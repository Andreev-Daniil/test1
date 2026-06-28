"""Rolling backtesting VaR за 2025 год (п.6 задания)."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats
from tqdm.auto import tqdm

import pricing as P
import factor_simulation as FS
import portfolio_risk as PR

# контекст воркеров rolling VaR
_ROLLING_CTX: dict | None = None


def actual_pnl_series(portfolio: dict, market_data: pd.DataFrame,
                      start: str = "2025-01-01", end: str = "2025-12-30") -> pd.DataFrame:
    """Фактический дневной P&L total и по классам."""
    bt = P.backtest_portfolio(portfolio, market_data, start, end)
    out = pd.DataFrame(index=bt.index)
    out["pnl_total"] = bt["pnl"]
    out["pnl_bonds"] = bt["bonds"].diff()
    out["pnl_equities"] = bt["equities"].diff()
    out["pnl_fx"] = bt["fx"].diff()
    out.iloc[0, 1:] = 0.0
    return out


def _var_one_day(portfolio, market_data, cashflows, as_of, n_sim, params, history,
                 corr, equity_fit, rate_ld, fx_method, seed,
                 pnl_n_jobs: int = 1) -> dict:
    prev = PR._prev_trading_date(market_data, as_of)
    snap = PR.load_market_snapshot(market_data, prev, cashflows)
    snap["date"] = pd.Timestamp(as_of)

    paths, names = FS.simulate_factor_paths(
        n_sim, 1, as_of, params=params, history=history.loc[:prev],
        corr=corr, fx_method=fx_method, seed=seed)
    pnls = PR.simulate_portfolio_pnl(
        portfolio, snap, paths, names,
        equity_fit=equity_fit, rate_loadings=rate_ld, seed=seed,
        n_jobs=pnl_n_jobs, show_progress=False)
    out = {}
    for seg in ("total", "bonds", "equities", "fx"):
        out[seg] = PR.compute_var_es(pnls[seg])["var"]
    return out


def _init_rolling_pool(ctx: dict) -> None:
    global _ROLLING_CTX
    _ROLLING_CTX = ctx


def _rolling_var_worker(task: tuple) -> dict:
    """Воркер: VaR на один торговый день."""
    i, d, seed = task
    ctx = _ROLLING_CTX
    v = _var_one_day(
        ctx["portfolio"], ctx["market_data"], ctx["cashflows"], d,
        ctx["n_sim"], ctx["params"], ctx["risk_factors"], ctx["corr"],
        ctx["equity_fit"], ctx["rate_ld"], ctx["fx_method"], seed,
        pnl_n_jobs=ctx.get("pnl_n_jobs", 1),
    )
    return {"date": d, **{f"var_{k}": v[k] for k in v}}


def _resolve_n_jobs(n_jobs: int | None) -> int:
    if n_jobs is None or n_jobs < 0:
        return os.cpu_count() or 1
    return max(1, n_jobs)


def rolling_var(portfolio: dict, market_data: pd.DataFrame,
                eval_dates: pd.DatetimeIndex, n_sim: int = 5000,
                *, cashflows: pd.DataFrame = None,
                risk_factors: pd.DataFrame = None,
                stock_pca: dict = None,
                fx_method: str = "bootstrap",
                params: dict = None,
                seed: int = P.RANDOM_SEED,
                n_jobs: int | None = None,
                show_progress: bool = True,
                pnl_n_jobs: int = 1) -> pd.DataFrame:
    """VaR 99% (1 день) на каждую дату eval_dates.

    n_jobs — параллель по торговым дням.
    pnl_n_jobs — параллель по MC-путям внутри дня (обычно 1, если n_jobs > 1).
    """
    if cashflows is None:
        cashflows = PR.prepare_cashflows()
    if risk_factors is None:
        risk_factors = FS.load_factor_history()

    params = params if params is not None else FS.load_model_params()
    corr = FS.estimate_corr_matrix(risk_factors)
    rate_ld = P.load_rate_pca_loadings()
    equity_fit = P.equity_factor_fit(stock_pca, risk_factors) if stock_pca else None

    workers = _resolve_n_jobs(n_jobs)
    tasks = [(i, d, seed + i) for i, d in enumerate(eval_dates)]

    if workers <= 1 or len(tasks) < 2:
        rows = []
        iterator = tasks
        if show_progress:
            iterator = tqdm(tasks, desc="Rolling VaR (days)")
        for i, d, s in iterator:
            v = _var_one_day(
                portfolio, market_data, cashflows, d, n_sim, params,
                risk_factors, corr, equity_fit, rate_ld, fx_method, s,
                pnl_n_jobs=pnl_n_jobs)
            rows.append({"date": d, **{f"var_{k}": v[k] for k in v}})
        return pd.DataFrame(rows).set_index("date")

    ctx = {
        "portfolio": portfolio,
        "market_data": market_data,
        "cashflows": cashflows,
        "n_sim": n_sim,
        "params": params,
        "risk_factors": risk_factors,
        "corr": corr,
        "equity_fit": equity_fit,
        "rate_ld": rate_ld,
        "fx_method": fx_method,
        "pnl_n_jobs": pnl_n_jobs,
    }

    rows = []
    with ProcessPoolExecutor(
        max_workers=min(workers, len(tasks)),
        initializer=_init_rolling_pool,
        initargs=(ctx,),
    ) as ex:
        futures = [ex.submit(_rolling_var_worker, t) for t in tasks]
        iterator = futures
        if show_progress:
            iterator = tqdm(futures, desc=f"Rolling VaR ({len(tasks)} days, {workers} workers)")
        for fut in iterator:
            rows.append(fut.result())

    df = pd.DataFrame(rows).set_index("date").sort_index()
    return df


def count_violations(actual_pnl: np.ndarray, var_forecast: np.ndarray,
                     p0: float = 0.01) -> dict:
    """Пробои VaR: actual P&L < -VaR (убыток превышает VaR)."""
    actual = np.asarray(actual_pnl, dtype=float)
    var_f = np.asarray(var_forecast, dtype=float)
    violations = actual < -var_f
    n = len(actual)
    x = int(violations.sum())
    p_hat = x / n if n else 0.0
    p_val = float(stats.binom.sf(x - 1, n, p0)) if n else 1.0
    return {"n": n, "violations": x, "rate": p_hat,
            "expected_rate": p0, "binom_pvalue": p_val}


def run_backtest_2025(
    portfolio: dict = None,
    n_sim: int = 5000,
    *,
    market_data: pd.DataFrame = None,
    cashflows: pd.DataFrame = None,
    risk_factors: pd.DataFrame = None,
    stock_pca: dict = None,
    fx_method: str = "bootstrap",
    params: dict = None,
    seed: int = P.RANDOM_SEED,
    out_path: str = "var_backtest_2025.csv",
    n_jobs: int | None = None,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Backtesting 1-дневного VaR 99% на каждый торговый день 2025."""
    if portfolio is None:
        portfolio = P.DEFAULT_PORTFOLIO
    if market_data is None:
        market_data = pd.read_csv("data/data_clean.csv", parse_dates=["DATE"]).set_index("DATE")
    if cashflows is None:
        cashflows = PR.prepare_cashflows()
    if risk_factors is None:
        risk_factors = FS.load_factor_history()

    actual = actual_pnl_series(portfolio, market_data, "2025-01-01", "2025-12-30")
    eval_dates = actual.index[1:]

    workers = _resolve_n_jobs(n_jobs)
    print(f"Rolling VaR: {len(eval_dates)} дней, n_sim={n_sim}, workers={workers}")
    var_df = rolling_var(
        portfolio, market_data, eval_dates, n_sim,
        cashflows=cashflows, risk_factors=risk_factors,
        stock_pca=stock_pca, fx_method=fx_method, params=params, seed=seed,
        n_jobs=n_jobs, show_progress=show_progress, pnl_n_jobs=1)

    bt = actual.loc[eval_dates].join(var_df, how="inner")
    bt["viol_total"] = bt["pnl_total"] < -bt["var_total"]
    bt["viol_bonds"] = bt["pnl_bonds"] < -bt["var_bonds"]
    bt["viol_equities"] = bt["pnl_equities"] < -bt["var_equities"]
    bt["viol_fx"] = bt["pnl_fx"] < -bt["var_fx"]

    if out_path:
        bt.to_csv(out_path)
    return bt
