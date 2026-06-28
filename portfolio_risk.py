"""Monte Carlo оценка VaR и ES портфеля по симулированным риск-факторам."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import pricing as P
import factor_simulation as FS

# контекст воркеров (initializer для multiprocessing)
_PNL_CTX: dict | None = None


def prepare_cashflows(path: str = "data/ofz_cashflows.csv") -> pd.DataFrame:
    cf = pd.read_csv(path, parse_dates=["date"])
    cf["ofz_id"] = cf["secid"].map(P.OFZ_ISIN_TO_ID)
    return cf


def load_market_snapshot(market_data: pd.DataFrame, date, cashflows: pd.DataFrame = None) -> dict:
    """Снимок рынка на date: кривая, цены, базовые уровни."""
    date = pd.Timestamp(date)
    row = market_data.loc[date]
    curve = P.get_rate_curve(date, market_data)
    prices = P.historical_prices(market_data, date)
    base_equity = {tk: float(row[f"STK_{tk}"]) for tk in P.STOCK_TICKERS}
    base_fx = {ccy: float(row[f"FX_{ccy}"]) for ccy in P.FX_CURRENCIES}
    return {
        "date": date,
        "curve": curve,
        "prices": prices,
        "base_equity": base_equity,
        "base_fx": base_fx,
        "cashflows": cashflows,
    }


def _prev_trading_date(market_data: pd.DataFrame, date) -> pd.Timestamp:
    date = pd.Timestamp(date)
    prior = market_data.index[market_data.index < date]
    if len(prior) == 0:
        raise ValueError(f"нет торговых дней до {date}")
    return prior[-1]


def _simulate_paths_loop(
    portfolio: dict,
    snapshot: dict,
    factor_paths: np.ndarray,
    factor_names: list[str],
    *,
    equity_fit: dict = None,
    idio_noise: bool = True,
    rate_loadings: pd.DataFrame = None,
    seed: int = P.RANDOM_SEED,
    show_progress: bool = False,
    progress_desc: str = "MC paths",
) -> dict:
    """Внутренний цикл MC по путям (один процесс)."""
    n_paths, horizon, _ = factor_paths.shape
    idx = {c: i for i, c in enumerate(factor_names)}
    cf = snapshot["cashflows"]
    base_curve = snapshot["curve"]
    asof = snapshot["date"]

    capital0 = float(portfolio["total_rub_capital"])
    rng = np.random.default_rng(seed + horizon)

    pnl_total = np.zeros(n_paths)
    pnl_bonds = np.zeros(n_paths)
    pnl_eq = np.zeros(n_paths)
    pnl_fx = np.zeros(n_paths)

    path_iter = range(n_paths)
    if show_progress:
        path_iter = tqdm(path_iter, desc=progress_desc, leave=False)

    for p in path_iter:
        capital = capital0
        prev_prices = dict(snapshot["prices"])
        cum_rate = np.zeros(3)
        seg_bonds = seg_eq = seg_fx = 0.0

        for h in range(horizon):
            holdings = P.build_holdings(portfolio, prev_prices, capital)
            bonds_start = sum(holdings[oid] * prev_prices[oid] for oid in portfolio["bonds"])
            eq_start = sum(holdings[tk] * prev_prices[tk] for tk in portfolio["equities"])
            fx_start = sum(holdings[ccy] * prev_prices[ccy] for ccy in portfolio["fx"])

            for k, col in enumerate(FS.RATE_COLS):
                cum_rate[k] += factor_paths[p, h, idx[col]]

            curve = P.pcs_to_curve(base_curve, cum_rate, rate_loadings)
            prices = {}
            for ofz_id in P.OFZ_IDS:
                clean_pct, _, _ = P.price_bond(ofz_id, asof, curve, cf)
                prices[ofz_id] = clean_pct / 100.0 * P._nominal(ofz_id, cf)
            for tk in P.STOCK_TICKERS:
                dr = factor_paths[p, h, idx[f"r_{tk}"]]
                if idio_noise and equity_fit:
                    dr += rng.normal(0, equity_fit[tk]["resid_std"])
                prices[tk] = prev_prices[tk] * np.exp(dr)
            for ccy in P.FX_CURRENCIES:
                dr = factor_paths[p, h, idx[f"r_{ccy}"]]
                prices[ccy] = prev_prices[ccy] * np.exp(dr)

            res = P.price_portfolio(
                portfolio, {"date": asof, "prices": prices},
                prev_prices, capital)

            seg_bonds += res["by_class"]["bonds"] - bonds_start
            seg_eq += res["by_class"]["equities"] - eq_start
            seg_fx += res["by_class"]["fx"] - fx_start

            capital = res["value"]
            prev_prices = prices

        pnl_total[p] = capital - capital0
        pnl_bonds[p] = seg_bonds
        pnl_eq[p] = seg_eq
        pnl_fx[p] = seg_fx

    return {"total": pnl_total, "bonds": pnl_bonds,
            "equities": pnl_eq, "fx": pnl_fx}


def _init_pnl_pool(ctx: dict) -> None:
    global _PNL_CTX
    _PNL_CTX = ctx


def _pnl_chunk_worker(task: tuple) -> dict:
    """Воркер: симуляция среза путей factor_paths[start:end]."""
    start, end, factor_paths, factor_names, seed = task
    ctx = _PNL_CTX
    chunk = factor_paths[start:end]
    return _simulate_paths_loop(
        ctx["portfolio"], ctx["snapshot"], chunk, factor_names,
        equity_fit=ctx.get("equity_fit"),
        idio_noise=ctx.get("idio_noise", True),
        rate_loadings=ctx.get("rate_loadings"),
        seed=seed,
        show_progress=False,
    )


def _merge_pnl_dicts(parts: list[dict]) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _resolve_n_jobs(n_jobs: int | None) -> int:
    if n_jobs is None or n_jobs < 0:
        return os.cpu_count() or 1
    return max(1, n_jobs)


def simulate_portfolio_pnl(
    portfolio: dict,
    snapshot: dict,
    factor_paths: np.ndarray,
    factor_names: list[str],
    *,
    equity_fit: dict = None,
    idio_noise: bool = True,
    rate_loadings: pd.DataFrame = None,
    seed: int = P.RANDOM_SEED,
    n_jobs: int = 1,
    show_progress: bool = False,
    progress_desc: str = "MC paths",
) -> dict:
    """P&L по сценариям: total, bonds, equities, fx — формы (n_paths,).

    n_jobs > 1 — параллель по чанкам MC-путей (отдельные процессы).
    show_progress — tqdm по путям (только при n_jobs == 1).
    """
    n_paths = factor_paths.shape[0]
    workers = _resolve_n_jobs(n_jobs if n_jobs != 1 else 1)

    if workers <= 1 or n_paths < 50:
        return _simulate_paths_loop(
            portfolio, snapshot, factor_paths, factor_names,
            equity_fit=equity_fit, idio_noise=idio_noise,
            rate_loadings=rate_loadings, seed=seed,
            show_progress=show_progress, progress_desc=progress_desc)

    chunk_size = max(1, int(np.ceil(n_paths / workers)))
    tasks = []
    for i, start in enumerate(range(0, n_paths, chunk_size)):
        end = min(start + chunk_size, n_paths)
        tasks.append((start, end, factor_paths, factor_names, seed + i))

    ctx = {
        "portfolio": portfolio,
        "snapshot": snapshot,
        "equity_fit": equity_fit,
        "idio_noise": idio_noise,
        "rate_loadings": rate_loadings,
    }

    parts = []
    with ProcessPoolExecutor(
        max_workers=min(workers, len(tasks)),
        initializer=_init_pnl_pool,
        initargs=(ctx,),
    ) as ex:
        futures = [ex.submit(_pnl_chunk_worker, t) for t in tasks]
        iterator = futures
        if show_progress:
            iterator = tqdm(futures, desc=progress_desc, leave=False)
        for fut in iterator:
            parts.append(fut.result())

    return _merge_pnl_dicts(parts)


def compute_var_es(pnl: np.ndarray, alpha_var: float = 0.01,
                   alpha_es: float = 0.025) -> dict:
    """VaR 99% и ES 97.5% в рублях (положительные = потери)."""
    pnl = np.asarray(pnl, dtype=float)
    loss = -pnl
    var = float(max(np.quantile(loss, 1.0 - alpha_var), 0.0))
    es_threshold = np.quantile(loss, 1.0 - alpha_es)
    tail = loss[loss >= es_threshold]
    es = float(tail.mean()) if len(tail) else float(es_threshold)
    return {
        "var": var,
        "es": es,
        "var_level_pnl": float(-var),
        "es_level_pnl": float(-es),
    }


def run_risk_report(
    portfolio: dict = None,
    as_of: str = "2025-12-02",
    horizons: list[int] = None,
    n_sim: int = 20_000,
    *,
    market_data: pd.DataFrame = None,
    cashflows: pd.DataFrame = None,
    risk_factors: pd.DataFrame = None,
    stock_pca: dict = None,
    fx_method: str = "bootstrap",
    seed: int = P.RANDOM_SEED,
    params: dict = None,
    out_path: str = "risk_report.csv",
    n_jobs: int | None = None,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """VaR/ES по портфелю и подпортфелям для горизонтов h."""
    if portfolio is None:
        portfolio = P.DEFAULT_PORTFOLIO
    if horizons is None:
        horizons = [1, 10]
    if market_data is None:
        market_data = pd.read_csv("data/data_clean.csv", parse_dates=["DATE"]).set_index("DATE")
    if cashflows is None:
        cashflows = prepare_cashflows()
    if risk_factors is None:
        risk_factors = FS.load_factor_history()

    workers = _resolve_n_jobs(n_jobs)

    prev = _prev_trading_date(market_data, as_of)
    snap_prev = load_market_snapshot(market_data, prev, cashflows)
    snap = {**snap_prev, "date": pd.Timestamp(as_of)}

    equity_fit = None
    if stock_pca is not None:
        equity_fit = P.equity_factor_fit(stock_pca, risk_factors)
    rate_ld = P.load_rate_pca_loadings()

    params = params if params is not None else FS.load_model_params()
    history = risk_factors
    corr = FS.estimate_corr_matrix(history)

    rows = []
    pnl_store = {}
    horizon_iter = horizons
    if show_progress:
        horizon_iter = tqdm(horizons, desc="VaR horizons")

    for h in horizon_iter:
        paths, names = FS.simulate_factor_paths(
            n_sim, h, as_of, params=params, history=history,
            corr=corr, fx_method=fx_method, seed=seed + h)
        pnls = simulate_portfolio_pnl(
            portfolio, snap, paths, names,
            equity_fit=equity_fit, rate_loadings=rate_ld, seed=seed + h,
            n_jobs=workers, show_progress=show_progress,
            progress_desc=f"MC h={h}")
        pnl_store[h] = pnls
        for seg in ("total", "bonds", "equities", "fx"):
            m = compute_var_es(pnls[seg])
            rows.append({"horizon": h, "segment": seg,
                         "VaR_99": m["var"], "ES_97_5": m["es"],
                         "mean_pnl": float(np.mean(pnls[seg])),
                         "std_pnl": float(np.std(pnls[seg]))})

    report = pd.DataFrame(rows)
    if out_path:
        report.to_csv(out_path, index=False)
    return report, pnl_store
