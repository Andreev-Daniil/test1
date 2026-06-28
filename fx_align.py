"""Выравнивание FX-рядов (ЦБ / MOEX) к календарю MOEX и пересборка r_USD, r_EUR."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model

import factor_simulation as FS

FX_CCYS = ["USD", "EUR"]
FX_RETURN_COLS = [f"r_{c}" for c in FX_CCYS]


def moex_calendar(market_data: pd.DataFrame = None) -> pd.DatetimeIndex:
    if market_data is None:
        market_data = pd.read_csv(
            "data/data_clean.csv", parse_dates=["DATE"]
        ).set_index("DATE")
    return market_data.index.sort_values()


def load_cbr_fx(path: str = "data/fx_prices.csv") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["TRADEDATE"]).set_index("TRADEDATE").sort_index()
    return df[FX_CCYS].astype(float)


def load_moex_fx(path: str = "data/fx_prices_moex.csv") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["TRADEDATE"]).set_index("TRADEDATE").sort_index()
    return df[FX_CCYS].astype(float)


def align_fx_to_calendar(
    fx_levels: pd.DataFrame,
    calendar: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Последний известный курс на дату ≤ t (merge_asof), без ffill-артефактов."""
    left = pd.DataFrame({"DATE": pd.DatetimeIndex(calendar).sort_values()})
    right = fx_levels.sort_index().reset_index()
    date_col = right.columns[0]
    right = right.rename(columns={date_col: "DATE"})
    merged = pd.merge_asof(left, right, on="DATE", direction="backward")
    return merged.set_index("DATE")[FX_CCYS]


def fx_log_returns(levels: pd.DataFrame) -> pd.DataFrame:
    ret = np.log(levels).diff()
    return ret.rename(columns={c: f"r_{c}" for c in FX_CCYS})


def build_fx_levels(source: str, calendar: pd.DatetimeIndex = None) -> pd.DataFrame:
    """Уровни FX на календаре MOEX: source in ('cbr_asof', 'moex_asof')."""
    if calendar is None:
        calendar = moex_calendar()
    if source == "cbr_asof":
        raw = load_cbr_fx()
    elif source == "moex_asof":
        raw = load_moex_fx()
    else:
        raise ValueError(f"unknown FX source: {source!r}")
    return align_fx_to_calendar(raw, calendar)


def compare_fx_sources(calendar: pd.DatetimeIndex = None) -> pd.DataFrame:
    """Сводная статистика CBR-asof vs MOEX-asof."""
    if calendar is None:
        calendar = moex_calendar()
    rows = []
    levels = {}
    for src in ("cbr_asof", "moex_asof"):
        lv = build_fx_levels(src, calendar)
        levels[src] = lv
        ret = fx_log_returns(lv)
        for ccy in FX_CCYS:
            col = f"r_{ccy}"
            r = ret[col].dropna()
            rows.append({
                "source": src,
                "ccy": ccy,
                "zero_pct": float((r == 0).mean() * 100),
                "mean": float(r.mean()),
                "std": float(r.std()),
                "kurtosis": float(r.kurtosis()),
                "n_obs": int(len(r)),
            })
    stats = pd.DataFrame(rows)
    usd_cbr = levels["cbr_asof"]["USD"]
    usd_moex = levels["moex_asof"]["USD"]
    overlap = pd.concat([usd_cbr, usd_moex], axis=1, keys=["cbr", "moex"]).dropna()
    if len(overlap):
        stats.attrs["usd_level_corr"] = float(overlap.corr().iloc[0, 1])
        stats.attrs["usd_mean_abs_diff_pct"] = float(
            (overlap["moex"] / overlap["cbr"] - 1).abs().mean() * 100
        )
    return stats


def _fit_one_garch(series: pd.Series) -> dict:
    s = series.dropna()
    best = None
    for dist in ("normal", "t"):
        try:
            model = arch_model(s * 100.0, vol="GARCH", p=1, q=1, dist=dist, rescale=False)
            res = model.fit(disp="off", show_warning=False)
            aic = float(res.aic)
            if best is None or aic < best["aic"]:
                best = {"aic": aic, "dist": dist, "res": res}
        except Exception:
            continue
    if best is None:
        raise RuntimeError(f"GARCH fit failed for {series.name}")
    p = best["res"].params
    rec = {
        "model_type": "GARCH",
        "best_dist": best["dist"],
        "aic": best["aic"],
        "mu": float(p.get("mu", 0.0)),
        "omega": float(p["omega"]),
        "alpha1": float(p["alpha[1]"]),
        "beta1": float(p["beta[1]"]),
    }
    if best["dist"] == "t" and "nu" in p.index:
        rec["nu"] = float(p["nu"])
    return rec


def fit_fx_garch_params(
    risk_factors: pd.DataFrame,
    out_path: str | Path | None = None,
) -> dict:
    """GARCH(1,1) только для r_USD, r_EUR по обновлённому ряду."""
    out = {}
    for col in FX_RETURN_COLS:
        out[col] = _fit_one_garch(risk_factors[col])
    if out_path:
        rows = []
        for factor, rec in out.items():
            row = {"factor": factor, **rec}
            rows.append(row)
        pd.DataFrame(rows).to_csv(out_path, index=False)
    return out


def patch_risk_factors_fx(
    base_factors: pd.DataFrame,
    fx_source: str,
    calendar: pd.DatetimeIndex = None,
) -> pd.DataFrame:
    """Копия risk_factors с заменёнными r_USD, r_EUR."""
    if calendar is None:
        calendar = base_factors.index
    levels = build_fx_levels(fx_source, calendar)
    out = base_factors.copy()
    rets = fx_log_returns(levels)
    for ccy in FX_CCYS:
        out[f"r_{ccy}"] = rets[f"r_{ccy}"]
    return out


def load_factor_history_fx(
    source: str = "moex_asof",
    base_path: str = "risk_factors_output/risk_factors.csv",
    market_data: pd.DataFrame = None,
) -> pd.DataFrame:
    base = pd.read_csv(base_path, parse_dates=["DATE"]).set_index("DATE").sort_index()
    cal = base.index if market_data is None else market_data.index
    patched = patch_risk_factors_fx(base, source, cal)
    return patched[FS.FACTOR_COLS]


def load_model_params_fx(
    source: str = "moex_asof",
    base_path: str = "model_params.csv",
    risk_factors: pd.DataFrame = None,
    market_data: pd.DataFrame = None,
) -> dict:
    """Базовые model_params + пересчитанные GARCH для FX."""
    params = FS.load_model_params(base_path)
    if risk_factors is None:
        risk_factors = load_factor_history_fx(source, market_data=market_data)
    fx_params = fit_fx_garch_params(risk_factors)
    merged = copy.deepcopy(params)
    merged.update(fx_params)
    return merged


def choose_fx_source(compare_stats: pd.DataFrame = None) -> str:
    """Эвристика: меньше нулей и |mean| ближе к 0 → предпочтительнее MOEX."""
    if compare_stats is None:
        compare_stats = compare_fx_sources()
    sub = compare_stats[compare_stats["ccy"] == "USD"].set_index("source")
    scores = {}
    for src in sub.index:
        scores[src] = sub.loc[src, "zero_pct"] + abs(sub.loc[src, "mean"]) * 1e4
    return min(scores, key=scores.get)
