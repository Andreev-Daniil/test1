"""Бонусное задание (п.8): опционы Black-76 и ОФЗ со встроенными опционами."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

import pricing as P

BONUS_EVAL_DATE = "2025-06-16"
FUTURES_PRICE = 71.21
OPTION_EXPIRY = "2025-07-28"
EMBEDDED_OPTION_DATE = "2026-01-01"
BONUS_OFZ = "OFZ_26212"


def black76_price(F: float, K: float, T: float, r: float, sigma: float,
                   opt_type: str) -> float:
    """Цена опциона на фьючерс (Black-76). F, K — в USD/bbl; T — в годах."""
    if T <= 0:
        intrinsic = max(F - K, 0) if opt_type.upper() in ("C", "CALL") else max(K - F, 0)
        return float(intrinsic * np.exp(-r * T))
    if sigma <= 0:
        return float(max(F - K, 0) if opt_type.upper() in ("C", "CALL") else max(K - F, 0))
    d1 = (np.log(F / K) + 0.5 * sigma ** 2 * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    df = np.exp(-r * T)
    if opt_type.upper() in ("C", "CALL"):
        return float(df * (F * stats.norm.cdf(d1) - K * stats.norm.cdf(d2)))
    return float(df * (K * stats.norm.cdf(-d2) - F * stats.norm.cdf(-d1)))


def implied_vol(market_price: float, F: float, K: float, T: float, r: float,
                opt_type: str, vol_bounds=(1e-4, 5.0)) -> float:
    """Подразумеваемая волатильность Black-76."""
    if market_price <= 0 or T <= 0:
        return np.nan

    def obj(sig):
        return black76_price(F, K, T, r, sig, opt_type) - market_price

    try:
        lo, hi = vol_bounds
        if obj(lo) * obj(hi) > 0:
            return np.nan
        return float(brentq(obj, lo, hi))
    except (ValueError, RuntimeError):
        return np.nan


def _zcyc_rate(market_data: pd.DataFrame, date, tenor: float = 0.25) -> float:
    curve = P.get_rate_curve(date, market_data)
    return curve[tenor] / 100.0


def select_itm_options(chain: pd.DataFrame, F: float,
                       eval_date: str = BONUS_EVAL_DATE) -> dict:
    """1 ITM Call и 1 ITM Put с разными страйками."""
    calls = chain[chain["OPTTYPE"] == "C"].sort_values("STRIKE")
    puts = chain[chain["OPTTYPE"] == "P"].sort_values("STRIKE")
    call = calls[calls["STRIKE"] < F].iloc[-1] if (calls["STRIKE"] < F).any() else calls.iloc[0]
    put = puts[puts["STRIKE"] > F].iloc[0] if (puts["STRIKE"] > F).any() else puts.iloc[-1]
    return {
        "eval_date": eval_date,
        "F": F,
        "call": call.to_dict(),
        "put": put.to_dict(),
        "notional_rub": 1_000_000.0,
    }


def compare_option_prices(
    chain_path: str = "data/brent_options_BRQ5_20250616.csv",
    market_data: pd.DataFrame = None,
    eval_date: str = BONUS_EVAL_DATE,
    F: float = FUTURES_PRICE,
) -> pd.DataFrame:
    """Калибровка σ по цепочке и сравнение model vs market для ITM Call/Put."""
    chain = pd.read_csv(chain_path)
    if market_data is None:
        market_data = pd.read_csv("data/data_clean.csv", parse_dates=["DATE"]).set_index("DATE")

    r = _zcyc_rate(market_data, eval_date)
    expiry = pd.Timestamp(OPTION_EXPIRY)
    T = (expiry - pd.Timestamp(eval_date)).days / 365.0

    sel = select_itm_options(chain, F, eval_date)
    rows = []
    for label, opt in (("call", sel["call"]), ("put", sel["put"])):
        K = float(opt["STRIKE"])
        mkt = float(opt["PRICE"])
        iv = implied_vol(mkt, F, K, T, r, label)
        model = black76_price(F, K, T, r, iv, label) if np.isfinite(iv) else np.nan
        rows.append({
            "type": label.upper(), "SECID": opt["SECID"], "strike": K,
            "market": mkt, "model": model, "iv": iv, "T_years": T, "r": r,
            "error": model - mkt if np.isfinite(model) else np.nan,
        })
    return pd.DataFrame(rows)


def price_plain_bond(ofz_id: str, asof, curve: dict, cashflows: pd.DataFrame) -> float:
    clean, _, _ = P.price_bond(ofz_id, asof, curve, cashflows)
    return clean / 100.0 * P._nominal(ofz_id, cashflows)


def _bond_cashflow_dates(ofz_id: str, asof, cashflows: pd.DataFrame,
                         option_date=None) -> list:
    asof = pd.Timestamp(asof)
    sub = cashflows[(cashflows["ofz_id"] == ofz_id) & (cashflows["date"] > asof)]
    if option_date is not None:
        opt = pd.Timestamp(option_date)
        sub = sub[sub["date"] <= opt]
    return list(zip(sub["date"], sub["value"].astype(float)))


def _pv_flows(flows: list, asof, curve: dict, terminal_value: float = 0.0,
              terminal_date=None) -> float:
    asof = pd.Timestamp(asof)
    pv = 0.0
    for d, v in flows:
        tau = (pd.Timestamp(d) - asof).days / P.YEAR_BASIS
        if tau <= 0:
            continue
        df = float(P.discount_factors(curve, tau)[0])
        pv += v * df
    if terminal_value and terminal_date:
        tau = (pd.Timestamp(terminal_date) - asof).days / P.YEAR_BASIS
        if tau > 0:
            pv += terminal_value * float(P.discount_factors(curve, tau)[0])
    return pv


def price_putable_bond(ofz_id: str, asof, curve: dict, cashflows: pd.DataFrame,
                       option_date: str = EMBEDDED_OPTION_DATE,
                       strike_pct: float = 100.0) -> float:
    """ОФЗ с put-офертой: на дату опциона держатель может предъявить по номиналу."""
    asof = pd.Timestamp(asof)
    opt = pd.Timestamp(option_date)
    nominal = P._nominal(ofz_id, cashflows)
    strike = strike_pct / 100.0 * nominal

    flows_to_opt = _bond_cashflow_dates(ofz_id, asof, cashflows, option_date)
    flows_after = _bond_cashflow_dates(ofz_id, opt, cashflows, option_date=None)

    continuation = _pv_flows(flows_after, opt, curve) if flows_after else 0.0
    value_at_opt = max(continuation, strike)
    return _pv_flows(flows_to_opt, asof, curve,
                     terminal_value=value_at_opt, terminal_date=opt)


def price_callable_bond(ofz_id: str, asof, curve: dict, cashflows: pd.DataFrame,
                        option_date: str = EMBEDDED_OPTION_DATE,
                        strike_pct: float = 100.0) -> float:
    """ОФЗ с call-отзывом: эмитент может отозвать по номиналу."""
    asof = pd.Timestamp(asof)
    opt = pd.Timestamp(option_date)
    nominal = P._nominal(ofz_id, cashflows)
    strike = strike_pct / 100.0 * nominal

    flows_to_opt = _bond_cashflow_dates(ofz_id, asof, cashflows, option_date)
    flows_after = _bond_cashflow_dates(ofz_id, opt, cashflows, option_date=None)

    continuation = _pv_flows(flows_after, opt, curve) if flows_after else 0.0
    value_at_opt = min(continuation, strike)
    return _pv_flows(flows_to_opt, asof, curve,
                     terminal_value=value_at_opt, terminal_date=opt)


def compare_embedded_bonds(
    ofz_id: str = BONUS_OFZ,
    asof: str = "2025-12-02",
    market_data: pd.DataFrame = None,
    cashflows: pd.DataFrame = None,
) -> pd.DataFrame:
    """Сравнение plain / putable / callable ОФЗ."""
    if market_data is None:
        market_data = pd.read_csv("data/data_clean.csv", parse_dates=["DATE"]).set_index("DATE")
    if cashflows is None:
        from portfolio_risk import prepare_cashflows
        cashflows = prepare_cashflows()

    curve = P.get_rate_curve(asof, market_data)
    plain = price_plain_bond(ofz_id, asof, curve, cashflows)
    putable = price_putable_bond(ofz_id, asof, curve, cashflows)
    callable_b = price_callable_bond(ofz_id, asof, curve, cashflows)
    mkt = float(market_data.loc[pd.Timestamp(asof), ofz_id]) / 100.0 * P._nominal(ofz_id, cashflows)

    return pd.DataFrame([
        {"variant": "plain", "price_rub": plain, "vs_plain": 0.0, "vs_market": plain - mkt},
        {"variant": "putable (put 01.01.2026)", "price_rub": putable,
         "vs_plain": putable - plain, "vs_market": putable - mkt},
        {"variant": "callable (call 01.01.2026)", "price_rub": callable_b,
         "vs_plain": callable_b - plain, "vs_market": callable_b - mkt},
        {"variant": "market", "price_rub": mkt, "vs_plain": mkt - plain, "vs_market": 0.0},
    ])


def describe_main_code_changes() -> str:
    return """## Модификация основного кода для инструментов из доп. портфелей

1. **`pricing.price_instrument()`** — добавить типы:
   - `futures_option`: Black-76 по F, K, T, σ; базовый актив — фьючерс Brent.
   - `putable_bond` / `callable_bond`: backward induction на денежных потоках с датой опциона.

2. **`factor_simulation.py`** — расширить вектор факторов:
   - implied vol surface (или ATM σ Brent) как GARCH/t-фактор;
   - для embedded options — те же RATE_PC, что и для plain ОФЗ.

3. **`portfolio_risk.simulate_portfolio_pnl()`** — ветки переоценки опционов
   (нелинейно по F и σ) и callable/putable ОФЗ (сравнение DCF и страйка на дату опциона).

4. **`DEFAULT_PORTFOLIO`** — словарь позиций с полями `type`, `strike`, `expiry`, `option_kind`.

5. **Backtesting** — для опционов нужен Greeks-aware VaR или полная переоценка
   по симулированным F и σ на каждом шаге MC.
"""
