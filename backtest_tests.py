"""Формальные тесты backtesting VaR (п.7): Kupiec, Christoffersen, Berkowitz."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _lr_pvalue(lr: float, df: int = 1) -> float:
    return float(stats.chi2.sf(max(lr, 0.0), df))


def kupiec_test(violations: np.ndarray, n: int = None, p0: float = 0.01) -> dict:
    """Kupiec (1995) LRuc: корректность частоты пробоев."""
    v = np.asarray(violations, dtype=bool)
    if n is None:
        n = len(v)
    x = int(v.sum())
    p_hat = x / n if n else 0.0
    if x == 0:
        lr = -2 * n * np.log(1 - p0)
    elif x == n:
        lr = -2 * n * np.log(p0)
    else:
        lr = -2 * (np.log((1 - p0) ** (n - x) * p0 ** x)
                   - np.log((1 - p_hat) ** (n - x) * p_hat ** x))
    p_val = _lr_pvalue(lr)
    return {"test": "Kupiec_LRuc", "statistic": float(lr), "p_value": p_val,
            "reject_H0_at_5pct": p_val < 0.05, "violations": x, "n": n}


def christoffersen_test(violations: np.ndarray) -> dict:
    """Christoffersen (1998): LRind (независимость) и LRcc (совмещённый)."""
    v = np.asarray(violations, dtype=int)
    n = len(v)
    if n < 2:
        return {"test": "Christoffersen", "statistic": np.nan, "p_value": np.nan,
                "reject_H0_at_5pct": False, "LRind": np.nan, "LRcc": np.nan}

    n00 = n01 = n10 = n11 = 0
    for i in range(1, n):
        a, b = v[i - 1], v[i]
        if a == 0 and b == 0:
            n00 += 1
        elif a == 0 and b == 1:
            n01 += 1
        elif a == 1 and b == 0:
            n10 += 1
        else:
            n11 += 1

    pi0 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi1 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11) if n > 1 else 0.0

    def _ll(n0, n1, p):
        if p <= 0:
            return n0 * 0 if n1 == 0 else -np.inf
        if p >= 1:
            return n1 * 0 if n0 == 0 else -np.inf
        return n0 * np.log(1 - p) + n1 * np.log(p)

    ll_ind = (_ll(n00, n01, pi0) + _ll(n10, n11, pi1)
              - _ll(n00 + n10, n01 + n11, pi))
    lr_ind = max(-2 * ll_ind, 0.0)

    x = int(v.sum())
    p_hat = x / n
    p0 = 0.01
    if x == 0 or x == n:
        lr_uc = kupiec_test(v, n, p0)["statistic"]
    else:
        lr_uc = -2 * (np.log((1 - p0) ** (n - x) * p0 ** x)
                      - np.log((1 - p_hat) ** (n - x) * p_hat ** x))
    lr_cc = lr_uc + lr_ind

    p_ind = _lr_pvalue(lr_ind)
    p_cc = _lr_pvalue(lr_cc)
    return {"test": "Christoffersen_LRcc", "statistic": float(lr_cc),
            "p_value": p_cc, "reject_H0_at_5pct": p_cc < 0.05,
            "LRind": float(lr_ind), "LRind_p": p_ind, "LRcc": float(lr_cc)}


def berkowitz_test(actual_pnl: np.ndarray, var_forecast: np.ndarray,
                   es_forecast: np.ndarray = None) -> dict:
    """Berkowitz et al. (2011) LRdb на нормализованных исключениях.

    H0: z_t ~ N(0,1), где z_t = (actual_pnl + VaR) / scale.
    scale оценивается по ES (если задан) или std(P&L).
    """
    pnl = np.asarray(actual_pnl, dtype=float)
    var_f = np.asarray(var_forecast, dtype=float)
    exc = pnl + var_f
    if es_forecast is not None:
        es_f = np.asarray(es_forecast, dtype=float)
        scale = np.where(es_f > 1e-6, es_f - var_f, np.nan)
        scale = np.where(scale > 1e-6, scale, np.nan)
        valid = np.isfinite(scale)
        z = np.zeros_like(exc)
        z[valid] = exc[valid] / scale[valid]
        z = z[valid]
    else:
        s = float(np.std(pnl, ddof=1))
        z = exc / s if s > 1e-12 else exc
    if len(z) < 3:
        return {"test": "Berkowitz_LRdb", "statistic": np.nan, "p_value": np.nan,
                "reject_H0_at_5pct": False}
    mu_hat = float(np.mean(z))
    sig_hat = float(np.std(z, ddof=1))
    sig_hat = max(sig_hat, 1e-6)
    ll_alt = np.sum(stats.norm.logpdf(z, mu_hat, sig_hat))
    ll_null = np.sum(stats.norm.logpdf(z, 0, 1))
    lr = max(-2 * (ll_null - ll_alt), 0.0)
    p_val = _lr_pvalue(lr, df=2)
    return {"test": "Berkowitz_LRdb", "statistic": float(lr), "p_value": p_val,
            "reject_H0_at_5pct": p_val < 0.05, "mu_hat": mu_hat, "sigma_hat": sig_hat}


SEGMENTS = {
    "total": ("pnl_total", "var_total", "viol_total"),
    "bonds": ("pnl_bonds", "var_bonds", "viol_bonds"),
    "equities": ("pnl_equities", "var_equities", "viol_equities"),
    "fx": ("pnl_fx", "var_fx", "viol_fx"),
}


def run_all_tests(backtest_df: pd.DataFrame,
                  out_path: str = "backtest_tests_results.csv") -> pd.DataFrame:
    """Прогон Kupiec, Christoffersen, Berkowitz по 4 сегментам."""
    rows = []
    for seg, (pnl_col, var_col, viol_col) in SEGMENTS.items():
        pnl = backtest_df[pnl_col].values
        var_f = backtest_df[var_col].values
        viol = backtest_df[viol_col].values

        for res in (kupiec_test(viol),
                    christoffersen_test(viol),
                    berkowitz_test(pnl, var_f)):
            rows.append({"segment": seg, **res})

    df = pd.DataFrame(rows)
    if out_path:
        df.to_csv(out_path, index=False)
    return df
