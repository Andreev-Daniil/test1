"""Симуляция совместных траекторий риск-факторов для VaR/ES.

Совместность: Gaussian copula (Cholesky исторической корреляции).
Ставки: iid Student-t (RATE_PC1-3). Доходности: GARCH(1,1) с t/normal инновациями.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import pricing as P

RATE_COLS = ["RATE_PC1", "RATE_PC2", "RATE_PC3"]
RETURN_COLS = [f"r_{tk}" for tk in P.STOCK_TICKERS] + [f"r_{c}" for c in P.FX_CURRENCIES] + ["r_BRENT"]
FACTOR_COLS = RATE_COLS + RETURN_COLS


def load_model_params(path: str = "model_params.csv") -> dict:
    """Парсинг model_params.csv в словарь {factor: {model_type, ...}}."""
    df = pd.read_csv(path)
    out = {}
    for _, row in df.iterrows():
        f = row["factor"]
        rec = {"model_type": row["model_type"], "best_dist": row.get("best_dist", "")}
        for col in ("df", "loc", "scale", "mu", "omega", "alpha[1]", "beta[1]", "nu"):
            if col in row and pd.notna(row[col]):
                key = col.replace("[1]", "1")
                rec[key] = float(row[col])
        out[f] = rec
    return out


def load_factor_history(path: str = "risk_factors_output/risk_factors.csv") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["DATE"]).set_index("DATE").sort_index()
    return df[FACTOR_COLS]


def estimate_corr_matrix(factors: pd.DataFrame = None) -> pd.DataFrame:
    if factors is None:
        factors = load_factor_history()
    return factors.corr()


def _cholesky_corr(corr: pd.DataFrame) -> np.ndarray:
    c = corr.values.astype(float)
    c = (c + c.T) / 2
    eigvals = np.linalg.eigvalsh(c)
    if eigvals.min() < 1e-8:
        c += (1e-6 - eigvals.min()) * np.eye(len(c))
    return np.linalg.cholesky(c)


def init_garch_states(params: dict, history: pd.DataFrame, as_of) -> dict:
    """Условная волатильность GARCH на конец as_of (фильтрация по истории ≤ as_of)."""
    as_of = pd.Timestamp(as_of)
    hist = history.loc[:as_of]
    states = {}
    for col in RETURN_COLS:
        p = params[col]
        mu = _effective_mu(col, p.get("mu", 0.0))
        omega = p["omega"]
        alpha = p["alpha1"]
        beta = p["beta1"]
        r = hist[col].values - mu
        var = float(np.var(r)) if len(r) > 1 else omega / (1 - alpha - beta)
        for eps in r:
            var = omega + alpha * eps ** 2 + beta * var
        states[col] = {"mu": mu, "sigma": float(np.sqrt(max(var, 1e-12))),
                       "omega": omega, "alpha": alpha, "beta": beta,
                       "nu": p.get("nu"), "dist": p.get("best_dist", "normal")}
    return states


def _t_innovation(z: np.ndarray, nu: float) -> np.ndarray:
    u = stats.norm.cdf(z)
    u = np.clip(u, 1e-10, 1 - 1e-10)
    raw = stats.t.ppf(u, nu)
    return raw / np.sqrt(nu / (nu - 2)) if nu > 2 else raw


def _rate_shock(z: np.ndarray, p: dict) -> np.ndarray:
    u = stats.norm.cdf(z)
    u = np.clip(u, 1e-10, 1 - 1e-10)
    return stats.t.ppf(u, p["df"]) * p["scale"] + p["loc"]


FX_BOOTSTRAP_COLS = [f"r_{c}" for c in P.FX_CURRENCIES]


def _fx_zero_inflated_sample(
    history: pd.DataFrame,
    col: str,
    as_of,
    rng: np.random.Generator,
    n_paths: int,
) -> np.ndarray:
    """Zero-inflated historical bootstrap: r=0 или выборка ненулевых приращений."""
    s = history.loc[:pd.Timestamp(as_of), col].dropna()
    p_zero = float((s == 0.0).mean()) if len(s) else 0.0
    nz = s[s != 0.0].values
    pool = nz if len(nz) else s.values
    pool = pool[np.isfinite(pool)]
    if len(pool) == 0:
        return np.zeros(n_paths)
    draws = rng.choice(pool, size=n_paths)
    if p_zero > 0:
        mask = rng.random(n_paths) < p_zero
        draws = draws.copy()
        draws[mask] = 0.0
    return draws


def _effective_mu(col: str, mu: float) -> float:
    """FX: MLE mu на разреженном ряду ЦБ мог быть артефактом; используем 0."""
    if col in FX_BOOTSTRAP_COLS and abs(mu) > 1e-3:
        return 0.0
    return mu


def simulate_factor_paths(
    n_paths: int,
    horizon: int,
    as_of,
    *,
    params: dict = None,
    history: pd.DataFrame = None,
    corr: pd.DataFrame = None,
    fx_method: str = "garch",
    seed: int = P.RANDOM_SEED,
) -> tuple[np.ndarray, list[str]]:
    """Симуляция факторов: (n_paths, horizon, n_factors) и список имён факторов.

    fx_method: 'garch' | 'bootstrap' (для r_USD/r_EUR — zero-inflated historical).
    """
    if params is None:
        params = load_model_params()
    if history is None:
        history = load_factor_history()
    if corr is None:
        corr = estimate_corr_matrix(history)

    as_of = pd.Timestamp(as_of)
    garch_states = init_garch_states(params, history, as_of)
    L = _cholesky_corr(corr)
    cols = FACTOR_COLS
    n_f = len(cols)
    col_idx = {c: i for i, c in enumerate(cols)}
    rng = np.random.default_rng(seed)

    paths = np.zeros((n_paths, horizon, n_f))
    sigmas = {c: np.full(n_paths, garch_states[c]["sigma"]) for c in RETURN_COLS}
    use_fx_bootstrap = fx_method == "bootstrap"

    for h in range(horizon):
        z = rng.standard_normal((n_paths, n_f))
        corr_z = z @ L.T

        for col in RATE_COLS:
            j = col_idx[col]
            paths[:, h, j] = _rate_shock(corr_z[:, j], params[col])

        for col in RETURN_COLS:
            j = col_idx[col]
            st = garch_states[col]
            mu = _effective_mu(col, st["mu"])
            omega, alpha, beta = st["omega"], st["alpha"], st["beta"]
            if use_fx_bootstrap and col in FX_BOOTSTRAP_COLS:
                r = _fx_zero_inflated_sample(history, col, as_of, rng, n_paths)
                paths[:, h, j] = r
                sigmas[col] = np.sqrt(np.maximum(
                    omega + alpha * (r - mu) ** 2 + beta * sigmas[col] ** 2, 1e-12))
                continue
            if st["dist"] == "t" and st.get("nu"):
                eps = _t_innovation(corr_z[:, j], st["nu"])
            else:
                eps = corr_z[:, j]
            r = mu + sigmas[col] * eps
            paths[:, h, j] = r
            sigmas[col] = np.sqrt(np.maximum(
                omega + alpha * (r - mu) ** 2 + beta * sigmas[col] ** 2, 1e-12))

    return paths, cols


def factor_index_map() -> dict:
    return {c: i for i, c in enumerate(FACTOR_COLS)}
