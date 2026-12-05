# ruff: noqa: E501
"""Market-implied FX exposure (augmented market model) and its blend with the company prior.

    r_stock,w = a + b * r_KSE100,w + g * r_FX,w + e_w          weekly log returns (Wed-Wed)

`g` is the FX exposure: the % move in the stock (beyond what the market explains) for a 1% move in
PKR per unit of foreign currency (positive r_FX = rupee weaker). Standard errors are Newey-West
(4 lags). The estimate is then blended with the profile prior by precision weighting (a normal
prior / normal likelihood posterior), so a noisy market estimate leans towards the business-model
prior and a precise one dominates it. Only data up to the analysis date is used.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

WEEK = "W-WED"  # Wednesday close avoids Friday/Monday holiday effects in both markets
WINDOW_WEEKS = 260  # 5 years: needs rupee episodes with real movement (2023-26 was a managed, flat rupee)
MIN_WEEKS = 78  # 1.5 years
NW_LAGS = 4
SHOCK = 0.01  # a week with the rupee >1% weaker counts as a depreciation shock
ROLL_WEEKS, ROLL_STEP, ROLL_MAX = 104, 13, 8  # stability check: 2-year windows, quarterly steps


def weekly_log_returns(s: pd.Series) -> pd.Series:
    s = s.dropna()
    s = s[s > 0]
    return np.log(s.resample(WEEK).last()).diff().dropna()


def basket_returns(fx_daily: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Weighted weekly log return of PKR per unit of the company's currency basket."""
    parts = [w * weekly_log_returns(fx_daily[c]) for c, w in weights.items() if c in fx_daily]
    if not parts:
        return pd.Series(dtype=float)
    return pd.concat(parts, axis=1).dropna().sum(axis=1)


def ols_nw(y: np.ndarray, X: np.ndarray, lags: int = NW_LAGS) -> tuple[np.ndarray, np.ndarray]:
    """OLS with an intercept; returns (coefficients, Newey-West standard errors)."""
    X = np.column_stack([np.ones(len(X)), X])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    xtx_inv = np.linalg.pinv(X.T @ X)
    xe = X * e[:, None]
    S = xe.T @ xe
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        G = xe[lag:].T @ xe[:-lag]
        S += w * (G + G.T)
    se = np.sqrt(np.clip(np.diag(xtx_inv @ S @ xtx_inv), 1e-18, None))
    return b, se


@dataclass
class Exposure:
    n_weeks: int
    window_start: str | None
    window_end: str | None
    beta_market: float | None
    gamma_market: float | None  # market-implied FX exposure
    se_market: float | None
    t_market: float | None
    shock_extra: float | None  # extra exposure in depreciation-shock weeks
    shock_t: float | None
    n_shock_weeks: int
    prior: float
    prior_se: float
    prior_basis: str
    gamma: float  # blended (posterior) exposure used by the agent
    se: float
    weight_market: float  # share of the blend that comes from the market estimate
    stability: float | None  # share of rolling 2y windows with the same sign as `gamma`
    n_roll: int
    r2: float | None

    def as_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def _blend(g: float | None, se: float | None, p: float, sp: float) -> tuple[float, float, float]:
    if g is None or se is None or not np.isfinite(g) or not np.isfinite(se) or se <= 0:
        return p, sp, 0.0
    wm, wp = 1 / se**2, 1 / sp**2
    post = (wm * g + wp * p) / (wm + wp)
    return float(post), float(np.sqrt(1 / (wm + wp))), float(wm / (wm + wp))


def estimate(
    stock_w: pd.Series,
    mkt_w: pd.Series,
    fx_w: pd.Series,
    prior: tuple[float, float, str],
    end: pd.Timestamp | None = None,
    window: int = WINDOW_WEEKS,
    min_weeks: int = MIN_WEEKS,
) -> Exposure:
    """Exposure as of `end` (inclusive) using at most `window` weeks of joint history."""
    d = pd.concat({"y": stock_w, "m": mkt_w, "fx": fx_w}, axis=1).dropna()
    if end is not None:
        d = d[d.index <= end]
    p, sp, basis = prior
    full = d
    d = d.tail(window)
    n = len(d)
    if n < min_weeks:
        g, se_p, wm = _blend(None, None, p, sp)
        return Exposure(n, None, None, None, None, None, None, None, None, 0, p, sp, basis,
                        g, se_p, wm, None, 0, None)
    y, X = d["y"].to_numpy(), d[["m", "fx"]].to_numpy()
    b, se = ols_nw(y, X)
    resid = y - np.column_stack([np.ones(n), X]) @ b
    r2 = 1 - resid.var() / y.var() if y.var() > 0 else None
    shock = (d["fx"] > SHOCK).astype(float)
    n_shock = int(shock.sum())
    s_extra = s_t = None
    if n_shock >= 6:
        b2, se2 = ols_nw(y, np.column_stack([X, d["fx"].to_numpy() * shock.to_numpy()]))
        s_extra, s_t = float(b2[3]), float(b2[3] / se2[3])
    g_m, se_m = float(b[2]), float(se[2])
    post, se_post, wm = _blend(g_m, se_m, p, sp)

    # sign stability over rolling 2-year windows (quarterly steps, most recent ROLL_MAX windows)
    signs = []
    ends = range(len(full), ROLL_WEEKS - 1, -ROLL_STEP)
    for e in list(ends)[:ROLL_MAX]:
        w = full.iloc[e - ROLL_WEEKS : e]
        bw, _ = ols_nw(w["y"].to_numpy(), w[["m", "fx"]].to_numpy(), lags=0)
        signs.append(np.sign(bw[2]))
    stab = float(np.mean([s == np.sign(post) for s in signs])) if signs and post != 0 else None
    return Exposure(
        n_weeks=n,
        window_start=str(d.index[0].date()),
        window_end=str(d.index[-1].date()),
        beta_market=float(b[1]),
        gamma_market=g_m,
        se_market=se_m,
        t_market=g_m / se_m,
        shock_extra=s_extra,
        shock_t=s_t,
        n_shock_weeks=n_shock,
        prior=p,
        prior_se=sp,
        prior_basis=basis,
        gamma=post,
        se=se_post,
        weight_market=wm,
        stability=stab,
        n_roll=len(signs),
        r2=float(r2) if r2 is not None else None,
    )
