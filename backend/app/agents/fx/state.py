# ruff: noqa: E501
"""Current state of the rupee: how far and how fast it has moved, and which FX regime that is.

All changes are in PKR per unit of foreign currency, so POSITIVE = rupee DEPRECIATION.
Only data on or before the analysis date is used.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

D1M, D3M, D12M = 21, 63, 252  # trading days
Z_LOOKBACK = 756  # 3 years of 1-month changes for the "how unusual is this move" z-score
STRESS_1M, STRESS_3M, STRESS_Z = 2.0, 5.0, 2.0  # % , % , robust z

STRESS, APPRECIATION, CALM, UNKNOWN = "PKR stress", "PKR appreciation", "PKR calm", "unknown"


@dataclass
class FxState:
    last_date: str
    level_usd: float | None
    chg_1m: float | None  # basket % change, positive = rupee weaker
    chg_3m: float | None
    chg_12m: float | None
    usd_chg_1m: float | None
    usd_chg_3m: float | None
    vol_1m: float | None  # annualised % volatility of daily basket changes
    vol_pctile: float | None  # share of the past 3 years with lower 1-month volatility
    z_1m: float | None  # robust z-score of the 1-month change vs the past 3 years
    regime: str
    basket: dict[str, float]

    def as_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def basket_log_level(fx: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    cols = [c for c in weights if c in fx]
    lv = sum(weights[c] * np.log(fx[c].where(fx[c] > 0)) for c in cols)
    return pd.Series(lv, index=fx.index).dropna()


def _pct(lv: pd.Series, k: int) -> float | None:
    return float((np.exp(lv.iloc[-1] - lv.iloc[-1 - k]) - 1) * 100) if len(lv) > k else None


def _robust_z_last(a: np.ndarray) -> float:
    """Robust z-score of the last value against the whole window (median / scaled MAD)."""
    med = np.median(a)
    mad = np.median(np.abs(a - med)) * 1.4826
    return float((a[-1] - med) / mad) if mad > 0 else np.nan


def regime_of(chg_1m: float | None, chg_3m: float | None, z_1m: float | None) -> str:
    if chg_1m is None:
        return UNKNOWN
    if chg_1m > STRESS_1M or (chg_3m is not None and chg_3m > STRESS_3M) or (z_1m or 0) > STRESS_Z:
        return STRESS
    if chg_1m < -STRESS_1M or (chg_3m is not None and chg_3m < -STRESS_3M) or (z_1m or 0) < -STRESS_Z:
        return APPRECIATION
    return CALM


def fx_state(fx: pd.DataFrame, weights: dict[str, float], as_of: pd.Timestamp) -> FxState | None:
    f = fx[fx.index <= as_of]
    lv = basket_log_level(f, weights)
    if len(lv) < D1M + 2:
        return None
    d = lv.diff().dropna()
    m1 = (lv - lv.shift(D1M)).dropna()
    hist = m1.tail(Z_LOOKBACK)
    z = None
    if len(hist) >= 250:
        z = _robust_z_last(hist.to_numpy())
        z = None if np.isnan(z) else z
    vol = d.rolling(D1M).std() * np.sqrt(250) * 100
    vol_now = float(vol.iloc[-1]) if vol.notna().any() else None
    vh = vol.dropna().tail(Z_LOOKBACK)
    vp = float((vh < vol_now).mean()) if vol_now is not None and len(vh) >= 250 else None
    usd = basket_log_level(f, {"USD": 1.0}) if "USD" in f else pd.Series(dtype=float)
    c1, c3 = _pct(lv, D1M), _pct(lv, D3M)
    return FxState(
        last_date=str(lv.index[-1].date()),
        level_usd=float(f["USD"].dropna().iloc[-1]) if "USD" in f and f["USD"].notna().any() else None,
        chg_1m=c1,
        chg_3m=c3,
        chg_12m=_pct(lv, D12M),
        usd_chg_1m=_pct(usd, D1M) if len(usd) else None,
        usd_chg_3m=_pct(usd, D3M) if len(usd) else None,
        vol_1m=vol_now,
        vol_pctile=vp,
        z_1m=z,
        regime=regime_of(c1, c3, z),
        basket=weights,
    )


def regime_series(fx: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.Series:
    """FX regime label for every date (no look-ahead: each label uses data up to that day).
    Used by the walk-forward evaluation so reliability is measured per FX regime."""
    lv = basket_log_level(fx, weights or {"USD": 1.0})
    c1 = (np.exp(lv - lv.shift(D1M)) - 1) * 100
    c3 = (np.exp(lv - lv.shift(D3M)) - 1) * 100
    m1 = lv - lv.shift(D1M)
    z = m1.rolling(Z_LOOKBACK, min_periods=250).apply(_robust_z_last, raw=True)
    out = [
        regime_of(None if pd.isna(a) else a, None if pd.isna(b) else b, None if pd.isna(c) else c)
        for a, b, c in zip(c1, c3, z, strict=True)
    ]
    return pd.Series(out, index=lv.index)
