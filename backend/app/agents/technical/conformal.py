"""Split-conformal 90% range for the 20-trading-day return relative to the KSE-100. Owner: Fatima.

Why: the agent's confidence (reliability x data quality) is a track-record weight for synthesis and
is low by construction. Users also need an uncertainty statement whose stated level is TRUE. A
conformal range gives one: "in back-tests the outcome fell inside ranges built this way 90% of the
time". A weak model does not get a high number; it gets a WIDE range (Vovk, Gammerman & Shafer
2005; Angelopoulos & Bates 2021; Gibbs & Candes 2021 on coverage under distribution shift).

Recipe (fitted on the 12-month calibration block, the same block the probability calibrator uses):
    target       z = 20-day excess return vs KSE-100 / (60-day daily vol x sqrt(20))   (the label)
    centre       m = sum_k P_cal(k) x mean z of class k in the calibration block
    nonconformity s = |z - m|
    q            = the ceil((n + 1)(1 - alpha)) / n empirical quantile of s     (alpha = 0.10)
    range (z)    = [m - q, m + q];  in % excess return: z x today's 20-day volatility x 100
Because z is volatility-scaled, the range is automatically wider for more volatile stocks.

Caveat: overlapping 20-day labels and changing markets mean the data are not exchangeable, so the
90% is not a theorem here; it is CHECKED out of sample by scripts/train_technical_model.py
(card["conformal"]["coverage"]).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

ALPHA = 0.10
HORIZON = 20
VOL_WINDOW = 60


def fit(z: np.ndarray, p_cal: np.ndarray, y: np.ndarray, alpha: float = ALPHA) -> dict:
    """Fit on a calibration block: z (n,), calibrated probabilities (n, 3), classes y (n,)."""
    z = np.asarray(z, float)
    overall = float(np.mean(z))
    mu = [float(np.mean(z[y == k])) if np.any(y == k) else overall for k in range(3)]
    m = np.asarray(p_cal, float) @ np.asarray(mu)
    s = np.abs(z - m)
    n = len(s)
    level = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
    q = float(np.quantile(s, level, method="higher"))
    # reference: the same recipe with NO model (centre 0); shows whether the model narrows the range
    q0 = float(np.quantile(np.abs(z), level, method="higher"))
    return {"alpha": alpha, "q": q, "mu": mu, "n": int(n), "q_no_model": q0}


def centre(conf: dict, p_cal: np.ndarray) -> np.ndarray:
    return np.atleast_2d(np.asarray(p_cal, float)) @ np.asarray(conf["mu"])


def interval_z(conf: dict, p_cal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = centre(conf, p_cal)
    return m - conf["q"], m + conf["q"]


def vol_20d(close: pd.Series) -> float | None:
    """Today's 20-day volatility (fraction), the same scale used to build the label z."""
    r = np.log(close / close.shift()).dropna().tail(VOL_WINDOW)
    if len(r) < VOL_WINDOW // 2:
        return None
    v = float(r.std() * math.sqrt(HORIZON))
    return v if np.isfinite(v) and v > 0 else None


def range_pct(conf: dict | None, p_cal: np.ndarray, vol: float | None) -> dict | None:
    """The 90% range in % excess return vs KSE-100 over the next 20 trading days."""
    if not conf or vol is None:
        return None
    lo, hi = interval_z(conf, p_cal)
    m = centre(conf, p_cal)
    return {
        "coverage_target": round(1 - conf["alpha"], 2),
        "horizon_days": HORIZON,
        "low_pct": round(float(lo[0]) * vol * 100, 1),
        "high_pct": round(float(hi[0]) * vol * 100, 1),
        "centre_pct": round(float(m[0]) * vol * 100, 1),
        "vol_20d_pct": round(vol * 100, 1),
        "half_width_z": round(conf["q"], 3),
        "half_width_z_no_model": round(conf["q_no_model"], 3),
    }
