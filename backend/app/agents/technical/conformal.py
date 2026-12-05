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

Volatility groups (Mondrian conformal, Vovk 2012; added Dec 2026): scaling by volatility alone gave
ranges that were too narrow for calm stocks (coverage ~82%) and too wide for volatile ones (~96%).
So q is fitted separately within 4 volatility groups (edges = quartiles of vol in the calibration
block): each group gets its own width and its own ~90% coverage.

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


N_GROUPS = 4
MIN_GROUP = 100  # fewer calibration rows in a group -> fall back to the pooled q


def quantile(s: np.ndarray, alpha: float = ALPHA) -> float:
    """Split-conformal quantile: the ceil((n + 1)(1 - alpha)) / n empirical quantile."""
    s = np.asarray(s, float)
    n = len(s)
    return float(np.quantile(s, min(1.0, math.ceil((n + 1) * (1 - alpha)) / n), method="higher"))


def vol_edges(vol: np.ndarray) -> list[float]:
    v = np.asarray(vol, float)
    return np.quantile(v[np.isfinite(v)], np.linspace(0, 1, N_GROUPS + 1)[1:-1]).tolist()


def group_of(vol, edges: list[float]) -> np.ndarray:
    return np.searchsorted(np.asarray(edges), np.atleast_1d(np.asarray(vol, float)), side="right")


def group_q(s: np.ndarray, vol: np.ndarray, edges: list[float],
            alpha: float = ALPHA) -> list[float]:
    """One conformal q per volatility group (pooled q where a group is too small)."""
    s = np.asarray(s, float)
    g = group_of(vol, edges)
    pooled = quantile(s, alpha)
    return [quantile(s[g == k], alpha) if (g == k).sum() >= MIN_GROUP else pooled
            for k in range(len(edges) + 1)]


def q_for(conf: dict, vol) -> np.ndarray:
    """q for each row: by volatility group when the fit has groups, else the pooled q."""
    if conf.get("q_by_group") and vol is not None:
        return np.asarray(conf["q_by_group"])[group_of(vol, conf["vol_edges"])]
    n = 1 if vol is None else len(np.atleast_1d(vol))
    return np.full(n, conf["q"])


def fit(z: np.ndarray, p_cal: np.ndarray, y: np.ndarray, alpha: float = ALPHA,
        vol: np.ndarray | None = None) -> dict:
    """Fit on a calibration block: z (n,), calibrated probabilities (n, 3), classes y (n,),
    and the 20-day volatility of each row (n,) for the volatility groups."""
    z = np.asarray(z, float)
    overall = float(np.mean(z))
    mu = [float(np.mean(z[y == k])) if np.any(y == k) else overall for k in range(3)]
    m = np.asarray(p_cal, float) @ np.asarray(mu)
    s = np.abs(z - m)
    out = {"alpha": alpha, "q": quantile(s, alpha), "mu": mu, "n": int(len(s)),
           # reference: the same recipe with NO model (centre 0); does the model narrow the range?
           "q_no_model": quantile(np.abs(z), alpha)}
    if vol is not None:
        edges = vol_edges(vol)
        out.update({"vol_edges": edges, "q_by_group": group_q(s, vol, edges, alpha)})
    return out


def centre(conf: dict, p_cal: np.ndarray) -> np.ndarray:
    return np.atleast_2d(np.asarray(p_cal, float)) @ np.asarray(conf["mu"])


def interval_z(conf: dict, p_cal: np.ndarray, vol=None) -> tuple[np.ndarray, np.ndarray]:
    m = centre(conf, p_cal)
    q = q_for(conf, vol)
    return m - q, m + q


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
    lo, hi = interval_z(conf, p_cal, vol)
    m = centre(conf, p_cal)
    q = float(q_for(conf, vol)[0])
    return {
        "coverage_target": round(1 - conf["alpha"], 2),
        "horizon_days": HORIZON,
        "low_pct": round(float(lo[0]) * vol * 100, 1),
        "high_pct": round(float(hi[0]) * vol * 100, 1),
        "centre_pct": round(float(m[0]) * vol * 100, 1),
        "vol_20d_pct": round(vol * 100, 1),
        "half_width_z": round(q, 3),
        "vol_group": (int(group_of(vol, conf["vol_edges"])[0]) + 1
                      if conf.get("vol_edges") else None),
        "half_width_z_no_model": round(conf["q_no_model"], 3),
    }
