"""Track record: how often past calls like today's were right, compared with guessing.

The confidence field measures the inputs (coverage x freshness x pillar agreement); in the 2010-2026
walk-forward it did not track accuracy. This module adds a separate, measured number.

"Calls like today's" = days in the same evaluation regime (calm / oil_shock / pkr_shock / rate_hike,
see evaluation.regime_labels) whose composite pointed the same way as today's. A call is right when
the KSE-100 moved that way over the next `horizon` trading days. Only outcomes fully known on the
analysis date are used, so the number has no look-ahead.

Guessing = always calling that direction in that regime: the share of all days in the regime on which
the market moved that way. Skill = (hit - guess) / (1 - guess), floored at 0, so 0 means "no better
than guessing" and 1 means "always right" (the same reading as the Technical agent's track record).
Overlapping 20-day windows are not independent, so counts are divided by the horizon for the interval.
"""
from __future__ import annotations

import math

import pandas as pd

from .evaluation import make_labels, regime_labels

MIN_INDEPENDENT = 10      # fewer independent windows than this -> no skill number


def _wilson(p: float, n: int, z: float = 1.645) -> tuple[float, float]:
    """90% Wilson interval for a proportion."""
    if n <= 0:
        return (0.0, 1.0)
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def track_record(score: pd.Series, raw: pd.DataFrame, kse: pd.Series, as_of: pd.Timestamp,
                 thresholds: dict, horizon_days: int = 20) -> dict | None:
    """Track record of calls like the one on `as_of`. None when there is no market index or no call."""
    kse = kse.dropna().sort_index()
    if kse.empty:
        return None
    kse = kse[kse.index <= as_of]
    score = score[score.index <= as_of].dropna()
    if kse.empty or score.empty:
        return None
    monthly = len(kse) > 2 and kse.index.to_series().diff().median() > pd.Timedelta(days=20)
    h = max(1, round(horizon_days / 21)) if monthly else horizon_days
    today = float(score.iloc[-1])
    if today == 0:
        return None
    direction = "up" if today > 0 else "down"
    regimes = regime_labels(raw, thresholds)
    regimes = regimes[regimes.index <= as_of]
    regime = str(regimes.iloc[-1]) if len(regimes) else "calm"

    lab = make_labels(kse, h)                      # drops the last h rows: outcomes not known yet
    d = pd.concat([score.rename("score"), regimes.rename("regime"), lab["fwd_ret"]],
                  axis=1, join="inner").dropna()
    d = d[(d["regime"] == regime) & (d["score"] != 0)]
    moved = d["fwd_ret"] > 0 if direction == "up" else d["fwd_ret"] < 0
    called = (d["score"] > 0) if direction == "up" else (d["score"] < 0)
    n = int(called.sum())
    n_ind = n // h
    out = {
        "regime": regime, "direction": direction, "horizon_days": horizon_days,
        "n_days": n, "n_independent": n_ind,
        "first": d.index.min().strftime("%Y-%m-%d") if len(d) else None,
        "last": d.index.max().strftime("%Y-%m-%d") if len(d) else None,
        "hit_rate": None, "guess_rate": None, "skill": None, "hit_rate_90": None,
    }
    if n == 0 or len(d) == 0:
        return out
    hit, guess = float(moved[called].mean()), float(moved.mean())
    out.update(hit_rate=round(hit, 4), guess_rate=round(guess, 4))
    if n_ind >= MIN_INDEPENDENT:
        lo, hi = _wilson(hit, n_ind)
        out["hit_rate_90"] = [round(lo, 4), round(hi, 4)]
        out["skill"] = round(max(0.0, (hit - guess) / (1 - guess)) if guess < 1 else 0.0, 4)
    return out
