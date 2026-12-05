# ruff: noqa: E501
"""Impact score, stance, scenarios and confidence for the FX Impact agent.

    impact (%)   = blended exposure x 3-month change in the company's FX basket
    score        = tanh(impact / 3%)                                  in [-1, +1]
    stance       = bullish / bearish only in a PKR STRESS regime, and only if |score| >= 0.20 AND
                   exposure certainty >= 0.30; neutral in calm / appreciation regimes (stance-v2).
                   Why: out of sample, FX exposure only separated stocks' next-month outcomes in
                   rupee-stress weeks (docs/fx_agent.md, "Decision rule"); elsewhere a call is a guess.
    confidence   = reliability  x  exposure certainty  x  data quality      (regime-neutral)

`reliability` is measured, not assumed: the walk-forward evaluation (scripts/fx_walkforward.py)
writes the out-of-sample skill of this agent's stance (overall and per FX regime) to data/processed/fx/fx_card.json,
on the SAME target as the technical agent (20-trading-day excess return vs KSE-100 / volatility),
so the synthesis agent can compare agents on one scale. Without that file reliability is 0.
The confidence uses the OVERALL skill only. The skill in the current FX regime is reported for
context: weighting agents by regime is the synthesis agent's job, so applying it here as well
would count the regime twice.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from app.agents.fx.exposure import Exposure
from app.agents.fx.state import STRESS, FxState
from app.core.config import REPO_ROOT
from app.schemas.agent_output import Stance

ARTIFACT_DIR = REPO_ROOT / "data" / "processed" / "fx"
CARD_PATH = ARTIFACT_DIR / "fx_card.json"
IMPACT_SCALE = 3.0  # % of stock value that maps to score tanh(1) ~ 0.76
STANCE_SCORE, STANCE_CERTAINTY = 0.20, 0.30
SCENARIOS = (-5.0, 5.0, 10.0)  # % moves in PKR per unit of the basket (positive = PKR weaker)
SHRINK_K = 200  # stock-weeks (~ technical agent's 1000 stock-days)
PROFILE_QUALITY = {"annual_report": 1.0, "analyst_hypothesis": 0.85, "sector_default": 0.7, "none": 0.6}


# --------------------------------------------------------------------------- impact
def impact_pct(exp: Exposure, st: FxState) -> float | None:
    if st.chg_3m is None:
        return None
    return float(exp.gamma * st.chg_3m)


def score_of(impact: float | None) -> float:
    return 0.0 if impact is None else float(math.tanh(impact / IMPACT_SCALE))


def certainty(exp: Exposure, expected_sign: int) -> dict:
    """How sure we are about the SIZE and SIGN of the exposure (0..1)."""
    t = exp.gamma / exp.se if exp.se > 0 else 0.0
    precision = t * t / (t * t + 4)  # 0.5 at |t| = 2
    if expected_sign == 0 or exp.gamma_market is None:
        agree = 1.0 if expected_sign == 0 else 0.75  # no market estimate: prior only
    else:
        agree = 1.0 if np.sign(exp.gamma_market) == expected_sign else 0.5
    stab = 0.5 if exp.stability is None else exp.stability
    return {
        "t_blended": round(float(t), 3),
        "precision": round(float(precision), 4),
        "sign_agreement": agree,
        "stability": round(float(stab), 3),
        "value": round(float(precision * agree * stab), 4),
    }


def stance_of(score: float, cert: float, regime: str | None) -> Stance:
    """Directional call only when the rupee is under stress (the regime decides WHETHER to call;
    the confidence itself stays regime-neutral). Thresholds are the pre-existing v1 gates, not tuned."""
    if regime != STRESS or cert < STANCE_CERTAINTY or abs(score) < STANCE_SCORE:
        return Stance.NEUTRAL
    return Stance.BULLISH if score > 0 else Stance.BEARISH


def scenarios(exp: Exposure) -> list[dict]:
    """Estimated effect on the stock (beyond the market) of an immediate PKR move of s%."""
    out = []
    for s in SCENARIOS:
        out.append(
            {
                "pkr_move_pct": s,
                "impact_pct": round(exp.gamma * s, 2),
                "low_pct": round(min((exp.gamma - 1.96 * exp.se) * s, (exp.gamma + 1.96 * exp.se) * s), 2),
                "high_pct": round(max((exp.gamma - 1.96 * exp.se) * s, (exp.gamma + 1.96 * exp.se) * s), 2),
            }
        )
    return out


RANGE_MOVES = (0.0, -5.0, 5.0, 10.0)  # % rupee moves over the next 20 trading days


def scenario_ranges(exp: Exposure, card: dict | None, vol_20d: float | None,
                    ticker: str | None = None) -> dict | None:
    """90% conformal ranges for the stock's 20-trading-day return vs KSE-100 IF the rupee moves s%
    over the same 20 days: exposure x s +- q x today's 20-day volatility. q comes from the walk-forward
    card (rolling 2-year calibration, one width per volatility group); the coverage shown is THIS
    stock's own back-tested coverage when available (scripts/fx_walkforward.py, part 3)."""
    from app.agents.technical.conformal import group_of

    cf = (card or {}).get("conformal") or {}
    if cf.get("q_latest") is None or vol_20d is None:
        return None
    group = None
    if cf.get("q_latest_by_group") and cf.get("vol_edges_latest"):
        group = int(group_of(vol_20d, cf["vol_edges_latest"])[0])
        q = float(cf["q_latest_by_group"][group])
    else:
        q = float(cf["q_latest"])
    own = (cf.get("by_ticker") or {}).get(ticker or "")
    half = q * vol_20d * 100
    return {
        "coverage_target": cf.get("target_coverage", 0.9),
        "coverage_measured": own["coverage"] if own else cf.get("coverage"),
        "coverage_n": own["n"] if own else cf.get("n"),
        "coverage_scope": "this stock" if own else "all stocks",
        "horizon_days": cf.get("horizon_days", 20),
        "vol_20d_pct": round(vol_20d * 100, 1),
        "vol_group": None if group is None else group + 1,
        "scenarios": [
            {"pkr_move_pct": m, "centre_pct": round(exp.gamma * m, 1),
             "low_pct": round(exp.gamma * m - half, 1), "high_pct": round(exp.gamma * m + half, 1)}
            for m in RANGE_MOVES
        ],
    }


def fx_risk_pct(exp: Exposure, st: FxState) -> float | None:
    """Annualised stock volatility (%) attributable to the rupee: |exposure| x FX volatility."""
    return None if st.vol_1m is None else float(abs(exp.gamma) * st.vol_1m)


# --------------------------------------------------------------------------- data quality
def freshness(last: pd.Timestamp, as_of: pd.Timestamp) -> float:
    gap = max(0, int(np.busday_count(last.date(), as_of.date())))
    return 1.0 if gap <= 3 else 0.5 if gap <= 10 else 0.2


def quality(exp: Exposure, fx_last, stock_last, as_of, basis: str) -> dict:
    f_fx = freshness(pd.Timestamp(fx_last), as_of)
    f_st = freshness(pd.Timestamp(stock_last), as_of)
    hist = min(1.0, exp.n_weeks / 156)
    prof = PROFILE_QUALITY.get(basis, 0.6)
    return {
        "fx_freshness": f_fx,
        "stock_freshness": f_st,
        "history": round(hist, 3),
        "profile": prof,
        "quality": round(f_fx * f_st * hist * prof, 4),
    }


# --------------------------------------------------------------------------- reliability card
@lru_cache(maxsize=2)
def _read_card(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_card() -> dict | None:
    try:
        return _read_card(str(CARD_PATH), CARD_PATH.stat().st_mtime) if CARD_PATH.exists() else None
    except (OSError, ValueError):
        return None


def reliability_for(card: dict | None, regime: str | None = None) -> dict:
    """Overall walk-forward skill (regime-neutral). The current regime's shrunk skill is returned
    as `regime_skill` for context only (used_in_confidence = False)."""
    if not card:
        return {"value": 0.0, "source": "no evaluation file (run scripts.fx_walkforward)", "n": 0,
                "regime": regime, "regime_skill": None}
    overall = max(0.0, float(card.get("skill_index", 0.0)))
    r = (card.get("by_regime") or {}).get(regime) if regime else None
    regime_skill = ({"value": max(0.0, float(r["skill_shrunk"])), "n": int(r["n"]),
                     "used_in_confidence": False} if r and r.get("n") else None)
    return {"value": overall, "source": "walk-forward, all regimes", "n": int(card.get("n", 0)),
            "regime": regime, "regime_skill": regime_skill}


def shrink(skill: float, n: int, overall: float, k: int = SHRINK_K) -> float:
    w = n / (n + k)
    return float(w * skill + (1 - w) * overall)


def confidence(rel: float, cert: float, qual: float) -> float:
    return float(np.clip(rel, 0, 1) * np.clip(cert, 0, 1) * np.clip(qual, 0, 1))
