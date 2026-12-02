"""Run-time access to the trained technical model (calibrated Random Forest).

The artifact + model card are produced by `python -m scripts.train_technical_model`. The agent
never trains anything; it loads, predicts and explains. If the artifact is missing or does not
match the feature list, `load_bundle()` returns None and the agent falls back to the rule score.

Output of one prediction
    probs      calibrated P(AVOID), P(HOLD), P(BUY) for the next ~20 trading days vs KSE-100
    stance     decision "argmax" (default, artifacts from Nov 2026 on): the model's own class
               prediction = argmax of its class-weighted RAW probabilities. This is the decision
               the walk-forward balanced accuracy / skill index is measured on, so stance and
               confidence describe the same thing (scripts/rule_vs_model_walkforward.py showed the
               old calibrated-score threshold rule had no out-of-sample skill: bal. acc 0.32).
               decision "threshold" (legacy): bullish / bearish only in the outer tails of the
               calibrated score on the calibration block.
    score_raw  p_buy - p_avoid of the probabilities that drive the stance (raw for argmax)
    score      score_raw / scale clipped to [-1, 1] (argmax: sign always agrees with the stance)
    p_big_move 1 - calibrated p_hold
    margin     top raw class probability minus the second one (per-call conviction)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from functools import lru_cache

import joblib
import numpy as np

from app.agents.technical.features import FEATURE_COLS
from app.core.config import REPO_ROOT
from app.schemas.agent_output import Stance

log = logging.getLogger(__name__)

ARTIFACT_DIR = REPO_ROOT / "data" / "processed" / "technical"
PRODUCTION_PATH = ARTIFACT_DIR / "technical_model.joblib"
CARD_PATH = ARTIFACT_DIR / "technical_model_card.json"
CLASSES = ["AVOID", "HOLD", "BUY"]

# Legacy names kept ONLY for `scripts.technical_eval` / evaluation.py (old rules-vs-model blend
# study). They deliberately point at different files so that script can never overwrite or delete
# the production artifact above.
MODEL_PATH = ARTIFACT_DIR / "model.joblib"
REPORT_PATH = ARTIFACT_DIR / "evaluation_report.json"
BLEND_WEIGHT = 0.5

LOAD_ERROR: str | None = None


@dataclass
class Prediction:
    probs: dict[str, float]
    raw_probs: dict[str, float]
    score_raw: float
    score: float
    stance: Stance
    call: str
    p_big_move: float
    thresholds_scaled: tuple[float, float] = (0.0, 0.0)  # legacy threshold rule only
    decision: str = "argmax"
    margin: float = 0.0
    extra: dict = field(default_factory=dict)


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, 1e-6, 1.0))


@lru_cache
def load_bundle() -> dict | None:
    global LOAD_ERROR
    LOAD_ERROR = None
    if not PRODUCTION_PATH.exists():
        LOAD_ERROR = f"model artifact not found ({PRODUCTION_PATH.name})"
        return None
    try:
        art = joblib.load(PRODUCTION_PATH)
        if list(art["feature_cols"]) != list(FEATURE_COLS):
            LOAD_ERROR = "model artifact was trained with a different feature list; retrain"
            return None
        return art
    except Exception as exc:  # noqa: BLE001  corrupt / incompatible artifact -> rule fallback
        LOAD_ERROR = f"could not load model artifact: {type(exc).__name__}: {exc}"
        log.warning(LOAD_ERROR)
        return None


@lru_cache
def load_card() -> dict | None:
    try:
        return json.loads(CARD_PATH.read_text(encoding="utf-8")) if CARD_PATH.exists() else None
    except Exception:  # noqa: BLE001
        return None


def clear_cache() -> None:
    load_bundle.cache_clear()
    load_card.cache_clear()


def skill_index(card: dict | None) -> float:
    """Share of the way from chance to perfect on the 3-class task, measured out-of-sample."""
    return float(card["skill_index"]) if card and card.get("skill_index") is not None else 0.0


def reliability_for(card: dict | None, regime: str | None = None,
                    margin: float | None = None) -> dict:
    """Measured out-of-sample reliability (0..1) of the shipped stance. REGIME-NEUTRAL.

    value = overall walk-forward skill index of the argmax stance (all regimes pooled), scaled by
            the per-call conviction factor ONLY if the card says the strong-vs-weak difference was
            established out-of-sample (bootstrap CI above zero); otherwise conviction is reported
            but does not change the number. Old cards / no card -> overall skill index -> 0.

    The market regime deliberately does NOT change the value: weighting agents by regime is the
    synthesis agent's job, and putting it here as well would count the regime twice. The skill
    measured in `regime` is returned as `regime_skill` for context (and as evidence the synthesis
    agent may use when it sets its own regime weights)."""
    overall = skill_index(card)
    rel = (card or {}).get("reliability") or {}
    out = {"value": overall, "source": "overall out-of-sample skill index", "regime": regime,
           "regime_skill": None, "conviction": None}
    reg = (rel.get("by_regime") or {}).get(regime) if regime else None
    if reg and reg.get("skill_shrunk") is not None:
        out["regime_skill"] = {"value": float(reg["skill_shrunk"]), "n": reg.get("n"),
                               "used_in_confidence": False}
    conv = rel.get("conviction") or {}
    thr = conv.get("margin_threshold")
    if margin is not None and thr is not None:
        level = "strong" if margin >= thr else "weak"
        out["conviction"] = level
        if conv.get("established") and conv.get(level, {}).get("skill_shrunk") is not None:
            # scale the regime number by how this conviction level compares with all calls
            ratio = conv[level]["skill_shrunk"] / max(overall, 1e-6)
            out.update(value=out["value"] * ratio,
                       source=out["source"] + f" x {level}-conviction factor {ratio:.2f}")
    out["value"] = float(np.clip(out["value"], 0.0, 1.0))
    return out


def _calibrated(bundle: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    raw = bundle["model"].predict_proba(X.astype(np.float32))
    return raw, bundle["calibrator"].predict_proba(_logit(raw))


DECISIONS = ("argmax", "threshold")
STANCE_OF_CLASS = {0: Stance.BEARISH, 1: Stance.NEUTRAL, 2: Stance.BULLISH}


def decision_of(bundle: dict) -> str:
    d = bundle.get("decision", "argmax")
    return d if d in DECISIONS else "argmax"


def _scores(bundle: dict, raw: np.ndarray, cal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(score_raw, score) for a batch. argmax: from raw probs; threshold: legacy calibrated."""
    if decision_of(bundle) == "argmax":
        s_raw = raw[:, 2] - raw[:, 0]
        scale = float(bundle.get("raw_scale", 1.0))
        return s_raw, np.clip(s_raw / max(scale, 1e-6), -1, 1)
    s_raw = cal[:, 2] - cal[:, 0]
    return s_raw, np.clip((s_raw - float(bundle["center"])) / float(bundle["scale"]), -1, 1)


def _stance(bundle: dict, raw: np.ndarray, score_raw: float) -> Stance:
    if decision_of(bundle) == "argmax":
        return STANCE_OF_CLASS[int(np.argmax(raw))]
    if score_raw >= bundle["thr_hi"]:
        return Stance.BULLISH
    if score_raw <= bundle["thr_lo"]:
        return Stance.BEARISH
    return Stance.NEUTRAL


def predict(bundle: dict, x: np.ndarray) -> Prediction:
    """`x` is the 16 oriented feature scores of ONE day, in FEATURE_COLS order (no NaN)."""
    raw, cal = _calibrated(bundle, x[None, :])
    s_raw, s = _scores(bundle, raw, cal)
    raw, cal, s_raw, s = raw[0], cal[0], float(s_raw[0]), float(s[0])
    stance = _stance(bundle, raw, s_raw)
    top2 = np.sort(raw)[-2:]
    thr = (0.0, 0.0)
    if decision_of(bundle) == "threshold":
        centre, scale = float(bundle["center"]), float(bundle["scale"])
        thr = ((bundle["thr_lo"] - centre) / scale, (bundle["thr_hi"] - centre) / scale)
    return Prediction(
        probs=dict(zip(CLASSES, (float(v) for v in cal), strict=True)),
        raw_probs=dict(zip(CLASSES, (float(v) for v in raw), strict=True)),
        score_raw=s_raw,
        score=s,
        stance=stance,
        call={Stance.BULLISH: "BUY", Stance.BEARISH: "AVOID", Stance.NEUTRAL: "HOLD"}[stance],
        p_big_move=float(1 - cal[1]),
        thresholds_scaled=thr,
        decision=decision_of(bundle),
        margin=float(top2[1] - top2[0]),
    )


def occlusion(bundle: dict, x: np.ndarray) -> list[dict]:
    """Per-feature attribution by occlusion: replace ONE feature with its training median (the
    neutral value of these oriented scores) and see how the model output moves. Cheap (one batch
    of 17 rows), dependency-free and deterministic. It is a counterfactual, not SHAP: effects of
    correlated features overlap and do not add up exactly.

    effect_score = score(x) - score(x with feature neutral), in points of the -1..+1 score
    effect_move  = same for P(big move), in probability points (+0.03 = three points)"""
    ref = np.asarray(bundle["ref"], dtype=np.float32)
    X = np.tile(x.astype(np.float32), (len(FEATURE_COLS) + 1, 1))
    for i in range(len(FEATURE_COLS)):
        X[i + 1, i] = ref[i]
    raw, cal = _calibrated(bundle, X)
    _, score = _scores(bundle, raw, cal)
    move = 1 - cal[:, 1]
    return [
        {
            "feature": f,
            "value": float(x[i]),
            "effect_score": float(score[0] - score[i + 1]),
            "effect_move": float(move[0] - move[i + 1]),
        }
        for i, f in enumerate(FEATURE_COLS)
    ]
