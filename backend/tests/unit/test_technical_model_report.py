"""Model path + LLM report tests. Hermetic: tiny synthetic model, fake LLM, temp cache dir."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from app.agents.technical import model, report
from app.agents.technical.agent import TechnicalAgent
from app.agents.technical.features import FEATURE_COLS
from app.ingestion import prices
from app.llm import client as llm
from app.schemas.agent_output import AgentStatus, Stance


def _raw(n=600, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, n)))
    d = pd.DataFrame(
        {
            "Date": pd.bdate_range("2020-01-01", periods=n),
            "Open": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close * 2,
            "Adj. Close": close,
            "Change": pd.Series(0.0, index=range(n)).astype(object),
            "Volume": rng.integers(1e5, 1e6, n).astype(object),
        }
    )
    return d.sort_values("Date", ascending=False)  # raw files are newest-first


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    _raw().to_csv(tmp_path / "TEST.csv", index=False)
    bench = _raw(seed=1)[["Date", "Close"]].copy()
    bench["Date"] = bench["Date"].dt.strftime("%d-%b-%Y")
    bench.to_csv(tmp_path / "kse.csv", index=False)
    monkeypatch.setattr(prices, "PRICE_DIR", tmp_path)
    monkeypatch.setattr(prices, "BENCHMARK_PATH", tmp_path / "kse.csv")
    return tmp_path


CARD = {
    "model": "Random Forest (calibrated)",
    "oos_period": "2022-06-16..2026-06-15",
    "n_oos": 9804,
    "n_folds": 4,
    "skill_index": 0.0774,
    "base_rates": {"AVOID": 0.24, "HOLD": 0.51, "BUY": 0.25},
    "bal_acc": {"value": 0.385, "ci": [0.36, 0.417], "chance": 0.333, "beats_random": True},
    "tail": {"auc": 0.564, "ci": [0.53, 0.60], "atr_only_auc": 0.61, "tail_base_rate": 0.498},
    "direction": {"auc": 0.505, "ci": [0.463, 0.545]},
    "calls": {"buy": {"hit": 0.267, "base": 0.254}, "avoid": {"hit": 0.216, "base": 0.244}},
    "by_regime": {"KSE downtrend (<200d SMA)": {"n": 2380, "bal_acc": 0.396}},
    "verdict": {"big_move_signal_established": True, "direction_signal_established": False},
}


@pytest.fixture
def fake_model(monkeypatch, tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, len(FEATURE_COLS))).astype(np.float32)
    y = rng.integers(0, 3, 600)
    rf = RandomForestClassifier(n_estimators=20, min_samples_leaf=20, random_state=0).fit(X, y)
    raw = rf.predict_proba(X)
    cal = LogisticRegression(max_iter=500).fit(np.log(np.clip(raw, 1e-6, 1)), y)
    sc = cal.predict_proba(np.log(np.clip(raw, 1e-6, 1)))
    s = sc[:, 2] - sc[:, 0]
    bundle = {
        "model": rf,
        "calibrator": cal,
        "feature_cols": list(FEATURE_COLS),
        "thr_lo": float(np.quantile(s, 0.15)),
        "thr_hi": float(np.quantile(s, 0.85)),
        "center": float(np.median(s)),
        "scale": float(np.quantile(np.abs(s - np.median(s)), 0.95)),
        "ref": np.zeros(len(FEATURE_COLS), np.float32),
        "base_rates_train": [0.25, 0.5, 0.25],
        "trained_through": "2020-01-01",
        "calibrated_on": "x..y",
        "name": "Test RF",
    }
    monkeypatch.setattr(model, "load_bundle", lambda: bundle)
    monkeypatch.setattr(model, "load_card", lambda: CARD)
    monkeypatch.setattr(report, "CACHE_DIR", tmp_path / "reports")
    return bundle


def test_model_path_contract(data_dir, fake_model):
    import asyncio

    out = asyncio.run(TechnicalAgent().run("TEST", "2022-05-01", "template"))
    m = out.metrics
    assert out.status == AgentStatus.OK and m["version"] == "technical-rf-calibrated-v1"
    assert sum(m["model"]["probabilities"].values()) == pytest.approx(1, abs=1e-3)
    assert -1 <= out.score <= 1
    # confidence = measured reliability x data quality, never above the skill index
    assert out.confidence <= CARD["skill_index"] + 1e-9
    assert m["confidence_parts"]["model_reliability"] == CARD["skill_index"]
    assert len(m["model"]["drivers_score"]) == 3 and m["report"]["source"] == "template"
    assert "not a forecast" in out.summary and len(m["chart"]) == 250 and out.evidence


def test_missing_artifact_falls_back_to_rules(data_dir, monkeypatch):
    import asyncio

    monkeypatch.setattr(model, "load_bundle", lambda: None)
    monkeypatch.setattr(model, "LOAD_ERROR", "model artifact not found", raising=False)
    out = asyncio.run(TechnicalAgent().run("TEST", "2022-05-01", "llm"))
    assert out.status == AgentStatus.DEGRADED and out.metrics["version"] == "level2-rules-fallback"
    assert any("train_technical_model" in w for w in out.warnings)


def test_occlusion_is_zero_when_feature_is_already_neutral(fake_model):
    x = np.zeros(len(FEATURE_COLS), np.float32)
    assert all(abs(d["effect_score"]) < 1e-9 for d in model.occlusion(fake_model, x))


# ------------------------------------------------------------------ verifier
FACTS = [
    {"id": "M1", "kind": "model", "text": "BUY class 25%, HOLD class 58%. Latest 2026-07-14."},
    {"id": "Q3", "kind": "reliability", "text": "Direction AUC 0.50, not distinguishable."},
]


def _ok():
    return {
        "stance": "neutral",
        "summary": "The model puts 25% on BUY. The signal is weak overall.",
        "key_findings": [
            {"text": "HOLD is 58% likely.", "facts": ["M1"]},
            {"text": "Direction is a coin flip.", "facts": ["Q3"]},
        ],
        "risks": [{"text": "Direction AUC is 0.50 so it is unreliable.", "facts": ["Q3"]}],
        "what_would_change_the_view": "A jump in volatility would change this reading.",
    }


def test_verify_accepts_faithful_report():
    assert report.verify(_ok(), FACTS, Stance.NEUTRAL, CARD) == []


@pytest.mark.parametrize(
    "mutate,needle",
    [
        (lambda o: o.update(stance="bullish"), "stance"),
        (lambda o: o.update(summary="There is a 73% chance of gains. The signal is weak."), "73"),
        (lambda o: o["key_findings"][0].update(facts=["Z9"]), "unknown fact ids"),
        (lambda o: o.update(summary="Shares will rise soon, signal weak overall."), "forbidden"),
        (lambda o: o.update(summary="On 2026-08-01 the model is 25% sure; weak."), "dates"),
        (
            lambda o: (
                o.update(summary="The model puts 25% on BUY and 58% on HOLD, fairly sure."),
                o["key_findings"][1].update(text="Direction is informative."),
                o["risks"][0].update(text="Volatility may rise."),
            ),
            "weak",
        ),
        (lambda o: o.pop("risks"), "risks"),
    ],
)
def test_verify_rejects(mutate, needle):
    o = _ok()
    mutate(o)
    assert any(needle in p for p in report.verify(o, FACTS, Stance.NEUTRAL, CARD))


# ------------------------------------------------------------------ LLM orchestration
def _llm_json(facts_ok=True):
    def build(prompt):
        ids = dict(
            line.split(": ", 1)
            for line in prompt.splitlines()
            if line[:1] in "MTIRQ" and ": " in line
        )

        def first(t):
            return t.split(". ")[0].rstrip(".") + "."

        s = first(ids["M1"]) + " The up-versus-down signal is weak and not reliable."
        if not facts_ok:
            s += " That is a 91% chance."
        return json.dumps(
            {
                "stance": prompt.split("copy exactly): ")[1].split()[0],
                "summary": s,
                "key_findings": [
                    {"text": first(ids["T1"]), "facts": ["T1"]},
                    {"text": first(ids["M3"]), "facts": ["M3"]},
                ],
                "risks": [{"text": first(ids["Q3"]), "facts": ["Q3"]}],
                "what_would_change_the_view": "A change in the main drivers changes this reading.",
            }
        )

    return build


def _patch_llm(monkeypatch, builder, calls):
    async def fake(prompt, system=None, temperature=0.1, **kw):
        calls.append(prompt)
        return builder(prompt)

    monkeypatch.setattr(llm, "complete_json", fake)


def _run(coro):
    import asyncio

    return asyncio.run(coro)


def test_llm_report_verified_cached_and_auto_mode(data_dir, fake_model, monkeypatch):
    calls: list[str] = []
    _patch_llm(monkeypatch, _llm_json(), calls)
    a = TechnicalAgent()
    auto0 = _run(a.run("TEST", "2022-05-01", "auto"))
    assert auto0.metrics["report"]["pending"] is True and not calls  # never waits for the LLM
    out = _run(a.run("TEST", "2022-05-01", "llm"))
    r = out.metrics["report"]
    assert r["source"] in ("ollama", "llm") and r["verified"] and len(calls) == 1
    assert r["citations"]["key_findings"] == [["T1"], ["M3"]] and "not a forecast" in out.summary
    again = _run(a.run("TEST", "2022-05-01", "auto"))  # cache hit, no new call
    assert again.metrics["report"]["cached"] and len(calls) == 1


def test_llm_hallucination_twice_falls_back_to_template(data_dir, fake_model, monkeypatch):
    calls: list[str] = []
    _patch_llm(monkeypatch, _llm_json(facts_ok=False), calls)
    out = _run(TechnicalAgent().run("TEST", "2022-05-01", "llm"))
    assert len(calls) == 2 and "rejected" in calls[1]  # retried once with the problems listed
    assert out.metrics["report"]["source"] == "template" and "91" not in out.summary
    assert any("verification" in w for w in out.warnings)


def test_llm_down_falls_back_without_crashing(data_dir, fake_model, monkeypatch):
    async def boom(*a, **k):
        raise llm.LLMUnavailable("ConnectError: refused")

    monkeypatch.setattr(llm, "complete_json", boom)
    out = _run(TechnicalAgent().run("TEST", "2022-05-01", "llm"))
    assert out.status == AgentStatus.OK and out.metrics["report"]["source"] == "template"
    assert any("LLM report unavailable" in w for w in out.warnings)


def test_numbers_helper_ignores_dates_and_thousands():
    d, n = report._numbers("On 2026-07-14, 9,804 days, 25% and +0.06")
    assert d == {"2026-07-14"} and n == {9804.0, 25.0, 0.06}


# ------------------------------------------------------------------ decision rule + reliability
def test_argmax_stance_matches_class_prediction_and_score_sign(fake_model):
    rng = np.random.default_rng(3)
    for _ in range(20):
        x = rng.normal(size=len(FEATURE_COLS)).astype(np.float32)
        p = model.predict(fake_model, x)
        top = max(p.raw_probs, key=p.raw_probs.get)
        assert p.decision == "argmax" and p.call == top
        if p.stance == Stance.BULLISH:
            assert p.score >= 0
        if p.stance == Stance.BEARISH:
            assert p.score <= 0
        assert 0 <= p.margin <= 1


def test_legacy_threshold_decision_still_supported(fake_model):
    legacy = {**fake_model, "decision": "threshold"}
    p = model.predict(legacy, np.zeros(len(FEATURE_COLS), np.float32))
    assert p.decision == "threshold" and p.thresholds_scaled != (0.0, 0.0)


REL_CARD = {
    **CARD,
    "reliability": {
        "overall": 0.0774,
        "by_regime": {
            "KSE downtrend (<200d SMA)": {"n": 2380, "skill": 0.094, "skill_shrunk": 0.089},
            "KSE uptrend (>200d SMA)": {"n": 7424, "skill": 0.073, "skill_shrunk": 0.073},
        },
        "conviction": {
            "strong": {"n": 5000, "skill_shrunk": 0.10},
            "weak": {"n": 4800, "skill_shrunk": 0.06},
            "established": False,
            "margin_threshold": 0.05,
        },
    },
}


def test_reliability_is_regime_neutral_and_ignores_unproven_conviction():
    down = model.reliability_for(REL_CARD, "KSE downtrend (<200d SMA)", margin=0.2)
    up = model.reliability_for(REL_CARD, "KSE uptrend (>200d SMA)", margin=0.2)
    unknown = model.reliability_for(REL_CARD, "unknown")
    # same overall skill whatever the regime; the regime's own skill is reported, not used
    assert down["value"] == up["value"] == unknown["value"] == pytest.approx(0.0774)
    assert down["conviction"] == "strong"
    assert down["regime_skill"] == {"value": 0.089, "n": 2380, "used_in_confidence": False}
    assert unknown["regime_skill"] is None
    assert model.reliability_for(None, "x")["value"] == 0.0


def test_reliability_applies_conviction_only_when_established():
    card = json.loads(json.dumps(REL_CARD))
    card["reliability"]["conviction"]["established"] = True
    strong = model.reliability_for(card, "KSE uptrend (>200d SMA)", margin=0.2)["value"]
    weak = model.reliability_for(card, "KSE uptrend (>200d SMA)", margin=0.01)["value"]
    assert strong == pytest.approx(0.10) and weak == pytest.approx(0.06)  # overall x conviction
    assert strong > 0.0774 > weak


def test_confidence_is_regime_neutral(data_dir, fake_model, monkeypatch):
    import asyncio

    monkeypatch.setattr(model, "load_card", lambda: REL_CARD)
    out = asyncio.run(TechnicalAgent().run("TEST", "2022-05-01", report="template"))
    parts = out.metrics["confidence_parts"]
    assert parts["regime"] == out.metrics["regime"]
    assert parts["model_reliability"] == pytest.approx(model.skill_index(REL_CARD), abs=1e-4)
    expected = parts["model_reliability"] * parts["data_quality"]
    assert out.confidence == pytest.approx(expected, abs=1e-3)
