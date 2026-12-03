"""Calibrated confidence for the fundamentals call (valuation/confidence.py)."""
import math

import numpy as np
import pandas as pd
import pytest

from app.agents.fundamentals.valuation import confidence as C


def _table(n=400, edge=0.0, seed=0, agree=True):
    """gap_log uniform in [-1, 1]; excess = edge * gap + noise (edge > 0: gap predicts)."""
    rng = np.random.default_rng(seed)
    gap = rng.uniform(-1, 1, n)
    excess = edge * gap + rng.normal(0, 0.2, n)
    return pd.DataFrame({"obs_year": 2024 + (np.arange(n) % 3), "gap_log": gap,
                         "agree": agree, "excess": excess})


def test_wilson_interval_contains_rate_and_narrows_with_n():
    lo, hi = C.wilson(30, 60)
    assert lo < 0.5 < hi
    lo2, hi2 = C.wilson(300, 600)
    assert hi2 - lo2 < hi - lo
    assert C.wilson(0, 0) == (0.0, 1.0)


def test_agreement_requires_all_models_same_side():
    assert C.agree_of({"sector_pe_baseline": -0.2, "ridge": -0.4, "gbm": -0.1})
    assert not C.agree_of({"sector_pe_baseline": 0.1, "ridge": -0.4, "gbm": -0.1})


def test_confidence_is_the_measured_hit_rate_of_neighbours():
    t = _table(edge=0.5)
    a = C.assess(t, gap_log=-0.9, agree=True, threshold=0.5)
    assert a["call"] == "AVOID" and not a["abstained"]
    assert a["confidence"] == pytest.approx(a["right"] / a["n"], abs=1e-3)
    assert a["n"] == C.K_NEIGHBOURS
    lo, hi = a["interval_95"]
    assert lo <= a["confidence"] <= hi


def test_signal_without_predictive_record_is_withheld():
    t = _table(edge=0.0)                       # gap carries no information
    a = C.assess(t, gap_log=-0.9, agree=True, threshold=0.5)
    assert a["raw_call"] == "AVOID"
    assert a["call"] == "HOLD" and a["abstained"]
    assert "not clearly above" in a["abstain_reason"]


def test_signal_is_withheld_when_models_disagree():
    t = pd.concat([_table(edge=0.5, agree=True), _table(edge=0.5, seed=1, agree=False)])
    a = C.assess(t, gap_log=-0.9, agree=False, threshold=0.5)
    assert a["call"] == "HOLD" and a["abstained"]
    assert "disagree" in a["abstain_reason"]


def test_neighbours_come_from_the_same_agreement_group():
    t = pd.concat([_table(edge=0.5, agree=True), _table(edge=0.0, seed=1, agree=False)])
    a = C.assess(t, gap_log=-0.9, agree=True, threshold=0.5)
    assert not a["pooled_all"] and a["call"] == "AVOID"


def test_hold_is_right_within_the_median_band_so_chance_is_half():
    t = _table(edge=0.5)
    a = C.assess(t, gap_log=0.0, agree=True, threshold=0.5)
    assert a["call"] == "HOLD" and not a["abstained"]
    assert a["chance_rate"] == pytest.approx(0.5, abs=0.01)
    assert a["hold_band"] == pytest.approx(float(t["excess"].abs().median()), abs=1e-3)


def test_sentence_states_counts_range_and_chance():
    a = C.assess(_table(edge=0.0), gap_log=-0.9, agree=True, threshold=0.5)
    s = C.sentence(a)
    assert f"{a['right']} of {a['n']}" in s and "chance" in s and "not issued" in s


def test_walk_forward_validation_uses_only_earlier_years():
    t = _table(n=600, edge=0.5)
    v = C.validate(t, threshold=0.5)
    assert v["test_years"] == [2025, 2026]          # 2024 is only ever used as history
    assert v["rows"] == int((t["obs_year"] > 2024).sum())
    assert 0 <= v["actual_right"] <= 1
    assert math.isfinite(v["brier_p_outperform"])
