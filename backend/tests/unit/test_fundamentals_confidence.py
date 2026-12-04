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


def test_app_symbols_resolve_to_official_psx_symbols():
    from app.agents.fundamentals.agent import resolve_ticker
    from app.agents.fundamentals.data.loader import companies

    for app_symbol in ("LUCKY", "OGDCL", "SYSTEMS", "ptc", "HBL"):
        assert resolve_ticker(app_symbol) in companies().index


def test_neighbourhood_size_is_chosen_on_earlier_years_only():
    t = _table(n=900, edge=0.5)
    sel = C.choose_k(t, threshold=0.5)
    assert sel["k"] in C.K_GRID and sel["chosen_by"].startswith("walk-forward")
    assert all(2 * k <= int((t["obs_year"] == 2024).sum()) for k in sel["brier"])
    one_year = t[t["obs_year"] == 2024]
    assert C.choose_k(one_year, threshold=0.5)["k"] == C.K_NEIGHBOURS  # nothing to score yet
    v = C.validate(t, threshold=0.5)
    assert v["k_by_test_year"][2025]["hold"] == C.K_NEIGHBOURS  # only 2024 before 2025


def _flows(rows):
    from datetime import date

    return pd.DataFrame(
        [{"line_item": i, "value": v, "period_start": date.fromisoformat(s),
          "period_end": date.fromisoformat(e), "published_at": date(2026, 11, 1),
          "source": "test", "source_ref": f"{i}-{s}"} for i, v, s, e in rows]
    )


def test_missing_revenue_periods_filled_only_when_data_shows_same_amount():
    from app.agents.fundamentals.data.loader import fill_equivalent

    rows = [("revenue", 30.0, "2026-01-01", "2026-09-30"),
            ("total_income", 10.0, "2026-01-01", "2026-03-31"),
            ("total_income", 10.0, "2026-04-01", "2026-06-30"),
            ("total_income", 10.0, "2026-07-01", "2026-09-30"),
            ("total_income", 40.0, "2025-01-01", "2025-12-31")]
    filled, note = fill_equivalent(_flows(rows), "revenue", "total_income")
    annual = filled[(filled["line_item"] == "revenue") & (filled["value"] == 40.0)]
    assert len(annual) == 1 and "equal on 1 overlapping" in note

    rows[0] = ("revenue", 45.0, "2026-01-01", "2026-09-30")  # different amounts: keep apart
    same, note = fill_equivalent(_flows(rows), "revenue", "total_income")
    assert note is None and (same["line_item"] == "revenue").sum() == 1


def test_signal_neighbourhood_judges_tail_signals_on_their_own_cases():
    # Edge only in the far tail: gap < -0.8 underperforms, elsewhere pure noise.
    rng = np.random.default_rng(3)
    gap = rng.uniform(-1, 1, 900)
    excess = np.where(gap < -0.8, -0.15, 0.0) + rng.normal(0, 0.2, 900)
    t = pd.DataFrame({"obs_year": 2024 + (np.arange(900) % 3), "gap_log": gap,
                      "agree": True, "excess": excess})
    wide = C.assess(t, gap_log=-0.9, agree=True, threshold=0.5, k=600)
    narrow = C.assess(t, gap_log=-0.9, agree=True, threshold=0.5, k=600, k_signal=60)
    assert wide["abstained"] and not narrow["abstained"] and narrow["call"] == "AVOID"
    assert narrow["n"] == 60 and narrow["signal_rate"] == narrow["confidence"]
    hold = C.assess(t, gap_log=0.0, agree=True, threshold=0.5, k=600, k_signal=60)
    assert hold["n"] == 600 and hold["signal_rate"] is None  # HOLD uses the HOLD neighbourhood
    sel = C.choose_k_signal(t, threshold=0.5, k=180)
    assert sel["k"] in C.K_SIGNAL_GRID


def test_ttm_candidates_stop_at_latest_fiscal_year_end():
    from datetime import date

    from app.agents.fundamentals.data.loader import _ttm_candidates

    ends = [date(2026, 9, 30), date(2026, 6, 30), date(2026, 3, 31), date(2025, 12, 31),
            date(2025, 9, 30)]
    assert _ttm_candidates(ends, 12) == ends[:4]  # down to the December annual, not past it
    assert _ttm_candidates(ends, 6) == ends[:2]  # June fiscal year: 2026-06-30 is the annual
