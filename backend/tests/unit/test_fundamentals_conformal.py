"""Conformal intervals: finite-sample coverage on synthetic data with known coverage."""

import math

import numpy as np

from app.agents.fundamentals.evaluation.conformal import ACI, conformal_quantile, knn_median


def test_quantile_edge_cases():
    assert conformal_quantile([], 0.1) == math.inf
    assert conformal_quantile([1.0, 2.0], 0.1) == math.inf  # ceil(3*0.9)=3 > 2
    assert conformal_quantile([1.0, 2.0], 0.0) == math.inf
    assert conformal_quantile([1.0, 2.0], 1.0) == 0.0
    # n=9, alpha=0.2: ceil(10*0.8)=8th smallest
    assert conformal_quantile(range(1, 10), 0.2) == 8.0


def test_split_conformal_coverage_exchangeable():
    rng = np.random.default_rng(0)
    for level in (0.8, 0.9):
        covered = []
        for _ in range(2000):
            cal = np.abs(rng.standard_t(3, size=100))
            q = conformal_quantile(cal, 1 - level)
            covered.append(abs(rng.standard_t(3)) <= q)
        # theory: coverage in [level, level + 1/(n+1)]; allow Monte-Carlo error (~0.007)
        assert level - 0.02 <= np.mean(covered) <= level + 1 / 101 + 0.02


def test_aci_restores_coverage_under_drift():
    rng = np.random.default_rng(1)
    level, n = 0.9, 4000
    scale = np.linspace(1, 4, n)  # errors grow: a fixed calibration set under-covers
    fixed = np.abs(rng.normal(size=200))
    aci = ACI(1 - level, gamma=0.01)
    window, cov_aci, cov_split = list(fixed), [], []
    q_split = conformal_quantile(fixed, 1 - level)
    for t in range(n):
        s = abs(rng.normal() * scale[t])
        q = aci.radius(window[-200:])
        cov_aci.append(s <= q)
        cov_split.append(s <= q_split)
        aci.update([0 if s <= q else 1])
        window.append(s)
    assert np.mean(cov_split) < 0.6
    assert abs(np.mean(cov_aci) - level) < 0.03


def test_knn_median():
    gaps = np.arange(10, dtype=float)
    vals = gaps * 10
    assert knn_median(gaps, vals, 4.2, k=3) == 40.0
    assert knn_median(gaps, vals, 0.0, k=11) is None


def test_fair_value_interval_from_config():
    from app.agents.fundamentals.valuation.intervals import fair_value_interval, sentence

    cfg = {"method": "split", "calibrated_through": "2025-05-20",
           "fair_value": {"80": {"radius_log": math.log(2), "coverage": 0.776, "n": 412},
                          "90": {"radius_log": math.inf, "coverage": 0.9, "n": 412}},
           "fair_value_by_sector": {"Textile": {"80": 0.6, "90": 0.8, "n": 31, "under": True}},
           "excess_return": {"available": False}}
    iv = fair_value_interval(100.0, "Textile", cfg)
    assert iv["levels"]["80"]["low"] == 50.0 and iv["levels"]["80"]["high"] == 200.0
    assert "90" not in iv["levels"]  # an infinite radius is never shown
    assert iv["sector_check"]["under"] is True
    assert sentence(iv, "80") == ("Fair value PKR 50.00–200.00 (80% interval; historical "
                                  "coverage 77.6% on 412 development cases).")
    cfg["fair_value"]["80"].update(test_coverage=0.861, test_n=675)
    iv = fair_value_interval(100.0, "Textile", cfg)
    assert sentence(iv, "80").endswith("77.6% on 412 development cases and 86.1% on 675 later "
                                       "test cases).")
    assert fair_value_interval(None, "Textile", cfg) is None


def test_excess_interval_uses_nearest_cases():
    import pandas as pd

    from app.agents.fundamentals.valuation.intervals import excess_interval, return_sentence

    ref = pd.DataFrame({"gap_log": [0.0, 0.1, 0.2, 2.0, 2.1], "excess": [0.0, 0.1, 0.2, 1.0, 1.0]})
    cfg = {"excess_return": {"available": True, "k_neighbours": 3, "reference_cases": 5,
                             "reference_through": "2026-11-30",
                             "levels": {"90": {"radius_log": math.log(2), "test_coverage": 0.949,
                                               "test_n": 394}}}}
    ex = excess_interval(0.05, cfg, ref)
    assert ex["point_log"] == 0.1  # median of the 3 closest gaps (0, 0.1, 0.2)
    assert math.isclose(ex["levels"]["90"]["high_pct"], math.expm1(0.1 + math.log(2)))
    assert "historical coverage 94.9% on 394 test cases" in return_sentence(ex)
    assert excess_interval(0.05, {"excess_return": {"available": False}}, ref) is None
