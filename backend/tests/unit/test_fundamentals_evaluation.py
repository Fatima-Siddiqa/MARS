"""Evaluation safeguards: locked-period assertion, Wilson intervals, Newey-West, monthly IC."""
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from app.agents.fundamentals.evaluation import config as E
from app.agents.fundamentals.evaluation import stats as S

AFTER = pd.Timestamp(E.LOCK_CUTOFF) + timedelta(days=1)
BEFORE = pd.Timestamp(E.LOCK_CUTOFF)


def test_lock_assertion_fails_on_locked_dates_and_passes_before(monkeypatch):
    monkeypatch.delenv(E.UNLOCK_ENV, raising=False)
    E.assert_not_locked([BEFORE, BEFORE - timedelta(days=400)], "test")
    with pytest.raises(E.LockedPeriodError, match="lock cutoff"):
        E.assert_not_locked([BEFORE, AFTER], "training")
    monkeypatch.setenv(E.UNLOCK_ENV, "wrong-token")
    with pytest.raises(E.LockedPeriodError):
        E.assert_not_locked([AFTER], "training")
    monkeypatch.setenv(E.UNLOCK_ENV, E.UNLOCK_TOKEN)  # only the Phase 3 run
    E.assert_not_locked([AFTER], "training")


def test_training_calibration_and_outcomes_refuse_the_locked_period(monkeypatch):
    from app.agents.fundamentals.evaluation import cases, decisions
    from app.agents.fundamentals.valuation.dataset import FEATURES, TARGET

    monkeypatch.delenv(E.UNLOCK_ENV, raising=False)
    dates = pd.date_range(BEFORE - timedelta(days=300), AFTER + timedelta(days=40), freq="D")
    rng = np.random.default_rng(0)
    ds = pd.DataFrame({f: rng.normal(size=len(dates)) for f in FEATURES})
    ds["sector_code"] = "0807"
    ds[TARGET] = rng.normal(size=len(dates))
    ds["obs_date"] = dates
    with pytest.raises(E.LockedPeriodError):
        cases.walk_forward_monthly(ds)
    with pytest.raises(E.LockedPeriodError):
        cases.outcome(None, AFTER)
    hist = pd.DataFrame({"status": "ok", "obs_date": [AFTER], "exit_date": [AFTER],
                         "excess": [0.1], "gap_log": [0.0], "agree": [True]})
    with pytest.raises(E.LockedPeriodError):
        decisions.history(hist, AFTER + timedelta(days=30))


def test_wilson_matches_reference_values_and_covers_truth():
    lo, hi = S.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    assert S.wilson(0, 0) == (0.0, 1.0)
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(2000):
        k = rng.binomial(80, 0.3)
        lo, hi = S.wilson(k, 80)
        hits += lo <= 0.3 <= hi
    assert 0.93 <= hits / 2000 <= 0.97  # nominal 95%


def test_newey_west_equals_classic_se_without_lags_and_widens_with_autocorrelation():
    rng = np.random.default_rng(2)
    x = rng.normal(0.1, 1, 400)
    nw0 = S.newey_west_t(x, lag=0)
    assert nw0["se"] == pytest.approx(x.std(ddof=0) / np.sqrt(len(x)), rel=1e-9)
    ar = np.convolve(rng.normal(size=405), np.ones(6) / 6, mode="valid")  # overlapping sums
    assert S.newey_west_t(ar, lag=5)["se"] > S.newey_west_t(ar, lag=0)["se"]


def test_monthly_ic_skips_thin_months():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"obs_date": ["2024-01-05"] * 12 + ["2024-02-05"] * 5,
                       "gap_log": rng.normal(size=17)})
    df["excess"] = df["gap_log"] + rng.normal(0, 0.1, 17)
    m = S.monthly_ic(df, min_cases=10)
    assert list(m["month"]) == ["2024-01"] and m["ic"].iloc[0] > 0.8
