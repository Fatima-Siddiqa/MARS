"""Evaluation settings fixed in docs/fundamentals_evaluation/evaluation_plan.md (one place).

LOCK_CUTOFF defines the locked final test period: every case with obs_date AFTER it is held out.
During development no training, calibration, tuning or outcome step may see such a case;
`assert_not_locked` enforces that and raises LockedPeriodError. Only the single Phase 3 run sets
the environment variable UNLOCK_ENV to UNLOCK_TOKEN.
"""

from __future__ import annotations

import os
from datetime import date

import pandas as pd

from app.core.config import REPO_ROOT

# --- locked final test period (approved 5 Dec 2026, plan Q1) ----------------------------------
LOCK_CUTOFF = date(2025, 5, 20)  # obs_date > LOCK_CUTOFF is locked
UNLOCK_ENV = "MARS_FUNDAMENTALS_EVAL_UNLOCK"
UNLOCK_TOKEN = "phase3-final-run"

# --- plan sections 2-5, 7 ----------------------------------------------------------------------
HORIZON = 126  # trading days
CORPORATE_ACTION_FALL = 0.40  # a one-day fall above this inside a window = corporate action
T_GRID = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.75, 1.00)
MIN_BUCKET = 20  # cases needed on each side (BUY and AVOID) to calibrate T
CONFIDENCE_CUTOFFS = (None, 0.50, 0.55, 0.60, 0.65)
MIN_IC_CASES = 10  # cases a month needs to enter the monthly IC test
NW_LAG = 5  # Newey-West lag: 6-month returns overlap across monthly periods
ALPHA = 0.05
COVERAGE_LEVELS = (0.80, 0.90)
MIN_GROUP_CASES = 30  # coverage groups smaller than this are reported, not judged
TOO_GOOD_HIT_RATE = 0.75  # plan section 8: investigate before reporting
TOO_GOOD_COVERAGE_MARGIN = 0.05

# --- walk-forward of the (unchanged) valuation model --------------------------------------------
MIN_TRAIN_ROWS = 150  # same as valuation/train.py
MODEL = "gbm"  # the production model; chosen earlier on all years (disclosed in reports)

OUT_DIR = REPO_ROOT / "docs" / "fundamentals_evaluation"
CACHE_DIR = REPO_ROOT / "data" / "processed" / "fundamentals" / "evaluation"
EXPERIMENTS_LOG = OUT_DIR / "experiments_log.csv"


class LockedPeriodError(AssertionError):
    """Raised when development code touches the locked final test period."""


def unlocked() -> bool:
    return os.environ.get(UNLOCK_ENV) == UNLOCK_TOKEN


def assert_not_locked(dates, stage: str) -> None:
    """Fail if any date is inside the locked period (unless this is the Phase 3 run)."""
    if unlocked():
        return
    d = pd.to_datetime(pd.Series(dates if not isinstance(dates, (str, date)) else [dates]))
    bad = d[d > pd.Timestamp(LOCK_CUTOFF)]
    if len(bad):
        raise LockedPeriodError(
            f"{stage}: {len(bad)} date(s) after the lock cutoff {LOCK_CUTOFF} "
            f"(first {bad.min().date()}); the locked period is reserved for Phase 3"
        )
