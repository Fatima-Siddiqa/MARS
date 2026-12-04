"""Evaluation cases: walk-forward valuation gaps and later excess returns (plan sections 1-2, 6).

The valuation model itself is unchanged (valuation/train.make). It is refitted every calendar
month on cases observed strictly before that month (production retrains at least every 30 days),
so every prediction is out of sample. During development only cases up to LOCK_CUTOFF exist here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.agents.fundamentals.evaluation.config import (
    CORPORATE_ACTION_FALL,
    HORIZON,
    LOCK_CUTOFF,
    MIN_TRAIN_ROWS,
    MODEL,
    assert_not_locked,
    unlocked,
)
from app.agents.fundamentals.valuation.confidence import agree_of
from app.agents.fundamentals.valuation.dataset import FEATURES, TARGET, build_training_set
from app.agents.fundamentals.valuation.market_index import market_return
from app.agents.fundamentals.valuation.train import ORDER, make
from app.ingestion import psx_eod


def training_rows() -> pd.DataFrame:
    """Point-in-time training set; the locked period is removed unless this is Phase 3."""
    ds = build_training_set(save=False)
    ds["obs_date"] = pd.to_datetime(ds["obs_date"])
    ds["sector_code"] = ds["sector_code"].astype(str).str.zfill(4)
    if not unlocked():
        ds = ds[ds["obs_date"] <= pd.Timestamp(LOCK_CUTOFF)]
    return ds.sort_values("obs_date").reset_index(drop=True)


def walk_forward_monthly(ds: pd.DataFrame) -> pd.DataFrame:
    """Out-of-sample predictions of every candidate model, refitted each calendar month."""
    month = ds["obs_date"].dt.to_period("M")
    frames = []
    for m in sorted(month.unique()):
        train = ds[ds["obs_date"] < m.start_time]
        test = ds[month == m]
        if len(train) < MIN_TRAIN_ROWS or test.empty:
            continue
        assert_not_locked(train["obs_date"], "model training")
        assert_not_locked(test["obs_date"], "model prediction")
        f = test.copy()
        f["n_train"] = len(train)
        for name in ORDER:
            model = make(name).fit(train[FEATURES], train[TARGET])
            f[f"pred_{name}"] = model.predict(test[FEATURES])
            f[f"gap_{name}"] = f[f"pred_{name}"] - f[TARGET]
        frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    out["gap_log"] = out[f"gap_{MODEL}"]
    out["agree"] = [agree_of({m: r[f"gap_{m}"] for m in ORDER}) for _, r in out.iterrows()]
    out["obs_year"] = out["obs_date"].dt.year
    return out


def outcome(prices: pd.DataFrame | None, obs_date) -> dict:
    """Excess return over HORIZON trading days, entering at the close after obs_date."""
    assert_not_locked([obs_date], "outcome")
    if prices is None:
        return {"status": "no prices"}
    closes = prices[prices.index > pd.Timestamp(obs_date)]["close"]
    if len(closes) <= HORIZON:
        return {"status": "window not complete"}
    w = closes.iloc[: HORIZON + 1]
    if (w.pct_change() < -CORPORATE_ACTION_FALL).any():
        return {"status": "corporate action in window"}
    entry, exit_ = w.index[0], w.index[-1]
    mkt = market_return(entry, exit_)
    if mkt is None:
        return {"status": "no benchmark"}
    return {"status": "ok", "entry_date": entry, "exit_date": exit_,
            "excess": float(np.log(w.iloc[-1] / w.iloc[0]) - mkt)}


def add_outcomes(cases: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ticker, g in cases.groupby("ticker"):
        prices = psx_eod.load_symbol(ticker)
        for i, r in g.iterrows():
            rows.append({"_i": i, **outcome(prices, r["obs_date"])})
    o = pd.DataFrame(rows).set_index("_i")
    return cases.join(o)


def build_cases() -> pd.DataFrame:
    return add_outcomes(walk_forward_monthly(training_rows()))
