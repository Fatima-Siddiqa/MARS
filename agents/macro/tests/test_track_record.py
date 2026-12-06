import numpy as np
import pandas as pd

from macro_agent.track_record import track_record

THR = {"rate_hike_pp": 1.0, "pkr_shock_pct": 5.0, "oil_shock_pct": 20.0}


def _data(n=1500, seed=0):
    idx = pd.bdate_range("2015-01-01", periods=n)
    rng = np.random.default_rng(seed)
    kse = pd.Series(1000 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), index=idx)
    raw = pd.DataFrame({"brent_3m": 0.0, "pkr_dep_30d": 0.0, "rate_change_6m": 0.0}, index=idx)  # all calm
    return idx, kse, raw


def test_perfect_foresight_scores_full_skill():
    idx, kse, raw = _data()
    fwd = kse.shift(-20) / kse - 1
    score = np.sign(fwd).fillna(-1.0) * 0.5          # always right where the outcome is known
    score.iloc[-1] = -0.5
    tr = track_record(score, raw, kse, idx[-1], THR)
    assert tr["regime"] == "calm" and tr["direction"] == "down"
    assert tr["hit_rate"] == 1.0
    assert tr["skill"] == 1.0
    assert tr["n_independent"] >= 10


def test_random_calls_score_near_zero_skill():
    idx, kse, raw = _data(seed=1)
    score = pd.Series(np.random.default_rng(2).choice([-0.5, 0.5], len(idx)), index=idx)
    tr = track_record(score, raw, kse, idx[-1], THR)
    assert tr["skill"] is not None and tr["skill"] < 0.15
    assert abs(tr["hit_rate"] - tr["guess_rate"]) < 0.1


def test_uses_only_outcomes_known_on_the_analysis_date():
    idx, kse, raw = _data()
    as_of = idx[1000]
    score = pd.Series(0.5, index=idx)
    tr = track_record(score, raw, kse, as_of, THR)
    # the last usable call is 20 trading days before as_of; later prices are never read
    assert pd.Timestamp(tr["last"]) <= idx[1000 - 20]
    future = kse.copy()
    future.iloc[1001:] *= 5                          # changing the future must not change the result
    assert track_record(score, raw, future, as_of, THR) == tr


def test_no_direction_or_no_market_index_gives_none():
    idx, kse, raw = _data()
    assert track_record(pd.Series(0.0, index=idx), raw, kse, idx[-1], THR) is None
    assert track_record(pd.Series(0.5, index=idx), raw, pd.Series(dtype=float), idx[-1], THR) is None


def test_too_few_independent_windows_gives_no_skill():
    idx, kse, raw = _data(n=200)
    tr = track_record(pd.Series(0.5, index=idx), raw, kse, idx[-1], THR)
    assert tr["n_independent"] < 10 and tr["skill"] is None
