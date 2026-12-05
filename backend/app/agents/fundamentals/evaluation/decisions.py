"""Walk-forward BUY / HOLD / AVOID decisions with an outcome embargo (plan sections 3, 4, 6).

For every test month, the calibration history is the cases whose outcome window ended before the
month started. From that history only: the threshold T, the HOLD band tau, the chance rates and
the track-record neighbourhood sizes. The agent's decision rule (valuation/confidence.assess) is
applied unchanged.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from app.agents.fundamentals.evaluation.config import MIN_BUCKET, T_GRID, assert_not_locked
from app.agents.fundamentals.valuation import confidence as C

NO_T = 1e9  # "no threshold could be calibrated": every raw call is HOLD


def history(cases: pd.DataFrame, before) -> pd.DataFrame:
    """Cases whose outcome was known before `before` (outcome embargo)."""
    before = pd.Timestamp(before)
    h = cases[(cases["status"] == "ok") & (cases["exit_date"] < before)
              & (cases["obs_date"] < before)]
    assert_not_locked(h["obs_date"], "calibration history")
    return h


def calibrate_threshold(h: pd.DataFrame, grid=T_GRID, min_bucket: int = MIN_BUCKET) -> dict:
    """T with the widest mean excess spread (BUY - AVOID), >= min_bucket cases each side."""
    rows = []
    for t in grid:
        lt = math.log1p(t)
        buy, avoid = h[h["gap_log"] >= lt]["excess"], h[h["gap_log"] <= -lt]["excess"]
        row = {"T": t, "n_buy": len(buy), "n_avoid": len(avoid)}
        if len(buy) >= min_bucket and len(avoid) >= min_bucket:
            row["spread"] = float(buy.mean() - avoid.mean())
        rows.append(row)
    valid = [r for r in rows if "spread" in r]
    best = max(valid, key=lambda r: r["spread"]) if valid else None
    return {"T": best["T"] if best else None, "grid": rows}


def correct(call: str, excess: float, tau: float) -> bool:
    return {"BUY": excess > 0, "AVOID": excess < 0, "HOLD": abs(excess) < tau}[call]


def run(cases: pd.DataFrame, fixed_T: float | None = None, grid_for_curve=T_GRID) -> pd.DataFrame:
    """One row per test case with an outcome: raw / agent calls, confidence, correctness, and
    the raw-signal confidence for every T in grid_for_curve (accuracy-coverage curve).

    fixed_T: use this threshold instead of the walk-forward one (for the before/after check).
    """
    test_cases = cases[cases["status"] == "ok"]
    assert_not_locked(test_cases["obs_date"], "evaluation")
    month = test_cases["obs_date"].dt.to_period("M")
    out = []
    for m in sorted(month.unique()):
        h = history(cases, m.start_time)
        test = test_cases[month == m]
        info = {"month": str(m), "n_history": len(h)}
        if len(h) < 2 * MIN_BUCKET:
            for _, r in test.iterrows():
                out.append({**_ids(r), **info, "skipped": "insufficient history"})
            continue
        cal = calibrate_threshold(h)
        T = fixed_T if fixed_T is not None else cal["T"]
        Tuse = T if T is not None else NO_T
        k = C.choose_k(h, Tuse)["k"]
        ks = C.choose_k_signal(h, Tuse, k)["k"]
        tau = float(h["excess"].abs().median())
        chance = {"BUY": float((h["excess"] > 0).mean()), "AVOID": float((h["excess"] < 0).mean()),
                  "HOLD": float((h["excess"].abs() < tau).mean())}
        info.update(T=T, k=k, k_signal=ks, tau=tau)
        for _, r in test.iterrows():
            a = C.assess(h, r["gap_log"], bool(r["agree"]), Tuse, k, ks)
            row = {**_ids(r), **info,
                   "raw_call": a["raw_call"], "call": a["call"], "abstained": a["abstained"],
                   "confidence": a["confidence"], "signal_rate": a["signal_rate"],
                   "chance_raw": chance[a["raw_call"]], "chance_call": chance[a["call"]],
                   "raw_correct": correct(a["raw_call"], r["excess"], tau),
                   "call_correct": correct(a["call"], r["excess"], tau)}
            for t in grid_for_curve:
                b = C.assess(h, r["gap_log"], bool(r["agree"]), t, k, ks)
                row[f"curve_{t}_call"] = b["raw_call"]
                row[f"curve_{t}_conf"] = b["signal_rate"]
                row[f"curve_{t}_chance"] = chance[b["raw_call"]]
                row[f"curve_{t}_correct"] = correct(b["raw_call"], r["excess"], tau)
            out.append(row)
    return pd.DataFrame(out)


def _ids(r) -> dict:
    return {"ticker": r["ticker"], "obs_date": r["obs_date"], "gap_log": r["gap_log"],
            "agree": bool(r["agree"]), "excess": r["excess"], "is_bank": r["is_bank"],
            "sector_code": r["sector_code"]}


def summarise_calls(d: pd.DataFrame, call_col: str, correct_col: str, chance_col: str) -> dict:
    """Per call: n, hits, hit rate, Wilson 95% interval, mean chance, one-sided binomial p."""
    from app.agents.fundamentals.evaluation.stats import binom_greater, wilson

    res = {}
    for c in ("BUY", "AVOID", "HOLD"):
        g = d[d[call_col] == c]
        n, k = len(g), int(g[correct_col].sum())
        ch = float(g[chance_col].mean()) if n else float("nan")
        lo, hi = wilson(k, n)
        res[c] = {"n": n, "hits": k, "hit_rate": k / n if n else float("nan"),
                  "wilson95": [lo, hi], "chance": ch,
                  "p_above_chance": binom_greater(k, n, ch) if n else float("nan")}
    return res


def curve(d: pd.DataFrame, grid=T_GRID, cutoffs=(None, 0.5, 0.55, 0.6, 0.65)) -> pd.DataFrame:
    """Accuracy-coverage points: for fixed T and confidence cut-off, share of cases with a
    BUY / AVOID call and the hit rate of those calls (with Wilson interval and chance)."""
    from app.agents.fundamentals.evaluation.stats import binom_greater, wilson

    rows = []
    n_all = len(d)
    for t in grid:
        call, conf = d[f"curve_{t}_call"], d[f"curve_{t}_conf"]
        for c in cutoffs:
            sel = call.isin(["BUY", "AVOID"])
            if c is not None:
                sel &= conf.fillna(-1) >= c
            g = d[sel]
            n, k = len(g), int(g[f"curve_{t}_correct"].sum())
            lo, hi = wilson(k, n)
            ch = float(g[f"curve_{t}_chance"].mean()) if n else float("nan")
            rows.append({"T": t, "cutoff": c, "n_calls": n, "coverage": n / n_all if n_all else 0,
                         "hit_rate": k / n if n else np.nan, "lo": lo, "hi": hi, "chance": ch,
                         "p_above_chance": binom_greater(k, n, ch) if n else np.nan})
    return pd.DataFrame(rows)
