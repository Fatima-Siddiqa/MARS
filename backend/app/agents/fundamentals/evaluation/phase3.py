"""Phase 3: the single final run on the locked test period (plan section 8).

    python -m app.agents.fundamentals.evaluation.phase3 --rehearsal   # plumbing check, dev data
    MARS_FUNDAMENTALS_EVAL_UNLOCK=phase3-final-run \
        python -m app.agents.fundamentals.evaluation.phase3           # the one real run

The real run refuses to start unless the lock is opened with the token and the evaluation code
is committed (no uncommitted changes under the fundamentals, ingestion or core packages); the
commit hash is recorded in the report and in experiments_log.csv. Nothing is tuned here: every
setting is the one fixed in Phases 1-2. The walk-forward protocol simply continues into the
locked months (each month still only uses earlier cases / matured outcomes), and the fair-value
radii shown in the app (calibrated on development data only) are tested as frozen.

The rehearsal runs the same code on the development data with a pseudo-boundary six months
before the lock; its numbers say nothing about performance and are written only to the cache.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import subprocess
import traceback
from datetime import date

import numpy as np
import pandas as pd

from app.agents.fundamentals.evaluation import cases as cases_mod
from app.agents.fundamentals.evaluation import decisions as D
from app.agents.fundamentals.evaluation import phase1 as P1
from app.agents.fundamentals.evaluation import phase2 as P2
from app.agents.fundamentals.evaluation.config import (
    CACHE_DIR,
    CONFIDENCE_CUTOFFS,
    COVERAGE_LEVELS,
    LOCK_CUTOFF,
    MIN_GROUP_CASES,
    NW_LAG,
    OUT_DIR,
    T_GRID,
    TOO_GOOD_COVERAGE_MARGIN,
    UNLOCK_ENV,
    unlocked,
)
from app.agents.fundamentals.evaluation.explog import log_run
from app.agents.fundamentals.evaluation.stats import wilson
from app.agents.fundamentals.valuation import intervals as production_intervals
from app.core.config import REPO_ROOT

REHEARSAL_BOUNDARY = date(2024, 11, 20)  # six months before the lock, inside development data
FROZEN_PATHS = ("backend/app/agents/fundamentals", "backend/app/ingestion", "backend/app/core")
P3 = OUT_DIR / "phase3"


def frozen_commit() -> str:
    """Commit hash of the frozen code; fails if the evaluated code has uncommitted changes."""
    dirty = subprocess.run(["git", "status", "--porcelain", "--", *FROZEN_PATHS], cwd=REPO_ROOT,
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is not frozen, uncommitted changes:\n{dirty}")
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()


def frozen_radius_coverage(fv_test: pd.DataFrame, cfg: dict) -> dict:
    """Coverage of the radii the app shows (calibrated on development data), tested as frozen."""
    out = {}
    for k, lv in cfg["fair_value"].items():
        cov = (fv_test["score"] <= lv["radius_log"])
        n, c = int(len(fv_test)), int(cov.sum())
        lo, hi = wilson(c, n)
        nominal = int(k) / 100
        out[k] = {"radius_log": lv["radius_log"], "n": n, "covered": c,
                  "coverage": c / n if n else math.nan, "wilson_lo": lo, "wilson_hi": hi,
                  "under": bool(n >= MIN_GROUP_CASES and hi < nominal),
                  "over": bool(n >= MIN_GROUP_CASES and c / n > nominal + TOO_GOOD_COVERAGE_MARGIN),
                  "dev_coverage": lv["coverage"], "dev_n": lv["n"]}
    return out


def run(rehearsal: bool) -> dict:
    if rehearsal:
        if unlocked():
            raise RuntimeError("rehearsal must run with the lock closed")
        boundary, commit = REHEARSAL_BOUNDARY, "rehearsal"
    else:
        if not unlocked():
            raise RuntimeError(f"set {UNLOCK_ENV} to run the final test")
        boundary, commit = LOCK_CUTOFF, frozen_commit()
    cfg = production_intervals.load()
    if cfg is None or str(cfg["calibrated_through"]) != str(LOCK_CUTOFF):
        raise RuntimeError("production interval file missing or not calibrated through the lock")

    c = cases_mod.build_cases()
    b = pd.Timestamp(boundary)
    test = c["obs_date"] > b
    ct, ok_t = c[test], c[test & (c["status"] == "ok")]
    res: dict = {
        "commit": commit, "rehearsal": rehearsal, "boundary": boundary,
        "run_date": date.today(),
        "cases": {"all_oos": int(len(c)), "test": int(len(ct)),
                  "test_obs_range": [str(ct["obs_date"].min().date()),
                                     str(ct["obs_date"].max().date())],
                  "test_status": ct["status"].value_counts().to_dict(),
                  "test_with_outcome": int(len(ok_t))},
        "r2": P1.r2_section(ct),
        "ic": P1.ic_section(ok_t),
    }
    d = D.run(c)
    d = d[pd.to_datetime(d["obs_date"]) > b]
    ev = d[d["skipped"].isna()] if "skipped" in d else d
    res["decisions"] = {"test_cases": int(len(d)), "evaluated": int(len(ev)),
                        "skipped_insufficient_history": int(len(d) - len(ev)),
                        "months": ev.groupby("month").agg(
                            n=("ticker", "size"), T=("T", "first"), k=("k", "first"),
                            k_signal=("k_signal", "first"), tau=("tau", "first"))
                        .reset_index().to_dict("records")}
    res["raw_signals"] = D.summarise_calls(ev, "raw_call", "raw_correct", "chance_raw")
    res["agent_calls"] = D.summarise_calls(ev, "call", "call_correct", "chance_call")
    res["curve"] = D.curve(ev, T_GRID, CONFIDENCE_CUTOFFS).to_dict("records")

    sectors = P2._sector_names()
    fv, ex = P2.fair_value(c), P2.excess_return(c)
    fv_t, ex_t = fv[fv["obs_date"] > b], ex[ex["obs_date"] > b]
    res["fair_value_frozen"] = frozen_radius_coverage(fv_t, cfg)
    res["fair_value_walk_forward"] = P2.summarise(fv_t, sectors)
    res["excess_return_walk_forward"] = P2.summarise(ex_t, sectors)
    res["excess_return_walk_forward"]["n_with_point_prediction"] = int(ex_t["pred"].notna().sum())
    res["flags"] = P1.flags(res) + P2.flags({"fair_value": res["fair_value_walk_forward"],
                                             "excess_return": res["excess_return_walk_forward"]})
    for k, v in res["fair_value_frozen"].items():
        if v["under"]:
            res["flags"].append(f"UNDER-COVERAGE: frozen app radius {k}%: {v['coverage']:.1%}")
        if v["over"]:
            res["flags"].append(f"OVER-COVERAGE (investigate): frozen app radius {k}%: "
                                f"{v['coverage']:.1%}")
    res["development"] = _development_results()

    out_dir = CACHE_DIR / "phase3_rehearsal" if rehearsal else P3
    out_dir.mkdir(parents=True, exist_ok=True)
    fv_t.to_csv(out_dir / "fair_value_cases.csv", index=False)
    ex_t.to_csv(out_dir / "excess_cases.csv", index=False)
    ev.to_csv(out_dir / "decisions.csv", index=False)
    (out_dir / "final_results.json").write_text(json.dumps(res, indent=2, default=str),
                                                encoding="utf-8")
    res = json.loads(json.dumps(res, default=str))
    md = render(res)
    (out_dir / "final_results.md").write_text(md, encoding="utf-8")
    if not rehearsal:
        (OUT_DIR / "final_results.md").write_text(md, encoding="utf-8")
    return res


def _development_results() -> dict:
    p1 = json.loads((OUT_DIR / "phase1" / "phase1_results.json").read_text(encoding="utf-8"))
    p2 = json.loads((OUT_DIR / "phase2" / "phase2_results.json").read_text(encoding="utf-8"))
    return {"ic": p1["ic"], "raw_signals": p1["raw_signals"], "agent_calls": p1["agent_calls"],
            "r2": p1["r2"], "fair_value_overall": p2["results"]["fair_value"]["overall"][0],
            "excess_overall": (p2["results"]["excess_return"]["overall"] or [None])[0]}


def _p(x) -> str:
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1%}"


def _num(x, fmt=".3f") -> str:
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else format(x, fmt)


def render(r: dict) -> str:
    dev, ic, dic = r["development"], r["ic"], r["development"]["ic"]
    head = ("# Phase 3 REHEARSAL (development data, numbers not meaningful)" if r["rehearsal"]
            else "# Final results: locked test period (Phase 3)")
    L = [head, "",
         "Generated by `python -m app.agents.fundamentals.evaluation.phase3` in a single run with "
         f"frozen code, commit `{r['commit']}`, on {r['run_date']}. Settings are the ones fixed in "
         "`evaluation_plan.md` and Phases 1-2; nothing was tuned on this period. Every metric is "
         "reported, including those that got worse.", "",
         "## Test cases", "",
         f"- Test period: observations after {r['boundary']} "
         f"({r['cases']['test_obs_range'][0]} to {r['cases']['test_obs_range'][1]}), "
         f"{r['cases']['test']} out-of-sample company-years.",
         f"- Outcome status: {r['cases']['test_status']}. Cases whose 6-month window has not "
         "closed cannot be scored on returns.",
         f"- Decisions evaluated: {r['decisions']['evaluated']} "
         f"(skipped for insufficient history: {r['decisions']['skipped_insufficient_history']}).",
         "",
         "## 1. Does the valuation gap predict 6-month excess returns?", "",
         "| | Development | Locked test |", "|---|---|---|",
         f"| Mean monthly Spearman IC | {_num(dic['mean_monthly_ic'])} | "
         f"{_num(ic['mean_monthly_ic'])} |",
         f"| Newey-West t (lag 5) | {_num(dic['nw_t'], '.2f')} | {_num(ic['nw_t'], '.2f')} |",
         f"| p-value | {_num(dic['nw_p'])} | {_num(ic['nw_p'])} |",
         f"| Months used | {dic['months_used']} | {ic['months_used']} |",
         f"| Pooled IC (reference only) | {_num(dev['ic'].get('pooled_ic'))} | "
         f"{_num(ic['pooled_ic'])} |", ""]
    if ic["months_used"] <= 2 * (NW_LAG + 1):
        L += [f"**Caution:** only {ic['months_used']} months with >= 10 cases; a Newey-West "
              f"standard error with lag {NW_LAG} is unreliable on so few months, so the t and p "
              "above should not be relied on (the monthly ICs are in `final_results.json`).", ""]
    L += [
         "## 2. BUY / AVOID hit rates", "",
         "Raw signals (gap beyond the walk-forward threshold), locked test:", ""]
    L += P1._calls_table(r["raw_signals"])
    L += ["", "Agent calls (after the track-record gate), locked test:", ""]
    L += P1._calls_table(r["agent_calls"])
    L += ["", "Development, for comparison (raw / agent):", "",
          "| call | dev raw n | dev raw hit | dev agent n | dev agent hit | test raw n | "
          "test raw hit | test agent n | test agent hit |", "|---|---|---|---|---|---|---|---|---|"]
    for c in ("BUY", "AVOID", "HOLD"):
        a, b_, x, y = (dev["raw_signals"][c], dev["agent_calls"][c], r["raw_signals"][c],
                       r["agent_calls"][c])
        L.append(f"| {c} | {a['n']} | {_p(a['hit_rate'])} | {b_['n']} | {_p(b_['hit_rate'])} | "
                 f"{x['n']} | {_p(x['hit_rate'])} | {y['n']} | {_p(y['hit_rate'])} |")
    L += ["", "Walk-forward settings used in each test month:", "",
          "| month | n | T | k | k_signal | tau |", "|---|---|---|---|---|---|"]
    for m in r["decisions"]["months"]:
        L.append(f"| {m['month']} | {m['n']} | {m['T']} | {m['k']} | {m['k_signal']} | "
                 f"{_num(m['tau'])} |")
    L += ["", "## 3. Fit (R², locked test cases)", "",
          "| model | R² log rel. mcap (dev) | (test) | partial R² after size (dev) | (test) |",
          "|---|---|---|---|---|"]
    for name, x in r["r2"].items():
        dx = dev["r2"][name]
        L.append(f"| {name} | {_num(dx['r2_log_rel_mcap'])} | {_num(x['r2_log_rel_mcap'])} | "
                 f"{_num(dx['partial_r2_after_size'])} | {_num(x['partial_r2_after_size'])} |")
    L += ["", "## 4. Fair-value intervals", "",
          "**As shown in the app** (radius calibrated on development data only, tested frozen):",
          "",
          "| Level | Radius (log) | Development coverage | Locked-test coverage [95% Wilson] | "
          "N test | Verdict |", "|---|---|---|---|---|---|"]
    for k, v in r["fair_value_frozen"].items():
        verdict = "UNDER-COVERED" if v["under"] else "OVER (+5pp)" if v["over"] else "ok"
        L.append(f"| {k}% | {v['radius_log']:.3f} | {_p(v['dev_coverage'])} (n={v['dev_n']}) | "
                 f"{_p(v['coverage'])} [{_p(v['wilson_lo'])}, {_p(v['wilson_hi'])}] | {v['n']} | "
                 f"{verdict} |")
    fw = r["fair_value_walk_forward"]
    L += ["", "**Walk-forward split conformal and ACI** (calibration keeps rolling forward):", ""]
    L += P2._table(fw["overall"], "Overall")
    L += P2._table(fw["by_year"], "By year")
    L += P2._table(fw["bank"], "Bank vs non-bank")
    judged = [x for x in fw["sector"] if x["judged"]]
    if judged:
        L += P2._table(judged, "By PSX sector (judged groups, n>=30)")
    else:
        L += ["**By PSX sector:** no sector has 30 or more test cases.", ""]
    L.append(f"All sector rows (including small groups) are in `final_results.json`. Sectors "
             f"with fewer than {MIN_GROUP_CASES} cases are not judged.")
    ex = r["excess_return_walk_forward"]
    L += ["", "## 5. 6-month excess-return intervals", "",
          f"{ex['n_with_point_prediction']} locked-test cases received a point prediction; "
          f"intervals issued for {ex['n_issued']}.", ""]
    if ex["overall"]:
        L += P2._table(ex["overall"], "Overall")
        L += P2._table(ex["by_year"], "By year")
        L += P2._table(ex["bank"], "Bank vs non-bank")
    L += ["## Flags (plan section 8)", ""]
    L += [f"- {f}" for f in r["flags"]] or ["- none"]
    L += ["", "## Limitations carried over", "",
          "- Survivorship: the training universe only contains companies still listed (Phase 0).",
          "- Returns are price-only on both the stock and the benchmark (dividends excluded).",
          "- The production model family (`gbm`) was chosen earlier on all years.",
          "- Intervals give marginal coverage over all companies, not per sector.", ""]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rehearsal", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    phase = "phase3-rehearsal" if args.rehearsal else "phase3"
    config = {"boundary": str(REHEARSAL_BOUNDARY if args.rehearsal else LOCK_CUTOFF),
              "levels": COVERAGE_LEVELS, "frozen_paths": FROZEN_PATHS}
    try:
        r = run(args.rehearsal)
    except Exception as exc:  # failed runs are logged too
        log_run(phase, "failed", config, {}, f"{type(exc).__name__}: {exc} | "
                f"{traceback.format_exc(limit=2)}")
        raise
    metrics = {"commit": r["commit"], "ic": {k: r["ic"][k] for k in
                                             ("mean_monthly_ic", "nw_t", "nw_p", "months_used")},
               "raw_signals": {c: {k: r["raw_signals"][c][k] for k in ("n", "hit_rate", "chance")}
                               for c in ("BUY", "AVOID")},
               "agent_calls": {c: {k: r["agent_calls"][c][k] for k in ("n", "hit_rate", "chance")}
                               for c in ("BUY", "AVOID", "HOLD")},
               "fair_value_frozen": {k: {x: v[x] for x in ("n", "coverage")}
                                     for k, v in r["fair_value_frozen"].items()},
               "flags": r["flags"]}
    run_id = log_run(phase, "ok", config, metrics)
    print(f"{phase} done ({run_id})")


if __name__ == "__main__":
    main()
