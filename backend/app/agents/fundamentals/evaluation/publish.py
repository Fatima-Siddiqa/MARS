"""Publish the tested intervals to the app (after Phase 3).

    python -m app.agents.fundamentals.evaluation.publish

Reads only saved outputs: Phase 2 (development) and the single Phase 3 run (locked test). Writes
models/conformal_intervals.json and models/excess_reference.csv. Nothing is fitted or tuned:

- Fair value: the radius stays the frozen development radius that Phase 3 tested, so both quoted
  coverages (development and locked test) refer to exactly the radius shown.
- 6-month excess return: the tested procedure is "median excess of the KNN_EXCESS nearest past
  cases by gap, ± the split-conformal radius of all matured past scores". The app continues that
  procedure on every case whose outcome is now known (development + locked test); the coverage
  quoted is the walk-forward coverage measured on the locked test.
"""

from __future__ import annotations

import json
from datetime import date

import pandas as pd

from app.agents.fundamentals.evaluation.config import CACHE_DIR, COVERAGE_LEVELS, OUT_DIR
from app.agents.fundamentals.evaluation.conformal import KNN_EXCESS, conformal_quantile
from app.agents.fundamentals.evaluation.explog import log_run
from app.agents.fundamentals.valuation.intervals import INTERVALS_PATH, REFERENCE_PATH

P2_JSON = OUT_DIR / "phase2" / "phase2_results.json"
P3_DIR = OUT_DIR / "phase3"


def _k(lv: float) -> str:
    return f"{round(lv * 100)}"


def build() -> tuple[dict, pd.DataFrame]:
    p2 = json.loads(P2_JSON.read_text(encoding="utf-8"))
    p3 = json.loads((P3_DIR / "final_results.json").read_text(encoding="utf-8"))
    if p3.get("rehearsal"):
        raise RuntimeError("Phase 3 output is a rehearsal")
    prod, frozen = p2["production"], p3["fair_value_frozen"]

    fair = {}
    for k, lv in prod["fair_value"].items():
        f = frozen[k]
        if abs(f["radius_log"] - lv["radius_log"]) > 1e-12:
            raise RuntimeError("Phase 3 tested a different fair-value radius")
        fair[k] = {**lv, "test_coverage": f["coverage"], "test_n": f["n"],
                   "test_wilson_lo": f["wilson_lo"], "test_wilson_hi": f["wilson_hi"]}

    sectors: dict = {}
    for period, rows in (("development", p2["results"]["fair_value"]["sector"]),
                         ("test", p3["fair_value_walk_forward"]["sector"])):
        for row in rows:
            if not row["judged"]:
                continue
            s = sectors.setdefault(row["group"], {"under": False})
            s[period] = {"n": row["n"], **{k: row[f"split_{k}"]["coverage"] for k in fair},
                         "under": any(row[f"split_{k}"]["under"] for k in fair)}
            s["under"] = s["under"] or s[period]["under"]

    dev = pd.read_csv(CACHE_DIR / "phase2_excess.csv", parse_dates=["obs_date", "exit_date"])
    test = pd.read_csv(P3_DIR / "excess_cases.csv", parse_dates=["obs_date", "exit_date"])
    cols = ["ticker", "obs_date", "exit_date", "gap_log", "excess", "score"]
    ref = pd.concat([dev[cols], test[cols]], ignore_index=True).sort_values("obs_date")
    scores = ref["score"].dropna().to_numpy()
    ex_test = p3["excess_return_walk_forward"]["overall"][0]
    excess = {"available": True, "k_neighbours": KNN_EXCESS, "reference_cases": int(len(ref)),
              "calibration_scores": int(len(scores)),
              "reference_through": str(ref["exit_date"].max().date()), "levels": {}}
    for lv in COVERAGE_LEVELS:
        k = _k(lv)
        c = ex_test[f"split_{k}"]
        excess["levels"][k] = {"radius_log": conformal_quantile(scores, 1 - lv),
                               "test_coverage": c["coverage"], "test_n": ex_test["n"],
                               "test_wilson_lo": c["wilson_lo"], "test_wilson_hi": c["wilson_hi"]}

    cfg = {**prod, "fair_value": fair, "fair_value_by_sector": sectors, "excess_return": excess,
           "phase3_commit": p3["commit"], "published": date.today()}
    return cfg, ref[["ticker", "obs_date", "exit_date", "gap_log", "excess"]]


def main() -> None:
    cfg, ref = build()
    INTERVALS_PATH.parent.mkdir(parents=True, exist_ok=True)
    INTERVALS_PATH.write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
    ref.to_csv(REFERENCE_PATH, index=False)
    log_run("publish", "ok", {"reads": "phase2 + phase3 saved outputs"},
            {"fair_value": cfg["fair_value"], "excess_return": cfg["excess_return"]["levels"],
             "reference_cases": len(ref)})
    print(f"wrote {INTERVALS_PATH} and {REFERENCE_PATH}")


if __name__ == "__main__":
    main()
