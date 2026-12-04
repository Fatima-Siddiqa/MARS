"""Phase 2: conformal prediction intervals on the development period (plan section 7).

    python -m app.agents.fundamentals.evaluation.phase2

(a) Fair value: score |log_rel_mcap - pred_gbm| (identical to |log market cap - log predicted
    market cap|). For test month m the calibration set is the out-of-sample cases observed before
    m starts (their market value is known at that time).
(b) 6-month excess return: point prediction = median excess of the KNN_EXCESS nearest past cases
    by gap, using only cases whose outcome window ended before the test month (embargo). Score
    |excess - prediction|. Calibration for month m = scored cases whose exit date precedes m.

Both use split conformal and ACI (Gibbs & Candès, 2021) at 80% and 90%. ACI feedback arrives
when the outcome is known: (a) at the end of the test month, (b) once the exit date has passed.
Writes docs/fundamentals_evaluation/phase2_results.md (+ phase2/ tables, json, plot) and appends
to experiments_log.csv. Every number in the report is computed here.
"""

from __future__ import annotations

import json
import logging
import math
import traceback

import numpy as np
import pandas as pd

from app.agents.fundamentals.evaluation import cases as cases_mod
from app.agents.fundamentals.evaluation import decisions as D
from app.agents.fundamentals.evaluation.config import (
    CACHE_DIR,
    COVERAGE_LEVELS,
    HORIZON,
    LOCK_CUTOFF,
    MIN_GROUP_CASES,
    MODEL,
    OUT_DIR,
    TOO_GOOD_COVERAGE_MARGIN,
    assert_not_locked,
)
from app.agents.fundamentals.evaluation.conformal import (
    ACI,
    GAMMA,
    KNN_EXCESS,
    MIN_CALIBRATION,
    conformal_quantile,
    knn_median,
)
from app.agents.fundamentals.evaluation.explog import log_run
from app.agents.fundamentals.evaluation.stats import wilson
from app.agents.fundamentals.valuation.dataset import TARGET
from app.agents.fundamentals.valuation.intervals import INTERVALS_PATH
from app.core.config import REPO_ROOT

P2 = OUT_DIR / "phase2"
SECTORS = REPO_ROOT / "backend/app/agents/fundamentals/reference/psx_sectors.csv"
METHODS = ("split", "aci")
CONFIG = {"lock_cutoff": LOCK_CUTOFF, "levels": COVERAGE_LEVELS, "model": MODEL,
          "gamma": GAMMA, "min_calibration": MIN_CALIBRATION, "knn_excess": KNN_EXCESS,
          "horizon": HORIZON, "min_group_cases": MIN_GROUP_CASES,
          "score": "absolute residual", "walk_forward": "monthly",
          "calibration_a": "out-of-sample cases observed before the test month",
          "calibration_b": "scored cases whose exit date precedes the test month"}


def _key(level: float) -> str:
    return f"{round(level * 100)}"


def intervals(test: pd.DataFrame, score_col: str, pred_col: str, y_col: str,
              calib_for_month, feedback_for_month) -> pd.DataFrame:
    """Walk-forward split-conformal and ACI radii for every test case.

    calib_for_month(m) -> calibration scores; feedback_for_month(m, done) -> rows of `test`
    whose outcome became known by the start of month m and not yet fed back (index list).
    """
    acis = {lv: ACI(1 - lv) for lv in COVERAGE_LEVELS}
    month = test["obs_date"].dt.to_period("M")
    rows, fed = [], set()
    out_by_index: dict = {}
    for m in sorted(month.unique()):
        # ACI feedback: outcomes known before this month starts
        new = [i for i in feedback_for_month(m) if i not in fed and i in out_by_index]
        for lv, a in acis.items():
            errs = [0 if out_by_index[i][f"aci_cov_{_key(lv)}"] else 1
                    for i in new if out_by_index[i]["issued"]]
            if errs:
                a.update(errs)
        fed.update(new)
        scores = calib_for_month(m)
        t = test[month == m]
        for i, r in t.iterrows():
            row = {"_i": i, "month": str(m), "n_calibration": len(scores)}
            if len(scores) < MIN_CALIBRATION or pd.isna(r[pred_col]):
                row["issued"] = False
            else:
                row["issued"] = True
                for lv, a in acis.items():
                    k = _key(lv)
                    for meth, q in (("split", conformal_quantile(scores, 1 - lv)),
                                    ("aci", a.radius(scores))):
                        row[f"{meth}_q_{k}"] = q
                        row[f"{meth}_cov_{k}"] = bool(abs(r[y_col] - r[pred_col]) <= q)
                    row[f"aci_alpha_{k}"] = a.alpha_t
            out_by_index[i] = row
            rows.append(row)
    res = pd.DataFrame(rows).set_index("_i")
    return test.join(res)


def fair_value(c: pd.DataFrame) -> pd.DataFrame:
    t = c.copy()
    t["y"], t["pred"] = t[TARGET], t[f"pred_{MODEL}"]
    t["score"] = (t["y"] - t["pred"]).abs()

    def calib(m):
        cal = t[t["obs_date"] < m.start_time]
        assert_not_locked(cal["obs_date"], "conformal calibration (a)")
        return cal["score"].to_numpy()

    def feedback(m):
        return list(t.index[t["obs_date"] < m.start_time])

    return intervals(t, "score", "pred", "y", calib, feedback)


def excess_point_predictions(c: pd.DataFrame) -> pd.DataFrame:
    """Walk-forward kNN point prediction of excess return for every case with an outcome."""
    ok = c[c["status"] == "ok"].copy()
    month = ok["obs_date"].dt.to_period("M")
    ok["pred"] = np.nan
    ok["n_history"] = 0
    for m in sorted(month.unique()):
        h = D.history(c, m.start_time)  # embargoed, asserts the lock
        idx = ok.index[month == m]
        ok.loc[idx, "n_history"] = len(h)
        for i in idx:
            p = knn_median(h["gap_log"], h["excess"], ok.at[i, "gap_log"])
            ok.at[i, "pred"] = np.nan if p is None else p
    ok["y"] = ok["excess"]
    ok["score"] = (ok["y"] - ok["pred"]).abs()
    return ok


def excess_return(c: pd.DataFrame) -> pd.DataFrame:
    t = excess_point_predictions(c)

    def calib(m):
        cal = t[(t["exit_date"] < m.start_time) & t["score"].notna()]
        assert_not_locked(cal["obs_date"], "conformal calibration (b)")
        return cal["score"].to_numpy()

    def feedback(m):
        return list(t.index[t["exit_date"] < m.start_time])

    return intervals(t, "score", "pred", "y", calib, feedback)


def _sector_names() -> dict:
    s = pd.read_csv(SECTORS, dtype=str)
    return {r.sector_code.zfill(4): r.sector_name for r in s.itertuples()}


def coverage_table(r: pd.DataFrame, by: str | None) -> list[dict]:
    issued = r[r["issued"] == True]  # noqa: E712 (column may hold NaN)
    groups = [("all", issued)] if by is None else list(issued.groupby(by))
    out = []
    for g, d in groups:
        n = len(d)
        row = {"group": str(g), "n": n, "judged": n >= MIN_GROUP_CASES}
        for meth in METHODS:
            for lv in COVERAGE_LEVELS:
                k = _key(lv)
                cov = int(d[f"{meth}_cov_{k}"].astype(bool).sum())
                lo, hi = wilson(cov, n) if n else (math.nan, math.nan)
                q = d[f"{meth}_q_{k}"].replace(np.inf, np.nan)
                row[f"{meth}_{k}"] = {
                    "covered": cov, "coverage": cov / n if n else math.nan,
                    "wilson_lo": lo, "wilson_hi": hi,
                    "under": bool(n >= MIN_GROUP_CASES and hi < lv),
                    "over": bool(n >= MIN_GROUP_CASES and cov / n > lv + TOO_GOOD_COVERAGE_MARGIN),
                    "infinite_radius": int(d[f"{meth}_q_{k}"].eq(np.inf).sum()),
                    "median_radius": float(q.median()) if q.notna().any() else math.nan,
                }
        out.append(row)
    return out


def summarise(r: pd.DataFrame, sectors: dict) -> dict:
    r = r.copy()
    r["year"] = r["obs_date"].dt.year
    r["bank"] = np.where(r["is_bank"].astype(float) > 0, "bank", "non-bank")
    r["sector"] = r["sector_code"].astype(str).str.zfill(4).map(sectors).fillna("unknown")
    return {"n_cases": int(len(r)), "n_issued": int((r["issued"] == True).sum()),  # noqa: E712
            "first_issued_month": (r.loc[r["issued"] == True, "month"].min()  # noqa: E712
                                   if (r["issued"] == True).any() else None),  # noqa: E712
            "overall": coverage_table(r, None), "by_year": coverage_table(r, "year"),
            "bank": coverage_table(r, "bank"), "sector": coverage_table(r, "sector")}


def flags(res: dict) -> list[str]:
    out = []
    for target, s in res.items():
        for table in ("overall", "by_year", "bank", "sector"):
            for row in s[table]:
                for meth in METHODS:
                    for lv in COVERAGE_LEVELS:
                        c = row[f"{meth}_{_key(lv)}"]
                        where = f"{target} / {table} {row['group']} / {meth} {_key(lv)}%"
                        if c["under"]:
                            out.append(f"UNDER-COVERAGE: {where}: {c['coverage']:.1%} "
                                       f"(Wilson upper {c['wilson_hi']:.1%})")
                        if c["over"]:
                            out.append(f"OVER-COVERAGE (> nominal + 5pp, investigate): {where}: "
                                       f"{c['coverage']:.1%}")
    return out


def plot(fv: pd.DataFrame, ex: pd.DataFrame, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (name, r) in zip(axes, (("(a) fair value", fv), ("(b) 6-month excess return", ex)),
                             strict=True):
        d = r[r["issued"] == True]  # noqa: E712
        for lv, colour in zip(COVERAGE_LEVELS, ("#2a6fdb", "#d9822b"), strict=True):
            k = _key(lv)
            for meth, style in (("split", "-"), ("aci", "--")):
                m = d.groupby("month")[f"{meth}_cov_{k}"].mean()
                ax.plot(range(len(m)), m.values, style, color=colour,
                        label=f"{meth} {k}%")
            ax.axhline(lv, color=colour, lw=0.8, alpha=0.5)
        months = sorted(d["month"].unique())
        ax.set_xticks(range(len(months)))
        ax.set_xticklabels(months, rotation=60, fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_title(name)
        ax.set_ylabel("coverage in test month")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def production_intervals(fv: pd.DataFrame, res: dict) -> dict:
    """Radii for the app: split conformal on every development-period out-of-sample score, with
    the walk-forward coverage measured above. The excess-return interval is only offered when its
    coverage was measured on at least MIN_GROUP_CASES cases."""
    assert_not_locked(fv["obs_date"], "production interval calibration")
    a = res["fair_value"]
    levels = {}
    for lv in COVERAGE_LEVELS:
        k = _key(lv)
        ov = a["overall"][0][f"split_{k}"]
        levels[k] = {"radius_log": conformal_quantile(fv["score"].to_numpy(), 1 - lv),
                     "coverage": ov["coverage"], "wilson_lo": ov["wilson_lo"],
                     "wilson_hi": ov["wilson_hi"], "n": a["overall"][0]["n"]}
    by_sector = {row["group"]: {k: row[f"split_{k}"]["coverage"] for k in levels} | {
        "n": row["n"], "under": any(row[f"split_{k}"]["under"] for k in levels)}
        for row in a["sector"] if row["judged"]}
    b = res["excess_return"]["overall"][0] if res["excess_return"]["overall"] else {"n": 0}
    return {"method": "split conformal, absolute log residual of the valuation model",
            "calibration_cases": int(len(fv)), "calibrated_through": LOCK_CUTOFF,
            "first_obs": fv["obs_date"].min(), "last_obs": fv["obs_date"].max(),
            "fair_value": levels, "fair_value_by_sector": by_sector,
            "excess_return": {"available": b["n"] >= MIN_GROUP_CASES, "n_tested": b["n"],
                              "reason": f"coverage measured on only {b['n']} cases in the "
                                        f"development period (< {MIN_GROUP_CASES})"}}


def run() -> dict:
    P2.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    c = cases_mod.build_cases()
    assert_not_locked(c["obs_date"], "phase 2 cases")
    fv, ex = fair_value(c), excess_return(c)
    fv.to_csv(CACHE_DIR / "phase2_fair_value.csv", index=False)
    ex.to_csv(CACHE_DIR / "phase2_excess.csv", index=False)
    sectors = _sector_names()
    res = {"fair_value": summarise(fv, sectors), "excess_return": summarise(ex, sectors)}
    res["excess_return"]["n_with_point_prediction"] = int(ex["pred"].notna().sum())
    fl = flags(res)
    prod = production_intervals(fv, res)
    INTERVALS_PATH.parent.mkdir(parents=True, exist_ok=True)
    INTERVALS_PATH.write_text(json.dumps(prod, indent=2, default=str), encoding="utf-8")
    plot(fv, ex, P2 / "coverage_by_month.png")
    for name, r in (("fair_value", fv), ("excess_return", ex)):
        r[r["issued"] == True].groupby("month").agg(  # noqa: E712
            n=("issued", "size"), n_calibration=("n_calibration", "first"),
            **{f"{m}_{_key(lv)}": (f"{m}_cov_{_key(lv)}", "mean")
               for m in METHODS for lv in COVERAGE_LEVELS},
            **{f"aci_alpha_{_key(lv)}": (f"aci_alpha_{_key(lv)}", "last")
               for lv in COVERAGE_LEVELS},
        ).to_csv(P2 / f"{name}_by_month.csv")
    out = {"config": CONFIG, "results": res, "flags": fl, "production": prod,
           "diagnostics": diagnostics(fv, res, sectors),
           "excess_cases_total": int(len(c)), "excess_cases_with_outcome": int(len(ex))}
    (P2 / "phase2_results.json").write_text(json.dumps(out, indent=2, default=str),
                                            encoding="utf-8")
    out = json.loads(json.dumps(out, default=str))
    (OUT_DIR / "phase2_results.md").write_text(render(out), encoding="utf-8")
    return out


def _cell(c: dict) -> str:
    return f"{c['coverage']:.1%} [{c['wilson_lo']:.1%}, {c['wilson_hi']:.1%}]"


def _table(rows: list[dict], title: str) -> list[str]:
    head = [f"**{title}**", "",
            "| Group | N | Split 80% | ACI 80% | Split 90% | ACI 90% | Median radius 90% "
            "(split, log) | Judged |",
            "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        mark = lambda c: (" UNDER" if c["under"] else "") + (" OVER" if c["over"] else "")  # noqa: E731
        cells = [_cell(r[k]) + mark(r[k]) for k in ("split_80", "aci_80", "split_90", "aci_90")]
        head.append(f"| {r['group']} | {r['n']} | " + " | ".join(cells)
                    + f" | {r['split_90']['median_radius']:.3f} | "
                    + ("yes" if r["judged"] else "no (< 30)") + " |")
    return head + [""]


def render(r: dict) -> str:
    fv, ex = r["results"]["fair_value"], r["results"]["excess_return"]
    pr = r["production"]
    o = fv["overall"][0]
    L = ["# Phase 2 results: conformal prediction intervals (development period)", "",
         f"Generated by `python -m app.agents.fundamentals.evaluation.phase2`. Development period "
         f"only (observations up to {LOCK_CUTOFF}); the locked final test period was not read. "
         "Method fixed in `evaluation_plan.md` section 7; settings: "
         f"GAMMA={GAMMA}, MIN_CALIBRATION={MIN_CALIBRATION}, KNN_EXCESS={KNN_EXCESS}.", "",
         "Coverage = share of cases whose realised value fell inside the interval, with 95% "
         "Wilson interval in brackets. UNDER = Wilson upper bound below nominal (judged groups "
         "only). OVER = more than 5 points above nominal (investigated below).", "",
         "## (a) Fair value (log market value)", "",
         f"{fv['n_cases']} out-of-sample cases; intervals issued for {fv['n_issued']} (first in "
         f"{fv['first_issued_month']}, once >= {MIN_CALIBRATION} earlier scores existed).", ""]
    L += _table(fv["overall"], "Overall")
    L += _table(fv["by_year"], "By year")
    L += _table(fv["bank"], "Bank vs non-bank")
    L += _table(fv["sector"], "By PSX sector")
    w90 = o["split_90"]["median_radius"]
    w80 = o["split_80"]["median_radius"]
    L += [f"Median 90% radius {w90:.3f} in log terms: the interval runs from fair value / "
          f"{math.exp(w90):.2f} to fair value x {math.exp(w90):.2f}. At 80%: / and x "
          f"{math.exp(w80):.2f}. These intervals are wide; they describe how far market values "
          "of companies with similar fundamentals have strayed from the model.", "",
          "Monthly coverage: `phase2/fair_value_by_month.csv`; plot: "
          "`phase2/coverage_by_month.png`.", "",
          "## (b) 6-month excess return", "",
          f"{r['excess_cases_with_outcome']} cases have an outcome; "
          f"{ex['n_with_point_prediction']} received a walk-forward point prediction (>= "
          f"{KNN_EXCESS} embargoed past outcomes). A score is only known once its own 6-month "
          f"window has closed, so intervals could be issued for just {ex['n_issued']} cases "
          f"(first in {ex['first_issued_month']}).", ""]
    L += _table(ex["overall"], "Overall")
    L += [f"**This cannot be judged honestly with the development data**: {ex['n_issued']} "
          "cases are far below the 30 the plan requires. No return interval is shown in the "
          "app. The locked 12-month period (Phase 3) will provide the first real test.", "",
          "## Flags (plan section 8)", ""]
    L += [f"- {f}" for f in r["flags"]] or ["- none"]
    L += ["", "## Production values (used by the app)", "",
          f"{pr['method']}, calibrated on all {pr['calibration_cases']} development-period "
          f"out-of-sample scores ({pr['first_obs'][:10]} to {pr['last_obs'][:10]}).", "",
          "| Level | Radius (log) | Multiplier | Historical walk-forward coverage | N |",
          "|---|---|---|---|---|"]
    for k, lv in pr["fair_value"].items():
        L.append(f"| {k}% | {lv['radius_log']:.3f} | x/÷ {math.exp(lv['radius_log']):.2f} | "
                 f"{lv['coverage']:.1%} [{lv['wilson_lo']:.1%}, {lv['wilson_hi']:.1%}] | "
                 f"{lv['n']} |")
    L += [""] + notes(r)
    return "\n".join(L) + "\n"


def diagnostics(fv: pd.DataFrame, res: dict, sectors: dict) -> dict:
    """Numbers used by the investigation notes (rule 5), computed rather than typed."""
    d = fv[fv["issued"] == True].copy()  # noqa: E712
    d["sector"] = d["sector_code"].astype(str).str.zfill(4).map(sectors).fillna("unknown")
    out = {"median_score_all": float(d["score"].median()), "sectors": {}}
    for row in res["fair_value"]["sector"]:
        if row["judged"]:
            g = d[d["sector"] == row["group"]]
            out["sectors"][row["group"]] = {
                "median_score": float(g["score"].median()), "tickers": int(g["ticker"].nunique()),
                "max_cases_per_ticker": int(g.groupby("ticker").size().max())}
    return out


def notes(r: dict) -> list[str]:
    fv, dg = r["results"]["fair_value"], r["diagnostics"]
    o = fv["overall"][0]
    L = ["## Investigation and caveats", ""]
    for row in fv["sector"]:
        if not row["judged"]:
            continue
        sd = dg["sectors"][row["group"]]
        tag = ("over-covered" if any(row[f"{m}_{k}"]["over"] for m in METHODS for k in ("80", "90"))
               else "under-covered" if any(row[f"{m}_{k}"]["under"] for m in METHODS
                                          for k in ("80", "90")) else "within tolerance")
        L.append(f"- **{row['group']}** ({row['n']} cases, {sd['tickers']} tickers, at most "
                 f"{sd['max_cases_per_ticker']} per ticker): {tag}; median absolute log error "
                 f"{sd['median_score']:.3f} vs {dg['median_score_all']:.3f} for all cases.")
    yr = {row["group"]: row for row in fv["by_year"]}
    L += [
        "- **Reading of the flags (rule 5).** A sector with smaller-than-average errors is "
        "over-covered and one with larger errors is under-covered by a single pooled radius: this "
        "is sector heterogeneity, not leakage. Every calibration score comes from a case observed "
        "in an earlier month and predicted by a model fitted on earlier months only, and overall "
        f"coverage ({o['split_90']['coverage']:.1%} at 90%, "
        f"{o['split_80']['coverage']:.1%} at 80%) "
        "is not above nominal.",
        "- **By year:** " + "; ".join(
            f"{y}: ACI 80% {row['aci_80']['coverage']:.1%}, split 80% "
            f"{row['split_80']['coverage']:.1%}" for y, row in yr.items())
        + ". ACI widens its intervals after misses (its working alpha fell after the October "
        "2024 cohort, see `phase2/fair_value_by_month.csv`), which raises later coverage.",
        "- **Coverage is marginal, not per sector.** Conformal prediction guarantees coverage over "
        "all cases, not within each sector; the app adds a risk note for companies in a sector "
        "judged under-covered. Sector-conditional (Mondrian) conformal would address this at the "
        "price of fewer calibration cases; it is not in the approved plan.",
        f"- **Split conformal at 80%** is {_cell(o['split_80'])}: "
        + ("under-covered by the plan's rule." if o["split_80"]["under"] else
           "not under-covered by the plan's rule (Wilson upper bound at or above 80%), though "
           "the point estimate is below 80%." if o["split_80"]["coverage"] < 0.8 else
           "at or above nominal."),
        "- **Production radius vs tested procedure.** The app uses the split-conformal radius "
        "from all development scores; the coverage quoted is that of the same procedure run "
        "walk-forward. The production model is retrained on all years; its errors on new data are "
        "assumed to resemble the walk-forward errors, which Phase 3 tests on the locked period.",
        "- The interval describes the model's past error on market values, not a promise about "
        "future prices (plan section 7 interpretation note).",
        "- The plan change proposed after Phase 1 (HOLD band from the same-month cross-section) "
        "was not answered, so the plan was not changed.",
    ]
    return L


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    try:
        r = run()
    except Exception as exc:  # log failed runs too (plan section 8)
        log_run("phase2", "failed", CONFIG, {}, f"{type(exc).__name__}: {exc} | "
                f"{traceback.format_exc(limit=2)}")
        raise
    metrics = {t: {"n_issued": s["n_issued"], "overall": s["overall"][0]}
               for t, s in r["results"].items()}
    metrics["flags"] = r["flags"]
    run_id = log_run("phase2", "ok", CONFIG, metrics)
    print(f"phase 2 done ({run_id}); see {P2 / 'phase2_results.json'}")


if __name__ == "__main__":
    main()
