"""Phase 1: rigorous evaluation of the existing signals on the development period.

    python -m app.agents.fundamentals.evaluation.phase1

Writes docs/fundamentals_evaluation/phase1_results.md (+ phase1/ tables and plot) and appends
to experiments_log.csv. Every number in the report is computed here.
"""

from __future__ import annotations

import json
import logging
import traceback

import numpy as np
import pandas as pd
from scipy import stats as sps

from app.agents.fundamentals.evaluation import cases as cases_mod
from app.agents.fundamentals.evaluation import decisions as D
from app.agents.fundamentals.evaluation.config import (
    CACHE_DIR,
    CONFIDENCE_CUTOFFS,
    HORIZON,
    LOCK_CUTOFF,
    MIN_BUCKET,
    MIN_IC_CASES,
    MODEL,
    NW_LAG,
    OUT_DIR,
    T_GRID,
    TOO_GOOD_HIT_RATE,
)
from app.agents.fundamentals.evaluation.explog import log_run
from app.agents.fundamentals.evaluation.stats import monthly_ic, newey_west_t, r2, residualise
from app.agents.fundamentals.valuation.dataset import TARGET
from app.agents.fundamentals.valuation.train import ORDER

P1 = OUT_DIR / "phase1"
CONFIG = {"lock_cutoff": LOCK_CUTOFF, "horizon": HORIZON, "entry": "close of next trading day",
          "benchmark": "median log return of PSX companies priced at entry and exit",
          "T_grid": T_GRID, "min_bucket": MIN_BUCKET, "min_ic_cases": MIN_IC_CASES,
          "nw_lag": NW_LAG, "model": MODEL, "walk_forward": "monthly refit, expanding window",
          "embargo": "calibration uses cases whose exit date precedes the test month",
          "statements": "point-in-time (first published version)"}


def r2_section(c: pd.DataFrame) -> dict:
    out = {}
    for name in ORDER:
        y, p = c[TARGET].to_numpy(), c[f"pred_{name}"].to_numpy()
        rev = c["log_revenue"].notna()
        yr, pr, size = y[rev], p[rev], c.loc[rev, "log_revenue"].to_numpy()
        ey, ep = residualise(yr, size), residualise(pr, size)
        # log(market cap / revenue): level and revenue are the same for y and p
        lev = c.loc[rev, "market_log_pe"].to_numpy()
        out[name] = {
            "n": int(len(y)), "r2_log_rel_mcap": r2(y, p),
            "n_with_revenue": int(rev.sum()),
            "r2_log_mcap_over_revenue": r2(yr + lev - size, pr + lev - size),
            "r2_size_only_in_sample": r2(yr, yr - ey),
            "partial_r2_after_size": r2(ey, ep),
        }
    return out


def ic_section(ok: pd.DataFrame) -> dict:
    pooled = sps.spearmanr(ok["gap_log"], ok["excess"])
    m = monthly_ic(ok, MIN_IC_CASES)
    nw = newey_west_t(m["ic"], NW_LAG)
    return {"pooled_ic": float(pooled.statistic), "pooled_p_reference_only": float(pooled.pvalue),
            "n_cases": int(len(ok)), "months_used": int(len(m)),
            "cases_in_months_used": int(m["n"].sum()) if len(m) else 0,
            "mean_monthly_ic": nw["mean"], "nw_se": nw["se"], "nw_t": nw["t"], "nw_p": nw["p"],
            "monthly": m.to_dict("records")}


def plot_curve(cv: pd.DataFrame, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    shown = cv[cv["n_calls"] > 0]
    # NaN cut-off = no cut-off; groupby drops NaN keys, so map it to -1 first
    for c, g in shown.groupby(shown["cutoff"].fillna(-1.0), sort=False):
        g = g.sort_values("coverage")
        label = "all raw signals" if c < 0 else f"confidence ≥ {c:.0%}"
        ax.errorbar(g["coverage"], g["hit_rate"],
                    yerr=[g["hit_rate"] - g["lo"], g["hi"] - g["hit_rate"]],
                    marker="o", capsize=3, linewidth=1, label=label, alpha=0.85)
    ch = cv.loc[cv["n_calls"] > 0, "chance"]
    if len(ch):
        ax.axhline(float(np.average(ch, weights=cv.loc[cv["n_calls"] > 0, "n_calls"])),
                   color="grey", linestyle="--", label="chance (call-weighted)")
    ax.set_xlabel("Share of test cases given a BUY / AVOID call (coverage)")
    ax.set_ylabel("Hit rate of those calls (95% Wilson interval)")
    ax.set_title("Accuracy-coverage, development period (walk-forward, embargoed)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def flags(summary: dict) -> list[str]:
    out = []
    for block in ("raw_signals", "agent_calls", "raw_signals_in_sample_T"):
        for c in ("BUY", "AVOID"):
            s = summary.get(block, {}).get(c)
            if s and s["n"] >= 10 and s["hit_rate"] > TOO_GOOD_HIT_RATE:
                out.append(f"{block} {c} hit rate {s['hit_rate']:.0%} > "
                           f"{TOO_GOOD_HIT_RATE:.0%}: investigate for leakage")
    return out


def run() -> dict:
    P1.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    c = cases_mod.build_cases()
    c.to_csv(CACHE_DIR / "phase1_cases.csv", index=False)
    ok = c[c["status"] == "ok"]
    res: dict = {
        "cases": {"oos_predictions": int(len(c)),
                  "obs_range": [str(c["obs_date"].min().date()), str(c["obs_date"].max().date())],
                  "status": c["status"].value_counts().to_dict(),
                  "first_test_month": str(c["obs_date"].min().to_period("M"))},
        "r2": r2_section(c),
        "ic": ic_section(ok),
    }
    d = D.run(c)
    d.to_csv(CACHE_DIR / "phase1_decisions.csv", index=False)
    ev = d[d.get("skipped").isna()] if "skipped" in d else d
    res["decisions"] = {
        "test_cases": int(len(d)), "evaluated": int(len(ev)),
        "skipped_insufficient_history": int(len(d) - len(ev)),
        "months": ev.groupby("month").agg(n=("ticker", "size"), n_history=("n_history", "first"),
                                          T=("T", "first"), k=("k", "first"),
                                          k_signal=("k_signal", "first"),
                                          tau=("tau", "first")).reset_index().to_dict("records"),
    }
    res["hold_band_check"] = [
        {"month": m, "n": int(len(g)), "tau_history": float(g["tau"].iloc[0]),
         "test_median_abs_excess": float(g["excess"].abs().median()),
         "share_within_tau": float((g["excess"].abs() < g["tau"].iloc[0]).mean())}
        for m, g in ev.groupby("month")
    ]
    res["raw_signals"] = D.summarise_calls(ev, "raw_call", "raw_correct", "chance_raw")
    res["agent_calls"] = D.summarise_calls(ev, "call", "call_correct", "chance_call")
    # Before / after: T calibrated in-sample on all development outcomes (what production does)
    t_in = D.calibrate_threshold(ok)
    res["threshold_in_sample"] = t_in
    d_in = D.run(c, fixed_T=t_in["T"], grid_for_curve=())
    ev_in = d_in[d_in.get("skipped").isna()] if "skipped" in d_in else d_in
    res["raw_signals_in_sample_T"] = D.summarise_calls(ev_in, "raw_call", "raw_correct",
                                                       "chance_raw")
    res["agent_calls_in_sample_T"] = D.summarise_calls(ev_in, "call", "call_correct",
                                                       "chance_call")
    cv = D.curve(ev, T_GRID, CONFIDENCE_CUTOFFS)
    cv.to_csv(P1 / "accuracy_coverage.csv", index=False)
    plot_curve(cv, P1 / "accuracy_coverage.png")
    res["curve"] = cv.to_dict("records")
    res["flags"] = flags(res)
    (P1 / "phase1_results.json").write_text(json.dumps(res, indent=2, default=str),
                                            encoding="utf-8")
    (OUT_DIR / "phase1_results.md").write_text(render(res), encoding="utf-8")
    return res


def _pct(x) -> str:
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1%}"


def _calls_table(s: dict) -> list[str]:
    lines = ["| call | n | hits | hit rate | 95% Wilson | chance | p (rate > chance) |",
             "|---|---|---|---|---|---|---|"]
    for c in ("BUY", "AVOID", "HOLD"):
        x = s[c]
        p = "-" if np.isnan(x["p_above_chance"]) else f"{x['p_above_chance']:.3f}"
        lines.append(f"| {c} | {x['n']} | {x['hits']} | {_pct(x['hit_rate'])} | "
                     f"{_pct(x['wilson95'][0])}–{_pct(x['wilson95'][1])} | {_pct(x['chance'])} | "
                     f"{p} |")
    return lines


def render(r: dict) -> str:
    ic, dec = r["ic"], r["decisions"]
    L = ["# Phase 1 results: rigorous evaluation of the existing signals", "",
         "Generated by `python -m app.agents.fundamentals.evaluation.phase1`; every number below "
         "is computed by that code (raw data in `phase1/phase1_results.json`). Development period "
         f"only: cases observed up to {LOCK_CUTOFF} (the locked period after it was not read).", "",
         "## Setup", "",
         f"- Out-of-sample predictions: {r['cases']['oos_predictions']} company-years observed "
         f"{r['cases']['obs_range'][0]} to {r['cases']['obs_range'][1]}. The valuation model is "
         "refitted every month on earlier cases only (point-in-time statement versions). The "
         f"production model (`{MODEL}`) is evaluated; it was chosen earlier using all years, which "
         "is disclosed as a limitation.",
         f"- Outcome status: {r['cases']['status']}.",
         f"- Return: {HORIZON} trading days from the close of the day after observation, minus the "
         "median return of PSX companies over the same days (price-only on both sides).",
         "- Calibration for a test month uses only cases whose outcome window ended before that "
         f"month (embargo). Months with fewer than {2 * MIN_BUCKET} such cases are skipped: "
         f"{dec['skipped_insufficient_history']} of {dec['test_cases']} cases with an outcome were "
         f"skipped, {dec['evaluated']} evaluated.", ""]
    if r["flags"]:
        L += ["## Flags (investigate before use)", ""] + [f"- {f}" for f in r["flags"]] + [""]
    L += ["## 1. Hit rates with Wilson 95% intervals", "",
          "**Raw signals** (gap beyond the walk-forward threshold T):", ""]
    L += _calls_table(r["raw_signals"])
    L += ["", "**Agent calls** (after the model-agreement and track-record gates; withheld "
          "signals become HOLD):", ""]
    L += _calls_table(r["agent_calls"])
    L += ["", "Chance = share of the calibration history with excess > 0 (BUY), < 0 (AVOID), or "
          "|excess| < τ (HOLD), averaged over the calls. p = one-sided exact binomial test "
          "against that chance rate.", "",
          "## 2. Does the gap predict excess returns? (monthly IC, Newey-West)", "",
          "| measure | value |", "|---|---|",
          f"| cases with an outcome | {ic['n_cases']} |",
          f"| months with ≥ {MIN_IC_CASES} cases | {ic['months_used']} "
          f"({ic['cases_in_months_used']} cases) |",
          f"| mean monthly Spearman IC | {ic['mean_monthly_ic']:+.3f} |",
          f"| Newey-West SE (lag {NW_LAG}) | {ic['nw_se']:.3f} |",
          f"| t | {ic['nw_t']:+.2f} |", f"| p (two-sided) | {ic['nw_p']:.3f} |",
          f"| pooled IC (reference only; ignores shared periods) | {ic['pooled_ic']:+.3f} "
          f"(p {ic['pooled_p_reference_only']:.3f}) |", "",
          "| month | n | IC |", "|---|---|---|"]
    L += [f"| {m['month']} | {m['n']} | {m['ic']:+.3f} |" for m in ic["monthly"]]
    L += ["", "## 3. R²: how much is size?", "",
          "| model | n | R² log relative market cap | R² log(market cap / revenue) | "
          "R² of size alone (in-sample OLS on log revenue) | partial R² after size |",
          "|---|---|---|---|---|---|"]
    for name, x in r["r2"].items():
        L.append(f"| {name} | {x['n']} | {x['r2_log_rel_mcap']:.3f} | "
                 f"{x['r2_log_mcap_over_revenue']:.3f} | {x['r2_size_only_in_sample']:.3f} | "
                 f"{x['partial_r2_after_size']:.3f} |")
    L += ["", "R² log(market cap / revenue) and partial R² use the cases with revenue "
          f"(n = {r['r2'][MODEL]['n_with_revenue']}). Partial R² = R² of the model's prediction "
          "for the part of the target not explained by log revenue (both residualised on log "
          "revenue).", "",
          "## 4. Was the threshold calibrated only on earlier data?", "",
          "Production (`valuation/calibrate.py`) calibrates T once on **all** out-of-sample years, "
          "including the years it is later judged on: **not walk-forward**. Here T is refitted "
          "each month from embargoed history (table in section 6). Before/after on the same "
          "development cases:", "",
          f"In-sample T (all development outcomes): **{r['threshold_in_sample']['T']}**.", "",
          "**Raw signals with the in-sample T (before):**", ""]
    L += _calls_table(r["raw_signals_in_sample_T"])
    L += ["", "**Raw signals with walk-forward T (after):** see section 1.", "",
          "## 5. Accuracy-coverage curve", "",
          "![accuracy-coverage](phase1/accuracy_coverage.png)", "",
          "Each point: a fixed T from the grid and a confidence cut-off (the raw signal's track "
          "record computed from embargoed history); coverage = share of evaluated cases with a "
          "BUY / AVOID call. Table: `phase1/accuracy_coverage.csv`.", "",
          "| T | cut-off | calls | coverage | hit rate | 95% Wilson | chance | p |",
          "|---|---|---|---|---|---|---|---|"]
    for x in r["curve"]:
        none = x["cutoff"] is None or (isinstance(x["cutoff"], float) and np.isnan(x["cutoff"]))
        cut = "none" if none else f"{x['cutoff']:.0%}"
        p = "-" if x["n_calls"] == 0 else f"{x['p_above_chance']:.3f}"
        L.append(f"| {x['T']:.0%} | {cut} | {x['n_calls']} | {_pct(x['coverage'])} | "
                 f"{_pct(x['hit_rate'])} | {_pct(x['lo'])}–{_pct(x['hi'])} | "
                 f"{_pct(x['chance'])} | {p} |")
    L += ["", "## 5b. Why HOLD scores below chance: the band comes from calmer history", "",
          "HOLD is correct when |excess| < τ, with τ = median |excess| of the calibration "
          "history (plan section 4). If the test period is more volatile than its history, "
          "fewer than half of the stocks stay inside τ whatever the model does.", "",
          "| month | n | τ from history | median abs. excess in test month | share within τ |",
          "|---|---|---|---|---|"]
    L += [f"| {h['month']} | {h['n']} | {h['tau_history']:.3f} | "
          f"{h['test_median_abs_excess']:.3f} | {_pct(h['share_within_tau'])} |"
          for h in r["hold_band_check"]]
    L += ["", "## 6. Walk-forward settings by test month", "",
          "| month | test cases | history cases | T | k (HOLD) | k (signal) | τ |",
          "|---|---|---|---|---|---|---|"]
    for m in dec["months"]:
        t = "none" if m["T"] is None or (isinstance(m["T"], float) and np.isnan(m["T"])) \
            else f"{m['T']:.0%}"
        L.append(f"| {m['month']} | {m['n']} | {m['n_history']} | {t} | {m['k']} | "
                 f"{m['k_signal']} | {m['tau']:.3f} |")
    L += ["", "## Limitations", "",
          "- Survivorship: companies delisted before today are missing (plan Q4).",
          "- The production model type and the original 50% threshold were chosen after viewing "
          "2024-26 aggregates; this phase re-fits T walk-forward but keeps the model type.",
          "- Prices are not dividend-adjusted (benchmark is also price-only).", ""]
    return "\n".join(L)


NOTE = ("re-run: plot bug fixed (the no-cut-off series was dropped by groupby on NaN); "
        "numbers unchanged by design")


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    try:
        r = run()
    except Exception as exc:  # log failed runs too (plan section 8)
        log_run("phase1", "failed", CONFIG, {}, f"{type(exc).__name__}: {exc} | "
                f"{traceback.format_exc(limit=2)}")
        raise
    metrics = {"ic": {k: r["ic"][k] for k in ("mean_monthly_ic", "nw_t", "nw_p", "months_used")},
               "raw_signals": {c: {k: r["raw_signals"][c][k] for k in ("n", "hit_rate", "chance")}
                               for c in ("BUY", "AVOID")},
               "agent_calls": {c: {k: r["agent_calls"][c][k] for k in ("n", "hit_rate", "chance")}
                               for c in ("BUY", "AVOID", "HOLD")},
               "r2_gbm": r["r2"][MODEL], "T_in_sample": r["threshold_in_sample"]["T"],
               "flags": r["flags"]}
    run_id = log_run("phase1", "ok", CONFIG, metrics, NOTE)
    print(f"phase 1 done ({run_id}); see {OUT_DIR / 'phase1_results.md'}")


if __name__ == "__main__":
    main()
