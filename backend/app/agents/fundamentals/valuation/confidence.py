"""Calibrated confidence for the BUY / HOLD / AVOID call: the measured track record of similar
out-of-sample cases, model agreement as valuation uncertainty, and abstention when the
evidence does not beat chance.

Why: the old confidence was a hand-set product of factors (coverage x model fit x peers x
margin). It was capped near 0.55 by the model fit and did not mean "x% of such calls were
right". Here confidence is a frequency that can be checked.

Method (fixed before looking at results, see docs/fundamentals_confidence.md):

1. Track record (calibration). Every walk-forward out-of-sample company-year (train.py) has a
   valuation gap from a model that never saw that year, and a 126-day excess return after it
   (calibrate.forward_excess). For a live call we take the K_NEIGHBOURS past cases with the
   same model-agreement status and the closest valuation gap, and count how often the stated
   call turned out right:
     BUY right   = excess return > 0
     AVOID right = excess return < 0
     HOLD right  = |excess return| < tau, tau = median |excess| (so chance is 50%)
   Confidence = that share; a Wilson interval goes with it.
   Backing: Allen, Burnello & Ziegel (2026, International Journal of Forecasting) on checking
   calibration conditionally, not only on average.

2. Valuation uncertainty = disagreement between valuation models. Train.py already fits three
   models (sector multiple baseline, ridge, gradient boosting). If they do not agree on the
   direction of the gap, the valuation is uncertain. Backing: Golubov & Konstantinidi (2026,
   The Accounting Review), valuation uncertainty as the spread of alternative intrinsic values.

3. Abstention. BUY / AVOID is issued only if the models agree AND the one-sided 95% Wilson
   lower bound of the track record is above the chance rate for that direction. Otherwise the
   call is HOLD with the reason stated (reject option, Chow 1970).

4. Neighbourhood size from the data. How many similar cases to use is chosen on earlier years
   only: for each candidate size, the track record of year Y is built from years before Y and
   its stated confidence is scored against what happened (Brier score); the size with the
   lowest score is used. It is re-chosen at every rebuild (K_GRID; K_NEIGHBOURS is the
   fallback when there is not enough history to choose).

5. Validation. Walk-forward by observation year: the track record used for year Y is built
   only from years before Y. Reported: reliability by confidence bin, Brier score of
   P(outperform) against the prior base rate, accuracy of issued vs abstained calls, and the
   same split by model agreement and by year.

    python -m app.agents.fundamentals.valuation.confidence
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from app.agents.fundamentals.valuation.calibrate import HORIZON, forward_excess, load_calibration
from app.agents.fundamentals.valuation.dataset import (
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    TRAINING_CSV,
)
from app.agents.fundamentals.valuation.train import MODEL_DIR, OOS_CSV, ORDER, make

K_NEIGHBOURS = 60  # fallback only; the size used is chosen by choose_k()
K_GRID = (30, 45, 60, 90, 120, 180)
K_SIGNAL_GRID = (20, 30, 45, 60, 90, 120, 180)
Z_ONE_SIDED_95 = 1.645
TABLE_CSV = MODEL_DIR / "confidence_table.csv"
AUX_MODELS = MODEL_DIR / "agreement_models.joblib"
REPORT_JSON = MODEL_DIR / "confidence_report.json"
REPORT_MD = MODEL_DIR / "confidence_report.md"
MODEL_LABELS = {"sector_pe_baseline": "sector P/E", "ridge": "ridge", "gbm": "gradient boosting"}


# ------------------------------------------------------------------ statistics
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def agree_of(gaps: dict[str, float]) -> bool:
    """True when every valuation model puts the price on the same side of fair value."""
    signs = {np.sign(g) for g in gaps.values() if g is not None and not np.isnan(g)}
    return len(signs) == 1 and len(gaps) == len(ORDER)


# ------------------------------------------------------------------ track-record table
def build_table() -> pd.DataFrame:
    """Out-of-sample cases with per-model gaps, agreement and the later excess return."""
    oos = pd.read_csv(OOS_CSV)
    for m in ORDER:
        oos[f"gap_{m}"] = oos[f"pred_{m}"] - oos[TARGET]
    oos["agree"] = [
        agree_of({m: r[f"gap_{m}"] for m in ORDER}) for _, r in oos.iterrows()
    ]
    oos["excess"] = [forward_excess(t, d) for t, d in zip(oos["ticker"], oos["obs_date"])]
    table = oos.dropna(subset=["excess", "gap_log"]).reset_index(drop=True)
    cols = ["ticker", "obs_date", "obs_year", "gap_log", "agree", "excess"]
    return table[cols + [f"gap_{m}" for m in ORDER]]


@lru_cache(maxsize=1)
def _table_cached(mtime: float) -> pd.DataFrame:
    return pd.read_csv(TABLE_CSV)


def load_table() -> pd.DataFrame | None:
    return _table_cached(TABLE_CSV.stat().st_mtime) if TABLE_CSV.exists() else None


# ------------------------------------------------------------------ the decision
def _nearest(pool: pd.DataFrame, gap_log: float, k: int) -> pd.DataFrame:
    return pool.iloc[np.argsort(np.abs(pool["gap_log"].to_numpy() - gap_log))[:k]]


def _rights(x: pd.Series, tau: float) -> dict[str, int]:
    return {"BUY": int((x > 0).sum()), "AVOID": int((x < 0).sum()),
            "HOLD": int((x.abs() < tau).sum())}


def assess(
    table: pd.DataFrame,
    gap_log: float,
    agree: bool,
    threshold: float,
    k: int = K_NEIGHBOURS,
    k_signal: int | None = None,
) -> dict:
    """Call, calibrated confidence and the track record behind it.

    `k` neighbours give the HOLD track record; a BUY / AVOID signal is judged on its own
    `k_signal` neighbours (default: k), chosen for how well they predicted past signals.
    """
    tau = float(table["excess"].abs().median())
    base = {
        "BUY": float((table["excess"] > 0).mean()),
        "AVOID": float((table["excess"] < 0).mean()),
        "HOLD": float((table["excess"].abs() < tau).mean()),
    }
    pool = table[table["agree"] == agree]
    pooled_all = len(pool) < max(k, k_signal or k)
    if pooled_all:
        pool = table
    t = math.log1p(threshold)
    raw = "BUY" if gap_log >= t else "AVOID" if gap_log <= -t else "HOLD"
    nn = _nearest(pool, gap_log, k)
    sig = _nearest(pool, gap_log, k_signal or k) if raw != "HOLD" else nn
    sig_right, n_sig = _rights(sig["excess"], tau)[raw], int(len(sig))
    call, reason = raw, None
    if raw != "HOLD":
        lo95, _ = wilson(sig_right, n_sig, Z_ONE_SIDED_95)
        if not agree:
            call = "HOLD"
            reason = (f"valuation models disagree on direction, so the {raw} signal is not "
                      "issued (in past tests the gap had no predictive value in such cases)")
        elif lo95 <= base[raw]:
            call = "HOLD"
            reason = (f"{raw} signal not issued: {sig_right} of {n_sig} similar past cases were "
                      f"right ({sig_right / n_sig:.0%}), not clearly above the "
                      f"{base[raw]:.0%} chance rate")
    used = sig if call != "HOLD" else nn  # the record behind the stated call
    right = _rights(used["excess"], tau)
    n = int(len(used))
    lo, hi = wilson(right[call], n)
    p_out = _rights(nn["excess"], tau)["BUY"] / len(nn) if len(nn) else 0.5
    return {
        "call": call,
        "raw_call": raw,
        "abstained": call != raw,
        "abstain_reason": reason,
        "confidence": round(right[call] / n, 3) if n else 0.0,
        "interval_95": [round(lo, 3), round(hi, 3)],
        "right": right[call],
        "n": n,
        "chance_rate": round(base[call], 3),
        # the raw signal's own record (also when withheld)
        "signal_rate": round(sig_right / n_sig, 3) if raw != "HOLD" and n_sig else None,
        "signal_n": n_sig if raw != "HOLD" else None,
        # informational only: in walk-forward validation this did not beat the base rate
        # (Brier), so it is not used as the agent's score
        "p_outperform": round(p_out, 3),
        "models_agree": bool(agree),
        "neighbour_gap_range": [float(used["gap_log"].min()), float(used["gap_log"].max())],
        "hold_band": round(tau, 4),
        "horizon_trading_days": HORIZON,
        "pooled_all": pooled_all,
        "sample": {"cases": int(len(table)),
                   "years": sorted(int(y) for y in table["obs_year"].unique())},
    }


def sentence(c: dict) -> str:
    """Plain-language track record for the UI and the agent summary."""
    rule = {"BUY": "outperformed the market", "AVOID": "underperformed the market",
            "HOLD": f"stayed within ±{c['hold_band']:.0%} of the market"}[c["call"]]
    s = (f"Track record: {c['right']} of {c['n']} similar past cases "
         f"{rule} over the next 6 months ({c['confidence']:.0%}, 95% range "
         f"{c['interval_95'][0]:.0%}–{c['interval_95'][1]:.0%}; chance {c['chance_rate']:.0%}).")
    if c["abstained"]:
        s += f" {c['abstain_reason'][0].upper()}{c['abstain_reason'][1:]}."
    return s


# ------------------------------------------------------------------ live model agreement
def fit_aux_models() -> dict:
    """Refit every candidate model on all years (as train.py does for the chosen one)."""
    ds = pd.read_csv(TRAINING_CSV, dtype={"sector_code": str})
    ds["sector_code"] = ds["sector_code"].astype(str).str.zfill(4)
    models = {m: make(m).fit(ds[FEATURES], ds[TARGET]) for m in ORDER}
    joblib.dump(models, AUX_MODELS)
    return models


@lru_cache(maxsize=1)
def _aux_cached(mtime: float) -> dict:
    return joblib.load(AUX_MODELS)


def model_gaps(features: dict, level: float, market_cap: float) -> dict[str, float] | None:
    """Log valuation gap from each model for one company (same scale as gap_log)."""
    if not AUX_MODELS.exists() or not features or not market_cap or level is None:
        return None
    X = pd.DataFrame([features])[FEATURES]
    X[NUMERIC_FEATURES] = X[NUMERIC_FEATURES].astype(float)
    models = _aux_cached(AUX_MODELS.stat().st_mtime)
    return {m: float(models[m].predict(X)[0]) + level - math.log(market_cap) for m in ORDER}


# ------------------------------------------------------------------ neighbourhood size
def _scored(prior: pd.DataFrame, test: pd.DataFrame, threshold: float, k: int) -> list[float]:
    """Squared error of the stated confidence vs the outcome, for each test case."""
    tau = float(prior["excess"].abs().median())
    out = []
    for r in test.itertuples():
        a = assess(prior, r.gap_log, bool(r.agree), threshold, k)
        ok = {"BUY": r.excess > 0, "AVOID": r.excess < 0, "HOLD": abs(r.excess) < tau}
        out.append((a["confidence"] - float(ok[a["call"]])) ** 2)
    return out


def choose_k(table: pd.DataFrame, threshold: float) -> dict:
    """Neighbourhood size with the best walk-forward Brier score on the years in `table`.

    Year Y is scored with a track record built only from years before Y; a size is a
    candidate only if every scored year has at least 2k earlier cases. With fewer than two
    years there is nothing to score and the fallback K_NEIGHBOURS is used.
    """
    years = sorted(table["obs_year"].unique())
    scores: dict[int, float] = {}
    for k in K_GRID:
        errs: list[float] = []
        usable = True
        for y in years[1:]:
            prior, test = table[table["obs_year"] < y], table[table["obs_year"] == y]
            if len(prior) < 2 * k:
                usable = False
                break
            errs += _scored(prior, test, threshold, k)
        if usable and errs:
            scores[k] = round(float(np.mean(errs)), 5)
    if not scores:
        return {"k": K_NEIGHBOURS, "chosen_by": "fallback (not enough history)", "brier": {}}
    best = min(scores, key=lambda k: (scores[k], k))
    return {"k": int(best), "chosen_by": "walk-forward Brier score", "brier": scores}


def choose_k_signal(table: pd.DataFrame, threshold: float, k: int) -> dict:
    """Neighbourhood size for judging BUY / AVOID signals.

    Scored only on past directional signals with agreeing models (the only ones that can be
    issued): the Brier score of the signal's estimated hit rate against whether it came true,
    year Y judged from earlier years only. Choosing it separately from `k` matters because
    HOLD cases are most of the data and favour wide neighbourhoods, which blur the tails.
    """
    t = math.log1p(threshold)
    years = sorted(table["obs_year"].unique())
    scores: dict[int, float] = {}
    for ks in K_SIGNAL_GRID:
        errs: list[float] = []
        usable = True
        for y in years[1:]:
            prior, test = table[table["obs_year"] < y], table[table["obs_year"] == y]
            test = test[test["agree"] & (test["gap_log"].abs() >= t)]
            if len(prior[prior["agree"]]) < 2 * ks:
                usable = False
                break
            for r in test.itertuples():
                a = assess(prior, r.gap_log, True, threshold, k, ks)
                hit = r.excess > 0 if a["raw_call"] == "BUY" else r.excess < 0
                errs.append((a["signal_rate"] - float(hit)) ** 2)
        if usable and errs:
            scores[ks] = round(float(np.mean(errs)), 5)
    if not scores:
        return {"k": k, "chosen_by": "fallback (same as HOLD neighbourhood)", "brier": {}}
    best = min(scores, key=lambda q: (scores[q], -q))
    return {"k": int(best), "chosen_by": "walk-forward Brier score on past BUY/AVOID signals",
            "brier": scores}


@lru_cache(maxsize=1)
def _k_cached(mtime: float) -> tuple[int, int]:
    r = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    k = int(r.get("k_neighbours", K_NEIGHBOURS))
    return k, int(r.get("k_signal", k))


def load_k() -> int:
    """Neighbourhood size chosen at the last rebuild."""
    return _k_cached(REPORT_JSON.stat().st_mtime)[0] if REPORT_JSON.exists() else K_NEIGHBOURS


def load_k_signal() -> int:
    """Neighbourhood size for BUY / AVOID signals chosen at the last rebuild."""
    return _k_cached(REPORT_JSON.stat().st_mtime)[1] if REPORT_JSON.exists() else K_NEIGHBOURS


# ------------------------------------------------------------------ validation
def validate(table: pd.DataFrame, threshold: float) -> dict:
    """Walk-forward: the track record for year Y uses only earlier years."""
    rows, k_used = [], {}
    years = sorted(table["obs_year"].unique())
    for y in years[1:]:
        prior, test = table[table["obs_year"] < y], table[table["obs_year"] == y]
        k = choose_k(prior, threshold)["k"]  # nested: chosen without seeing year y
        ks = choose_k_signal(prior, threshold, k)["k"]
        k_used[int(y)] = {"hold": k, "signal": ks}
        if len(prior) < 2 * k:
            continue
        base_up = float((prior["excess"] > 0).mean())
        tau = float(prior["excess"].abs().median())
        for r in test.itertuples():
            a = assess(prior, r.gap_log, bool(r.agree), threshold, k, ks)
            ok = {"BUY": r.excess > 0, "AVOID": r.excess < 0, "HOLD": abs(r.excess) < tau}
            rows.append({"year": int(y), "agree": bool(r.agree), "call": a["call"],
                         "raw_call": a["raw_call"], "abstained": a["abstained"],
                         "confidence": a["confidence"], "correct": bool(ok[a["call"]]),
                         "raw_correct": bool(ok[a["raw_call"]]),
                         "p_out": a["p_outperform"], "up": bool(r.excess > 0),
                         "base_up": base_up})
    v = pd.DataFrame(rows)
    if v.empty:
        return {"rows": 0}
    out: dict = {"rows": int(len(v)), "test_years": sorted(int(y) for y in v["year"].unique()),
                 "k_by_test_year": k_used}
    bins = [0, 0.4, 0.5, 0.6, 0.7, 1.01]
    v["bin"] = pd.cut(v["confidence"], bins, right=False)
    out["reliability"] = [
        {"bin": f"{b.left:.0%}–{min(b.right, 1):.0%}", "n": int(len(g)),
         "mean_confidence": round(float(g["confidence"].mean()), 3),
         "actual_right": round(float(g["correct"].mean()), 3)}
        for b, g in v.groupby("bin", observed=True)
    ]
    out["brier_p_outperform"] = round(float(((v["p_out"] - v["up"]) ** 2).mean()), 4)
    out["brier_base_rate"] = round(float(((v["base_up"] - v["up"]) ** 2).mean()), 4)
    out["mean_confidence"] = round(float(v["confidence"].mean()), 3)
    out["actual_right"] = round(float(v["correct"].mean()), 3)

    def mean(s, col):
        return None if s.empty else round(float(s[col].mean()), 3)

    def calls(g):
        res = {}
        for c in ("BUY", "AVOID", "HOLD"):
            s = g[g["call"] == c]
            res[c] = {"n": int(len(s)), "right": mean(s, "correct"),
                      "mean_confidence": mean(s, "confidence")}
        ab = g[g["abstained"]]
        res["abstained_signals"] = {"n": int(len(ab)),
                                    "would_have_been_right": mean(ab, "raw_correct")}
        return res

    out["calls"] = calls(v)
    out["by_agreement"] = {("agree" if k else "disagree"): calls(g) for k, g in v.groupby("agree")}
    out["by_year"] = {int(k): {"n": int(len(g)),
                               "mean_confidence": round(float(g["confidence"].mean()), 3),
                               "actual_right": round(float(g["correct"].mean()), 3)}
                      for k, g in v.groupby("year")}
    return out


def build() -> dict:
    """Build the track-record table, refit the agreement models, validate, write a report."""
    threshold = float(load_calibration().get("threshold", 0.25))
    table = build_table()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLE_CSV, index=False)
    fit_aux_models()
    k_sel = choose_k(table, threshold)
    ks_sel = choose_k_signal(table, threshold, k_sel["k"])
    agree = table["agree"]
    from scipy.stats import spearmanr

    def ic(s):
        r, p = spearmanr(s["gap_log"], s["excess"])
        return {"n": int(len(s)), "ic": round(float(r), 4), "p": round(float(p), 4)}

    report = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "threshold": threshold,
        "k_neighbours": k_sel["k"],
        "k_selection": k_sel,
        "k_signal": ks_sel["k"],
        "k_signal_selection": ks_sel,
        "cases": int(len(table)),
        "years": sorted(int(y) for y in table["obs_year"].unique()),
        "hold_band": round(float(table["excess"].abs().median()), 4),
        "ic_all": ic(table),
        "ic_models_agree": ic(table[agree]),
        "ic_models_disagree": ic(table[~agree]),
        "validation": validate(table, threshold),
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    REPORT_MD.write_text(render_md(report), encoding="utf-8")
    return report


def render_md(r: dict) -> str:
    v = r["validation"]
    lines = [
        "# Fundamentals call: calibrated confidence",
        "",
        f"Built {r['built_at']} from {r['cases']} out-of-sample company-years "
        f"({', '.join(map(str, r['years']))}); {r['k_neighbours']} nearest similar cases per "
        f"HOLD record ({r['k_selection']['chosen_by']}), {r['k_signal']} for BUY / AVOID "
        f"signals; call threshold ±{r['threshold']:.0%}; "
        f"HOLD band ±{r['hold_band']:.1%}.",
        "",
        "## Does the valuation gap predict 6-month excess returns?",
        "",
        "| cases | n | Spearman IC | p |",
        "|---|---|---|---|",
    ]
    for k, lab in (("ic_all", "all"), ("ic_models_agree", "models agree"),
                   ("ic_models_disagree", "models disagree")):
        lines.append(f"| {lab} | {r[k]['n']} | {r[k]['ic']:+.3f} | {r[k]['p']:.3f} |")
    if v.get("rows"):
        lines += [
            "",
            f"## Walk-forward validation (test years {', '.join(map(str, v['test_years']))}, "
            f"{v['rows']} calls)",
            "",
            f"Mean stated confidence {v['mean_confidence']:.1%}; actually right "
            f"{v['actual_right']:.1%}. Brier score of P(outperform): "
            f"{v['brier_p_outperform']:.4f} vs {v['brier_base_rate']:.4f} for the prior base "
            "rate (lower is better).",
            "",
            "| confidence bin | n | mean confidence | actually right |",
            "|---|---|---|---|",
        ]
        for b in v["reliability"]:
            lines.append(f"| {b['bin']} | {b['n']} | {b['mean_confidence']:.1%} | "
                         f"{b['actual_right']:.1%} |")
        lines += ["", "| group | BUY n / right | AVOID n / right | HOLD n / right | "
                  "abstained n / would have been right |", "|---|---|---|---|---|"]
        for lab, c in [("all", v["calls"])] + list(v["by_agreement"].items()):
            def rate(x):
                return "-" if x is None else f"{x:.0%}"

            ab = c["abstained_signals"]
            lines.append(
                f"| {lab} | {c['BUY']['n']} / {rate(c['BUY']['right'])} | "
                f"{c['AVOID']['n']} / {rate(c['AVOID']['right'])} | "
                f"{c['HOLD']['n']} / {rate(c['HOLD']['right'])} | "
                f"{ab['n']} / {rate(ab['would_have_been_right'])} |"
            )
        lines += ["", "| year | n | mean confidence | actually right |", "|---|---|---|---|"]
        for y, d in v["by_year"].items():
            lines.append(
                f"| {y} | {d['n']} | {d['mean_confidence']:.1%} | {d['actual_right']:.1%} |"
            )
    lines += ["", "Limitations: few test years; PSX closes are not dividend-adjusted; the "
              "call threshold was calibrated on all out-of-sample years.", ""]
    return "\n".join(lines)


def main() -> None:
    r = build()
    print(render_md(r))


if __name__ == "__main__":
    main()
