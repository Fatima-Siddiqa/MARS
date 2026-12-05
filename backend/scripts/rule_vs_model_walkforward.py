"""Rule-based score vs the shipped Random Forest, on IDENTICAL walk-forward folds.

Run from backend/ (about 1-3 minutes):

    python -m scripts.rule_vs_model_walkforward
    python -m scripts.rule_vs_model_walkforward --boot 1000 --coverage 0.30

Why: the rule score (the equal-weight mean of the trend / momentum / relative-strength / risk
families the agent also computes) had never been put through the same protocol as the model.
Without that baseline we cannot say whether training a model adds anything. Results and the
decision they led to: docs/technical_agent_reliability.md.

Contenders (same folds, same purged train | 12m calibration | 12m test blocks as
train_technical_model.py; nothing is tuned on a test block)
    RF threshold     the OLD stance rule: Random Forest -> logistic calibrator on the calibration
                     block -> score = p_buy - p_avoid -> two-sided thresholds at --coverage
    Rule + calib     rule score (no training at all) -> the same calibrator / threshold recipe,
                     fitted on the calibration block. Only 2 numbers are learned per fold
                     (thresholds) + a 1-feature logistic map for probabilities.
    RF argmax        the SHIPPED stance: the RF's own class prediction (argmax of its
                     class-weighted raw probabilities), the decision the skill index measures
    Rule argmax      the same idea for the rules: class-balanced logistic map from the rule score
                     (s, |s|) to the 3 classes, fitted on the training block, argmax
    Rule fixed 0.20  the agent's old fallback: BUY if rule > +0.20, AVOID if < -0.20 (no fitting)
    Vol logistic     multinomial logistic regression on 2 volatility features (ATR%, volatility
                     percentile), fitted on the training block: probabilities only (does a tiny
                     transparent model match the RF where the RF has skill?)
    Random score     chance level of every decision statistic
    Prior-only       class frequencies of the training block (probability reference)

Outputs (data/processed/technical/)
    rule_vs_model_summary.csv      one row per contender, pooled out-of-sample, with 95% CIs
    rule_vs_model_paired.csv       paired differences RF vs rules (and vs Vol logistic) with CIs
    rule_vs_model_by_regime.csv    the same headline numbers per market regime
    rule_vs_model_conviction.csv   do stronger signals hit more often? (signal-strength buckets)
    rule_vs_model.json             everything above, machine readable
"""

from __future__ import annotations

import argparse
import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from app.agents.technical.features import FAMILIES
from app.agents.technical.regime import regime_series
from app.ingestion.prices import load_benchmark
from scripts.train_compare_models import CLASSES, OUT_DIR, build_panel, log, sklearn_models, xy
from scripts.train_technical_model import (
    fit_calibrator,
    logit_feats,
    pct_ci,
    r4,
    row_brier,
    row_log_loss,
    safe_auc,
    score_of,
    two_sided_thresholds,
)
from scripts.walk_forward_compare import cm_metrics, date_ic, make_folds, resample_index_list

warnings.filterwarnings("ignore")

RF, RULE, RULE_FIX, RAND, PRIOR, VOL = (
    "RF threshold rule (old)",
    "Rule + calib",
    "Rule fixed 0.20",
    "Random score",
    "Prior-only",
    "Vol logistic (2 features)",
)
RF_ARG, RULE_ARG = "RF argmax (shipped)", "Rule argmax (class-weighted logistic)"
VOL_COLS = ["atr_pct", "vol_pctile"]  # risk-family features only
FIXED_THR = 0.20


def rule_score(d: pd.DataFrame) -> np.ndarray:
    """Equal-weight mean of the family means; identical to features.rule_score on complete rows."""
    fam = np.column_stack([d[cols].mean(axis=1).to_numpy() for cols in FAMILIES.values()])
    return fam.mean(axis=1)


def fit_rule_calibrator(s: np.ndarray, y: np.ndarray) -> LogisticRegression:
    # s and |s|: lets the map express "strong signal either way -> fewer HOLDs"
    return LogisticRegression(C=1.0, max_iter=2000).fit(np.column_stack([s, np.abs(s)]), y)


def rule_proba(cal: LogisticRegression, s: np.ndarray) -> np.ndarray:
    return cal.predict_proba(np.column_stack([s, np.abs(s)]))


def calls_from(score, lo, hi):
    return np.where(score >= hi, 2, np.where(score <= lo, 0, 1))


# --------------------------------------------------------------------------- folds
def collect(panel: pd.DataFrame, args) -> pd.DataFrame:
    folds = make_folds(panel, args.folds, args.min_train)
    rows = []
    for k, (label, tr, va, te, _) in enumerate(folds, 1):
        Xtr, ytr = xy(tr)
        Xva, yva = xy(va)
        Xte, yte = xy(te)
        rf = sklearn_models(args.seed, skip_svm=True)["Random Forest"].fit(Xtr, ytr)
        pva_raw, pte_raw = rf.predict_proba(Xva), rf.predict_proba(Xte)
        calib = fit_calibrator(pva_raw, yva)
        p_rf = calib.predict_proba(logit_feats(pte_raw))
        rf_lo, rf_hi = two_sided_thresholds(
            score_of(calib.predict_proba(logit_feats(pva_raw))), args.coverage
        )
        s_va, s_te = rule_score(va), rule_score(te)
        rcal = fit_rule_calibrator(s_va, yva)
        p_rule = rule_proba(rcal, s_te)
        r_lo, r_hi = two_sided_thresholds(s_va, args.coverage)
        prior = np.bincount(ytr, minlength=3) / len(ytr)
        s_tr = rule_score(tr)
        rarg = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(
            np.column_stack([s_tr, np.abs(s_tr)]), ytr)
        vol = LogisticRegression(C=1.0, max_iter=2000).fit(tr[VOL_COLS].to_numpy(), ytr)
        p_vol = vol.predict_proba(te[VOL_COLS].to_numpy())

        d = te[["date", "ticker", "z"]].reset_index(drop=True)
        d["y"], d["fold"] = yte, label
        d["rf_score"], d["rule_score"] = score_of(p_rf), s_te
        d["rf_call"] = calls_from(d["rf_score"].to_numpy(), rf_lo, rf_hi)
        d["rule_call"] = calls_from(s_te, r_lo, r_hi)
        d["fix_call"] = calls_from(s_te, -FIXED_THR, FIXED_THR)
        d["rf_raw_argmax"] = pte_raw.argmax(1)
        d["rule_argmax"] = rule_proba(rarg, s_te).argmax(1)
        # signal strength as a percentile of the calibration block (no look-ahead)
        sc_va_rf = score_of(calib.predict_proba(logit_feats(pva_raw)))
        d["rf_strength"] = _pctile(np.abs(sc_va_rf - np.median(sc_va_rf)),
                                   np.abs(d["rf_score"].to_numpy() - np.median(sc_va_rf)))
        d["rule_strength"] = _pctile(np.abs(s_va - np.median(s_va)),
                                     np.abs(s_te - np.median(s_va)))
        for j, c in enumerate(CLASSES):
            d[f"p_rf_{c}"], d[f"p_rule_{c}"], d[f"p_prior_{c}"] = p_rf[:, j], p_rule[:, j], prior[j]
            d[f"p_vol_{c}"] = p_vol[:, j]
        d["atr_feat"] = te["atr_pct"].to_numpy()
        rows.append(d)
        log(f"  fold {k}/{len(folds)} {label}: n_test={len(te)}  RF thr [{rf_lo:+.3f},{rf_hi:+.3f}]"
            f"  rule thr [{r_lo:+.3f},{r_hi:+.3f}]")
    return pd.concat(rows, ignore_index=True)


def _pctile(ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    ref = np.sort(ref)
    return np.searchsorted(ref, x, side="right") / max(len(ref), 1)


# --------------------------------------------------------------------------- statistics
def call_skill(y: np.ndarray, call: np.ndarray, base: np.ndarray) -> float:
    """Mean over BUY/AVOID calls of (hit - base) / (1 - base): 0 = no better than the base rate."""
    out = []
    for c in (0, 2):
        m = call == c
        if m.sum():
            out.append(((y[m] == c).mean() - base[c]) / (1 - base[c]))
    return float(np.mean(out)) if out else float("nan")


def directional_edge(y: np.ndarray, call: np.ndarray) -> float:
    """Average over BUY and AVOID calls of P(called class) - P(opposite class).
    Separates direction from volatility: a call that only spots big moves raises both."""
    out = []
    for c, o in ((2, 0), (0, 2)):
        m = call == c
        if m.sum():
            out.append((y[m] == c).mean() - (y[m] == o).mean())
    return float(np.mean(out)) if out else float("nan")


def spread(call, z):
    b, a = z[call == 2], z[call == 0]
    return float(b.mean() - a.mean()) if len(a) and len(b) else np.nan


def summarise(D: pd.DataFrame, args, rng) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    y = D["y"].to_numpy()
    z = D["z"].clip(-3, 3).to_numpy()
    dates = D["date"].to_numpy()
    base = np.bincount(y, minlength=3) / len(y)
    tail = (y != 1).astype(int)
    dmask = y != 1
    rand_score = np.random.default_rng(1).standard_normal(len(y))
    q = np.quantile(rand_score, [args.coverage / 2, 1 - args.coverage / 2])
    rand_call = calls_from(rand_score, *q)
    P = {
        nm: D[[f"p_{nm}_{c}" for c in CLASSES]].to_numpy()
        for nm in ("rf", "rule", "prior", "vol")
    }

    spec = {
        RF: dict(score=D["rf_score"].to_numpy(), call=D["rf_call"].to_numpy(), p=P["rf"]),
        RULE: dict(score=D["rule_score"].to_numpy(), call=D["rule_call"].to_numpy(), p=P["rule"]),
        RF_ARG: dict(score=D["rf_score"].to_numpy(), call=D["rf_raw_argmax"].to_numpy(), p=None),
        RULE_ARG: dict(score=D["rule_score"].to_numpy(), call=D["rule_argmax"].to_numpy(),
                       p=None),
        RULE_FIX: dict(score=D["rule_score"].to_numpy(), call=D["fix_call"].to_numpy(), p=None),
        RAND: dict(score=rand_score, call=rand_call, p=None),
        PRIOR: dict(score=None, call=None, p=P["prior"]),
        VOL: dict(score=None, call=None, p=P["vol"]),
    }
    log(f"STEP 3  Block bootstrap ({args.boot} draws, blocks of {args.block} dates)")
    res = resample_index_list(dates, args.boot, args.block, rng)
    ll_prior, br_prior = row_log_loss(y, P["prior"]), row_brier(y, P["prior"])

    rows, boot = [], {}
    for nm, s in spec.items():
        r = {"model": nm}
        bs = {}
        if s["call"] is not None:
            c = s["call"]
            r["coverage"] = r4((c != 1).mean())
            r["n_buy"], r["n_avoid"] = int((c == 2).sum()), int((c == 0).sum())
            r["buy_hit"] = r4((y[c == 2] == 2).mean()) if (c == 2).any() else None
            r["avoid_hit"] = r4((y[c == 0] == 0).mean()) if (c == 0).any() else None
            r["calls_bal_acc"] = r4(cm_metrics(y, c)[0])
            r["call_skill"] = r4(call_skill(y, c, base))
            r["spread_z"] = r4(spread(c, z))
            r["directional_edge"] = r4(directional_edge(y, c))
            bs["calls_bal_acc"] = np.array([cm_metrics(y[i], c[i])[0] for i in res])
            bs["call_skill"] = np.array([call_skill(y[i], c[i], base) for i in res])
            bs["spread_z"] = np.array([spread(c[i], z[i]) for i in res])
            bs["directional_edge"] = np.array([directional_edge(y[i], c[i]) for i in res])
        if s["score"] is not None:
            sc = s["score"]
            r["direction_auc"] = r4(safe_auc((y[dmask] == 2).astype(int), sc[dmask]))
            bs["direction_auc"] = np.array(
                [safe_auc((y[i][dmask[i]] == 2).astype(int), sc[i][dmask[i]]) for i in res]
            )
            ic = date_ic(sc, z, dates)
            r["ic_mean"] = r4(ic.mean())
        if s["p"] is not None:
            p = s["p"]
            ll, br = row_log_loss(y, p), row_brier(y, p)
            r["log_loss"], r["brier"] = r4(ll.mean()), r4(br.mean())
            r["tail_auc"] = r4(safe_auc(tail, 1 - p[:, 1])) if nm != PRIOR else 0.5
            if nm != PRIOR:
                bs["d_log_loss_vs_prior"] = np.array([(ll[i] - ll_prior[i]).mean() for i in res])
                bs["d_brier_vs_prior"] = np.array([(br[i] - br_prior[i]).mean() for i in res])
                bs["tail_auc"] = np.array([safe_auc(tail[i], 1 - p[i][:, 1]) for i in res])
        for k, v in bs.items():
            v = v[~np.isnan(v)]
            r[f"{k}_ci"] = str([r4(a) for a in pct_ci(v)]) if len(v) else None
        rows.append(r)
        boot[nm] = bs

    a = D["atr_feat"].to_numpy()
    _a = safe_auc(tail, a)
    rows.append({"model": "ATR% alone (tail only)", "tail_auc": r4(max(_a, 1 - _a))})
    summary = pd.DataFrame(rows)

    # paired: RF minus Rule+calib on the same resamples (positive = RF better, except losses)
    paired = []
    pairs = [(RF, RULE, k) for k in ("calls_bal_acc", "call_skill", "directional_edge",
                                     "spread_z", "direction_auc", "tail_auc",
                                     "d_log_loss_vs_prior", "d_brier_vs_prior")]
    pairs += [(RF_ARG, RULE_ARG, k) for k in ("calls_bal_acc", "call_skill", "directional_edge")]
    for a_nm, b_nm, k in pairs:
        if k in boot[a_nm] and k in boot[b_nm]:
            dlt = boot[a_nm][k] - boot[b_nm][k]
            dlt = dlt[~np.isnan(dlt)]
            lo, hi = pct_ci(dlt)
            better_low = k.startswith("d_")
            if better_low:
                verdict = "RF better" if hi < 0 else "Rule better" if lo > 0 else "no diff"
            else:
                verdict = "RF better" if lo > 0 else "Rule better" if hi < 0 else "no diff"
            paired.append({"metric": f"{k} ({a_nm} - {b_nm})", "difference": r4(np.mean(dlt)),
                           "ci": str([r4(lo), r4(hi)]), "verdict": verdict})
    for k in ("tail_auc", "d_log_loss_vs_prior", "d_brier_vs_prior"):
        dlt = boot[RF][k] - boot[VOL][k]
        dlt = dlt[~np.isnan(dlt)]
        lo, hi = pct_ci(dlt)
        if k.startswith("d_"):
            verdict = "RF better" if hi < 0 else "Vol better" if lo > 0 else "no diff"
        else:
            verdict = "RF better" if lo > 0 else "Vol better" if hi < 0 else "no diff"
        paired.append({"metric": f"{k} ({RF} - {VOL})", "difference": r4(np.mean(dlt)),
                       "ci": str([r4(lo), r4(hi)]), "verdict": verdict})
    return summary, pd.DataFrame(paired), {"base_rates": [r4(b) for b in base]}


def by_regime(D: pd.DataFrame) -> pd.DataFrame:
    bench = load_benchmark()
    reg = regime_series(bench).reindex(D["date"].to_numpy(), method="ffill").to_numpy()
    y, z = D["y"].to_numpy(), D["z"].clip(-3, 3).to_numpy()
    base = np.bincount(y, minlength=3) / len(y)
    out = []
    for name in sorted(set(reg)):
        m = reg == name
        if m.sum() < 200 or name == "unknown":
            continue
        for nm, col, sc in ((RF, "rf_call", "rf_score"), (RULE, "rule_call", "rule_score"),
                            (RF_ARG, "rf_raw_argmax", "rf_score"),
                            (RULE_ARG, "rule_argmax", "rule_score")):
            c = D[col].to_numpy()[m]
            ym, dm = y[m], y[m] != 1
            out.append({
                "regime": name, "model": nm, "n": int(m.sum()),
                "calls_bal_acc": r4(cm_metrics(ym, c)[0]),
                "call_skill": r4(call_skill(ym, c, base)),
                "spread_z": r4(spread(c, z[m])),
                "directional_edge": r4(directional_edge(ym, c)),
                "direction_auc": r4(safe_auc((ym[dm] == 2).astype(int),
                                             D[sc].to_numpy()[m][dm])),
            })
    return pd.DataFrame(out)


def conviction(D: pd.DataFrame) -> pd.DataFrame:
    """Among BUY/AVOID calls: does a stronger signal (calibration-block percentile) hit more?"""
    y = D["y"].to_numpy()
    base = np.bincount(y, minlength=3) / len(y)
    out = []
    for nm, col, st in ((RF, "rf_call", "rf_strength"), (RULE, "rule_call", "rule_strength")):
        c, s = D[col].to_numpy(), D[st].to_numpy()
        m = c != 1
        edges = np.quantile(s[m], [0, 0.5, 1.0])
        for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            mb = m & (s >= lo) & (s <= hi if b == len(edges) - 2 else s < hi)
            out.append({"model": nm, "bucket": ["weaker half", "stronger half"][b],
                        "n_calls": int(mb.sum()),
                        "call_skill": r4(call_skill(y[mb], c[mb], base))})
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--block", type=int, default=20)
    ap.add_argument("--coverage", type=float, default=0.30)
    ap.add_argument("--min-train", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    panel, _ = build_panel(1)
    log(f"STEP 2  Walk-forward: RF vs rule score ({args.folds} folds)")
    D = collect(panel, args)
    summary, paired, extra = summarise(D, args, np.random.default_rng(args.seed))
    reg, conv = by_regime(D), conviction(D)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT_DIR / "rule_vs_model_summary.csv", index=False)
    paired.to_csv(OUT_DIR / "rule_vs_model_paired.csv", index=False)
    reg.to_csv(OUT_DIR / "rule_vs_model_by_regime.csv", index=False)
    conv.to_csv(OUT_DIR / "rule_vs_model_conviction.csv", index=False)
    (OUT_DIR / "rule_vs_model.json").write_text(json.dumps({
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "oos_period": f"{D['date'].min().date()}..{D['date'].max().date()}",
        "n_oos": int(len(D)), "coverage": args.coverage, **extra,
        "summary": summary.to_dict("records"), "paired": paired.to_dict("records"),
        "by_regime": reg.to_dict("records"), "conviction": conv.to_dict("records"),
    }, indent=2, default=float))

    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\nSUMMARY (pooled out-of-sample)\n", summary.to_string(index=False))
    print("\nPAIRED differences (A - B), block-bootstrap 95% CI\n", paired.to_string(index=False))
    print("\nBY REGIME\n", reg.to_string(index=False))
    print("\nCONVICTION\n", conv.to_string(index=False))
    log(f"saved rule_vs_model_* to {OUT_DIR}")


if __name__ == "__main__":
    main()
