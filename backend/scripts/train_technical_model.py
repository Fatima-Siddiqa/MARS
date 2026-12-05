"""Train, evaluate and save the PRODUCTION model of the Historical Price & Technical agent.

Run from backend/ (about 2-4 minutes, no GPU needed):

    python -m scripts.train_technical_model
    python -m scripts.train_technical_model --boot 1000      # tighter CIs, slower
    python -m scripts.train_technical_model --skip-eval      # just refit the artifact (fast)

Why this script exists
----------------------
`walk_forward_compare.py` answers "which model family?". This script answers "how good is the
exact pipeline we ship?" and produces the two files the agent reads at run time:

    data/processed/technical/technical_model.joblib       fitted model + calibrator + thresholds
    data/processed/technical/technical_model_card.json    out-of-sample evidence shown in the UI,
                                                          used for `confidence`, LLM report

Shipped pipeline (chosen in the walk-forward comparison; see
docs/technical_agent_model_selection.md and scripts/rule_vs_model_walkforward.py)
    Random Forest (balanced_subsample)  ->  raw class-weighted probabilities (AVOID / HOLD / BUY)
    -> STANCE = argmax of the raw probabilities (the model's own class prediction). This is the
       decision whose out-of-sample balanced accuracy / skill index the card reports, so the
       stance and the agent's confidence describe the same decision. The older rule
       (threshold on the calibrated score) is still evaluated and reported as
       `calls_threshold_rule`: it had no out-of-sample skill.
    -> multinomial-logistic calibrator fitted on the 12 months BEFORE the period being predicted
       -> calibrated probabilities shown to the user and P(big move) = 1 - P(HOLD)

Reliability for the agent's confidence (card["reliability"])
    overall skill index (this is what the confidence uses: regime-neutral), per-regime skill shrunk
    towards it by n / (n + SHRINK_K) (reported for context and for the synthesis agent only), and a
    conviction test (top-minus-second raw probability above/below the calibration-block median).
    Conviction only enters the confidence if its bootstrap CI shows strong calls really are
    more accurate ("established").

Evaluation protocol (identical for every fold, nothing is tuned on a test block)
    fold k:  train (expanding, purged) | calibration block (12m) | test block (12m)
    The four test blocks (2022-06 .. 2026-06) are pooled; CIs are moving-block bootstrap over
    trading dates (blocks of --block dates) so the 10 stocks sharing a date and the overlapping
    20-day labels are resampled together.

Final artifact (what production uses): the same recipe shifted one year forward -
    train (everything older than 12 months) | calibration (the most recent labelled 12 months).
"""

from __future__ import annotations

import argparse
import json
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from app.agents.technical import conformal
from scripts.train_compare_models import (
    CLASSES,
    FEATURE_COLS,
    OUT_DIR,
    build_panel,
    log,
    sklearn_models,
    xy,
)
from scripts.walk_forward_compare import (
    cm_metrics,
    date_ic,
    make_folds,
    regime_labels,
    resample_index_list,
)

warnings.filterwarnings("ignore")

MODEL_FILE = OUT_DIR / "technical_model.joblib"
CARD_FILE = OUT_DIR / "technical_model_card.json"
MODEL_NAME = "Random Forest"
CHANCE = 1 / 3
SHRINK_K = 1000  # stock-days (~100 trading dates x 10 stocks) of "prior weight" for regime skill


# --------------------------------------------------------------------------- helpers
def logit_feats(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, 1e-6, 1.0))


def fit_calibrator(p_raw: np.ndarray, y: np.ndarray) -> LogisticRegression:
    return LogisticRegression(C=1.0, max_iter=2000).fit(logit_feats(p_raw), y)


def score_of(p: np.ndarray) -> np.ndarray:
    return p[:, 2] - p[:, 0]


def two_sided_thresholds(score_cal: np.ndarray, coverage: float) -> tuple[float, float]:
    """(lo, hi): AVOID if score <= lo, BUY if score >= hi. Each side gets coverage/2 of the
    calibration block, so the rule cannot collapse to one side when a calibration year was
    dominated by one class (a symmetric |score| threshold did exactly that)."""
    return (
        float(np.quantile(score_cal, coverage / 2)),
        float(np.quantile(score_cal, 1 - coverage / 2)),
    )


def row_log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))


def row_brier(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.sum((p - np.eye(3)[y]) ** 2, axis=1)


def pct_ci(a, lo=2.5, hi=97.5) -> list[float]:
    return [float(np.percentile(a, lo)), float(np.percentile(a, hi))]


def safe_auc(y_bin: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y_bin, s)) if 0 < y_bin.sum() < len(y_bin) else float("nan")


def r4(x) -> float | None:
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


def skill_of(bal_acc: float) -> float:
    return max(0.0, (bal_acc - CHANCE) / (1 - CHANCE))


def shrink(skill: float, n: int, overall: float) -> float:
    w = n / (n + SHRINK_K)
    return w * skill + (1 - w) * overall


def margin_of(p: np.ndarray) -> np.ndarray:
    s = np.sort(p, axis=1)
    return s[:, -1] - s[:, -2]


def directional_edge(y: np.ndarray, call: np.ndarray) -> float:
    """Average over BUY / AVOID calls of P(called class) - P(opposite class). Spotting big moves
    alone raises both, so only a real up-versus-down signal makes this positive."""
    out = []
    for c, o in ((2, 0), (0, 2)):
        m = call == c
        if m.sum():
            out.append((y[m] == c).mean() - (y[m] == o).mean())
    return float(np.mean(out)) if out else float("nan")


# --------------------------------------------------------------------------- walk-forward evidence
def run_walk_forward(panel: pd.DataFrame, args) -> dict:
    folds = make_folds(panel, args.folds, args.min_train)
    log(f"STEP 2  Walk-forward evidence of the shipped pipeline ({len(folds)} folds)")
    rows = []
    for k, (label, tr, va, te, _) in enumerate(folds, 1):
        Xtr, ytr = xy(tr)
        Xva, yva = xy(va)
        Xte, yte = xy(te)
        model = sklearn_models(args.seed, skip_svm=True)[MODEL_NAME]
        model.fit(Xtr, ytr)
        p_va_raw, p_te_raw = model.predict_proba(Xva), model.predict_proba(Xte)
        cal = fit_calibrator(p_va_raw, yva)
        p_te = cal.predict_proba(logit_feats(p_te_raw))
        sc_va = score_of(cal.predict_proba(logit_feats(p_va_raw)))
        lo, hi = two_sided_thresholds(sc_va, args.coverage)
        prior = np.bincount(ytr, minlength=3) / len(ytr)
        p_va = cal.predict_proba(logit_feats(p_va_raw))
        # 90% range, calibration block only, one width per volatility group
        cf = conformal.fit(va["z"].to_numpy(), p_va, yva, vol=va["vol"].to_numpy())
        c_lo, c_hi = conformal.interval_z(cf, p_te, te["vol"].to_numpy())
        c_m = conformal.centre(cf, p_te)
        d = te[["date", "ticker", "z", "vol"]].reset_index(drop=True)
        d["y"], d["fold"], d["lo"], d["hi"] = yte, label, lo, hi
        d["cf_lo"], d["cf_hi"], d["cf_q0"] = c_lo, c_hi, cf["q_no_model"]
        d["cf_m"], d["cf_qpool"] = c_m, cf["q"]  # pooled q: the pre-Dec-2026 single-width recipe
        d["cf_group"] = conformal.group_of(te["vol"].to_numpy(), cf["vol_edges"]) + 1
        for j, c in enumerate(CLASSES):
            d[f"raw_{c}"] = p_te_raw[:, j]
            d[f"cal_{c}"] = p_te[:, j]
            d[f"prior_{c}"] = prior[j]
        d["atr_feat"] = te["atr_pct"].to_numpy()
        d["strong"] = margin_of(p_te_raw) >= float(np.median(margin_of(p_va_raw)))
        rows.append(d)
        log(
            f"  fold {k}/{len(folds)} {label}: train n={len(tr)} cal n={len(va)} test n={len(te)} "
            f"AVOID<= {lo:+.4f}  BUY>= {hi:+.4f}"
        )
    D = pd.concat(rows, ignore_index=True)

    y = D["y"].to_numpy()
    dates = D["date"].to_numpy()
    p_raw = D[[f"raw_{c}" for c in CLASSES]].to_numpy()
    p_cal = D[[f"cal_{c}" for c in CLASSES]].to_numpy()
    p_prior = D[[f"prior_{c}" for c in CLASSES]].to_numpy()
    z = D["z"].clip(-3, 3).to_numpy()
    score = score_of(p_cal)
    tail = (y != 1).astype(int)
    p_move = 1 - p_cal[:, 1]
    rng = np.random.default_rng(args.seed)
    pred_raw = p_raw.argmax(1)
    pred_rand = np.random.default_rng(1).choice(3, size=len(y), p=p_prior[0])
    call = pred_raw  # shipped stance = the model's own class prediction
    call_thr = np.where(score >= D["hi"].to_numpy(), 2, np.where(score <= D["lo"].to_numpy(), 0, 1))
    raw_score = score_of(p_raw)  # the score whose sign agrees with the argmax stance
    strong = D["strong"].to_numpy()

    log(f"STEP 3  Block bootstrap ({args.boot} draws, blocks of {args.block} dates)")
    res = resample_index_list(dates, args.boot, args.block, rng)

    ba_pt = cm_metrics(y, pred_raw)[0]
    ba_bs = np.array([cm_metrics(y[i], pred_raw[i])[0] for i in res])
    ba_rand = np.array([cm_metrics(y[i], pred_rand[i])[0] for i in res])
    ll_m, ll_p = row_log_loss(y, p_cal), row_log_loss(y, p_prior)
    br_m, br_p = row_brier(y, p_cal), row_brier(y, p_prior)
    ll_d = np.array([(ll_m[i] - ll_p[i]).mean() for i in res])
    br_d = np.array([(br_m[i] - br_p[i]).mean() for i in res])
    ll_ci, br_ci = pct_ci(ll_d), pct_ci(br_d)

    def verdict(ci):  # lower is better
        return "BETTER" if ci[1] < 0 else "worse" if ci[0] > 0 else "no diff"

    dir_mask = y != 1
    dir_score = raw_score
    tail_auc_bs = np.array([safe_auc(tail[i], p_move[i]) for i in res])
    dir_auc_bs = np.array(
        [safe_auc((y[i][dir_mask[i]] == 2).astype(int), dir_score[i][dir_mask[i]]) for i in res]
    )
    tail_auc = safe_auc(tail, p_move)
    dir_auc = safe_auc((y[dir_mask] == 2).astype(int), dir_score[dir_mask])
    _a = safe_auc(tail, D["atr_feat"].to_numpy())
    atr_auc = max(_a, 1 - _a)  # one feature (ATR%) alone, whichever sign is better

    ic = date_ic(score, z, dates)
    ic_t = (
        float(ic.mean() / (ic.std() / np.sqrt(max(len(ic) / args.block, 1))))
        if len(ic) > 5
        else float("nan")
    )

    def calls_block(cls: int, opp: int, call=call) -> dict:
        m = call == cls
        n = int(m.sum())
        return {
            "n": n,
            "hit": r4((y[m] == cls).mean()) if n else None,
            "opp": r4((y[m] == opp).mean()) if n else None,
            "base": r4((y == cls).mean()),
            "opp_base": r4((y == opp).mean()),
        }

    def spread(idx):
        b, a = z[idx][call[idx] == 2], z[idx][call[idx] == 0]
        return b.mean() - a.mean() if len(a) and len(b) else np.nan

    sp_bs = np.array([spread(i) for i in res])
    sp_ci = [float(np.nanpercentile(sp_bs, 2.5)), float(np.nanpercentile(sp_bs, 97.5))]
    de_bs = np.array([directional_edge(y[i], call[i]) for i in res])
    thr_ba_bs = np.array([cm_metrics(y[i], call_thr[i])[0] for i in res])

    by_fold = []
    for f, g in D.groupby("fold", sort=True):
        yi = g["y"].to_numpy()
        pc = g[[f"cal_{c}" for c in CLASSES]].to_numpy()
        pr = g[[f"raw_{c}" for c in CLASSES]].to_numpy()
        m = yi != 1
        by_fold.append(
            {
                "fold": f,
                "n": int(len(g)),
                "bal_acc": r4(cm_metrics(yi, pr.argmax(1))[0]),
                "tail_auc": r4(safe_auc((yi != 1).astype(int), 1 - pc[:, 1])),
                "direction_auc": r4(safe_auc((yi[m] == 2).astype(int), score_of(pr)[m])),
            }
        )

    bal = float(ba_pt)
    skill = skill_of(bal)

    reg = regime_labels(D["date"], None).to_numpy()
    by_regime, rel_regime = {}, {}
    for name in sorted(set(reg)):
        m = reg == name
        if m.sum() < 200 or name == "unknown":
            continue
        b_r = cm_metrics(y[m], pred_raw[m])[0]
        b_bs = np.array([cm_metrics(y[i][m[i]], pred_raw[i][m[i]])[0] for i in res])
        by_regime[str(name)] = {
            "n": int(m.sum()),
            "bal_acc": r4(b_r),
            "bal_acc_ci": [r4(v) for v in pct_ci(b_bs)],
            "tail_auc": r4(safe_auc(tail[m], p_move[m])),
            "direction_auc": r4(
                safe_auc((y[m & dir_mask] == 2).astype(int), dir_score[m & dir_mask])
            ),
            "directional_edge": r4(directional_edge(y[m], call[m])),
        }
        rel_regime[str(name)] = {
            "n": int(m.sum()),
            "skill": r4(skill_of(b_r)),
            "skill_shrunk": r4(shrink(skill_of(b_r), int(m.sum()), skill)),
        }

    # conformal 90% range: is the stated coverage TRUE out of sample?
    zr = D["z"].to_numpy()
    covered = (zr >= D["cf_lo"].to_numpy()) & (zr <= D["cf_hi"].to_numpy())
    covered0 = np.abs(zr) <= D["cf_q0"].to_numpy()
    covered_pool = np.abs(zr - D["cf_m"].to_numpy()) <= D["cf_qpool"].to_numpy()
    width_z = (D["cf_hi"] - D["cf_lo"]).to_numpy()
    width_pct = width_z * D["vol"].to_numpy() * 100
    cov_bs = np.array([covered[i].mean() for i in res])
    conformal_card = {
        "method": "split conformal, |z - centre| scores on the 12m calibration block before each "
        "test year; centre = calibrated P(class) x class-mean z (technical/conformal.py)",
        "target_coverage": round(1 - conformal.ALPHA, 2),
        "coverage": r4(covered.mean()),
        "coverage_ci": [r4(v) for v in pct_ci(cov_bs)],
        "coverage_no_model": r4(covered0.mean()),
        "mean_width_z": r4(width_z.mean()),
        "mean_width_z_no_model": r4((2 * D["cf_q0"]).mean()),
        "median_width_pct": r4(float(np.nanmedian(width_pct))),
        "by_fold": [
            {"fold": f, "coverage": r4(covered[g.index].mean()),
             "width_z": r4(width_z[g.index].mean())}
            for f, g in D.groupby("fold", sort=True)
        ],
        "by_regime": {
            str(n): {"n": int((reg == n).sum()), "coverage": r4(covered[reg == n].mean())}
            for n in sorted(set(reg)) if n != "unknown" and (reg == n).sum() >= 200
        },
        "volatility_groups": "q fitted separately in 4 groups (quartiles of 20d vol in the "
        "calibration block); group 1 = calmest",
        "by_vol_group": {
            str(k): {"n": int(m.sum()), "coverage": r4(covered[m].mean()),
                     "coverage_single_width": r4(covered_pool[m].mean())}
            for k in (1, 2, 3, 4) for m in [D["cf_group"].to_numpy() == k] if m.any()
        },
        "coverage_single_width": r4(covered_pool.mean()),
        "by_ticker": {
            t: {"n": int(len(g)), "coverage": r4(covered[g.index].mean()),
                "coverage_single_width": r4(covered_pool[g.index].mean())}
            for t, g in D.groupby("ticker")
        },
    }

    # conviction: are calls with a larger top-minus-second margin more accurate?
    conv = {}
    for lvl, mk in (("strong", strong), ("weak", ~strong)):
        s_l = skill_of(cm_metrics(y[mk], pred_raw[mk])[0])
        conv[lvl] = {"n": int(mk.sum()), "skill": r4(s_l),
                     "skill_shrunk": r4(shrink(s_l, int(mk.sum()), skill))}
    cdiff = np.array([
        skill_of(cm_metrics(y[i][strong[i]], pred_raw[i][strong[i]])[0])
        - skill_of(cm_metrics(y[i][~strong[i]], pred_raw[i][~strong[i]])[0])
        for i in res
    ])
    conv_ci = pct_ci(cdiff)
    conv.update({
        "strong_minus_weak_ci": [r4(v) for v in conv_ci],
        "established": bool(conv_ci[0] > 0),
        "margin_threshold": None,  # filled from the production artifact in main()
        "definition": "margin = top raw class probability - second; strong if >= the "
        "calibration-block median",
    })
    tail_ci, dir_ci = (
        pct_ci(tail_auc_bs[~np.isnan(tail_auc_bs)]),
        pct_ci(dir_auc_bs[~np.isnan(dir_auc_bs)]),
    )
    card = {
        "model": f"{MODEL_NAME} (calibrated)",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": (
            "expanding-window walk-forward; each fold = train | 12m calibration | 12m "
            "test, purged; probabilities calibrated on the preceding 12m block; "
            f"stance threshold from calibration block (coverage {args.coverage:.0%}, "
            "split evenly between BUY and AVOID); "
            "pooled out-of-sample, moving-block bootstrap CIs"
        ),
        "oos_period": f"{D['date'].min().date()}..{D['date'].max().date()}",
        "n_oos": int(len(D)),
        "n_folds": len(folds),
        "bootstrap": {"draws": args.boot, "block_dates": args.block},
        "label": "20-trading-day excess return vs KSE-100 / trailing volatility; "
        "AVOID < -0.5, BUY > +0.5, else HOLD",
        "base_rates": {c: r4((y == i).mean()) for i, c in enumerate(CLASSES)},
        "bal_acc": {
            "value": r4(bal),
            "ci": [r4(v) for v in pct_ci(ba_bs)],
            "chance": r4(CHANCE),
            "vs_random_ci": [r4(v) for v in pct_ci(ba_bs - ba_rand)],
            "beats_random": bool(pct_ci(ba_bs - ba_rand)[0] > 0),
            "note": "argmax of the raw class-weighted probabilities = the shipped stance",
        },
        "decision_rule": "argmax",
        "skill_index": r4(skill),
        "reliability": {
            "metric": "skill index = (balanced accuracy - 1/3) / (2/3) of the shipped stance",
            "overall": r4(skill),
            "shrinkage_k": SHRINK_K,
            "regime_definition": "KSE-100 vs its 200-day SMA (app/agents/technical/regime.py)",
            "used_in_confidence": "overall (+ conviction if established); by_regime = context",
            "by_regime": rel_regime,
            "conviction": conv,
        },
        "log_loss": {
            "model": r4(ll_m.mean()),
            "prior_only": r4(ll_p.mean()),
            "diff_ci": [r4(v) for v in ll_ci],
            "verdict": verdict(ll_ci),
        },
        "brier": {
            "model": r4(br_m.mean()),
            "prior_only": r4(br_p.mean()),
            "diff_ci": [r4(v) for v in br_ci],
            "verdict": verdict(br_ci),
        },
        "tail": {
            "auc": r4(tail_auc),
            "ci": [r4(v) for v in tail_ci],
            "atr_only_auc": r4(atr_auc),
            "tail_base_rate": r4(tail.mean()),
            "meaning": "can the model tell a BIG relative move (BUY or AVOID class) from HOLD?",
        },
        "direction": {
            "auc": r4(dir_auc),
            "ci": [r4(v) for v in dir_ci],
            "meaning": "among big moves, can it tell up (BUY) from down (AVOID)? 0.5 = no",
        },
        "ic": {"mean": r4(ic.mean()), "t_eff": r4(ic_t)},
        "calls": {
            "coverage": args.coverage,
            "buy": calls_block(2, 0),
            "avoid": calls_block(0, 2),
            "spread_buy_minus_avoid_z": {
                "value": r4(np.nanmean(sp_bs)),
                "ci": [r4(v) for v in sp_ci],
            },
            "directional_edge": {
                "value": r4(directional_edge(y, call)),
                "ci": [r4(v) for v in pct_ci(de_bs[~np.isnan(de_bs)])],
                "meaning": "P(called class) - P(opposite class), averaged over BUY and AVOID calls",
            },
        },
        "calls_threshold_rule": {
            "note": "old stance rule (calibrated score, two-sided thresholds at coverage); "
            "reported for comparison, not shipped",
            "coverage": r4((call_thr != 1).mean()),
            "bal_acc": r4(cm_metrics(y, call_thr)[0]),
            "bal_acc_ci": [r4(v) for v in pct_ci(thr_ba_bs)],
            "buy": calls_block(2, 0, call_thr),
            "avoid": calls_block(0, 2, call_thr),
        },
        "by_fold": by_fold,
        "by_regime": by_regime,
        "conformal": conformal_card,
    }
    card["verdict"] = {
        "beats_random": card["bal_acc"]["beats_random"],
        "probabilities_better_than_prior": card["log_loss"]["verdict"] == "BETTER",
        "big_move_signal_established": bool(tail_ci[0] > 0.5),
        "direction_signal_established": bool(dir_ci[0] > 0.5 and sp_ci[0] > 0),
    }
    return card


# --------------------------------------------------------------------------- final artifact
def fit_final(panel: pd.DataFrame, args) -> dict:
    log("STEP 4  Fitting the production artifact (same recipe, shifted one year forward)")
    last = panel["date"].max()
    cal_start = last - pd.Timedelta(days=365)
    cal = panel[panel["date"] >= cal_start]
    train = panel[(panel["date"] < cal_start) & (panel["label_end"] < cal_start)]
    Xtr, ytr = xy(train)
    Xca, yca = xy(cal)
    model = sklearn_models(args.seed, skip_svm=True)[MODEL_NAME]
    model.fit(Xtr, ytr)
    p_ca_raw = model.predict_proba(Xca)
    calibrator = fit_calibrator(p_ca_raw, yca)
    sc_cal = score_of(calibrator.predict_proba(logit_feats(p_ca_raw)))
    lo, hi = two_sided_thresholds(sc_cal, args.coverage)
    center = float(np.median(sc_cal))
    scale = float(np.quantile(np.abs(sc_cal - center), 0.95))
    raw_sc = score_of(p_ca_raw)
    p_ca = calibrator.predict_proba(logit_feats(p_ca_raw))
    conf_art = conformal.fit(cal["z"].to_numpy(), p_ca, yca, vol=cal["vol"].to_numpy())
    prior = np.bincount(ytr, minlength=3) / len(ytr)
    art = {
        "model": model,
        "calibrator": calibrator,
        "decision": "argmax",
        "raw_scale": max(float(np.quantile(np.abs(raw_sc), 0.95)), 1e-6),
        "margin_threshold": float(np.median(margin_of(p_ca_raw))),
        "feature_cols": list(FEATURE_COLS),
        "classes": CLASSES,
        "thr_lo": lo,
        "thr_hi": hi,
        "center": center,
        "scale": max(scale, 1e-6),
        "ref": np.median(Xtr, axis=0).astype(np.float32),
        "base_rates_train": prior.tolist(),
        "conformal": conf_art,
        "trained_through": str(train["date"].max().date()),
        "calibrated_on": f"{cal['date'].min().date()}..{cal['date'].max().date()}",
        "n_train": int(len(train)),
        "n_cal": int(len(cal)),
        "name": f"{MODEL_NAME} (calibrated)",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    log(
        f"  train n={len(train)} (to {art['trained_through']}) | calibration n={len(cal)} "
        f"({art['calibrated_on']}) | AVOID<= {lo:+.4f} BUY>= {hi:+.4f} center={center:+.4f} "
        f"scale={scale:.4f}"
    )
    return art


# --------------------------------------------------------------------------- printing
def print_card(c: dict) -> None:
    print("\n" + "=" * 78)
    print(f"MODEL CARD  {c['model']}   out-of-sample {c['oos_period']}  n={c['n_oos']}")
    print("=" * 78)
    b = c["bal_acc"]
    print(
        f"balanced accuracy (chance {b['chance']}): {b['value']}  95% CI {b['ci']}  "
        f"vs random CI {b['vs_random_ci']}  -> beats random: {b['beats_random']}"
    )
    print(f"skill index (share of the way from chance to perfect): {c['skill_index']}")
    for k in ("log_loss", "brier"):
        v = c[k]
        print(
            f"{k:9s} model {v['model']}  prior-only {v['prior_only']}  diff CI {v['diff_ci']}  "
            f"-> {v['verdict']}"
        )
    t, d = c["tail"], c["direction"]
    print(f"BIG-MOVE signal   AUC {t['auc']}  CI {t['ci']}   (ATR alone: {t['atr_only_auc']})")
    print(f"DIRECTION signal  AUC {d['auc']}  CI {d['ci']}   (0.5 = no skill)")
    print(f"rank IC {c['ic']['mean']}  t_eff {c['ic']['t_eff']}")
    for nm in ("buy", "avoid"):
        v = c["calls"][nm]
        print(
            f"{nm.upper():5s} calls n={v['n']}  right {v['hit']} (base {v['base']})  "
            f"opposite {v['opp']} (base {v['opp_base']})"
        )
    s = c["calls"]["spread_buy_minus_avoid_z"]
    print(f"spread BUY-AVOID (z) {s['value']}  CI {s['ci']}")
    print(
        "per fold:",
        *[
            f"[{f['fold'][:7]} bal {f['bal_acc']} tail {f['tail_auc']} dir {f['direction_auc']}]"
            for f in c["by_fold"]
        ],
    )
    print("by regime:", c["by_regime"])
    print("reliability (confidence uses 'overall'; by_regime is context only):",
          json.dumps(c["reliability"], indent=1))
    t = c["calls_threshold_rule"]
    print(f"old threshold rule (not shipped): bal acc {t['bal_acc']} CI {t['bal_acc_ci']}")
    cf = c.get("conformal")
    if cf:
        print(
            f"conformal {cf['target_coverage']:.0%} range: coverage {cf['coverage']} CI "
            f"{cf['coverage_ci']} | width z {cf['mean_width_z']} (no model "
            f"{cf['mean_width_z_no_model']}) | median width {cf['median_width_pct']}% | "
            f"by fold {[f['coverage'] for f in cf['by_fold']]}"
        )
        print("  by vol group (groups / single width):",
              {k: (v["coverage"], v["coverage_single_width"])
               for k, v in cf["by_vol_group"].items()})
        bt = sorted(cf["by_ticker"].items(), key=lambda kv: kv[1]["coverage"])
        print("  per stock:", [(t, v["coverage"]) for t, v in bt])
    print("verdict:", c["verdict"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--block", type=int, default=20)
    ap.add_argument(
        "--coverage",
        type=float,
        default=0.30,
        help="share of days that get a non-neutral stance (threshold on calibration block)",
    )
    ap.add_argument("--min-train", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-eval", action="store_true", help="refit the artifact only")
    args = ap.parse_args()

    panel, _ = build_panel(1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    card = None
    if not args.skip_eval:
        card = run_walk_forward(panel, args)
        print_card(card)
    elif CARD_FILE.exists():
        card = json.loads(CARD_FILE.read_text())
        log("  --skip-eval: keeping the existing model card")
    art = fit_final(panel, args)
    joblib.dump(art, MODEL_FILE)
    log(f"saved {MODEL_FILE}")
    if card is not None:
        card["artifact"] = {
            k: art[k]
            for k in (
                "trained_through",
                "calibrated_on",
                "n_train",
                "n_cal",
                "thr_lo",
                "thr_hi",
                "center",
                "scale",
                "decision",
                "raw_scale",
                "margin_threshold",
                "conformal",
                "created_at",
            )
        }
        if "reliability" in card:
            card["reliability"]["conviction"]["margin_threshold"] = art["margin_threshold"]
        CARD_FILE.write_text(json.dumps(card, indent=2, default=float))
        log(f"saved {CARD_FILE}")
    print(
        "\nNext: restart the API, then open /agents/technical/HBL "
        "(see docs/technical_agent_llm_report.md)."
    )


if __name__ == "__main__":
    main()
