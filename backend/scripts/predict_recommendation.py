# ruff: noqa: E501
"""Train + calibrate a model, then produce BUY / HOLD / AVOID for a ticker.

Save as backend/scripts/predict_recommendation.py and run from backend/:

    # 1) train, calibrate, evaluate on the last 12 months, save an artifact
    python -m scripts.predict_recommendation train --model random_forest
    python -m scripts.predict_recommendation train --model logistic

    # 2) get a recommendation (probabilities, score, stance, confidence)
    python -m scripts.predict_recommendation predict --ticker HBL --model random_forest
    python -m scripts.predict_recommendation predict --ticker HBL --model random_forest --json
    python -m scripts.predict_recommendation predict --all --model random_forest

Chronological layout used by `train` (all label windows are purged at the boundaries):
    train (fit the model)  |  calibration (12m, fit the calibrator)  |  test (last 12m, report only)

Calibration: the classifiers are trained with class weights, so their raw probabilities are not real
frequencies. A multinomial logistic regression on log(raw probabilities), fitted on the calibration
block only, maps them to calibrated probabilities. Before/after log loss, Brier score and ECE are
printed on the untouched test block.

Output contract for the synthesis agent:
    score      = p_buy - p_avoid                   in [-1, 1]  (calibrated probabilities)
    stance     = bullish if score >= +THR, bearish if score <= -THR, else neutral
                 (THR is chosen on the calibration block so ~30% of days get a call; override with --thr)
    recommend  = BUY / AVOID / HOLD from the same rule
    confidence = 1 - entropy(p) / ln(3)            in [0, 1]   (PROVISIONAL: multiply by data-quality
                                                                 factors / measured reliability later)
Only the classical models (logistic, random_forest, xgboost, svm) are supported here. If a neural
network wins the walk-forward comparison, its weights would need to be saved as well.
"""
from __future__ import annotations

import argparse
import json
import warnings
from datetime import date

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss

from app.agents.technical.features import compute_raw, feature_scores
from app.ingestion.prices import UNIVERSE, load_benchmark, load_stock
from scripts.train_compare_models import (
    CLASSES,
    FEATURE_COLS,
    OUT_DIR,
    build_panel,
    log,
    sklearn_models,
    xy,
)

warnings.filterwarnings("ignore")
MODEL_KEYS = {"logistic": "Logistic Regression", "random_forest": "Random Forest",
              "xgboost": "XGBoost", "svm": "SVM (RBF)"}
ART_DIR = OUT_DIR / "models"


# --------------------------------------------------------------------------- calibration helpers
def logit_features(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, 1e-6, 1.0))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.sum((p - np.eye(3)[y]) ** 2, axis=1)))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(1 / 3, 1.0, bins + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            tot += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(tot)


def score_of(p: np.ndarray) -> np.ndarray:
    return p[:, 2] - p[:, 0]


def decide(score: np.ndarray, thr: float) -> np.ndarray:
    return np.where(score >= thr, 2, np.where(score <= -thr, 0, 1))


def confidence_of(p: np.ndarray) -> np.ndarray:
    h = -np.sum(p * np.log(np.clip(p, 1e-12, 1)), axis=1)
    return np.clip(1 - h / np.log(3), 0, 1)


def reliability(y: np.ndarray, p_col: np.ndarray, cls: int, q: int = 5) -> pd.DataFrame:
    df = pd.DataFrame({"p": p_col, "hit": (y == cls).astype(float)})
    df["bin"] = pd.qcut(df["p"], q, duplicates="drop")
    return df.groupby("bin", observed=True).agg(n=("p", "size"), mean_predicted=("p", "mean"),
                                                observed_freq=("hit", "mean"))


# --------------------------------------------------------------------------- train
def cmd_train(args) -> None:
    key = MODEL_KEYS[args.model]
    panel, _ = build_panel(1)
    last = panel["date"].max()
    day = pd.Timedelta(days=365)
    t0, c0 = last - day, last - 2 * day
    test = panel[panel["date"] >= t0]
    cal = panel[(panel["date"] >= c0) & (panel["date"] < t0) & (panel["label_end"] < t0)]
    train = panel[(panel["date"] < c0) & (panel["label_end"] < c0)]
    log(f"split: train n={len(train)} (to {train['date'].max().date()}) | calibration n={len(cal)} "
        f"({cal['date'].min().date()}..{cal['date'].max().date()}) | test n={len(test)} "
        f"({test['date'].min().date()}..{test['date'].max().date()})")

    Xtr, ytr = xy(train)
    Xca, yca = xy(cal)
    Xte, yte = xy(test)
    prior = np.bincount(ytr, minlength=3) / len(ytr)
    model = sklearn_models(args.seed, skip_svm=False)[key]
    log(f"fitting {key} ...")
    model.fit(Xtr, ytr)
    p_cal_raw, p_te_raw = model.predict_proba(Xca), model.predict_proba(Xte)

    calibrator = LogisticRegression(C=1.0, max_iter=2000)
    calibrator.fit(logit_features(p_cal_raw), yca)
    p_te = calibrator.predict_proba(logit_features(p_te_raw))

    print(f"\n=== CALIBRATION QUALITY on the untouched test block ({key}) ===")
    print(pd.DataFrame({
        "raw": {"log_loss": log_loss(yte, p_te_raw, labels=[0, 1, 2]), "brier": brier(yte, p_te_raw),
                "ECE": ece(yte, p_te_raw)},
        "calibrated": {"log_loss": log_loss(yte, p_te, labels=[0, 1, 2]), "brier": brier(yte, p_te),
                       "ECE": ece(yte, p_te)},
        "prior_only": {"log_loss": log_loss(yte, np.tile(prior, (len(yte), 1)), labels=[0, 1, 2]),
                       "brier": brier(yte, np.tile(prior, (len(yte), 1))), "ECE": np.nan},
    }).round(4).to_string())
    print("(lower is better; 'prior_only' = always the TRAINING class frequencies, the honest reference. "
          "Uniform 1/3 would give log_loss 1.0986 / brier 0.6667 and is too easy a bar.)")

    for cls, nm in ((2, "BUY"), (0, "AVOID")):
        print(f"\nReliability of calibrated p_{nm.lower()} (5 quantile bins; the two columns should "
              f"match if calibrated):")
        print(reliability(yte, p_te[:, cls], cls).round(3).to_string())

    thr = args.thr
    if thr is None:  # set on the CALIBRATION block only (never on test): act on the strongest signals
        p_cal = calibrator.predict_proba(logit_features(p_cal_raw))
        thr = float(np.quantile(np.abs(score_of(p_cal)), 1 - args.coverage))
        log(f"auto threshold from calibration block: |score| >= {thr:.3f} "
            f"(~{args.coverage:.0%} of days get a BUY/AVOID call)")
    args.thr = thr
    sc = score_of(p_te)
    call = decide(sc, thr)
    print(f"\n=== DECISION RULE on test (|score| >= {thr:.3f} -> BUY/AVOID, else HOLD) ===")
    dist = pd.Series(call).map(dict(enumerate(CLASSES))).value_counts(normalize=True)
    print("calls made:", ", ".join(f"{k} {v:.1%}" for k, v in dist.items()))
    print(f"balanced accuracy {balanced_accuracy_score(yte, call):.3f} | macro-F1 "
          f"{f1_score(yte, call, average='macro'):.3f}  (chance: 0.333 / ~0.33)")
    for cls, nm in ((2, "BUY"), (0, "AVOID")):
        m = call == cls
        if m.any():
            right = (yte[m] == cls).mean()
            wrong = (yte[m] == (0 if cls == 2 else 2)).mean()
            print(f"  {nm} calls: n={m.sum()}  right direction {right:.1%}  opposite direction "
                  f"{wrong:.1%}  (base rates: {(yte == cls).mean():.1%} / "
                  f"{(yte == (0 if cls == 2 else 2)).mean():.1%})")
        else:
            print(f"  {nm} calls: none made")

    ART_DIR.mkdir(parents=True, exist_ok=True)
    path = ART_DIR / f"{args.model}.joblib"
    joblib.dump({"model": model, "calibrator": calibrator, "feature_cols": FEATURE_COLS,
                 "thr": args.thr, "trained_through": str(train["date"].max().date()),
                 "calibrated_on": f"{cal['date'].min().date()}..{cal['date'].max().date()}",
                 "name": key}, path)
    log(f"saved artifact -> {path}")
    print("\nNote: the model is fitted on data up to the calibration block only. Before a live "
          "deployment you would refit on all data and re-run the calibration.")


# --------------------------------------------------------------------------- predict
def features_for(ticker: str, as_of: str | None):
    df = load_stock(ticker)
    if df is None:
        raise SystemExit(f"No price file for {ticker}. Available: {', '.join(UNIVERSE)}")
    bench = load_benchmark()
    if bench is None:
        raise SystemExit("KSE-100 file missing (data/raw/KSE_100_index.csv).")
    sc = feature_scores(compute_raw(df, bench))[FEATURE_COLS]
    idx = sc.index if as_of is None else sc.index[sc.index <= pd.Timestamp(as_of)]
    if len(idx) == 0:
        raise SystemExit(f"No data on or before {as_of} for {ticker}")
    d = idx[-1]
    return d, sc.loc[d]


def recommend_one(art, ticker: str, as_of: str | None) -> dict:
    d, x = features_for(ticker, as_of)
    if x.isna().any():
        return {"ticker": ticker, "as_of": str(d.date()), "error": "insufficient history: missing "
                + ", ".join(x.index[x.isna()])}
    raw = art["model"].predict_proba(x.to_numpy(np.float32)[None, :])
    cal = art["calibrator"].predict_proba(logit_features(raw))
    sc = float(score_of(cal)[0])
    thr = art["thr"]
    stance = "bullish" if sc >= thr else "bearish" if sc <= -thr else "neutral"
    return {
        "ticker": ticker, "as_of": str(d.date()), "days_stale": (date.today() - d.date()).days,
        "model": art["name"], "trained_through": art["trained_through"],
        "raw_probs": dict(zip(CLASSES, raw[0].round(4).tolist(), strict=True)),
        "calibrated_probs": dict(zip(CLASSES, cal[0].round(4).tolist(), strict=True)),
        "score": round(sc, 4), "stance": stance,
        "recommendation": {"bullish": "BUY", "bearish": "AVOID", "neutral": "HOLD"}[stance],
        "confidence": round(float(confidence_of(cal)[0]), 4),
        "features": {k: round(float(v), 3) for k, v in x.items()},
    }


def cmd_predict(args) -> None:
    path = ART_DIR / f"{args.model}.joblib"
    if not path.exists():
        raise SystemExit(f"No artifact at {path}. Run: python -m scripts.predict_recommendation "
                         f"train --model {args.model}")
    art = joblib.load(path)
    tickers = UNIVERSE if args.all else [args.ticker]
    results = [recommend_one(art, t, args.as_of) for t in tickers]
    if args.json:
        print(json.dumps(results if args.all else results[0], indent=2))
        return
    if args.all:
        rows = [{"ticker": r["ticker"], "as_of": r["as_of"],
                 **({"error": r["error"]} if "error" in r else
                    {"p_avoid": r["calibrated_probs"]["AVOID"], "p_hold": r["calibrated_probs"]["HOLD"],
                     "p_buy": r["calibrated_probs"]["BUY"], "score": r["score"],
                     "recommend": r["recommendation"], "confidence": r["confidence"]})}
                for r in results]
        print(pd.DataFrame(rows).to_string(index=False))
        return
    r = results[0]
    if "error" in r:
        raise SystemExit(f"{r['ticker']}: {r['error']}")
    print(f"\n{r['ticker']}  |  as of {r['as_of']} ({r['days_stale']} days before today)  |  "
          f"{r['model']} (trained through {r['trained_through']})")
    print(f"  raw probabilities       : {r['raw_probs']}")
    print(f"  calibrated probabilities: {r['calibrated_probs']}")
    print(f"  score = p_buy - p_avoid : {r['score']:+.3f}   stance: {r['stance']}   "
          f"-> {r['recommendation']}   confidence {r['confidence']:.2f} (provisional)")
    print("  feature snapshot (oriented scores in [-1,1]; NOT attributions):")
    for k, v in sorted(r["features"].items(), key=lambda kv: -abs(kv[1]))[:6]:
        print(f"    {k:14s} {v:+.2f}")
    print("\nMeaning: estimated probability that this stock beats KSE-100 by a clear margin "
          "(BUY), lags it by a clear margin (AVOID) or neither (HOLD) over ~20 trading days. "
          "Decision support, not a forecast of price.")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--model", choices=MODEL_KEYS, default="random_forest")
    t.add_argument("--thr", type=float, default=None,
                   help="|score| threshold for BUY/AVOID (default: chosen on the calibration block)")
    t.add_argument("--coverage", type=float, default=0.30,
                   help="share of days that should get a BUY/AVOID call when --thr is not given")
    t.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("predict")
    p.add_argument("--model", choices=MODEL_KEYS, default="random_forest")
    p.add_argument("--ticker", default="HBL")
    p.add_argument("--all", action="store_true")
    p.add_argument("--as-of", default=None, help="YYYY-MM-DD (default: latest date in the file)")
    p.add_argument("--json", action="store_true")
    args = ap.parse_args()
    cmd_train(args) if args.cmd == "train" else cmd_predict(args)


if __name__ == "__main__":
    main()