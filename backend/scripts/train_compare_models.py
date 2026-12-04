"""Train and compare ML / DL models for the Historical Price & Technical agent.

Place in backend/scripts/ and run from backend/:

    python -m scripts.train_compare_models                 # everything
    python -m scripts.train_compare_models --skip-dl       # sklearn + XGBoost only (fast)
    python -m scripts.train_compare_models --epochs 200 --patience 8 --seq-len 30
    (--epochs is only a ceiling; each deep model stops itself via early stopping)

Target (3 classes): 20-trading-day forward excess return over KSE-100, divided by trailing
volatility. AVOID (0) < -THR, HOLD (1) in between, BUY (2) > +THR.

Split (chronological, with purging so no label window crosses a boundary):
    train | val (12 months, used for early stopping + model selection) | test (last 12 months)
The test period is only used to report numbers; the "selected" model is chosen on VALIDATION.

Needs: scikit-learn, xgboost, torch (torch only for the deep-learning models).
"""
from __future__ import annotations

import argparse
import copy
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight

from app.agents.technical.features import FEATURE_COLS, compute_raw, feature_scores
from app.core.config import REPO_ROOT
from app.ingestion.prices import UNIVERSE, load_benchmark, load_stock

warnings.filterwarnings("ignore")

HORIZON = 20  # trading days ahead
THR = 0.5  # label threshold in units of trailing volatility (tune on label balance, not on test)
CLASSES = ["AVOID", "HOLD", "BUY"]
TRAIN_START = "2017-07-01"
OUT_DIR = REPO_ROOT / "data" / "processed" / "technical"
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# --------------------------------------------------------------------------- data
def build_panel(seq_len: int) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    log("STEP 1/5  Loading prices and building features + labels")
    bench = load_benchmark()
    frames, closes, per_ticker_X = [], {}, {}
    stocks = {}
    for t in UNIVERSE:
        df = load_stock(t)
        if df is None:
            log(f"  skip {t}: no file")
            continue
        stocks[t] = df
        closes[t] = df["Close"]
    if bench is None:
        log("  WARNING: KSE-100 file not found -> using equal-weight index of the loaded stocks "
            "as a PROXY benchmark. Put data/raw/KSE_100_index.csv in place for real results.")
        rets = pd.concat(closes, axis=1).sort_index().pct_change(fill_method=None).mean(axis=1)
        bench = (1 + rets.fillna(0)).cumprod() * 100

    for t, df in stocks.items():
        raw = compute_raw(df, bench)
        sc = feature_scores(raw)[FEATURE_COLS]
        per_ticker_X[t] = sc.fillna(0.0).to_numpy(np.float32)
        b = bench.reindex(df.index.union(bench.index)).ffill().reindex(df.index)
        c = df["Close"]
        fwd_stock = c.shift(-HORIZON) / c - 1
        fwd_bench = b.shift(-HORIZON) / b - 1
        vol = np.log(c / c.shift()).rolling(60).std() * np.sqrt(HORIZON)
        z = (fwd_stock - fwd_bench) / vol
        p = sc.copy()
        p["pos"] = np.arange(len(df))
        p["ticker"] = t
        p["z"] = z
        p["vol"] = vol  # 20-day volatility at the prediction date (for the conformal range in %)
        p["label_end"] = pd.Series(df.index, index=df.index).shift(-HORIZON)
        # keep only days where ALL 16 features exist (and, for the LSTM, for the whole window),
        # so every model trains/tests on exactly the same complete rows (no fillna(0) guessing)
        complete = sc.notna().all(axis=1).astype(int).rolling(max(seq_len, 1)).min() == 1
        p = p[(p.index >= TRAIN_START)].dropna(subset=["z", "label_end"])
        n_before = len(p)
        p = p[complete.reindex(p.index).fillna(False)]
        frames.append(p)
        log(f"  {t:7s} rows={len(df):5d}  labelled={n_before:5d}  "
            f"dropped (missing features)={n_before - len(p):4d}  kept={len(p):5d}")

    panel = pd.concat(frames).rename_axis("date").reset_index()
    panel["y"] = np.where(panel["z"] > THR, 2, np.where(panel["z"] < -THR, 0, 1))
    dist = panel["y"].value_counts(normalize=True).sort_index()
    log("  class balance: " + ", ".join(f"{CLASSES[k]}={v:.1%}" for k, v in dist.items()))
    return panel, per_ticker_X


def split(panel: pd.DataFrame):
    log("STEP 2/5  Chronological split with purging")
    last = panel["date"].max()
    test_start = last - pd.Timedelta(days=365)
    val_start = test_start - pd.Timedelta(days=365)
    # label windows must END before the next block starts (purge)
    test = panel[panel["date"] >= test_start]
    val = panel[(panel["date"] >= val_start) & (panel["label_end"] < test_start)]
    train = panel[(panel["date"] < val_start) & (panel["label_end"] < val_start)]
    for name, d in [("train", train), ("val", val), ("test", test)]:
        log(f"  {name:5s} {d['date'].min().date()} -> {d['date'].max().date()}  n={len(d)}")
    return train, val, test


def xy(d: pd.DataFrame):
    return d[FEATURE_COLS].fillna(0.0).to_numpy(np.float32), d["y"].to_numpy()


def sequences(d: pd.DataFrame, per_ticker_X: dict[str, np.ndarray], L: int) -> np.ndarray:
    out = np.empty((len(d), L, len(FEATURE_COLS)), np.float32)
    for i, (t, pos) in enumerate(zip(d["ticker"].to_numpy(), d["pos"].to_numpy(), strict=True)):
        out[i] = per_ticker_X[t][pos - L + 1: pos + 1]
    return out


# --------------------------------------------------------------------------- metrics
def metrics(y, pred, proba=None) -> dict:
    m = {
        "accuracy": accuracy_score(y, pred),
        "bal_acc": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, average="macro", zero_division=0),
        "recall": recall_score(y, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y, pred, average="weighted", zero_division=0),
        "log_loss": log_loss(y, proba, labels=[0, 1, 2]) if proba is not None else np.nan,
    }
    rc = recall_score(y, pred, average=None, labels=[0, 1, 2], zero_division=0)
    for k, r in zip(CLASSES, rc, strict=True):
        m[f"recall_{k}"] = r
    return m


def show(results: dict[str, dict], title: str) -> pd.DataFrame:
    df = pd.DataFrame(results).T
    print(f"\n=== {title} ===")
    print(df.round(3).to_string())
    return df


# --------------------------------------------------------------------------- sklearn / xgboost
def sklearn_models(seed: int, skip_svm: bool):
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=50, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed),
    }
    if not skip_svm:
        models["SVM (RBF)"] = make_pipeline(
            StandardScaler(),
            SVC(C=1.0, kernel="rbf", probability=True, class_weight="balanced",
                random_state=seed))
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=20, reg_lambda=5.0,
            objective="multi:softprob", eval_metric="mlogloss", n_jobs=-1,
            random_state=seed, verbosity=0)
    except ImportError:
        log("  xgboost not installed -> `pip install xgboost` to include it")
    return models


# --------------------------------------------------------------------------- deep learning
def run_deep(Xtr, ytr, Xva, yva, Xte, yte, args, seq_data):
    try:
        import torch
        from torch import nn
    except ImportError:
        log("  torch not installed -> `pip install torch` to include ANN/MLP/LSTM")
        return {}, {}
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"  device: {dev}")
    n_feat = Xtr.shape[1]

    class ANN(nn.Module):  # one hidden layer
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(n_feat, 32), nn.ReLU(), nn.Dropout(0.3),
                                     nn.Linear(32, 3))

        def forward(self, x):
            return self.net(x)

    class MLP(nn.Module):  # deeper, with batch-norm
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_feat, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(32, 3))

        def forward(self, x):
            return self.net(x)

    class LSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_feat, 32, num_layers=1, batch_first=True)
            self.drop = nn.Dropout(0.3)
            self.head = nn.Linear(32, 3)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(self.drop(out[:, -1]))

    cw = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=ytr)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=dev))

    def to_t(a, dtype=torch.float32):
        return torch.tensor(a, dtype=dtype, device=dev)

    def predict_proba(model, X, bs=2048):
        model.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(X), bs):
                outs.append(torch.softmax(model(X[i:i + bs]), dim=1).cpu().numpy())
        return np.concatenate(outs)

    def fit(name, model, tr, va, te):
        Xt, Xv, Xe = (to_t(a) for a in (tr, va, te))
        yt = to_t(ytr, torch.long)
        model.to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        best, best_state, bad = (np.inf, None, 0)
        n = len(Xt)
        log(f"  training {name}: up to {args.epochs} epochs, early-stop patience {args.patience}")
        for ep in range(1, args.epochs + 1):
            t_ep = time.time()
            model.train()
            perm = torch.randperm(n, device=dev)
            tot = 0.0
            for i in range(0, n, args.batch):
                idx = perm[i:i + args.batch]
                if len(idx) < 2:  # BatchNorm needs >1 sample
                    continue
                opt.zero_grad()
                loss = loss_fn(model(Xt[idx]), yt[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += loss.item() * len(idx)
            pv = predict_proba(model, Xv)
            vl = log_loss(yva, pv, labels=[0, 1, 2])
            va_acc = accuracy_score(yva, pv.argmax(1))
            va_f1 = f1_score(yva, pv.argmax(1), average="macro", zero_division=0)
            flag = ""
            if vl < best - 1e-4:
                best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
                flag = " *best"
            else:
                bad += 1
            print(f"    [{name}] epoch {ep:02d}/{args.epochs} | train_loss {tot / n:.4f} | "
                  f"val_loss {vl:.4f} | val_acc {va_acc:.3f} | val_macroF1 {va_f1:.3f} | "
                  f"{time.time() - t_ep:4.1f}s{flag}", flush=True)
            if bad >= args.patience:
                log(f"  early stopping {name} at epoch {ep} (best val_loss {best:.4f})")
                break
        model.load_state_dict(best_state)
        return predict_proba(model, Xv), predict_proba(model, Xe)

    val_res, test_res = {}, {}
    jobs = [("ANN (1 hidden layer)", ANN(), (Xtr, Xva, Xte)),
            ("MLP (deep)", MLP(), (Xtr, Xva, Xte))]
    if seq_data is not None:
        jobs.append((f"LSTM (seq={args.seq_len})", LSTM(), seq_data))
    for name, model, (a, b, c) in jobs:
        pv, pt = fit(name, model, a, b, c)
        val_res[name] = metrics(yva, pv.argmax(1), pv)
        test_res[name] = metrics(yte, pt.argmax(1), pt)
    return val_res, test_res


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=200,
                    help="MAXIMUM epochs (a ceiling). Early stopping decides the real number.")
    ap.add_argument("--patience", type=int, default=8,
                    help="stop after this many epochs without validation-loss improvement")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-dl", action="store_true")
    ap.add_argument("--skip-svm", action="store_true", help="SVM is the slowest sklearn model")
    args = ap.parse_args()

    panel, per_ticker_X = build_panel(args.seq_len)
    train, val, test = split(panel)
    Xtr, ytr = xy(train)
    Xva, yva = xy(val)
    Xte, yte = xy(test)

    val_res, test_res = {}, {}
    maj = np.bincount(ytr).argmax()
    for res, y in ((val_res, yva), (test_res, yte)):
        res["Baseline: majority class"] = metrics(y, np.full(len(y), maj))

    log("STEP 3/5  Training classical ML models")
    for i, (name, model) in enumerate(sklearn_models(args.seed, args.skip_svm).items(), 1):
        t = time.time()
        log(f"  [{i}] fitting {name} ...")
        model.fit(Xtr, ytr)
        for res, X, y in ((val_res, Xva, yva), (test_res, Xte, yte)):
            res[name] = metrics(y, model.predict(X), model.predict_proba(X))
        log(f"      done in {time.time() - t:.1f}s | val macro-F1 "
            f"{val_res[name]['f1_macro']:.3f} | val acc {val_res[name]['accuracy']:.3f}")

    if not args.skip_dl:
        log("STEP 4/5  Training deep-learning models (per-epoch logs below)")
        seq = None
        if args.seq_len > 1:
            seq = tuple(sequences(d, per_ticker_X, args.seq_len) for d in (train, val, test))
        v, t_ = run_deep(Xtr, ytr, Xva, yva, Xte, yte, args, seq)
        val_res.update(v)
        test_res.update(t_)
    else:
        log("STEP 4/5  Skipped deep learning (--skip-dl)")

    log("STEP 5/5  Results")
    vdf = show(val_res, "VALIDATION (used to choose the model)")
    tdf = show(test_res, "TEST (last 12 months, report only)")
    cand = vdf.drop(index="Baseline: majority class")
    best = cand["f1_macro"].idxmax()
    print(f"\nSelected on validation macro-F1: {best}")
    print(f"  test macro-F1 {tdf.loc[best, 'f1_macro']:.3f} vs majority-class baseline "
          f"{tdf.loc['Baseline: majority class', 'f1_macro']:.3f}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vdf.assign(split="val").to_csv(OUT_DIR / "model_comparison_val.csv")
    tdf.assign(split="test").to_csv(OUT_DIR / "model_comparison_test.csv")
    log(f"Saved CSVs to {OUT_DIR}")
    print("\nNote: one chronological split is a smoke test. Before trusting any ranking, "
          "repeat with walk-forward folds and bootstrap confidence intervals.")


if __name__ == "__main__":
    main()