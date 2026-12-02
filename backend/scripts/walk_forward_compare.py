"""Walk-forward comparison of ML / DL models with multiple seeds and bootstrap confidence intervals.

Save as backend/scripts/walk_forward_compare.py (next to train_compare_models.py) and run from backend/:

    python -m scripts.walk_forward_compare --skip-dl                 # quick: classical models only
    python -m scripts.walk_forward_compare                           # everything (ANN, MLP, LSTM too)
    python -m scripts.walk_forward_compare --folds 4 --seeds 3 --boot 1000
    python -m scripts.walk_forward_compare --with-svm                # SVM is slow (~100 s per fit)
    python -m scripts.walk_forward_compare --regimes my_regimes.csv  # columns: name,start,end

What it does
------------
1. Builds the same labelled panel as train_compare_models.py (all 10 stocks, complete features only).
2. Creates N chronological folds with 12-month test blocks, each preceded by a 12-month validation
   block and an expanding training window (purged so no label window crosses a boundary):
       fold k:  train (everything before val) | val (12m, DL early stopping) | test (12m)
3. Fits every model in every fold. Stochastic models (random forest, XGBoost, ANN, MLP, LSTM and
   the random baseline) are repeated for --seeds seeds.
4. Pools the out-of-sample test predictions of all folds and reports
      - per-fold balanced accuracy / macro-F1 (mean over seeds)
      - pooled metrics with 95% moving-block-bootstrap CIs (blocks of --block trading dates, so
        the 10 stocks sharing a date and overlapping 20-day labels are resampled together)
      - paired differences vs. a random-guess baseline and vs. a reference model
      - results sliced by market regime (default proxy: KSE-100 above/below its own 200-day SMA,
        which uses only information available on that day; replace with macro regimes via --regimes)

Additions in this version (steps agreed after review of the first results)
----------------------------------------------------------------------
A. PRIOR-ONLY reference. The old 'uniform 1/3' log-loss bar (1.0986) is too easy: always predicting
   the training class frequencies already scores ~1.02. Every model's log-loss and Brier score are now
   compared with prior-only, with a paired block-bootstrap CI on the difference.
B. CALIBRATION / DECISION-RULE ABLATION inside every walk-forward fold. For Random Forest and Logistic
   Regression the rule  score = p_buy - p_avoid,  call if |score| >= thr  (thr = (1-coverage) quantile of
   |score| on the calibration block) is run on (1) RAW probabilities, (2) probabilities calibrated on the
   validation block, (3) probabilities calibrated on an OLDER block (model refitted without it).
   This separates 'the calibrator hurt' from 'the AVOID side does not generalise'.
C. CONTINUOUS TARGET. Random-forest and ridge regressors on z winsorised at +-3 (fixed thresholds over
   time, no per-day cut-offs), evaluated with the same decision rule and with the information
   coefficient (IC). A random-score baseline gives the chance level of every decision statistic.
IC note: with 10 stocks and 20-day overlapping labels there are only ~n_dates/20 independent dates,
so the effective standard error is printed next to the mean IC.

Selection discipline: classical models are fitted on the training block only; the validation block
is used only for early stopping of the deep models. Nothing is tuned on the test blocks.
"""
from __future__ import annotations

import argparse
import copy
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from app.ingestion.prices import load_benchmark
from scripts.train_compare_models import (
    CLASSES,
    FEATURE_COLS,
    OUT_DIR,
    build_panel,
    log,
    sequences,
    sklearn_models,
    xy,
)

try:
    import torch
    from torch import nn

    HAVE_TORCH = True
except ImportError:  # deep models are skipped
    HAVE_TORCH = False

warnings.filterwarnings("ignore")

RANDOM_NAME = "Random (train class priors)"
MAJORITY_NAME = "Majority class"
PRIOR_NAME = "Prior-only (train class freq)"
DETERMINISTIC = {"Logistic Regression", "SVM (RBF)", MAJORITY_NAME, PRIOR_NAME}
SHORT = {"Random Forest": "RF", "Logistic Regression": "LR"}
RF_REG, RIDGE_REG, RAND_SCORE = "RF regressor (z)", "Ridge (z)", "Random score"


# --------------------------------------------------------------------------- fast metrics
def cm_metrics(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """(balanced accuracy, macro-F1) from a 3x3 confusion matrix; fast enough for bootstrapping."""
    cm = np.bincount(y * 3 + p, minlength=9).reshape(3, 3).astype(float)
    tp = np.diag(cm)
    rec = tp / np.maximum(cm.sum(1), 1)
    prec = tp / np.maximum(cm.sum(0), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    return float(rec.mean()), float(f1.mean())


# --------------------------------------------------------------------------- folds
def make_folds(panel: pd.DataFrame, n_folds: int, min_train: int):
    last = panel["date"].max()
    day = pd.Timedelta(days=365)
    folds = []
    for k in range(n_folds):  # k = 0 is the most recent fold
        s = last - day * (k + 1)  # test start
        e = last + pd.Timedelta(days=1) if k == 0 else last - day * k  # test end (exclusive)
        v0 = s - day  # validation start
        te = panel[(panel["date"] >= s) & (panel["date"] < e)]
        va = panel[(panel["date"] >= v0) & (panel["date"] < s) & (panel["label_end"] < s)]
        tr = panel[(panel["date"] < v0) & (panel["label_end"] < v0)]
        if len(tr) < min_train:
            log(f"  skipping fold {k + 1} (only {len(tr)} training rows, need {min_train})")
            continue
        label = f"{s.date()}..{(e - pd.Timedelta(days=1)).date()}"
        folds.append((label, tr, va, te, v0))
    return folds[::-1]  # chronological order


# --------------------------------------------------------------------------- regimes
def regime_labels(dates: pd.Series, regimes_csv: str | None) -> pd.Series:
    if regimes_csv:
        r = pd.read_csv(regimes_csv, parse_dates=["start", "end"])
        out = pd.Series("other", index=dates.index)
        for _, row in r.iterrows():
            out[(dates >= row["start"]) & (dates <= row["end"])] = row["name"]
        return out
    bench = load_benchmark()
    if bench is None:
        return pd.Series("all", index=dates.index)
    trend = np.where(bench > bench.rolling(200).mean(), "KSE uptrend (>200d SMA)",
                     "KSE downtrend (<200d SMA)")
    trend = pd.Series(trend, index=bench.index).where(bench.rolling(200).mean().notna(), "unknown")
    return trend.reindex(dates.to_numpy(), method="ffill").set_axis(dates.index)


# --------------------------------------------------------------------------- deep models
if HAVE_TORCH:

    def make_net(kind: str, n_feat: int) -> "nn.Module":
        if kind == "ANN":
            return nn.Sequential(nn.Linear(n_feat, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 3))
        if kind == "MLP":
            return nn.Sequential(
                nn.Linear(n_feat, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(32, 3))

        class LSTM(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(n_feat, 32, num_layers=1, batch_first=True)
                self.drop = nn.Dropout(0.3)
                self.head = nn.Linear(32, 3)

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.head(self.drop(out[:, -1]))

        return LSTM()

    def fit_predict_deep(kind, Xtr, ytr, Xva, yva, Xte, seed, args, tag):
        torch.manual_seed(seed)
        np.random.seed(seed)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = make_net(kind, Xtr.shape[-1]).to(dev)
        cw = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=ytr)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=dev))
        Xt = torch.tensor(Xtr, dtype=torch.float32, device=dev)
        yt = torch.tensor(ytr, dtype=torch.long, device=dev)
        Xv = torch.tensor(Xva, dtype=torch.float32, device=dev)
        Xe = torch.tensor(Xte, dtype=torch.float32, device=dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

        def proba(X, bs=2048):
            model.eval()
            with torch.no_grad():
                return np.concatenate([torch.softmax(model(X[i:i + bs]), 1).cpu().numpy()
                                       for i in range(0, len(X), bs)])

        best, best_ep, best_state, bad, n = np.inf, 0, None, 0, len(Xt)
        ep = 0
        for ep in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(n, device=dev)
            tot = 0.0
            for i in range(0, n, args.batch):
                idx = perm[i:i + args.batch]
                if len(idx) < 2:
                    continue
                opt.zero_grad()
                loss = loss_fn(model(Xt[idx]), yt[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += loss.item() * len(idx)
            vl = log_loss(yva, proba(Xv), labels=[0, 1, 2])
            if args.verbose:
                print(f"      [{tag}] epoch {ep:03d} | train_loss {tot / n:.4f} | val_loss {vl:.4f}",
                      flush=True)
            if vl < best - 1e-4:
                best, best_ep, best_state, bad = vl, ep, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= args.patience:
                    break
        model.load_state_dict(best_state)
        return proba(Xe), ep, best_ep, best


# --------------------------------------------------------------------------- bootstrap
def block_bootstrap(y, preds, dates, B, block, rng):
    """Moving-block bootstrap over trading dates. Returns {model: (B,2) array of mean-over-seeds
    (balanced accuracy, macro-F1)}; every model sees the SAME resamples, so differences are paired."""
    order = np.argsort(dates, kind="stable")
    _, start = np.unique(dates[order], return_index=True)
    groups = np.split(order, start[1:])
    n_dates = len(groups)
    n_blocks = int(np.ceil(n_dates / block))
    res = {m: np.empty((B, 2)) for m in preds}
    for b in range(B):
        starts = rng.integers(0, max(n_dates - block, 1), size=n_blocks)
        didx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n_dates]
        idx = np.concatenate([groups[j] for j in didx])
        yb = y[idx]
        for m, plist in preds.items():
            res[m][b] = np.mean([cm_metrics(yb, p[idx]) for p in plist], axis=0)
    return res


def ci(a, lo=2.5, hi=97.5):
    return np.percentile(a, lo), np.percentile(a, hi)



# --------------------------------------------------------------------------- calibration / decision helpers
def logit_feats(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, 1e-6, 1.0))


def calibrate(p_cal: np.ndarray, y_cal: np.ndarray, p_te: np.ndarray):
    """Multinomial logistic regression on log(raw probabilities), fitted on the calibration block only.
    Returns (calibrated probs of the calibration block, calibrated probs of the test block)."""
    cal = LogisticRegression(C=1.0, max_iter=2000).fit(logit_feats(p_cal), y_cal)
    return cal.predict_proba(logit_feats(p_cal)), cal.predict_proba(logit_feats(p_te))


def score_of(p: np.ndarray) -> np.ndarray:
    return p[:, 2] - p[:, 0]


def decide(score: np.ndarray, thr: float) -> np.ndarray:
    return np.where(score >= thr, 2, np.where(score <= -thr, 0, 1))


def resample_index_list(dates, B, block, rng):
    """Moving-block bootstrap indices over trading dates, built once and reused so that every
    comparison below is paired on the same resamples."""
    order = np.argsort(dates, kind="stable")
    _, start = np.unique(dates[order], return_index=True)
    groups = np.split(order, start[1:])
    n_dates = len(groups)
    n_blocks = int(np.ceil(n_dates / block))
    out = []
    for _ in range(B):
        starts = rng.integers(0, max(n_dates - block, 1), size=n_blocks)
        didx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n_dates]
        out.append(np.concatenate([groups[j] for j in didx]).astype(np.int32))
    return out


def boot_mean_diff(a: np.ndarray, ref: np.ndarray, res) -> tuple[float, float]:
    d = a - ref
    m = np.array([d[i].mean() for i in res])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def verdict(lo: float, hi: float, lower_is_better: bool = True) -> str:
    if lower_is_better:
        return "BETTER" if hi < 0 else ("worse" if lo > 0 else "no diff")
    return "BETTER" if lo > 0 else ("worse" if hi < 0 else "no diff")


def date_ic(score, z, dates) -> pd.Series:
    """Per-date Spearman correlation between score and winsorised z (dates with >= 6 stocks)."""
    df = pd.DataFrame({"d": dates, "s": score, "z": z})
    df = df[df.groupby("d")["s"].transform("size") >= 6]
    r = df.groupby("d")[["s", "z"]].rank()
    df["rs"], df["rz"] = r["s"], r["z"]
    return df.groupby("d")[["rs", "rz"]].apply(lambda g: g["rs"].corr(g["rz"])).dropna()


def spread_stat(call: np.ndarray, z: np.ndarray) -> float:
    b, a = z[call == 2], z[call == 0]
    return float(b.mean() - a.mean()) if len(b) and len(a) else np.nan


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--block", type=int, default=20, help="bootstrap block length in trading dates")
    ap.add_argument("--epochs", type=int, default=200, help="MAX epochs; early stopping decides")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=30)
    ap.add_argument("--min-train", type=int, default=3000)
    ap.add_argument("--reference", default="Logistic Regression")
    ap.add_argument("--regimes", default=None, help="CSV with columns name,start,end")
    ap.add_argument("--coverage", type=float, default=0.30,
                    help="share of days that should get a BUY/AVOID call (threshold set on the calibration block)")
    ap.add_argument("--calib-models", default="Random Forest,Logistic Regression",
                    help="comma-separated classical models for the calibration / decision-rule ablation")
    ap.add_argument("--skip-reg", action="store_true", help="skip the continuous-target regressors")
    ap.add_argument("--skip-dl", action="store_true")
    ap.add_argument("--with-svm", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="print every epoch of every deep fit")
    args = ap.parse_args()

    use_dl = not args.skip_dl and HAVE_TORCH
    if not args.skip_dl and not HAVE_TORCH:
        log("torch not installed -> deep models skipped (pip install torch)")

    panel, per_ticker_X = build_panel(args.seq_len)
    log("STEP 2  Building walk-forward folds")
    folds = make_folds(panel, args.folds, args.min_train)
    for i, (label, tr, va, te, _v0) in enumerate(folds, 1):
        log(f"  fold {i}: test {label}  | train n={len(tr)} (to {tr['date'].max().date()}) "
            f"| val n={len(va)} | test n={len(te)}")

    store: dict[str, dict[int, list]] = {}  # model -> seed -> [pred per fold]
    store_p: dict[str, dict[int, list]] = {}  # probabilities, for log loss
    y_parts, date_parts, fold_ids, z_parts = [], [], [], []
    S: dict[str, dict[int, list]] = {}   # decision scores per fold
    C: dict[str, dict[int, list]] = {}   # BUY/HOLD/AVOID calls per fold
    PV: dict[str, dict[int, list]] = {}  # calibrated probability variants per fold
    calib_set = {s.strip() for s in args.calib_models.split(",") if s.strip()}

    def register(name, seed, s_va, s_te):
        thr = float(np.quantile(np.abs(s_va), 1 - args.coverage))  # set on the calibration block
        S.setdefault(name, {}).setdefault(seed, []).append(s_te)
        C.setdefault(name, {}).setdefault(seed, []).append(decide(s_te, thr))

    def keep_pv(name, seed, p):
        PV.setdefault(name, {}).setdefault(seed, []).append(p)

    def keep(name, seed, proba):
        store.setdefault(name, {}).setdefault(seed, []).append(proba.argmax(1))
        store_p.setdefault(name, {}).setdefault(seed, []).append(proba)

    for fi, (label, tr, va, te, v0) in enumerate(folds, 1):
        log(f"STEP 3  Fold {fi}/{len(folds)}  (test {label})")
        Xtr, ytr = xy(tr)
        Xva, yva = xy(va)
        Xte, yte = xy(te)
        y_parts.append(yte)
        z_parts.append(np.clip(te["z"].to_numpy(), -3, 3))
        ztr = np.clip(tr["z"].to_numpy(), -3, 3)
        cut = v0 - pd.Timedelta(days=365)  # older calibration block taken from the END of the training window
        older_tr = tr[(tr["date"] < cut) & (tr["label_end"] < cut)]
        older_cal = tr[tr["date"] >= cut]
        Xa, ya = xy(older_tr)
        Xb, yb = xy(older_cal)
        date_parts.append(te["date"].to_numpy())
        fold_ids.append(np.full(len(te), fi))
        prior = np.bincount(ytr, minlength=3) / len(ytr)
        maj = np.eye(3)[np.full(len(yte), prior.argmax())]
        keep(MAJORITY_NAME, 0, maj)
        keep(PRIOR_NAME, 0, np.tile(prior, (len(yte), 1)))
        seq = None
        if use_dl:
            seq = tuple(sequences(d, per_ticker_X, args.seq_len) for d in (tr, va, te))

        for seed in range(args.seeds):
            rng = np.random.default_rng(1000 + seed)
            keep(RANDOM_NAME, seed, np.eye(3)[rng.choice(3, size=len(yte), p=prior)])
            for name, model in sklearn_models(seed, not args.with_svm).items():
                if name in DETERMINISTIC and seed > 0:
                    continue
                t = time.time()
                model.fit(Xtr, ytr)
                keep(name, seed, model.predict_proba(Xte))
                b, f = cm_metrics(yte, store[name][seed][-1])
                log(f"    seed {seed} {name:20s} {time.time() - t:5.1f}s | test bal_acc {b:.3f} "
                    f"macroF1 {f:.3f}")
                if name in calib_set:
                    sh = SHORT.get(name, name)
                    p_te_raw = store_p[name][seed][-1]
                    p_va_raw = model.predict_proba(Xva)
                    register(f"{sh} | raw", seed, score_of(p_va_raw), score_of(p_te_raw))
                    pc_va, pc_te = calibrate(p_va_raw, yva, p_te_raw)  # block A: validation block
                    register(f"{sh} | cal(val)", seed, score_of(pc_va), score_of(pc_te))
                    keep_pv(f"{sh} | cal(val)", seed, pc_te)
                    if len(older_tr) >= 1500 and len(older_cal) >= 500:  # block B: older block
                        m2 = sklearn_models(seed, True)[name]
                        m2.fit(Xa, ya)
                        pb_cal, pb_te = m2.predict_proba(Xb), m2.predict_proba(Xte)
                        pbc_cal, pbc_te = calibrate(pb_cal, yb, pb_te)
                        register(f"{sh} | cal(older)", seed, score_of(pbc_cal), score_of(pbc_te))
                        keep_pv(f"{sh} | cal(older)", seed, pbc_te)
            if not args.skip_reg:
                regs = {RF_REG: RandomForestRegressor(n_estimators=300, min_samples_leaf=100,
                                                      max_features="sqrt", n_jobs=-1, random_state=seed),
                        RIDGE_REG: make_pipeline(StandardScaler(), Ridge(alpha=100.0))}
                for rname, reg in regs.items():
                    if rname == RIDGE_REG and seed > 0:
                        continue
                    reg.fit(Xtr, ztr)
                    register(rname, seed, reg.predict(Xva), reg.predict(Xte))
                rr = np.random.default_rng(5000 + seed)
                register(RAND_SCORE, seed, rr.normal(size=len(yva)), rr.normal(size=len(yte)))
            if use_dl:
                jobs = [("ANN (1 hidden layer)", "ANN", (Xtr, Xva, Xte)),
                        ("MLP (deep)", "MLP", (Xtr, Xva, Xte)),
                        (f"LSTM (seq={args.seq_len})", "LSTM", seq)]
                for name, kind, (a, b_, c) in jobs:
                    t = time.time()
                    pte, ep, best_ep, bvl = fit_predict_deep(
                        kind, a, ytr, b_, yva, c, seed, args, f"{kind} f{fi} s{seed}")
                    keep(name, seed, pte)
                    bb, ff = cm_metrics(yte, pte.argmax(1))
                    log(f"    seed {seed} {name:20s} {time.time() - t:5.1f}s | stopped ep {ep} "
                        f"(best {best_ep}, val_loss {bvl:.4f}) | test bal_acc {bb:.3f} macroF1 {ff:.3f}")

    # ------------------------------------------------------------------ assemble pooled results
    log("STEP 4  Pooling out-of-sample predictions and bootstrapping")
    y = np.concatenate(y_parts)
    dates = np.concatenate(date_parts)
    fold_id = np.concatenate(fold_ids)
    preds = {m: [np.concatenate(store[m][s]) for s in sorted(store[m])] for m in store}
    probs = {m: [np.concatenate(store_p[m][s]) for s in sorted(store_p[m])] for m in store_p}
    names = list(preds)

    # per-fold table
    rows_b, rows_f = {}, {}
    for m in names:
        rb, rf = [], []
        for fi in range(1, len(folds) + 1):
            mask = fold_id == fi
            v = np.mean([cm_metrics(y[mask], p[mask]) for p in preds[m]], axis=0)
            rb.append(v[0])
            rf.append(v[1])
        rows_b[m], rows_f[m] = rb + [np.mean(rb)], rf + [np.mean(rf)]
    cols = [f"fold{i}" for i in range(1, len(folds) + 1)] + ["mean"]
    fold_bal = pd.DataFrame(rows_b, index=cols).T
    fold_f1 = pd.DataFrame(rows_f, index=cols).T
    print("\n=== PER-FOLD balanced accuracy (chance = 0.333; mean over seeds) ===")
    for i, (label, *_rest) in enumerate(folds, 1):
        print(f"  fold{i} = test {label}")
    print(fold_bal.round(3).to_string())
    print("\n=== PER-FOLD macro-F1 (mean over seeds) ===")
    print(fold_f1.round(3).to_string())

    # bootstrap
    rng = np.random.default_rng(42)
    boot = block_bootstrap(y, preds, dates, args.boot, args.block, rng)
    ref = args.reference if args.reference in boot else names[0]
    rows = []
    for m in names:
        pts = np.array([cm_metrics(y, p) for p in preds[m]])
        seed_std = pts.std(0) if len(pts) > 1 else np.zeros(2)
        b_lo, b_hi = ci(boot[m][:, 0])
        f_lo, f_hi = ci(boot[m][:, 1])
        d_rand = boot[m] - boot[RANDOM_NAME]
        d_ref = boot[m] - boot[ref]
        dr_lo, dr_hi = ci(d_rand[:, 0])
        df_lo, df_hi = ci(d_ref[:, 0])
        ll = (np.nan if m in (RANDOM_NAME, MAJORITY_NAME)  # hard 0/1 'probabilities': not meaningful
              else np.mean([log_loss(y, p, labels=[0, 1, 2]) for p in probs[m]]))
        rows.append({
            "model": m, "seeds": len(pts),
            "bal_acc": pts[:, 0].mean(), "bal_acc_CI95": f"[{b_lo:.3f}, {b_hi:.3f}]",
            "seed_std": seed_std[0],
            "macroF1": pts[:, 1].mean(), "macroF1_CI95": f"[{f_lo:.3f}, {f_hi:.3f}]",
            "log_loss": ll,
            "d_vs_random": f"[{dr_lo:+.3f}, {dr_hi:+.3f}]",
            "beats_random": "YES" if dr_lo > 0 else ("worse" if dr_hi < 0 else "no"),
            f"d_vs_{ref.split()[0]}": f"[{df_lo:+.3f}, {df_hi:+.3f}]",
            "beats_ref": "YES" if df_lo > 0 else ("worse" if df_hi < 0 else "no"),
        })
    pooled = pd.DataFrame(rows).set_index("model")
    print(f"\n=== POOLED OUT-OF-SAMPLE (n={len(y)} rows, {len(folds)} folds, "
          f"{args.boot} block-bootstrap draws, block={args.block} dates) ===")
    print("d_vs_* = paired difference in balanced accuracy with 95% CI. "
          "'YES' means the CI is entirely above 0.")
    print(pooled.round(3).to_string())

    # regimes
    reg_df = pd.DataFrame({"date": pd.to_datetime(dates)})
    reg = regime_labels(reg_df["date"], args.regimes).to_numpy()
    reg_rows = {}
    for r in pd.unique(reg):
        mask = reg == r
        if mask.sum() < 300:
            continue
        reg_rows[f"{r} (n={mask.sum()})"] = {
            m: np.mean([cm_metrics(y[mask], p[mask])[0] for p in preds[m]]) for m in names}
    by_reg = pd.DataFrame(reg_rows)
    print("\n=== BALANCED ACCURACY BY REGIME (pooled test rows; noisy, no CIs) ===")
    print(by_reg.round(3).to_string())


    # ------------------------------------------------------------------ A. probability quality vs PRIOR-ONLY
    z = np.concatenate(z_parts)
    res = resample_index_list(dates, args.boot, args.block, np.random.default_rng(7))
    n = len(y)

    def pool(d):  # keep only variants that exist in every fold
        return {m: [np.concatenate(v[s]) for s in sorted(v)] for m, v in d.items()
                if all(len(v[s]) == len(folds) for s in v)}

    pv = pool(PV)
    prob_sets = {m: p for m, p in probs.items() if m not in (RANDOM_NAME, MAJORITY_NAME)}
    prob_sets.update(pv)
    idx = np.arange(n)

    def row_ll(plist):
        return np.mean([-np.log(np.clip(p[idx, y], 1e-12, 1.0)) for p in plist], axis=0)

    def row_br(plist):
        oh = np.eye(3)[y]
        return np.mean([((p - oh) ** 2).sum(1) for p in plist], axis=0)

    ll_ref, br_ref = row_ll(prob_sets[PRIOR_NAME]), row_br(prob_sets[PRIOR_NAME])
    prow = []
    for m, plist in prob_sets.items():
        ll_m, br_m = row_ll(plist), row_br(plist)
        l_lo, l_hi = boot_mean_diff(ll_m, ll_ref, res)
        b_lo, b_hi = boot_mean_diff(br_m, br_ref, res)
        prow.append({"model": m, "log_loss": ll_m.mean(), "d_ll_vs_prior": f"[{l_lo:+.3f}, {l_hi:+.3f}]",
                     "ll_verdict": "(reference)" if m == PRIOR_NAME else verdict(l_lo, l_hi),
                     "brier": br_m.mean(), "d_brier_vs_prior": f"[{b_lo:+.3f}, {b_hi:+.3f}]",
                     "brier_verdict": "(reference)" if m == PRIOR_NAME else verdict(b_lo, b_hi)})
    prob_q = pd.DataFrame(prow).set_index("model")
    print(f"\n=== PROBABILITY QUALITY vs PRIOR-ONLY (pooled out-of-sample, n={n}) ===")
    print(f"prior-only log-loss = {ll_ref.mean():.4f}  (uniform 1/3 would be {np.log(3):.4f}; "
          f"d_* = model minus prior-only, negative = better; 95% paired block-bootstrap CI)")
    print(prob_q.round(4).to_string())

    # ------------------------------------------------------------------ B/C. decision-rule ablation + IC
    base_buy, base_avoid = float((y == 2).mean()), float((y == 0).mean())
    sc_pool, call_pool = pool(S), pool(C)
    drow = []
    for m in sc_pool:
        calls = call_pool[m]
        st = []
        for c in calls:
            nb, na = int((c == 2).sum()), int((c == 0).sum())
            st.append([nb, (y[c == 2] == 2).mean() if nb else np.nan, (y[c == 2] == 0).mean() if nb else np.nan,
                       na, (y[c == 0] == 0).mean() if na else np.nan, (y[c == 0] == 2).mean() if na else np.nan,
                       cm_metrics(y, c)[0], spread_stat(c, z)])
        st = np.nanmean(np.array(st, float), axis=0)
        sp = np.array([[spread_stat(c[i], z[i]) for c in calls] for i in res])
        sp = np.nanmean(sp, axis=1)
        s_lo, s_hi = (np.nanpercentile(sp, 2.5), np.nanpercentile(sp, 97.5)) if np.isfinite(sp).any() \
            else (np.nan, np.nan)
        ics = date_ic(np.mean(sc_pool[m], axis=0), z, dates)
        se = ics.std() / np.sqrt(max(len(ics) / args.block, 1))
        drow.append({"variant": m, "n_BUY": st[0], "BUY_hit": st[1], "BUY_opp": st[2], "n_AVOID": st[3],
                     "AVOID_hit": st[4], "AVOID_opp": st[5], "bal_acc": st[6],
                     "spread(BUY-AVOID z)": st[7], "spread_CI95": f"[{s_lo:+.2f}, {s_hi:+.2f}]",
                     "IC": ics.mean(), "IC_se_eff": se, "IC_t": ics.mean() / se if se > 0 else np.nan})
    dec = pd.DataFrame(drow).set_index("variant")
    print(f"\n=== DECISION RULE ABLATION (coverage target {args.coverage:.0%}; threshold set on each fold's "
          f"calibration block) ===")
    print(f"base rates in the pooled test rows: BUY-class {base_buy:.1%}, AVOID-class {base_avoid:.1%}. "
          f"A useful call has hit > base rate and opp < the opposite base rate.")
    print("spread = mean winsorised z of BUY calls minus mean z of AVOID calls (should be > 0; the CI is a "
          "block bootstrap). IC = mean per-date Spearman(score, z); IC_t uses the effective sample "
          "(dates/20). 'Random score' shows chance.")
    print(dec.round(3).to_string())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fold_bal.to_csv(OUT_DIR / "wf_per_fold_bal_acc.csv")
    fold_f1.to_csv(OUT_DIR / "wf_per_fold_macro_f1.csv")
    pooled.to_csv(OUT_DIR / "wf_pooled_ci.csv")
    prob_q.to_csv(OUT_DIR / "wf_prob_quality.csv")
    dec.to_csv(OUT_DIR / "wf_decision_rules.csv")
    by_reg.to_csv(OUT_DIR / "wf_by_regime.csv")
    log(f"Saved wf_*.csv to {OUT_DIR}")
    print("\nHow to read this: keep a model only if (1) beats_random is YES, (2) it is above chance in most "
          "folds and both regimes, (3) its log-loss is BETTER than prior-only, and (4) its BUY/AVOID calls "
          "show hit rates above the base rates and a positive spread whose CI excludes 0. If nothing "
          "clears (3) and (4), report that and describe the technical agent as a weak input.")

if __name__ == "__main__":
    main()