"""Trained models: peer-relative scaling, Isolation Forest, and the manipulation classifier.

Artifacts live in data/processed/forensics (not committed). Every PSX company has its own models,
trained on all OTHER companies, and every model has a training cut-off date, so a historical
`as_of` request never uses a model that saw later data.
"""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from app.agents.forensics.features import ML_BANK, ML_CORP
from app.agents.forensics.simulate import SCHEMES, simulate
from app.core.config import REPO_ROOT

ARTIFACT_DIR = REPO_ROOT / "data" / "processed" / "forensics"
MODEL_PATH = ARTIFACT_DIR / "models.joblib"
REPORT_PATH = ARTIFACT_DIR / "evaluation_report.json"
VINTAGES = ["2024-12-31", "2025-12-31", "2026-09-30"]   # last = methodology data freeze
MIN_ROWS = {"corp": 60, "bank": 30}
SHRINK, CLIP, SEED = 10, 4.0, 0


def out_of_fold_ref(fit_score, d: pd.DataFrame, folds: int = 5) -> np.ndarray:
    """Sorted scores of real statements from models that did not train on that company. An
    in-sample reference would be too low and make far too many unseen companies look extreme."""
    out = []
    for tr, te in GroupKFold(min(folds, d["key"].nunique())).split(d, groups=d["key"]):
        out.append(fit_score(d.iloc[tr].reset_index(drop=True), d.iloc[te]))
    return np.sort(np.concatenate(out))


def rank_in(ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.searchsorted(ref, x, side="right") / (len(ref) + 1)     # never exactly 100%


class PeerScaler:
    """Robust z-score against the sector median, shrunk to the all-company median when the sector
    is small. Missing values become 0 (= typical)."""

    def __init__(self, cols: list[str]):
        self.cols = cols

    def fit(self, d: pd.DataFrame) -> "PeerScaler":
        x = d[self.cols]
        self.med = x.median()
        self.scale = (1.4826 * (x - self.med).abs().median()).clip(lower=1e-3)
        self.sector = {}
        for s, g in d.groupby("sector"):
            w = len(g) / (len(g) + SHRINK)
            self.sector[s] = (w * g[self.cols].median().fillna(self.med) + (1 - w) * self.med)
        return self

    def transform(self, d: pd.DataFrame) -> np.ndarray:
        centre = np.vstack([self.sector.get(s, self.med).to_numpy(float) for s in d["sector"]])
        z = (d[self.cols].to_numpy(float) - centre) / self.scale.to_numpy(float)
        return np.nan_to_num(np.clip(z, -CLIP, CLIP), nan=0.0)


class Anomaly:
    """Isolation Forest; percentile against out-of-fold scores of the other companies."""

    def __init__(self, cols: list[str]):
        self.scaler = PeerScaler(cols)

    def calibrate(self, d: pd.DataFrame) -> "Anomaly":
        cols = self.scaler.cols
        self.ref = out_of_fold_ref(lambda tr, te: Anomaly(cols).fit(tr).score(te), d)
        return self

    def fit(self, d: pd.DataFrame) -> "Anomaly":
        x = self.scaler.fit(d).transform(d)
        # 'available' counts differ a lot between companies: weight each company equally
        w = 1.0 / d.groupby("key")["key"].transform("size").to_numpy(float)
        self.forest = IsolationForest(n_estimators=200, max_samples=min(128, len(d)),
                                      random_state=SEED).fit(x, sample_weight=w)
        return self

    def score(self, d: pd.DataFrame) -> np.ndarray:
        return -self.forest.score_samples(self.scaler.transform(d))

    def percentile(self, d: pd.DataFrame) -> np.ndarray:
        return rank_in(self.ref, self.score(d))

    def drivers(self, row: pd.DataFrame, n: int = 3) -> list[dict]:
        """Features that make the row unusual: score drop when each is reset to the peer median."""
        x = self.scaler.transform(row)
        base = -self.forest.score_samples(x)[0]
        out = []
        for j, c in enumerate(self.scaler.cols):
            y = x.copy()
            y[0, j] = 0.0
            out.append({"feature": c, "z": round(float(x[0, j]), 2),
                        "effect": round(float(base + self.forest.score_samples(y)[0]), 4)})
        return [o for o in sorted(out, key=lambda o: -o["effect"]) if o["effect"] > 0][:n]


def make_classifier(kind: str):
    if kind == "logit":
        return LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced")
    if kind == "forest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt",
                                      class_weight="balanced_subsample", random_state=SEED)
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                          min_samples_leaf=20, l2_regularization=1.0,
                                          class_weight="balanced", early_stopping=False,
                                          random_state=SEED)


class Manipulation:
    """Classifier trained on simulated manipulation of real statements."""

    def __init__(self, kind: str, schemes: list[str] | None = None, seed: int = SEED):
        self.kind, self.schemes, self.seed = kind, schemes or SCHEMES, seed

    def fit(self, panel: pd.DataFrame) -> "Manipulation":
        sim = simulate(panel, self.schemes, self.seed)
        self.scaler = PeerScaler(ML_CORP).fit(panel)
        w = 1.0 / sim.groupby(["key", "y"])["key"].transform("size").to_numpy(float)
        self.clf = make_classifier(self.kind)
        self.clf.fit(self.scaler.transform(sim), sim["y"], sample_weight=w / w.mean())
        return self

    def calibrate(self, panel: pd.DataFrame) -> "Manipulation":
        """Reference = out-of-fold probabilities of unmodified peer statements."""
        def fit_score(tr, te):
            return Manipulation(self.kind, self.schemes, self.seed).fit(tr).prob(te)
        self.ref = out_of_fold_ref(fit_score, panel)
        return self

    def prob(self, d: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(self.scaler.transform(d))[:, 1]

    def percentile(self, d: pd.DataFrame) -> np.ndarray:
        return rank_in(self.ref, self.prob(d))


def fit_pair(tr: pd.DataFrame, cols: list[str], kind: str | None) -> dict:
    """Both calibrated models for one target company (`tr` must not contain it)."""
    with threadpool_limits(1):       # small data: one thread per fit, companies run in parallel
        return {"if": Anomaly(cols).fit(tr).calibrate(tr),
                "clf": Manipulation(kind).fit(tr).calibrate(tr) if kind else None,
                "n_train": len(tr), "n_companies": int(tr["key"].nunique())}


def fit_vintages(corp: pd.DataFrame, bank: pd.DataFrame, kind: str) -> dict:
    """{(vintage, psx ticker): {'if': Anomaly, 'clf': Manipulation | None, ...}}"""
    jobs = {}
    for v in VINTAGES:
        for panel, cols, k, name in ((corp, ML_CORP, kind, "corp"), (bank, ML_BANK, None, "bank")):
            seen = panel[panel["available"] <= pd.Timestamp(v)]
            for t in panel.loc[panel["country"] == "Pakistan", "key"].unique():
                tr = seen[seen["key"] != t].reset_index(drop=True)
                if len(tr) >= MIN_ROWS[name]:
                    jobs[(v, t)] = joblib.delayed(fit_pair)(tr, cols, k)
    fitted = joblib.Parallel(n_jobs=-2)(jobs.values())
    return dict(zip(jobs, fitted, strict=True))


REAL_MODEL_PATH = ARTIFACT_DIR / "real_fraud_model.joblib"
REAL_REPORT_PATH = ARTIFACT_DIR / "real_model_report.json"


class RealFraud:
    """Classifier trained on real (US, SEC-confirmed) fraud labels, scale-free ratios only."""

    def __init__(self, kind: str, cols: list[str]):
        self.kind, self.cols = kind, cols

    def fit(self, d: pd.DataFrame, label: str = "misstate") -> "RealFraud":
        self.scaler = PeerScaler(self.cols).fit(d)
        self.clf = make_classifier(self.kind)
        if self.kind == "forest":
            self.clf.set_params(n_jobs=-1)
        self.clf.fit(self.scaler.transform(d), d[label].to_numpy())
        return self

    def prob(self, d: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(self.scaler.transform(d))[:, 1]

    def drivers(self, row: pd.DataFrame, n: int = 3) -> list[dict]:
        """Ratios that push the score up most (coefficient x robust z); logistic models only."""
        if not hasattr(self.clf, "coef_"):
            return []
        z = self.scaler.transform(row)[0]
        parts = [{"feature": c, "z": round(float(v), 2), "effect": round(float(w * v), 3)}
                 for c, v, w in zip(self.cols, z, self.clf.coef_[0], strict=True)]
        return [p for p in sorted(parts, key=lambda p: -p["effect"]) if p["effect"] > 0][:n]


def save_real(model: "RealFraud | None", report: dict) -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    if model is not None:
        joblib.dump(model, REAL_MODEL_PATH, compress=3)
    elif REAL_MODEL_PATH.exists():
        REAL_MODEL_PATH.unlink()
    REAL_REPORT_PATH.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    load_real.cache_clear()
    load_real_report.cache_clear()


@lru_cache
def load_real():
    """Only loads the artifact written by our own training script (joblib files run code)."""
    try:
        return joblib.load(REAL_MODEL_PATH) if REAL_MODEL_PATH.exists() else None
    except Exception:  # noqa: BLE001
        return None


@lru_cache
def load_real_report() -> dict:
    try:
        return json.loads(REAL_REPORT_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save(models: dict, report: dict) -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, MODEL_PATH, compress=3)
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    load_models.cache_clear()
    load_report.cache_clear()


@lru_cache
def load_models() -> dict:
    """Only loads the artifact written by our own training script (joblib files run code)."""
    try:
        return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else {}
    except Exception:  # noqa: BLE001  corrupt or incompatible artifact -> rules only
        return {}


@lru_cache
def load_report() -> dict:
    try:
        return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def models_for(ticker: str, as_of: pd.Timestamp) -> tuple[str, dict] | None:
    usable = [v for v in VINTAGES if pd.Timestamp(v) <= as_of and (v, ticker) in load_models()]
    return (usable[-1], load_models()[(usable[-1], ticker)]) if usable else None
