"""Scorer comparison on the human gold set (docs/sentiment_completion_plan.md, section 3).

    python -m app.agents.sentiment.newsagent.scorer_eval

S1 = production FinBERT + PSX LoRA scores stored in article_scores; S2 = target-aware LLM;
S3 = S2 with the company names masked. Gold labels are per (article, company). Metrics:
accuracy, macro-F1, and a 2,000-resample bootstrap 95% interval of macro-F1(S2) - macro-F1(S1).
Also split by headline date (before July 2024 = inside the LLM's training window). Every run is
appended to docs/sentiment_evaluation/experiments_log.csv.
"""

from __future__ import annotations

import csv
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from app.agents.sentiment.newsagent import config, llm_scorer
from app.agents.sentiment.newsagent.database import create_database
from app.core.config import REPO_ROOT

GOLD = Path(__file__).resolve().parent / "training" / "data" / "gold.csv"
OUT_DIR = REPO_ROOT / "docs" / "sentiment_evaluation"
LOG = OUT_DIR / "experiments_log.csv"
CLASSES = ("positive", "negative", "neutral")
FROM_LLM = {"YES": "positive", "NO": "negative", "UNKNOWN": "neutral", "INVALID": "neutral"}
N_BOOT, SEED = 2000, 0


def macro_f1(y, p) -> float:
    f = []
    for c in CLASSES:
        tp = sum(a == c and b == c for a, b in zip(y, p, strict=True))
        fp = sum(a != c and b == c for a, b in zip(y, p, strict=True))
        fn = sum(a == c and b != c for a, b in zip(y, p, strict=True))
        f.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f))


def metrics(y, p) -> dict:
    y, p = list(y), list(p)
    return {"n": len(y), "accuracy": float(np.mean([a == b for a, b in zip(y, p, strict=True)])),
            "macro_f1": macro_f1(y, p),
            "confusion": {t: {q: sum(a == t and b == q for a, b in zip(y, p, strict=True))
                              for q in CLASSES} for t in CLASSES}}


def boot_diff(y, a, b, n=N_BOOT, seed=SEED) -> list[float]:
    """95% bootstrap interval of macro_f1(a) - macro_f1(b)."""
    rng = np.random.default_rng(seed)
    y, a, b = np.array(y), np.array(a), np.array(b)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(macro_f1(y[i], a[i]) - macro_f1(y[i], b[i]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def _s1(conn, ids) -> dict:
    q = ("SELECT article_id, p_pos, p_neg, p_neu, model_version FROM article_scores "
         f"WHERE article_id IN ({','.join('?' * len(ids))})")
    out = {}
    for r in conn.execute(q, ids):
        probs = {"positive": r["p_pos"], "negative": r["p_neg"], "neutral": r["p_neu"]}
        out[r["article_id"]] = (max(probs, key=probs.get), r["model_version"])
    return out


def _dates(conn, ids) -> dict:
    q = f"SELECT id, effective_at FROM articles WHERE id IN ({','.join('?' * len(ids))})"
    return {r["id"]: r["effective_at"] for r in conn.execute(q, ids)}


def run() -> dict:
    gold = pd.read_csv(GOLD, encoding="utf-8-sig")
    conn = create_database(config.DB_PATH)
    try:
        ids = [int(i) for i in gold["article_id"]]
        s1, dates = _s1(conn, ids), _dates(conn, ids)
        # One gold row names two companies ("OGDCL,PPL") with one label for both: ask about
        # the first.
        heads = [(h, t.split(",")[0]) for h, t in zip(gold["headline"], gold["ticker"],
                                                       strict=True)]
        s2 = llm_scorer.asyncio.run(llm_scorer.score_pairs(heads, masked=False))
        s3 = llm_scorer.asyncio.run(llm_scorer.score_pairs(heads, masked=True))
    finally:
        conn.close()
    g = gold.assign(
        s1=[s1.get(int(i), (None, None))[0] for i in gold["article_id"]],
        s1_model=[s1.get(int(i), (None, None))[1] for i in gold["article_id"]],
        s2=[FROM_LLM[lab] for lab, _ in s2], s2_raw=[raw for _, raw in s2],
        s3=[FROM_LLM[lab] for lab, _ in s3], s3_raw=[raw for _, raw in s3],
        date=[dates.get(int(i)) for i in gold["article_id"]])
    g = g[g["s1"].notna()]
    res = {"model": llm_scorer.model_name(), "prompt_version": llm_scorer.PROMPT_VERSION,
           "n_gold": int(len(gold)), "n_scored_by_s1": int(len(g)),
           "s1_models": g["s1_model"].value_counts().to_dict(),
           "invalid_answers": {"s2": int(sum(lab == "INVALID" for lab, _ in s2)),
                               "s3": int(sum(lab == "INVALID" for lab, _ in s3))}}
    for name in ("s1", "s2", "s3"):
        res[name] = metrics(g["label"], g[name])
    res["diff_s2_minus_s1_ci95"] = boot_diff(g["label"], g["s2"], g["s1"])
    res["diff_s3_minus_s1_ci95"] = boot_diff(g["label"], g["s3"], g["s1"])
    res["agreement_s2_s3"] = float((g["s2"] == g["s3"]).mean())
    post = g["date"].fillna("") >= "2024-07-01"
    res["by_period"] = {
        label: {n: metrics(g.loc[m, "label"], g.loc[m, n]) for n in ("s1", "s2", "s3")}
        for label, m in (("before 2024-07 (inside LLM training window)", ~post),
                         ("2024-07 on (after LLM training cutoff)", post)) if m.sum()}
    res["decision"] = ("S2 primary" if res["diff_s2_minus_s1_ci95"][0] > 0
                       else "S1 stays primary")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    g.to_csv(OUT_DIR / "gold_predictions.csv", index=False)
    (OUT_DIR / "scorer_comparison.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    log_run("scorer_eval", res)
    return res


def log_run(phase: str, metrics_: dict, note: str = "") -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    with LOG.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp_utc", "phase", "git_commit", "metrics", "note"])
        w.writerow([datetime.now(UTC).isoformat(timespec="seconds"), phase, commit,
                    json.dumps(metrics_, default=str), note])


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: r[k] for k in ("model", "invalid_answers", "diff_s2_minus_s1_ci95",
                                        "agreement_s2_s3", "decision")}, indent=2))
    for n in ("s1", "s2", "s3"):
        print(n, {k: round(r[n][k], 3) for k in ("accuracy", "macro_f1")})
