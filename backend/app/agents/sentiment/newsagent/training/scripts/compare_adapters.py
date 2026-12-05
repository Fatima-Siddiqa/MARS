"""Paired comparison of two LoRA adapters on the human gold set.

    python -m app.agents.sentiment.newsagent.training.scripts.compare_adapters ^
        --old app\\agents\\sentiment\\newsagent\\training\\runs\\ft1\\adapter ^
        --new app\\agents\\sentiment\\newsagent\\training\\runs\\ft_filtered\\adapter

Both adapters score the same gold headlines with the same code; the result is each one's
accuracy and macro-F1 plus the paired bootstrap 95% interval of macro-F1(new) - macro-F1(old)
(2,000 resamples). Decision rule (docs/sentiment_completion_plan.md, change log): adopt the new
adapter only if the whole interval is above zero. Written to
docs/sentiment_evaluation/adapter_comparison.json and logged in experiments_log.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from app.agents.sentiment.newsagent.scorer_eval import (
    CLASSES,
    OUT_DIR,
    boot_diff,
    log_run,
    metrics,
)
from app.agents.sentiment.newsagent.training.scripts.finetune_finbert_labelled import (
    read_labels,
)

GOLD = Path(__file__).resolve().parents[1] / "data" / "gold.csv"
BASE = "ProsusAI/finbert"


def predict(adapter: str, texts: list[str]) -> list[str]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload().eval()
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            b = tok(texts[i:i + 64], padding=True, truncation=True, max_length=128,
                    return_tensors="pt")
            out += [id2label[int(j)] for j in model(**b).logits.argmax(-1)]
    assert set(out) <= set(CLASSES)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    a = ap.parse_args()
    gold = read_labels(GOLD)
    texts, y = [r["headline"] for r in gold], [r["label"] for r in gold]
    old, new = predict(a.old, texts), predict(a.new, texts)
    ci = boot_diff(y, new, old)
    res = {"old": a.old, "new": a.new, "n": len(y),
           "old_metrics": metrics(y, old), "new_metrics": metrics(y, new),
           "diff_new_minus_old_ci95": ci,
           "agreement_old_new": float(np.mean([p == q for p, q in zip(old, new, strict=True)])),
           "decision": "adopt new" if ci[0] > 0 else "keep old",
           "rule": "adopt only if the whole 95% interval of macro-F1(new - old) is above zero"}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "adapter_comparison.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    log_run("adapter_comparison", res)
    print(json.dumps({k: res[k] for k in ("diff_new_minus_old_ci95", "agreement_old_new",
                                          "decision")}, indent=2))
    for k in ("old_metrics", "new_metrics"):
        print(k, {m: round(res[k][m], 3) for m in ("accuracy", "macro_f1")})


if __name__ == "__main__":
    main()
