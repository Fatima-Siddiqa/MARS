"""Conformal fair-value intervals for the app (docs/fundamentals_evaluation/phase2_results.md).

The radii and their measured coverage are written by the Phase 2 evaluation
(python -m app.agents.fundamentals.evaluation.phase2) from development-period data only. This
module only reads them; it never fits anything. The valuation model itself is unchanged.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache

from app.agents.fundamentals.valuation.train import MODEL_DIR

INTERVALS_PATH = MODEL_DIR / "conformal_intervals.json"


@lru_cache(maxsize=1)
def _load(mtime: float) -> dict:
    return json.loads(INTERVALS_PATH.read_text(encoding="utf-8"))


def load() -> dict | None:
    return _load(INTERVALS_PATH.stat().st_mtime) if INTERVALS_PATH.exists() else None


def fair_value_interval(value_per_share: float | None, sector: str | None,
                        cfg: dict | None = None) -> dict | None:
    """{level: (low, high, coverage, n)} around the model fair value per share, or None."""
    cfg = cfg if cfg is not None else load()
    if cfg is None or not value_per_share:
        return None
    out = {"method": cfg["method"], "calibrated_through": cfg["calibrated_through"],
           "levels": {}}
    for k, lv in cfg["fair_value"].items():
        r = lv["radius_log"]
        if r is None or not math.isfinite(r):
            continue
        out["levels"][k] = {"low": value_per_share * math.exp(-r),
                            "high": value_per_share * math.exp(r), "radius_log": r,
                            "coverage": lv["coverage"], "n": lv["n"]}
    sec = cfg.get("fair_value_by_sector", {}).get(sector or "")
    if sec:
        out["sector_check"] = sec
    out["excess_return"] = cfg.get("excess_return")
    return out if out["levels"] else None


def sentence(iv: dict, level: str = "90") -> str | None:
    lv = iv["levels"].get(level)
    if lv is None:
        return None
    return (f"Fair value PKR {lv['low']:,.2f}–{lv['high']:,.2f} ({level}% interval; historical "
            f"coverage {lv['coverage']:.1%} on {lv['n']} cases).")
