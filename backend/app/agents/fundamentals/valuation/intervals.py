"""Conformal intervals for the app (docs/fundamentals_evaluation/phase2_results.md and
final_results.md).

Radii, reference cases and measured coverage are written by
`python -m app.agents.fundamentals.evaluation.publish` from the saved Phase 2 (development) and
Phase 3 (locked test) outputs. This module only reads them; it never fits anything. The
valuation model itself is unchanged.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache

import numpy as np
import pandas as pd

from app.agents.fundamentals.valuation.train import MODEL_DIR

INTERVALS_PATH = MODEL_DIR / "conformal_intervals.json"
REFERENCE_PATH = MODEL_DIR / "excess_reference.csv"


@lru_cache(maxsize=1)
def _load(mtime: float) -> dict:
    return json.loads(INTERVALS_PATH.read_text(encoding="utf-8"))


def load() -> dict | None:
    return _load(INTERVALS_PATH.stat().st_mtime) if INTERVALS_PATH.exists() else None


@lru_cache(maxsize=1)
def _reference(mtime: float) -> pd.DataFrame:
    return pd.read_csv(REFERENCE_PATH)


def reference() -> pd.DataFrame | None:
    return _reference(REFERENCE_PATH.stat().st_mtime) if REFERENCE_PATH.exists() else None


def _coverage_text(lv: dict) -> str:
    dev = f"{lv['coverage']:.1%} on {lv['n']} development cases"
    if lv.get("test_n"):
        return f"{dev} and {lv['test_coverage']:.1%} on {lv['test_n']} later test cases"
    return dev


def fair_value_interval(value_per_share: float | None, sector: str | None,
                        cfg: dict | None = None) -> dict | None:
    """Intervals around the model fair value per share for each level, or None."""
    cfg = cfg if cfg is not None else load()
    if cfg is None or not value_per_share:
        return None
    out = {"method": cfg["method"], "calibrated_through": cfg["calibrated_through"],
           "levels": {}}
    for k, lv in cfg["fair_value"].items():
        r = lv["radius_log"]
        if r is None or not math.isfinite(r):
            continue
        out["levels"][k] = {**lv, "low": value_per_share * math.exp(-r),
                            "high": value_per_share * math.exp(r)}
    sec = cfg.get("fair_value_by_sector", {}).get(sector or "")
    if sec:
        out["sector_check"] = sec
    return out if out["levels"] else None


def excess_interval(gap_log: float | None, cfg: dict | None = None,
                    ref: pd.DataFrame | None = None) -> dict | None:
    """6-month return relative to the PSX market: median of the k most similar past cases by
    valuation gap, ± the conformal radius. Returns are given as simple % (from log)."""
    cfg = cfg if cfg is not None else load()
    ref = ref if ref is not None else reference()
    ex = (cfg or {}).get("excess_return") or {}
    if gap_log is None or not ex.get("available") or ref is None:
        return None
    k = int(ex["k_neighbours"])
    if len(ref) < k:
        return None
    idx = np.argsort(np.abs(ref["gap_log"].to_numpy(float) - gap_log))[:k]
    point = float(np.median(ref["excess"].to_numpy(float)[idx]))
    out = {"point_log": point, "point_pct": math.expm1(point), "k": k,
           "reference_cases": ex["reference_cases"], "reference_through": ex["reference_through"],
           "levels": {}}
    for key, lv in ex["levels"].items():
        r = lv["radius_log"]
        if r is None or not math.isfinite(r):
            continue
        out["levels"][key] = {**lv, "low_pct": math.expm1(point - r),
                              "high_pct": math.expm1(point + r)}
    return out if out["levels"] else None


def sentence(iv: dict, level: str = "90") -> str | None:
    lv = iv["levels"].get(level)
    if lv is None:
        return None
    return (f"Fair value PKR {lv['low']:,.2f}–{lv['high']:,.2f} ({level}% interval; historical "
            f"coverage {_coverage_text(lv)}).")


def return_sentence(ex: dict, level: str = "90") -> str | None:
    lv = ex["levels"].get(level)
    if lv is None:
        return None
    return (f"6-month return vs the PSX market: {ex['point_pct']:+.1%} for the {ex['k']} most "
            f"similar past cases ({level}% interval {lv['low_pct']:+.1%} to "
            f"{lv['high_pct']:+.1%}; historical coverage {lv['test_coverage']:.1%} on "
            f"{lv['test_n']} test cases).")
