"""Unseen-cycle check, Oct 2006 - Nov 2009 (plan in docs/methodology_alignment.md, written first).

Run:  macro-agent history-check
Uses a temporary copy of the database; the live database is not changed.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .evaluation import baseline_scores
from .fetch_open import parse_gem, parse_sbp_export
from .pipeline import MacroPipeline
from .storage import Store

START, END = pd.Timestamp("2006-10-31"), pd.Timestamp("2009-11-30")
FLOOR = (pd.Timestamp("2008-09-01"), pd.Timestamp("2008-12-31"))   # KSE price floor froze trading
BLOCK, N_BOOT = 6, 2000
SPLICE_DATE, SPLICE_GAP = pd.Timestamp("2015-05-25"), 0.5


def policy_rate_history(manual: Path) -> pd.DataFrame:
    """Reverse-repo rate minus 0.5 before the 2015 target rate (SBPOL0010)."""
    f = next(manual.glob("sbp_policy_rate_*.csv"))
    rr = parse_sbp_export(f, "TS_GP_IR_SIRPR_AH.SBPOL0010")
    rr = rr[rr["obs_date"] < SPLICE_DATE].copy()
    rr["value"] = rr["value"] - SPLICE_GAP
    return rr


def kse_monthly(root: Path) -> pd.Series:
    f = sorted((root / "data" / "downloads").glob("*/wb_gem_DSTKMKTXN.json"))[0]
    d = parse_gem(json.loads(f.read_text(encoding="utf-8")))
    return d.set_index("obs_date")["value"].sort_index()


def spearman(a: pd.Series, b: pd.Series) -> float:
    m = a.notna() & b.notna()
    return float(a[m].rank().corr(b[m].rank())) if m.sum() >= 8 else float("nan")


def block_ci(a: pd.Series, b: pd.Series, seed: int = 0) -> list[float]:
    m = a.notna() & b.notna()
    x, y = a[m].to_numpy(), b[m].to_numpy()
    rng = np.random.default_rng(seed)
    starts = np.arange(0, len(x) - BLOCK + 1)
    nb = max(1, len(x) // BLOCK)
    out = []
    for _ in range(N_BOOT):
        idx = np.concatenate([np.arange(s, s + BLOCK) for s in rng.choice(starts, nb)])
        out.append(pd.Series(x[idx]).rank().corr(pd.Series(y[idx]).rank()))
    return [float(v) for v in np.nanpercentile(out, [5, 95])]


def run(root: Path | None = None) -> dict:
    cfg = load_config()
    root = root or cfg.root
    tmp = root / "data" / "_history_check.db"
    shutil.copyfile(root / "data" / "macro.db", tmp)
    try:
        cfg.database_url = f"sqlite:///{tmp.as_posix()}"
        cfg.series["policy_rate"].use_from = None
        store = Store(cfg.database_url, cfg.root)
        sc = cfg.series["policy_rate"]
        store.append_raw("policy_rate", policy_rate_history(root / "data" / "manual"), sc.unit,
                         sc.source_url)
        pipe = MacroPipeline(cfg, store)
        df, sf, _, comp = pipe.score_series(None, END + pd.Timedelta(days=31))
        scores = baseline_scores(sf, cfg, comp)
    finally:
        store.engine.dispose()
        tmp.unlink(missing_ok=True)

    kse = kse_monthly(root)
    fwd = (kse.shift(-1) / kse - 1).rename("fwd")
    months = pd.date_range(START, END, freq="ME")
    table = pd.DataFrame({"fwd": fwd.reindex(months)})
    for k in ("full_macro_agent", "policy_rate_only", "flat_features_no_pillars"):
        table[k] = scores[k].reindex(months, method="ffill")
    table["state"] = df["state"].reindex(months, method="ffill")

    def summary(t: pd.DataFrame) -> dict:
        out = {}
        for k in ("full_macro_agent", "policy_rate_only", "flat_features_no_pillars"):
            s = t[k]
            hit = (np.sign(s[s.abs() > 0.2]) == np.sign(t.loc[s.abs() > 0.2, "fwd"])).mean()
            out[k] = {"rank_corr": round(spearman(s, t["fwd"]), 3),
                      "ci90": [round(v, 3) for v in block_ci(s, t["fwd"])],
                      "hit_rate_when_not_neutral": None if np.isnan(hit) else round(float(hit), 3),
                      "months_scored": int(s.notna().sum())}
        out["by_state"] = {st: {"months": int(len(g)), "mean_next_month": round(float(g["fwd"].mean()), 4)}
                           for st, g in t.groupby("state")}
        return out

    no_floor = table[~table.index.to_series().between(*FLOOR)]
    report = {"window": [str(START.date()), str(END.date())], "months": len(table),
              "all_months": summary(table), "without_price_floor": summary(no_floor),
              "kse_source": "World Bank GEM DSTKMKTXN (monthly average index)",
              "policy_rate_before_2015": "SBPOL0010 reverse repo minus 0.5"}
    out = root / "reports"
    out.mkdir(exist_ok=True)
    (out / "history_check_2006_2009.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def render(r: dict) -> str:
    names = {"full_macro_agent": "Full agent (live rules)", "policy_rate_only": "Policy rate only",
             "flat_features_no_pillars": "All features, no pillars"}
    lines = [f"Unseen cycle {r['window'][0]} to {r['window'][1]} ({r['months']} months)", ""]
    for part, label in (("all_months", "All months"), ("without_price_floor", "Without Sep-Dec 2008")):
        lines += [f"{label}:", "| method | rank corr | 90% CI | hit rate (not neutral) | months |",
                  "|---|---|---|---|---|"]
        for k, n in names.items():
            v = r[part][k]
            lines.append(f"| {n} | {v['rank_corr']:+.3f} | [{v['ci90'][0]:+.2f}, {v['ci90'][1]:+.2f}] | "
                         f"{v['hit_rate_when_not_neutral']} | {v['months_scored']} |")
        lines += ["", "| state | months | mean next-month KSE change |", "|---|---|---|"]
        lines += [f"| {s} | {v['months']} | {v['mean_next_month']:+.2%} |"
                  for s, v in r[part]["by_state"].items()] + [""]
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(run()))
