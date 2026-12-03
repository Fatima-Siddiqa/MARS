"""Fresh per-stock test for sector betas, 2013-2015 (plan in docs/methodology_alignment.md, committed first).

Run once:  macro-agent stock-eval-fresh
Same models and settings as stock_eval.py; only the period and the price source differ. Prices for
2010-2016 come from Yahoo Finance (the supplied dataset starts in July 2016); HUBC and ENGRO are not on
Yahoo and SYS starts in 2015, so they are not part of this test.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .history_check import policy_rate_history
from .pipeline import MacroPipeline
from .stock_eval import (
    BOOT_P,
    HORIZON,
    METHODS,
    PREREG,
    attach_scores,
    block_boot_p,
    market_state,
    per_date_ic,
    run_methods,
    summarize,
)
from .storage import Store

START, END = pd.Timestamp("2010-01-01"), pd.Timestamp("2015-12-31")
TEST_YEARS = [2013, 2014, 2015]
YAHOO_TO_PSX = {"HBL": "HBL", "UBL": "UBL", "LUCK": "LUCK", "OGDC": "OGDC", "PPL": "PPL", "PTC": "PTCL",
                "SEARL": "SEARL", "SYS": "SYS"}
MIN_HISTORY_DAYS = 365
NEED_YEARS, NEED_WINS = 8, 6


def load_yahoo(folder: Path) -> pd.DataFrame:
    """Adjusted close per ticker from Yahoo chart JSON files (date x ticker)."""
    out = {}
    for f in sorted(folder.glob("*.KA.json")):
        sym = f.name.split(".")[0]
        if sym not in YAHOO_TO_PSX:
            continue
        r = json.loads(f.read_text(encoding="utf-8"))["chart"]["result"][0]
        days = (pd.to_datetime(r["timestamp"], unit="s") + pd.Timedelta(hours=5)).normalize()
        vol = pd.Series(r["indicators"]["quote"][0]["volume"], index=days, dtype=float)
        adj = pd.Series(r["indicators"]["adjclose"][0]["adjclose"], index=days, dtype=float)
        adj = adj[(vol > 0) & (adj > 0)]               # Yahoo repeats the last price on holidays
        out[YAHOO_TO_PSX[sym]] = adj.groupby(level=0).last().sort_index()
    if not out:
        raise FileNotFoundError(f"no Yahoo files in {folder}")
    return pd.DataFrame(out)


def decision_panel(kse: pd.Series, prices: pd.DataFrame) -> pd.DataFrame:
    """As stock_eval.decision_panel, for 2010-2015; a stock enters after a year of prices."""
    k = kse.dropna().sort_index()
    k = k[k.index >= START]
    days, rows = k.index, []
    for i in range(0, len(days) - HORIZON, HORIZON):
        t, e = days[i], days[i + HORIZON]
        if t > END:
            break
        mkt = k.iloc[i + HORIZON] / k.iloc[i] - 1
        for tk in prices.columns:
            p = prices[tk].dropna()
            if p.empty or t < p.index[0] + pd.Timedelta(days=MIN_HISTORY_DAYS) or e > p.index[-1]:
                continue
            p0, p1 = p.asof(t), p.asof(e)
            if pd.notna(p0) and pd.notna(p1):
                rows.append({"date": t, "label_end": e, "ticker": tk, "y": p1 / p0 - 1 - mkt,
                             "mkt_ret": mkt})
    return pd.DataFrame(rows)


def old_test_diffs(root: Path) -> tuple[pd.Series, dict]:
    """Per-date IC advantage and yearly ICs of the 2022-2026 test, exactly as reported."""
    od = root / "reports" / "stock_eval"
    panel = pd.read_csv(od / "stock_eval_test_panel.csv", parse_dates=["date"])
    rep = json.loads((od / "stock_eval_test.json").read_text(encoding="utf-8"))
    ic_r, ic_m = per_date_ic(panel, "rules"), per_date_ic(panel, "sector_beta")
    diff = (ic_m - ic_r.reindex(ic_m.index).fillna(0.0)).dropna()
    return diff, rep["adoption"]["sector_beta"]["ic_by_year"]


def run(force: bool = False) -> dict:
    cfg = load_config()
    root = cfg.root
    marker = root / "data" / "stock_eval_fresh_test.json"
    if marker.exists() and not force:
        raise RuntimeError(f"fresh test already used ({marker}); results are final")
    tmp = root / "data" / "_fresh_test.db"
    shutil.copyfile(root / "data" / "macro.db", tmp)
    store = None
    try:
        cfg.database_url = f"sqlite:///{tmp.as_posix()}"
        cfg.series["policy_rate"].use_from = None
        store = Store(cfg.database_url, cfg.root)
        sc = cfg.series["policy_rate"]
        store.append_raw("policy_rate", policy_rate_history(root / "data" / "manual"), sc.unit,
                         sc.source_url)
        pipe = MacroPipeline(cfg, store)
        prices = load_yahoo(root.parent.parent / "data" / "raw" / "stocks_2010" / "_yahoo_json")
        kse = pipe.kse100()
        panel, pills = attach_scores(decision_panel(kse, prices), pipe)
    finally:
        if store is not None:
            store.engine.dispose()
        tmp.unlink(missing_ok=True)
    panel["state"] = market_state(kse).reindex(panel["date"]).to_numpy()
    blocks = [(f"{y}-01-01", f"{y}-12-31") for y in TEST_YEARS]
    test = run_methods(panel, pills, blocks)

    ic_r, ic_m = per_date_ic(test, "rules"), per_date_ic(test, "sector_beta")
    new_years = {}
    for yr in TEST_YEARS:
        r, m = ic_r[ic_r.index.year == yr], ic_m[ic_m.index.year == yr]
        new_years[yr] = {"rules": None if r.empty else float(r.mean()),
                         "sector_beta": None if m.empty else float(m.mean())}
    new_diff = (ic_m - ic_r.reindex(ic_m.index).fillna(0.0)).dropna()
    old_diff, old_years = old_test_diffs(root)
    years = {**{str(k): v for k, v in new_years.items()}, **old_years}
    wins = sum(1 for v in years.values() if v["rules"] is not None and v["sector_beta"] is not None
               and v["sector_beta"] > v["rules"])
    pooled = pd.concat([new_diff, old_diff])
    p = block_boot_p(pooled)
    adopted = bool(len(years) >= NEED_YEARS and wins >= NEED_WINS and p >= BOOT_P)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(), "model_version": cfg.model_version,
        "prereg": {**PREREG, "fresh_test_years": TEST_YEARS, "rule": "6 of 8 years and P >= 0.90"},
        "tickers": sorted(test["ticker"].unique()), "price_source": "Yahoo Finance adjusted close",
        "fresh_test": {m: summarize(test, m) for m in METHODS},
        "fresh_by_state": {st: {m: summarize(g, m) for m in METHODS} for st, g in test.groupby("state")},
        "ic_by_year": years, "years_better": wins, "years": len(years),
        "boot_p_pooled": p, "adopted": adopted,
        "rules_identical_dates_share": float(test.groupby("date")["rules"].nunique().le(2).mean()),
    }
    od = root / "reports" / "stock_eval"
    od.mkdir(parents=True, exist_ok=True)
    (od / "stock_eval_fresh_2013_2015.json").write_text(json.dumps(report, indent=2, default=str),
                                                        encoding="utf-8")
    test.to_csv(od / "stock_eval_fresh_2013_2015_panel.csv", index=False)
    marker.write_text(json.dumps({"run_at": report["generated_at"]}), encoding="utf-8")
    return report


def render(r: dict) -> str:
    def f(x):
        return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.3f}"
    lines = [f"Fresh test 2013-2015, stocks: {', '.join(r['tickers'])}", "",
             "| method | obs | cross-sectional IC | 90% CI | hit |", "|---|---|---|---|---|"]
    for m, v in r["fresh_test"].items():
        lines.append(f"| {m} | {v['n_obs']} | {f(v['ic_cross_sectional'])} | "
                     f"[{f(v['ic_ci90'][0])}, {f(v['ic_ci90'][1])}] | {f(v['hit'])} |")
    lines += ["", "| year | rules IC | sector beta IC |", "|---|---|---|"]
    lines += [f"| {y} | {f(v['rules'])} | {f(v['sector_beta'])} |" for y, v in r["ic_by_year"].items()]
    lines += ["", f"Sector betas better in {r['years_better']} of {r['years']} years; pooled bootstrap "
              f"P = {r['boot_p_pooled']:.3f}; adopted: {r['adopted']} (rule: >= 6 of 8 and P >= 0.90)."]
    return "\n".join(lines)
