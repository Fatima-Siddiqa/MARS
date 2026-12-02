"""Per-ticker data audit for the price files (run from backend/):

    python -m scripts.data_audit

Prints, for every ticker in UNIVERSE:
  - date range, rows, duplicate dates, gaps longer than 10 calendar days
  - Adj. Close / Close ratio at start and end (a ratio of 0.29 can be legitimate cumulative
    dividends + bonus issues; the point is to compare it with known corporate actions)
  - the largest ratio jumps (= adjustment events) so you can match them to announcements
  - zero-volume (no-trade) share, days with |daily return| > 10% and > 20%
  - correlation with the KSE-100 daily return (a very low value suggests misaligned dates)
Also prints feature pairs with |correlation| > 0.7 on the pooled panel.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.ingestion.prices import UNIVERSE, load_benchmark, price_path
from scripts.train_compare_models import FEATURE_COLS, build_panel


def audit_one(t: str, bench: pd.Series | None) -> dict:
    p = price_path(t)
    if p is None:
        return {"ticker": t, "error": "no file"}
    raw = pd.read_excel(p) if p.suffix == ".xlsx" else pd.read_csv(p)
    raw["Date"] = pd.to_datetime(raw["Date"])
    n_dup = int(raw["Date"].duplicated().sum())
    d = raw.sort_values("Date").drop_duplicates("Date").copy()
    for c in ["Close", "Adj. Close", "Volume"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["Close", "Adj. Close"]).set_index("Date")
    ratio = d["Adj. Close"] / d["Close"]
    jumps = ratio.pct_change().abs().sort_values(ascending=False).head(3)
    ret = d["Adj. Close"].pct_change()
    gaps = d.index.to_series().diff().dt.days
    out = {
        "ticker": t, "start": d.index.min().date(), "end": d.index.max().date(), "rows": len(d),
        "dup_dates": n_dup, "gaps>10d": int((gaps > 10).sum()),
        "ratio_start": round(float(ratio.iloc[0]), 3), "ratio_end": round(float(ratio.iloc[-1]), 3),
        "top_adj_jumps": "; ".join(f"{i.date()}:{v:.1%}" for i, v in jumps.items()),
        "no_trade_%": round(float((d["Volume"].fillna(0) == 0).mean() * 100), 1),
        "|ret|>10%": int((ret.abs() > 0.10).sum()), "|ret|>20%": int((ret.abs() > 0.20).sum()),
    }
    if bench is not None:
        b = bench.pct_change()
        j = pd.concat([ret, b], axis=1, join="inner").dropna()
        out["corr_KSE"] = round(float(j.corr().iloc[0, 1]), 2)
    return out


def main() -> None:
    bench = load_benchmark()
    rows = [audit_one(t, bench) for t in UNIVERSE]
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(pd.DataFrame(rows).to_string(index=False))
    panel, _ = build_panel(1)
    c = panel[FEATURE_COLS].corr()
    pairs = [(a, b, c.loc[a, b]) for i, a in enumerate(FEATURE_COLS) for b in FEATURE_COLS[i + 1:]
             if abs(c.loc[a, b]) > 0.7]
    print("\nFeature pairs with |corr| > 0.7:")
    for a, b, v in sorted(pairs, key=lambda x: -abs(x[2])):
        print(f"  {a:14s} {b:14s} {v:+.2f}")


if __name__ == "__main__":
    main()