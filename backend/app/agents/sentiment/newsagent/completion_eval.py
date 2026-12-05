"""Return tests for the sentiment completion plan (docs/sentiment_completion_plan.md, 4-5).

    python -m app.agents.sentiment.newsagent.completion_eval insample    # A0 vs A1, 2021-2023
    python -m app.agents.sentiment.newsagent.completion_eval testA     # S1 vs S2, Test A
    python -m app.agents.sentiment.newsagent.completion_eval holdout     # once, 2026-10-08..

In-sample uses the FYP price files and the KSE-100 file (as docs/sentiment_evaluation.md).
Test A and Hold-out B use official PSX daily closes and opens (data/raw/psx_eod/symbols),
because the FYP price files end in July 2026; a window containing a one-day move above 40%
is dropped as a corporate action. Targets are universe-demeaned: open(d+1) -> close(d+h).
Signal for day d uses only items effective before d 11:00 UTC (the live Engine).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import replace
from datetime import date

import pandas as pd

from app.agents.sentiment.newsagent import config
from app.agents.sentiment.newsagent import evaluate as E
from app.agents.sentiment.newsagent.engine import Engine
from app.agents.sentiment.newsagent.entities import load_companies
from app.agents.sentiment.newsagent.scorer_eval import OUT_DIR, log_run
from app.core.config import REPO_ROOT

EOD_DIR = REPO_ROOT / "data" / "raw" / "psx_eod" / "symbols"
CACHE = config.DB_PATH.parent / "eval_cache"  # git-ignored; regenerated on demand
INSAMPLE = (date(2021, 1, 1), date(2023, 12, 31))
TEST_A = (date(2024, 7, 1), date(2026, 10, 7))  # after the LLM knowledge cutoff
HOLDOUT_START = date(2026, 10, 8)
CORPORATE_ACTION_MOVE = 0.40
BASE = replace(config.DEFAULT_PARAMS, tone_source="finbert", aggregation="zscore")


def params(tone_source: str, aggregation: str):
    return replace(BASE, tone_source=tone_source, aggregation=aggregation)


def scores(p, start: date, end: date) -> pd.DataFrame:
    """Daily engine scores, cached per parameter key and date range."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"scores_{p.key()}_{start}_{end}.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["as_of"])
    conn = sqlite3.connect(str(config.DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        df = pd.DataFrame(Engine(conn, p).score_table(start, end))
    finally:
        conn.close()
    df = df[["ticker", "as_of", "score", "state", "quality", "n_eff", "net_tone"]]
    df.to_csv(path, index=False)
    df["as_of"] = pd.to_datetime(df["as_of"])
    return df


def eod_targets() -> pd.DataFrame:
    """Universe-demeaned open(d+1) -> close(d+h) returns from official PSX daily data."""
    frames = []
    for c in load_companies():
        sym = E.PRICE_SYMBOL.get(c["ticker"], c["ticker"])
        f = EOD_DIR / f"{sym}.csv"
        if not f.exists():
            continue
        px = pd.read_csv(f, parse_dates=["date"]).drop_duplicates("date").set_index("date")
        px = px.sort_index()
        o = px["open"].where(px["open"] > 0, px["close"].shift(1))
        cl = px["close"]
        big = (cl.pct_change().abs() > CORPORATE_ACTION_MOVE).astype(float)
        out = pd.DataFrame(index=px.index)
        for h in (1, 5):
            r = cl.shift(-h) / o.shift(-1) - 1
            # any corporate-action-sized move between d+1 and d+h invalidates the window
            hit = sum(big.shift(-k) for k in range(1, h + 1)) > 0
            out[f"stk_trade_{h}d"] = r.where(~hit)
        out["ticker"] = c["ticker"]
        frames.append(out.reset_index().rename(columns={"date": "as_of"}))
    t = pd.concat(frames, ignore_index=True)
    for h in (1, 5):
        leg = t[f"stk_trade_{h}d"]
        t[f"trade_{h}d"] = leg - leg.groupby(t["as_of"]).transform("mean")
    return t


def ic_block(panel: pd.DataFrame, signal: str) -> dict:
    out = {}
    for target, lags in (("trade_1d", 1), ("trade_5d", 5)):
        if target in panel:
            out[target] = {**E._ic_stats(panel, signal, target, lags),
                           "states": E._state_stats(panel, target)}
    return out


def insample() -> dict:
    """A0 (z-score) vs A1 (raw tone) on FinBERT scores, 2021-2023: plan section 4."""
    bench = E.load_benchmark()
    res = {}
    for agg in ("zscore", "raw_tone"):
        s = scores(params("finbert", agg), *INSAMPLE)
        frames = []
        for c in load_companies():
            t = c["ticker"]
            prices = E.load_stock(E.PRICE_SYMBOL.get(t, t))
            if prices is None:
                continue
            fwd = E._forward_returns(prices, bench)
            j = s[s["ticker"] == t].set_index("as_of").join(fwd, how="inner")
            frames.append(j.reset_index().rename(columns={"index": "as_of"}))
        p = pd.concat(frames, ignore_index=True)
        for h in (1, 5):
            leg = p[f"stk_trade_{h}d"]
            p[f"trade_{h}d"] = leg - leg.groupby(p["as_of"]).transform("mean")
        res[agg] = {"rows": int(len(p)), **ic_block(p, "score")}
    a0, a1 = (res[a]["trade_1d"]["mean_daily_ic"] for a in ("zscore", "raw_tone"))
    res["chosen_aggregation"] = "raw_tone" if a1 > a0 else "zscore"
    res["rule"] = "higher in-sample mean daily IC on trade_1d (plan section 4)"
    return res


def _panel(p, start: date, end: date, targets: pd.DataFrame) -> pd.DataFrame:
    s = scores(p, start, end)
    return s.merge(targets, on=["ticker", "as_of"], how="inner")


def test_a(aggregation: str) -> dict:
    t = eod_targets()
    res = {"aggregation": aggregation, "period": [str(d) for d in TEST_A]}
    for name, src in (("S1_finbert", "finbert"), ("S2_llm", "llm")):
        p = _panel(params(src, aggregation), *TEST_A, t)
        res[name] = {"rows": int(len(p)), "rows_with_news": int((p["n_eff"] > 0).sum()),
                     **ic_block(p, "score")}
    res["llm_coverage"] = _llm_coverage(*TEST_A)
    return res


def holdout(aggregation: str, tone_source: str) -> dict:
    t = eod_targets()
    end = t.dropna(subset=["trade_5d"])["as_of"].max().date()
    res = {"period": [str(HOLDOUT_START), str(end)]}
    for name, p in (("previous_production", params("finbert", "zscore")),
                    ("new_production", params(tone_source, aggregation))):
        panel = _panel(p, HOLDOUT_START, end, t)
        res[name] = {"tone_source": p.tone_source, "aggregation": p.aggregation,
                     "rows": int(len(panel)), "rows_with_news": int((panel["n_eff"] > 0).sum()),
                     **ic_block(panel, "score")}
    res["llm_coverage"] = _llm_coverage(HOLDOUT_START, end)
    return res


def _llm_coverage(start: date, end: date) -> dict:
    conn = sqlite3.connect(str(config.DB_PATH))
    try:
        q = """SELECT COUNT(*) FROM articles a JOIN article_entities e ON e.article_id = a.id
               WHERE e.entity_type = 'ticker' AND a.effective_at >= ? AND a.effective_at < ?"""
        n = conn.execute(q, (str(start), str(end + pd.Timedelta(days=1).to_pytimedelta()))
                         ).fetchone()[0]
        m = conn.execute(q.replace("WHERE", "JOIN article_target_scores t ON t.article_id = a.id "
                                   "AND t.ticker = e.entity_id AND t.prompt_version = ? WHERE"),
                         (BASE.llm_prompt_version, str(start),
                          str(end + pd.Timedelta(days=1).to_pytimedelta()))).fetchone()[0]
    finally:
        conn.close()
    return {"linked_pairs": n, "llm_scored_pairs": m}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["insample", "testA", "holdout"])
    ap.add_argument("--aggregation", choices=["zscore", "raw_tone"])
    ap.add_argument("--tone-source", choices=["finbert", "llm"])
    a = ap.parse_args()
    if a.step == "insample":
        r = insample()
    elif a.step == "testA":
        r = test_a(a.aggregation)
    else:
        r = holdout(a.aggregation, a.tone_source)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{a.step}.json").write_text(json.dumps(r, indent=2, default=str),
                                            encoding="utf-8")
    log_run(a.step, r)
    print(json.dumps(r, indent=2, default=str)[:4000])


if __name__ == "__main__":
    main()
