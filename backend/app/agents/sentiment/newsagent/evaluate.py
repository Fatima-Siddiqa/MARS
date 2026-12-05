"""Point-in-time evaluation of the sentiment score against later market-adjusted returns.

Design (fixed before looking at results; see docs/sentiment_evaluation.md):
- Signal on day d uses only items with effective_at <= d 11:00 UTC (after the PSX
  close), via the same Engine as the live agent.
- Target: excess return (stock - KSE-100). "reaction": close(d) -> close(d+1), which
  P1 (Lopez-Lira & Tang, 2026) treats as the non-tradable initial reaction; "tradable":
  open(d+1) -> close(d+h) for h in {1, 5}.
- Periods: in-sample 2021-01-01..2023-12-31 (for later tuning), test 2024-01-01..end of
  benchmark data. Nothing is tuned on the test period.
- Metrics: daily cross-sectional Spearman IC (mean, Newey-West t), pooled Spearman,
  hit rate of Bullish/Bearish calls vs base rate, mean excess return by state.
- Baselines: raw recency-weighted FinBERT tone (no z-scores / shrinkage), 20-day
  momentum, and always-Neutral (which has no hit rate above the base rate by design).

    python -m app.agents.sentiment.newsagent.evaluate [--out report.md]
"""
import argparse
import json
import math
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from app.agents.sentiment.newsagent import config
from app.agents.sentiment.newsagent.engine import Engine
from app.agents.sentiment.newsagent.entities import load_companies
from app.ingestion.prices import load_benchmark, load_stock

PERIODS = {
    "in-sample 2021-2023": (date(2021, 1, 1), date(2023, 12, 31)),
    "test 2024+": (date(2024, 1, 1), None),
}
# sentiment ticker -> price symbol
PRICE_SYMBOL = {"LUCKY": "LUCK", "SYSTEMS": "SYS", "OGDCL": "OGDC"}


def _forward_returns(prices: pd.DataFrame, bench: pd.Series) -> pd.DataFrame:
    """Per trading day d: excess reaction and tradable forward returns."""
    df = prices[["Open", "Close"]].join(bench.rename("B"), how="inner").sort_index()
    o = df["Open"].where(df["Open"] > 0, df["Close"].shift(1))  # missing open -> prev close
    c, b = df["Close"], df["B"]
    out = pd.DataFrame(index=df.index)
    out["react_1d"] = (c.shift(-1) / c - 1) - (b.shift(-1) / b - 1)
    for h in (1, 5):
        # Raw stock leg only. The KSE-100 file has no opens, so a close-to-close index
        # leg would not match an open-to-close stock leg (it biased every state by about
        # -25 bp/day). build_panel subtracts the same-day mean of the universe instead.
        out[f"stk_trade_{h}d"] = c.shift(-h) / o.shift(-1) - 1
    out["mom_20d"] = (c / c.shift(20) - 1) - (b / b.shift(20) - 1)
    return out


def _nw_t(x: np.ndarray, lags: int) -> float:
    """Newey-West t-statistic of the mean of x."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    u = x - x.mean()
    s = u @ u / n
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        s += 2 * w * (u[lag:] @ u[:-lag]) / n
    return float(x.mean() / math.sqrt(s / n)) if s > 0 else float("nan")


def _spearman(a, b) -> float:
    a, b = pd.Series(a).rank(), pd.Series(b).rank()
    return float(a.corr(b))


def _scores(conn, start, end, cache: Path | None) -> pd.DataFrame:
    """Engine replay is slow (~15-20 min), so the daily scores are cached per params key."""
    key = f"{config.DEFAULT_PARAMS.key()}_{start}_{end}"
    if cache and cache.exists():
        df = pd.read_csv(cache)
        if (df["cache_key"] == key).all():
            return df
    df = pd.DataFrame(Engine(conn, config.DEFAULT_PARAMS).score_table(start, end))
    df["cache_key"] = key
    if cache:
        df.to_csv(cache, index=False)
    return df


def build_panel(conn, cache: Path | None = None) -> pd.DataFrame:
    bench = load_benchmark()
    if bench is None:
        raise RuntimeError("KSE-100 benchmark file not found (see app/ingestion/prices.py)")
    end = min(bench.index.max().date(), date.today() - timedelta(days=1))
    start = min(p[0] for p in PERIODS.values())
    scores = _scores(conn, start, end, cache)
    scores["as_of"] = pd.to_datetime(scores["as_of"])
    frames = []
    for c in load_companies():
        t = c["ticker"]
        prices = load_stock(PRICE_SYMBOL.get(t, t))
        if prices is None:
            continue
        fwd = _forward_returns(prices, bench)
        s = scores[scores["ticker"] == t].set_index("as_of")
        # signal for day d is evaluated only on trading days
        j = s.join(fwd, how="inner")
        j["ticker"] = t
        frames.append(j.reset_index().rename(columns={"index": "as_of"}))
    panel = pd.concat(frames, ignore_index=True)
    for h in (1, 5):
        leg = panel[f"stk_trade_{h}d"]
        panel[f"trade_{h}d"] = leg - leg.groupby(panel["as_of"]).transform("mean")
    panel["has_news"] = panel["n_eff"] > 0
    panel["raw_tone"] = panel["net_tone"].fillna(0.0)
    return panel


def _ic_stats(df, signal, target, lags):
    daily = []
    for _, g in df.groupby("as_of"):
        g = g.dropna(subset=[signal, target])
        if len(g) >= 5 and g[signal].nunique() > 1:
            daily.append(_spearman(g[signal], g[target]))
    daily = np.array(daily)
    pooled = df.dropna(subset=[signal, target])
    return {
        "mean_daily_ic": float(np.nanmean(daily)) if len(daily) else float("nan"),
        "nw_t": _nw_t(daily, lags),
        "days": int(len(daily)),
        "pooled_ic": _spearman(pooled[signal], pooled[target]) if len(pooled) > 10 else None,
    }


def _state_stats(df, target):
    d = df.dropna(subset=[target])
    base = float((d[target] > 0).mean())
    res = {"base_rate_up": round(base, 4)}
    for state, sign in (("Bullish", 1), ("Bearish", -1)):
        g = d[d["state"] == state]
        hit = float((np.sign(g[target]) == sign).mean()) if len(g) else None
        base_side = base if sign > 0 else float((d[target] < 0).mean())
        res[state] = {
            "n": int(len(g)),
            "hit_rate": None if hit is None else round(hit, 4),
            # hit rate minus how often that direction happens anyway
            "edge": None if hit is None else round(hit - base_side, 4),
            "mean_excess_bp": round(float(g[target].mean() * 1e4), 1) if len(g) else None,
        }
    neutral = d[d["state"] == "Neutral"]
    res["Neutral_mean_excess_bp"] = round(float(neutral[target].mean() * 1e4), 1)
    return res


def evaluate(panel: pd.DataFrame) -> dict:
    out = {}
    for name, (lo, hi) in PERIODS.items():
        p = panel[panel["as_of"] >= pd.Timestamp(lo)]
        if hi:
            p = p[p["as_of"] <= pd.Timestamp(hi)]
        res = {"rows": int(len(p)), "rows_with_news": int(p["has_news"].sum()),
               "from": str(p["as_of"].min().date()), "to": str(p["as_of"].max().date())}
        for target, lags in (("react_1d", 1), ("trade_1d", 1), ("trade_5d", 5)):
            res[target] = {
                "agent_score": _ic_stats(p, "score", target, lags),
                "agent_score_news_days": _ic_stats(p[p["has_news"]], "score", target, lags),
                "baseline_raw_tone": _ic_stats(p, "raw_tone", target, lags),
                "baseline_momentum_20d": _ic_stats(p, "mom_20d", target, lags),
                "states": _state_stats(p, target),
            }
        out[name] = res
    return out


def _fmt(x, nd=4):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def to_markdown(res: dict) -> str:
    lines = ["# Sentiment agent: point-in-time evaluation", ""]
    for period, r in res.items():
        lines += [f"## {period} ({r['from']} to {r['to']})",
                  f"Ticker-days: {r['rows']} (with own news: {r['rows_with_news']})", "",
                  "| Target | Signal | Mean daily IC | NW t | Days | Pooled IC |",
                  "|---|---|---|---|---|---|"]
        for target in ("react_1d", "trade_1d", "trade_5d"):
            for sig in ("agent_score", "agent_score_news_days", "baseline_raw_tone",
                        "baseline_momentum_20d"):
                s = r[target][sig]
                lines.append(f"| {target} | {sig} | {_fmt(s['mean_daily_ic'])} | "
                             f"{_fmt(s['nw_t'], 2)} | {s['days']} | {_fmt(s['pooled_ic'])} |")
        lines += ["", "| Target | Base rate up | Bullish n / hit / edge / mean bp | "
                  "Bearish n / hit / edge / mean bp | Neutral mean bp |", "|---|---|---|---|---|"]
        for target in ("react_1d", "trade_1d", "trade_5d"):
            s = r[target]["states"]
            bu, be = s["Bullish"], s["Bearish"]
            lines.append(
                f"| {target} | {s['base_rate_up']} | {bu['n']} / {bu['hit_rate']} / "
                f"{bu['edge']} / {bu['mean_excess_bp']} | {be['n']} / {be['hit_rate']} / "
                f"{be['edge']} / {be['mean_excess_bp']} | {s['Neutral_mean_excess_bp']} |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Point-in-time sentiment evaluation")
    ap.add_argument("--db", default=str(config.DB_PATH))
    ap.add_argument("--out", default=str(Path(config.DB_PATH).parent / "eval_report.md"))
    ap.add_argument("--no-cache", action="store_true", help="recompute the daily scores")
    a = ap.parse_args()
    cache = None if a.no_cache else Path(a.out).with_name("eval_scores_cache.csv")
    conn = sqlite3.connect(a.db)
    conn.row_factory = sqlite3.Row
    try:
        panel = build_panel(conn, cache)
    finally:
        conn.close()
    res = evaluate(panel)
    res["_meta"] = {"params_key": config.DEFAULT_PARAMS.key(),
                    "params": config.DEFAULT_PARAMS.to_dict(), "db": a.db}
    md = to_markdown({k: v for k, v in res.items() if not k.startswith("_")})
    Path(a.out).write_text(md, encoding="utf-8")
    Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=2, default=str),
                                                encoding="utf-8")
    print(md)
    print(f"\nWritten: {a.out}")


if __name__ == "__main__":
    main()
