# ruff: noqa: E501
"""Walk-forward evaluation of the FX Impact agent -> data/processed/fx/fx_card.json.

Run from backend/:   python -m scripts.fx_walkforward            (about 1 minute)

Every Wednesday from the first date with 78 weeks of history, for every stock, the agent's own
code path (app.agents.fx.core.read) is run with data up to that date only. Two things are measured:

1. DECISION skill on the SAME target as the technical agent, so the synthesis agent can compare
   agents on one scale: 20-trading-day excess return vs KSE-100 divided by trailing volatility,
   AVOID < -0.5 < HOLD < +0.5 < BUY. The FX stance maps bearish->AVOID, neutral->HOLD,
   bullish->BUY. Balanced accuracy, skill index (bal_acc - 1/3) / (2/3), rank IC of the score.
   Skill per FX regime is shrunk towards the overall value by n / (n + 200 stock-weeks).
   The stance is directional only in rupee-STRESS weeks (stance-v2, scoring.stance_of).
   CALL quality: for BUY / AVOID calls, the hit rate vs the base rate of other stocks on the same
   dates, and the mean outcome z of called stocks minus that of the other stocks on the same dates.
2. EXPOSURE validity (what the agent actually claims): in the following week, when the rupee moved
   more than 0.5%, did exposure x rupee move get the sign of the stock's market-adjusted return right?

95% intervals: moving-block bootstrap over dates (blocks of 5 weeks, 500 draws).
Nothing here is fitted on the test data: there are no tuned parameters, only past-data estimates.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from app.agents.fx import core, scoring
from app.agents.fx.exposure import MIN_WEEKS, WINDOW_WEEKS
from app.agents.fx.profiles import get_profile
from app.agents.fx.state import fx_state
from app.ingestion.fx import load_fx
from app.ingestion.prices import UNIVERSE, load_benchmark, load_stock
from app.schemas.agent_output import Stance

HORIZON, THR = 20, 0.5
CLASS = {Stance.BEARISH: 0, Stance.NEUTRAL: 1, Stance.BULLISH: 2}
SHRINK_K = 200  # stock-weeks (~ the technical agent's 1000 stock-days)
COND_MIN_MOVE = 0.005
OUT_DIR = scoring.ARTIFACT_DIR


def log(msg: str) -> None:
    print(msg, flush=True)


def labels(close: pd.Series, bench: pd.Series) -> pd.Series:
    b = bench.reindex(close.index.union(bench.index)).ffill().reindex(close.index)
    fwd_s = close.shift(-HORIZON) / close - 1
    fwd_b = b.shift(-HORIZON) / b - 1
    vol = np.log(close / close.shift()).rolling(60).std() * np.sqrt(HORIZON)
    return (fwd_s - fwd_b) / vol


def bal_acc(y: np.ndarray, p: np.ndarray) -> float:
    rec = [np.mean(p[y == k] == k) for k in (0, 1, 2) if np.any(y == k)]
    return float(np.mean(rec)) if rec else float("nan")


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def block_ci(df: pd.DataFrame, fn, draws: int = 500, block: int = 5, seed: int = 7) -> list[float]:
    dates = np.array(sorted(df["date"].unique()))
    groups = {d: g for d, g in df.groupby("date")}
    rng = np.random.default_rng(seed)
    nb = max(1, len(dates) // block)
    vals = []
    for _ in range(draws):
        starts = rng.integers(0, max(1, len(dates) - block + 1), nb)
        pick = [dates[s + i] for s in starts for i in range(block) if s + i < len(dates)]
        vals.append(fn(pd.concat([groups[d] for d in pick])))
    vals = np.array([v for v in vals if np.isfinite(v)])
    return [round(float(np.quantile(vals, 0.025)), 4), round(float(np.quantile(vals, 0.975)), 4)]


def call_stats(P: pd.DataFrame, k: int, draws: int) -> dict | None:
    """Calls of class k (2 = BUY, 0 = AVOID) vs all other stocks evaluated on the same dates."""
    dates = P.loc[P["stance"] == k, "date"].unique()
    S = P[P["date"].isin(dates)].assign(called=lambda d: d["stance"] == k)
    if not S["called"].any():
        return None
    sign = 1 if k == 2 else -1

    def edge(d: pd.DataFrame) -> float:  # hit rate of calls minus base rate of the others
        c, o = d[d["called"]], d[~d["called"]]
        return float((c["y"] == k).mean() - (o["y"] == k).mean()) if len(c) and len(o) else float("nan")

    def zdiff(d: pd.DataFrame) -> float:  # oriented: positive = calls went the right way
        c, o = d[d["called"]], d[~d["called"]]
        return float(sign * (c["z"].mean() - o["z"].mean())) if len(c) and len(o) else float("nan")

    c, o = S[S["called"]], S[~S["called"]]
    return {"n": int(len(c)), "n_dates": int(len(dates)),
            "hit": round(float((c["y"] == k).mean()), 4), "base_same_dates": round(float((o["y"] == k).mean()), 4),
            "edge": round(edge(S), 4), "edge_ci": block_ci(S, edge, draws),
            "z_diff": round(zdiff(S), 4), "z_diff_ci": block_ci(S, zdiff, draws)}


def run(draws: int) -> dict:
    t0 = time.time()
    fx, bench = load_fx(), load_benchmark()
    if fx is None or bench is None:
        raise SystemExit("Need data/raw/fx/sbp_bfer_daily.csv and data/raw/KSE_100_index.csv")
    rows, cond = [], []
    state_cache: dict = {}
    for t in UNIVERSE:
        df = load_stock(t)
        if df is None:
            log(f"  skip {t}: no price file")
            continue
        prof = get_profile(t)
        basket = prof.basket(list(fx.columns))
        wk = core.prepare_weekly(df["Close"], bench, fx, basket)
        z = labels(df["Close"], bench)
        dates = wk.stock.index[MIN_WEEKS + 1 :]
        n0 = len(rows)
        for d in dates:
            pos = df.index.searchsorted(d, side="right") - 1
            if pos < 0 or pos + HORIZON >= len(df):
                continue
            day = df.index[pos]
            key = (tuple(sorted(basket.items())), day)
            if key not in state_cache:
                state_cache[key] = fx_state(fx, basket, day)
            st = state_cache[key]
            if st is None:
                continue
            rd = core.read(prof, wk, fx, basket, day)
            zz = z.iloc[pos]
            if rd is None or not np.isfinite(zz):
                continue
            y = 2 if zz > THR else 0 if zz < -THR else 1
            rows.append({"date": d, "ticker": t, "regime": rd.state.regime, "score": rd.score,
                         "stance": CLASS[rd.stance], "y": y, "z": float(zz), "gamma": rd.exposure.gamma,
                         "gamma_mkt": rd.exposure.gamma_market, "cert": rd.certainty["value"]})
            # exposure validity: next week's same-week reaction (estimate uses weeks <= d only)
            nxt = wk.stock.index[wk.stock.index > d]
            if len(nxt) and rd.exposure.beta_market is not None:
                n_ = nxt[0]
                if n_ in wk.fx.index and n_ in wk.market.index:
                    f = float(wk.fx.loc[n_])
                    if abs(f) > COND_MIN_MOVE:
                        adj = float(wk.stock.loc[n_]) - rd.exposure.beta_market * float(wk.market.loc[n_])
                        cond.append({"date": n_, "ticker": t,
                                     "hit": float(np.sign(rd.exposure.gamma * f) == np.sign(adj))})
        log(f"  {t:7s} evaluated weeks={len(rows) - n0:4d}  ({time.time() - t0:.0f}s)")

    P = pd.DataFrame(rows)
    C = pd.DataFrame(cond)
    P.to_csv(OUT_DIR / "fx_walkforward_panel.csv", index=False)
    ba = bal_acc(P["y"].to_numpy(), P["stance"].to_numpy())
    overall = max(0.0, (ba - 1 / 3) / (2 / 3))
    ic = spearman(P["score"].to_numpy(), P["z"].to_numpy())
    by_regime = {}
    for reg, g in P.groupby("regime"):
        b = bal_acc(g["y"].to_numpy(), g["stance"].to_numpy())
        sk = (b - 1 / 3) / (2 / 3)
        by_regime[reg] = {"n": int(len(g)), "bal_acc": round(b, 4), "skill": round(sk, 4),
                          "skill_shrunk": round(max(0.0, scoring.shrink(sk, len(g), overall, SHRINK_K)), 4),
                          "ic": round(spearman(g["score"].to_numpy(), g["z"].to_numpy()), 4),
                          "non_neutral_share": round(float((g["stance"] != 1).mean()), 4)}
    ba_ci = block_ci(P, lambda d: bal_acc(d["y"].to_numpy(), d["stance"].to_numpy()), draws)
    ic_ci = block_ci(P, lambda d: spearman(d["score"].to_numpy(), d["z"].to_numpy()), draws)
    cond_out = None
    if len(C):
        cond_out = {"n": int(len(C)), "hit": round(float(C["hit"].mean()), 4),
                    "ci": block_ci(C, lambda d: float(d["hit"].mean()), draws),
                    "min_move": COND_MIN_MOVE}
    card = {
        "version": "fx-walkforward-v2",
        "stance_rule": "stance-v2: bullish/bearish only in PKR stress, |score|>=0.20 and certainty>=0.30",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "oos_period": f"{P['date'].min().date()} to {P['date'].max().date()}",
        "n": int(len(P)),
        "n_stocks": int(P["ticker"].nunique()),
        "exposure_window_weeks": WINDOW_WEEKS,
        "target": "20-trading-day excess return vs KSE-100 / trailing volatility; AVOID<-0.5<HOLD<+0.5<BUY",
        "base_rates": {k: round(float(v), 4) for k, v in P["y"].value_counts(normalize=True).sort_index()
                       .rename({0: "AVOID", 1: "HOLD", 2: "BUY"}).items()},
        "non_neutral_share": round(float((P["stance"] != 1).mean()), 4),
        "bal_acc": {"value": round(ba, 4), "chance": round(1 / 3, 4), "ci": ba_ci},
        "skill_index": round(overall, 4),
        "ic": {"value": round(ic, 4), "ci": ic_ci},
        "by_regime": by_regime,
        "conditional": cond_out,
        "calls": {"buy": call_stats(P, 2, draws), "avoid": call_stats(P, 0, draws)},
        "verdict": {
            "decision_skill_established": bool(ba_ci[0] > 1 / 3),
            "ic_established": bool(ic_ci[0] > 0),
            "exposure_direction_established": bool(cond_out and cond_out["ci"][0] > 0.5),
        },
        "per_stock": {t: {"n": int(len(g)), "last_gamma": round(float(g["gamma"].iloc[-1]), 4),
                          "last_gamma_market": None if pd.isna(g["gamma_mkt"].iloc[-1]) else round(float(g["gamma_mkt"].iloc[-1]), 4),
                          "ic": round(spearman(g["score"].to_numpy(), g["z"].to_numpy()), 4)}
                      for t, g in P.groupby("ticker")},
    }
    return card


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=500, help="bootstrap draws for the 95% intervals")
    a = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log("FX agent walk-forward evaluation")
    card = run(a.boot)
    (OUT_DIR / "fx_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    log(f"\nwrote {OUT_DIR / 'fx_card.json'}")
    log(f"period {card['oos_period']}  n={card['n']} stock-weeks  non-neutral calls {card['non_neutral_share']:.1%}")
    log(f"balanced accuracy {card['bal_acc']['value']:.3f} CI {card['bal_acc']['ci']}  skill index {card['skill_index']:.3f}")
    log(f"rank IC {card['ic']['value']:+.4f} CI {card['ic']['ci']}")
    if card["conditional"]:
        c = card["conditional"]
        log(f"exposure direction hit (next week, |FX|>{c['min_move']:.1%}): {c['hit']:.3f} CI {c['ci']} n={c['n']}")
    for side, v in card["calls"].items():
        if v:
            log(f"  {side.upper():5s} calls n={v['n']:4d} hit {v['hit']:.3f} vs {v['base_same_dates']:.3f} same dates;"
                f" edge {v['edge']:+.3f} CI {v['edge_ci']}; z diff {v['z_diff']:+.3f} CI {v['z_diff_ci']}")
    for k, v in card["by_regime"].items():
        log(f"  {k:18s} n={v['n']:5d} bal_acc={v['bal_acc']:.3f} skill_shrunk={v['skill_shrunk']:.3f} ic={v['ic']:+.3f}")
    log(f"verdict: {card['verdict']}")


if __name__ == "__main__":
    main()
