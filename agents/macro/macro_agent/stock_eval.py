"""Research: per-stock evaluation of the Macro agent, following the MARS methodology (v4).

Pre-registered design (fixed in this file before the test period is run; see PREREG):
  Universe     the ten PSX stocks of methodology 4.2 (supplied dataset, adjusted close, from July 2016).
  Decisions    one per stock every 20 KSE-100 trading days (non-overlapping outcomes).
  Target       20-trading-day stock return in excess of the KSE-100 (methodology 4.8).
  Splits       Phase A: train Jul 2016 - Dec 2020, validate 2021, test Jan 2022 - Aug 2026 with annual
               expanding refits. A training row is used only if its outcome ended before the period starts.
  Methods      rules           the agent's sector-adjusted score (the reference baseline, RQ5)
               sector_beta     hierarchical regressions of excess return on the 5 market-level pillar scores:
                               ridge per sector, each stock shrunk to its sector (weight n/(n+K)), deviation capped
                               (methodology 4.3; literature review "strengthening the macro agent", move 2)
               gbt_constrained gradient-boosted trees pooled over stocks on the sector-adjusted pillar scores with
                               monotone (economic sign) constraints, plus sector indicators (methodology 4.3; move 5)
  Metrics      rank IC per decision date across stocks (cross-sectional) and pooled; hit rate; top-3 minus
               bottom-3 spread; per test year; per market state (evaluation-only proxy, see market_state()).
  Adoption     a trained model counts as better only if its IC beats the rules in >= 3 of the 5 test years AND
               the block-bootstrap probability that its mean IC advantage is positive is >= 0.90 (RQ5).
  Integrity    constants are design priors, never tuned on the test period; the test phase runs once
               (data/stock_eval_test.json); the effective sample is reported (distinct macro episodes).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .ml_research import xgb_fit
from .pipeline import MacroPipeline

TICKER_FILES = {"ENGROH": "ENGROH", "HBL": "HBL", "HUBC": "HUBC", "LUCK": "Lucky Cement", "OGDC": "OGDC",
                "PPL": "PPL", "PTCL": "PTCL", "SEARL": "SERL", "SYS": "Systems Limited", "UBL": "UBL"}
HORIZON = 20
TRAIN_START, VALID_START, TEST_START, TEST_END = "2016-07-01", "2021-01-01", "2022-01-01", "2026-08-31"
TEST_YEARS = [2022, 2023, 2024, 2025, 2026]
RIDGE_ALPHA = 5.0        # sector regressions
SHRINK_K = 60            # stock-to-sector shrinkage: weight on the stock's own beta = n / (n + K)
BETA_CAP = 0.02          # max |stock beta - sector beta| per pillar (return per unit pillar score)
BOOT_BLOCK, BOOT_REPS, BOOT_P = 3, 2000, 0.90
PREREG = {k: v for k, v in {"HORIZON": HORIZON, "TRAIN_START": TRAIN_START, "VALID_START": VALID_START,
                                "TEST_START": TEST_START, "TEST_END": TEST_END, "RIDGE_ALPHA": RIDGE_ALPHA,
                                "SHRINK_K": SHRINK_K, "BETA_CAP": BETA_CAP, "BOOT_P": BOOT_P}.items()}
METHODS = ["rules", "sector_beta", "gbt_constrained"]


@dataclass
class StockEvalResult:
    report: dict
    panel: pd.DataFrame
    path_md: Path | None = None
    path_json: Path | None = None


# ------------------------------------------------------------------------------------------------ data
def load_prices(folder: Path) -> pd.DataFrame:
    """Adjusted close per ticker (date x ticker). Non-numeric cells ('-') are dropped."""
    out = {}
    for t, stem in TICKER_FILES.items():
        f = folder / f"{stem}.xlsx"
        if not f.exists():
            continue
        d = pd.read_excel(f, usecols=["Date", "Adj. Close"])
        s = pd.to_numeric(d["Adj. Close"], errors="coerce")
        s.index = pd.to_datetime(d["Date"])
        out[t] = s[s > 0].groupby(level=0).last().sort_index()
    if not out:
        raise FileNotFoundError(f"no stock files in {folder}")
    return pd.DataFrame(out)


def decision_panel(kse: pd.Series, prices: pd.DataFrame) -> pd.DataFrame:
    """Every 20th KSE trading day from TRAIN_START; excess return over the next 20 trading days."""
    k = kse.dropna().sort_index()
    k = k[k.index >= TRAIN_START]
    days = k.index
    rows = []
    for i in range(0, len(days) - HORIZON, HORIZON):
        t, e = days[i], days[i + HORIZON]
        if t > pd.Timestamp(TEST_END):
            break
        mkt = k.iloc[i + HORIZON] / k.iloc[i] - 1
        for tk in prices.columns:
            p = prices[tk].dropna()
            if p.empty or t < p.index[0] or e > p.index[-1]:
                continue
            p0, p1 = p.asof(t), p.asof(e)
            if pd.notna(p0) and pd.notna(p1):
                rows.append({"date": t, "label_end": e, "ticker": tk, "y": p1 / p0 - 1 - mkt, "mkt_ret": mkt})
    return pd.DataFrame(rows)


def market_state(kse: pd.Series) -> pd.Series:
    """Evaluation-only proxy for the regime layer (the RO2 HMM is not built yet), close to the methodology 4.5
    fallback rule without the stress index: Bull = above the 200-day average with a positive 13-week return,
    Bear = below it with a negative 13-week return, Neutral otherwise. Uses data up to t only."""
    k = kse.dropna().sort_index()
    above = k > k.rolling(200, min_periods=150).mean()
    r13 = k / k.shift(65) - 1
    st = pd.Series("Neutral", index=k.index, dtype=object)
    st[above & (r13 > 0)] = "Bull"
    st[~above & (r13 < 0)] = "Bear"
    return st


def attach_scores(panel: pd.DataFrame, pipe: MacroPipeline) -> tuple[pd.DataFrame, list[str]]:
    cfg = pipe.cfg
    cache: dict[str, tuple] = {}

    def series_for(tk: str | None):
        key = json.dumps(cfg.multipliers(tk), sort_keys=True)
        if key not in cache:
            _, sf, _, _ = pipe.score_series(tk)
            cache[key] = (sf.composite, sf.pillars)
        return cache[key]

    mcomp, mpil = series_for(None)
    pills = list(mpil.columns)
    out = []
    for tk, g in panel.groupby("ticker"):
        comp, pil = series_for(tk)
        g = g.copy()
        g["sector"] = cfg.sector_of(tk) or "other"
        g["rules"] = comp.reindex(g["date"]).to_numpy()
        for p in pills:
            g[f"adj_{p}"] = pil[p].reindex(g["date"]).to_numpy()
            g[f"mkt_{p}"] = mpil[p].reindex(g["date"]).to_numpy()
        g["mkt_score"] = mcomp.reindex(g["date"]).to_numpy()
        out.append(g)
    return pd.concat(out).sort_values(["date", "ticker"]).reset_index(drop=True), pills


# ------------------------------------------------------------------------------------------------ models
def _ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    xm, ym = X.mean(0), y.mean()
    A = X - xm
    b = np.linalg.solve(A.T @ A + alpha * np.eye(X.shape[1]), A.T @ (y - ym))
    return float(ym - xm @ b), b


def fit_sector_beta(tr: pd.DataFrame, cols: list[str]) -> dict:
    model = {}
    for sec, g in tr.groupby("sector"):
        X, y = g[cols].fillna(0.0).to_numpy(), g["y"].to_numpy()
        a_s, b_s = _ridge(X, y, RIDGE_ALPHA)
        for tk, h in g.groupby("ticker"):
            a_i, b_i = _ridge(h[cols].fillna(0.0).to_numpy(), h["y"].to_numpy(), RIDGE_ALPHA)
            w = len(h) / (len(h) + SHRINK_K)
            b = b_s + np.clip(w * (b_i - b_s), -BETA_CAP, BETA_CAP)
            model[tk] = (a_s + w * (a_i - a_s), b)
    return model


def predict_sector_beta(model: dict, te: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Macro-driven part only (no intercept): a stock's past average excess return is not a macro signal."""
    X = te[cols].fillna(0.0).to_numpy()
    return np.array([x @ model[tk][1] if tk in model else np.nan for tk, x in zip(te["ticker"], X)])


def gbt_inputs(df: pd.DataFrame, pills: list[str], sectors: list[str]) -> pd.DataFrame:
    X = df[[f"adj_{p}" for p in pills]].astype(float).copy()
    for s in sectors:
        X[f"sec_{s}"] = (df["sector"] == s).astype(float)
    return X


def run_methods(panel: pd.DataFrame, pills: list[str], blocks: list[tuple[str, str]]) -> pd.DataFrame:
    """Expanding refit at the start of each block; returns predictions for the block rows."""
    import xgboost as xgb
    mkt_cols = [f"mkt_{p}" for p in pills]
    sectors = sorted(panel["sector"].unique())
    out = []
    for start, end in blocks:
        tr = panel[(panel["label_end"] < pd.Timestamp(start)) & panel["y"].notna()].copy()
        # remove each stock's own average excess return so the models can only rank stocks through macro inputs
        tr["y"] = tr["y"] - tr.groupby("ticker")["y"].transform("mean")
        te = panel[(panel["date"] >= pd.Timestamp(start)) & (panel["date"] <= pd.Timestamp(end))].copy()
        if te.empty or len(tr) < 100:
            continue
        sb = fit_sector_beta(tr, mkt_cols)
        te["sector_beta"] = predict_sector_beta(sb, te, mkt_cols)
        Xtr = gbt_inputs(tr, pills, sectors)
        mono = tuple([1] * len(pills) + [0] * len(sectors))
        booster = xgb_fit(Xtr, tr["y"], mono)
        te["gbt_constrained"] = booster.predict(xgb.DMatrix(gbt_inputs(te, pills, sectors)))
        te["fit_rows"] = len(tr)
        out.append(te)
    return pd.concat(out) if out else pd.DataFrame()


# ------------------------------------------------------------------------------------------------ metrics
def per_date_ic(df: pd.DataFrame, col: str) -> pd.Series:
    def ic(g):
        if g[col].nunique() < 2 or len(g) < 4:
            return np.nan
        return stats.spearmanr(g[col], g["y"]).statistic
    return df.groupby("date")[[col, "y"]].apply(ic).dropna()


def spread(df: pd.DataFrame, col: str) -> float:
    def one(g):
        g = g.sort_values(col)
        if g[col].nunique() < 2 or len(g) < 6:
            return np.nan
        return g["y"].tail(3).mean() - g["y"].head(3).mean()
    return float(df.groupby("date")[[col, "y"]].apply(one).mean())


def block_boot_p(diff: pd.Series, block: int = BOOT_BLOCK, reps: int = BOOT_REPS, seed: int = 0) -> float:
    d = diff.dropna().to_numpy()
    n = len(d)
    if n < 2 * block:
        return float("nan")
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(reps):
        st = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        means.append(np.concatenate([d[s:s + block] for s in st])[:n].mean())
    return float(np.mean(np.array(means) > 0))


def boot_ci(x: pd.Series, block: int = BOOT_BLOCK, reps: int = BOOT_REPS, seed: int = 1) -> list[float | None]:
    d = x.dropna().to_numpy()
    n = len(d)
    if n < 2 * block:
        return [None, None]
    rng = np.random.default_rng(seed)
    means = [np.concatenate([d[s:s + block] for s in rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))])[:n].mean()
             for _ in range(reps)]
    return [float(np.percentile(means, 5)), float(np.percentile(means, 95))]


def summarize(df: pd.DataFrame, col: str) -> dict:
    ics = per_date_ic(df, col)
    pooled = df[[col, "y"]].dropna()
    return {"n_obs": len(pooled), "n_dates_with_ic": len(ics),
            "ic_cross_sectional": None if ics.empty else float(ics.mean()), "ic_ci90": boot_ci(ics),
            "ic_pooled": float(stats.spearmanr(pooled[col], pooled["y"]).statistic) if len(pooled) > 10 else None,
            "hit": float(np.mean(np.sign(pooled[col]) == np.sign(pooled["y"]))) if len(pooled) else None,
            "top3_minus_bottom3": spread(df, col)}


def effective_sample(df: pd.DataFrame) -> dict:
    m = df.drop_duplicates("date").set_index("date")["mkt_score"].dropna()
    rho = float(m.autocorr(1)) if len(m) > 3 else float("nan")
    n = len(m)
    state = np.sign(m.where(m.abs() >= 0.2, 0.0))
    return {"decision_dates": n, "stock_decisions": int(df["y"].notna().sum()), "macro_score_ar1": rho,
            "n_eff_dates": float(n * (1 - rho) / (1 + rho)) if n and not np.isnan(rho) else None,
            "distinct_macro_episodes": int((state != state.shift()).sum())}


def adoption(test: pd.DataFrame, model: str) -> dict:
    ic_r, ic_m = per_date_ic(test, "rules"), per_date_ic(test, model)
    by_year = {}
    for yr in TEST_YEARS:
        r = ic_r[ic_r.index.year == yr]
        m = ic_m[ic_m.index.year == yr]
        by_year[yr] = {"rules": None if r.empty else float(r.mean()), model: None if m.empty else float(m.mean())}
    wins = sum(1 for v in by_year.values() if v["rules"] is not None and v[model] is not None and v[model] > v["rules"])
    # dates where the rules have no cross-sectional IC (all ten scores equal) count as rules IC = 0
    diff = (ic_m - ic_r.reindex(ic_m.index).fillna(0.0)).dropna()
    p = block_boot_p(diff)
    return {"ic_by_year": by_year, "years_better": wins, "boot_p_better": p,
            "adopted": bool(wins >= 3 and p >= BOOT_P)}


# ------------------------------------------------------------------------------------------------ run
def run_stock_eval(pipe: MacroPipeline, phase: str = "validate", force: bool = False,
                   out_dir: str | Path | None = None) -> StockEvalResult:
    cfg = pipe.cfg
    prices = load_prices(cfg.root / "data" / "manual" / "stocks")
    kse = pipe.kse100()
    panel, pills = attach_scores(decision_panel(kse, prices), pipe)
    panel["state"] = market_state(kse).reindex(panel["date"]).to_numpy()
    report = {"generated_at": datetime.now(timezone.utc).isoformat(), "model_version": cfg.model_version,
              "phase": phase, "prereg": PREREG, "tickers": sorted(panel["ticker"].unique()),
              "scored_features": list(cfg.active_features())}

    valid = run_methods(panel, pills, [(VALID_START, "2021-12-31")])
    report["validation_2021"] = {m: summarize(valid, m) for m in METHODS}
    result_panel = valid
    if phase == "test":
        marker = cfg.root / "data" / "stock_eval_test.json"
        if marker.exists() and not force:
            raise RuntimeError(f"test period already used ({marker}); results are final")
        blocks = [(f"{y}-01-01", f"{y}-12-31" if y < 2026 else TEST_END) for y in TEST_YEARS]
        test = run_methods(panel, pills, blocks)
        report["test"] = {m: summarize(test, m) for m in METHODS}
        report["test_by_state"] = {st: {m: summarize(g, m) for m in METHODS} for st, g in test.groupby("state")}
        report["adoption"] = {m: adoption(test, m) for m in ("sector_beta", "gbt_constrained")}
        report["effective_sample"] = effective_sample(test)
        report["rules_identical_dates_share"] = float(test.groupby("date")["rules"].nunique().le(2).mean())
        marker.write_text(json.dumps({"run_at": report["generated_at"], "model_version": cfg.model_version}), encoding="utf-8")
        result_panel = test
    od = Path(out_dir) if out_dir else cfg.root / "reports" / "stock_eval"
    od.mkdir(parents=True, exist_ok=True)
    res = StockEvalResult(report, result_panel, od / f"stock_eval_{phase}.md", od / f"stock_eval_{phase}.json")
    res.path_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    res.path_md.write_text(render_md(report), encoding="utf-8")
    result_panel.to_csv(od / f"stock_eval_{phase}_panel.csv", index=False)
    return res


def _f(x, fmt="{:+.3f}") -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else fmt.format(x)


def _rows(res: dict) -> list[str]:
    L = ["| method | obs | cross-sectional IC | 90% CI | pooled IC | hit | top3-bottom3 (20d) |", "|---|---|---|---|---|---|---|"]
    for m, v in res.items():
        ci = v["ic_ci90"]
        L.append(f"| {m} | {v['n_obs']} | {_f(v['ic_cross_sectional'])} | [{_f(ci[0])}, {_f(ci[1])}] | {_f(v['ic_pooled'])} | "
                 f"{_f(v['hit'], '{:.2f}')} | {_f(v['top3_minus_bottom3'], '{:+.2%}')} |")
    return L


def render_md(r: dict) -> str:
    L = ["# Macro agent: per-stock evaluation (methodology Phase A)", "",
         f"Generated {r['generated_at']} - {r['model_version']} - phase: {r['phase']}", "",
         (f"Target: {HORIZON}-day return in excess of the KSE-100, one decision per stock every {HORIZON} trading days. "
         f"Stocks: {', '.join(r['tickers'])}."), "", "## Validation (2021; constants fixed in advance, reported only)", ""]
    L += _rows(r["validation_2021"])
    if "test" in r:
        L += ["", f"## Test (Jan 2022 - {TEST_END}, annual expanding refit; run once)", ""] + _rows(r["test"])
        L += ["", "### By market state (evaluation-only proxy)", ""]
        for st, res in r["test_by_state"].items():
            L += [f"**{st}**", ""] + _rows(res) + [""]
        L += ["### RQ5 adoption rule (>= 3 of 5 years better and bootstrap P >= 0.90)", "",
              "| model | years better | bootstrap P | adopted | IC by year (rules / model) |", "|---|---|---|---|---|"]
        for m, a in r["adoption"].items():
            yrs = "; ".join(f"{y}: {_f(v['rules'])} / {_f(v[m])}" for y, v in a["ic_by_year"].items())
            L.append(f"| {m} | {a['years_better']} / 5 | {_f(a['boot_p_better'], '{:.2f}')} | {a['adopted']} | {yrs} |")
        e = r["effective_sample"]
        L += ["", (f"Effective sample: {e['decision_dates']} decision dates, {e['stock_decisions']} stock decisions; "
              f"market macro score AR(1) = {_f(e['macro_score_ar1'], '{:.2f}')}, effective independent dates ~ "
              f"{_f(e['n_eff_dates'], '{:.0f}')}, distinct macro episodes = {e['distinct_macro_episodes']}. "
              f"Share of dates where the rules give (almost) the same score to every stock: {r['rules_identical_dates_share']:.0%}.")]
    return "\n".join(L) + "\n"
