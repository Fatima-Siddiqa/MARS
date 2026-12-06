"""Research only: literature-based monthly return-forecasting models vs the rule-based macro score.

Target: next-month KSE-100 log return from month-end closes (daily KSE-100 -> no averaging artefact).
Inputs at month-end t: the agent's own as-of oriented feature scores (higher = more bullish), so the pipeline's
no-look-ahead guarantees carry over. Every model is re-estimated each month on an expanding window that uses only
rows whose label was observed by t (XGBoost: once a year, for cost).

Candidates (each is a standard reference point in the return-predictability literature):
  hist_mean            prevailing historical mean, the benchmark (Welch & Goyal 2008)
  rules / rules_ols    the current agent score (ranked as is / linearly calibrated)
  combo_{mean,median,trimmed,dmsfe}
                       combinations of univariate predictive regressions (Rapach, Strauss & Zhou 2010)
  combo_mean_ct        the same with Campbell & Thompson (2008) restrictions: slope must have the economic sign
                       (>= 0 for oriented scores) and the forecast is floored at zero
  kitchen_sink         OLS on all predictors (Welch & Goyal's comparison model)
  ridge                shrinkage regression
  pca1 / pca2          diffusion index: OLS on the first principal components (Ludvigson & Ng 2007; Neely et al. 2014)
  xgb_mono             shallow monotone-constrained gradient boosting
  ar1                  AR(1) on market returns (time-series baseline)

Evaluation (development period only; the lock-box is used once, for the selected model):
  R2_OS vs the historical mean with the Clark & West (2007) MSFE-adjusted test, Spearman IC with block-bootstrap CI,
  directional hit rate, and the annualised certainty-equivalent return gain of a mean-variance investor
  (risk aversion 3, weight in [0, 1.5]; Campbell & Thompson 2008).
Selection rule (fixed before looking at results): highest R2_OS among models with Clark-West p < 0.10 and
R2_OS > 0; ties -> higher CER gain. If none qualifies, the rules are kept.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .ml_research import block_bootstrap_ic, build_dataset, xgb_fit
from .pipeline import MacroPipeline

GAMMA = 3.0          # risk aversion for the CER gain
VAR_WINDOW = 60      # months of returns used for the investor's variance estimate
MIN_TRAIN = 60       # months before the first out-of-sample forecast
DMSFE_THETA = 0.9


@dataclass
class SearchResult:
    report: dict
    predictions: pd.DataFrame
    path_md: Path | None = None
    path_json: Path | None = None


# ------------------------------------------------------------------------------ model pieces (train -> forecast)
def _ols(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    X = np.column_stack([np.ones(len(x)), x])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b[0], b[1:]


def univariate_forecasts(tr: pd.DataFrame, x_now: pd.Series, feats: list[str], ct: bool = False) -> pd.Series:
    out = {}
    for f in feats:
        d = tr[[f, "y"]].dropna()
        if len(d) < 24 or pd.isna(x_now[f]):
            continue
        a, b = _ols(d[[f]].to_numpy(), d["y"].to_numpy())
        if ct and b[0] < 0:          # Campbell-Thompson: wrong economic sign -> use the mean
            out[f] = d["y"].mean()
        else:
            out[f] = a + b[0] * x_now[f]
    return pd.Series(out, dtype=float)


def pca_forecast(tr: pd.DataFrame, x_now: pd.Series, feats: list[str], k: int) -> float:
    X = tr[feats].fillna(0.0).to_numpy()
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    _, _, vt = np.linalg.svd(Z, full_matrices=False)
    W = vt[:k].T
    a, b = _ols(Z @ W, tr["y"].to_numpy())
    z_now = (x_now[feats].fillna(0.0).to_numpy() - mu) / sd
    return float(a + (z_now @ W) @ b)


def ridge_forecast(tr: pd.DataFrame, x_now: pd.Series, feats: list[str], alpha: float) -> float:
    X = tr[feats].fillna(0.0).to_numpy()
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    A = (X - mu) / sd
    y = tr["y"].to_numpy()
    w = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (y - y.mean()))
    return float(y.mean() + ((x_now[feats].fillna(0.0).to_numpy() - mu) / sd) @ w)


# ------------------------------------------------------------------------------ recursive out-of-sample engine
def recursive_forecasts(data: pd.DataFrame, feats: list[str], alpha: float, start: int) -> pd.DataFrame:
    """One forecast per month t >= start, using rows 0..t-1 (their next-month labels are known at t)."""
    rows, uni_err = [], {f: [] for f in feats}   # univariate OOS errors feed the DMSFE weights
    xgb_model, xgb_year = None, None
    for t in range(start, len(data)):
        tr, now = data.iloc[:t], data.iloc[t]
        tr = tr.dropna(subset=["y"])
        r = {"date": data.index[t], "y": now["y"], "hist_mean": tr["y"].mean(), "rules": now["rule_score"]}
        a, b = _ols(tr[["rule_score"]].to_numpy(), tr["y"].to_numpy())
        r["rules_ols"] = a + b[0] * now["rule_score"]
        uf = univariate_forecasts(tr, now, feats)
        uf_ct = univariate_forecasts(tr, now, feats, ct=True)
        if len(uf):
            r["combo_mean"] = uf.mean()
            r["combo_median"] = uf.median()
            r["combo_trimmed"] = uf.drop([uf.idxmax(), uf.idxmin()]).mean() if len(uf) > 4 else uf.mean()
            disc = {f: sum(DMSFE_THETA ** (len(e) - 1 - i) * e[i] ** 2 for i in range(len(e))) for f, e in uni_err.items() if len(e) >= 12}
            if disc:
                inv = pd.Series({f: 1 / v for f, v in disc.items() if f in uf.index and v > 0})
                r["combo_dmsfe"] = float((uf[inv.index] * inv).sum() / inv.sum()) if len(inv) else uf.mean()
            else:
                r["combo_dmsfe"] = uf.mean()
            r["combo_mean_ct"] = max(0.0, uf_ct.mean())
        X = tr[feats].fillna(0.0)
        a, b = _ols(X.to_numpy(), tr["y"].to_numpy())
        r["kitchen_sink"] = a + now[feats].fillna(0.0).to_numpy() @ b
        r["ridge"] = ridge_forecast(tr, now, feats, alpha)
        r["pca1"] = pca_forecast(tr, now, feats, 1)
        r["pca2"] = pca_forecast(tr, now, feats, 2)
        m = tr[["mom1", "y"]].dropna()
        a, b = _ols(m[["mom1"]].to_numpy(), m["y"].to_numpy())
        r["ar1"] = a + b[0] * (0.0 if pd.isna(now["mom1"]) else now["mom1"])
        if xgb_model is None or data.index[t].year != xgb_year:
            xgb_model, xgb_year = xgb_fit(tr[feats], tr["y"], tuple(1 for _ in feats)), data.index[t].year
        import xgboost as xgb
        r["xgb_mono"] = float(xgb_model.predict(xgb.DMatrix(now[feats].to_frame().T.astype(float)))[0])
        rows.append(r)
        if not pd.isna(now["y"]):    # once y_t is realised, record each univariate model's error
            for f, v in uf.items():
                uni_err[f].append(now["y"] - v)
    return pd.DataFrame(rows).set_index("date")


# ------------------------------------------------------------------------------ evaluation
def clark_west(y: np.ndarray, bench: np.ndarray, model: np.ndarray) -> float:
    """One-sided p-value of the Clark-West MSFE-adjusted statistic (H1: model beats the nested benchmark)."""
    f = (y - bench) ** 2 - ((y - model) ** 2 - (bench - model) ** 2)
    if f.std(ddof=1) == 0:
        return float("nan")
    t = f.mean() / (f.std(ddof=1) / np.sqrt(len(f)))
    return float(1 - stats.norm.cdf(t))


def cer_gain(y: pd.Series, model: pd.Series, bench: pd.Series, hist_var: pd.Series) -> float:
    def cer(fc):
        w = (fc / (GAMMA * hist_var)).clip(0.0, 1.5)
        rp = w * y
        return rp.mean() - 0.5 * GAMMA * rp.var()
    return float((cer(model) - cer(bench)) * 12 * 100)   # annualised, percentage points


def evaluate(pred: pd.DataFrame, name: str, hist_var: pd.Series) -> dict:
    d = pd.DataFrame({"p": pred[name], "b": pred["hist_mean"], "y": pred["y"]}).dropna()
    y, p, b = d["y"].to_numpy(), d["p"].to_numpy(), d["b"].to_numpy()
    ic = stats.spearmanr(p, y).statistic
    lo, hi = block_bootstrap_ic(p, y)
    out = {"n": len(d), "ic": float(ic), "ic_ci90": [lo, hi], "hit": float(np.mean(np.sign(p) == np.sign(y)))}
    if name != "rules":   # the raw rule score is not a return forecast: rank metrics only
        out["r2_os"] = float(1 - np.sum((y - p) ** 2) / np.sum((y - b) ** 2))
        out["cw_p"] = clark_west(y, b, p) if name != "hist_mean" else None
        out["cer_gain_pct"] = cer_gain(d["y"], d["p"], d["b"], hist_var.reindex(d.index)) if name != "hist_mean" else 0.0
    return out


def select(results: dict) -> tuple[str, str]:
    ok = {k: v for k, v in results.items() if k not in ("hist_mean", "rules") and v.get("r2_os") is not None
          and v["r2_os"] > 0 and v.get("cw_p") is not None and v["cw_p"] < 0.10}
    if not ok:
        return "rules", "no model has R2_OS > 0 with Clark-West p < 0.10: the rules are kept"
    best = max(ok, key=lambda k: (round(ok[k]["r2_os"], 4), ok[k]["cer_gain_pct"]))
    return best, f"{best}: highest R2_OS among {sorted(ok)} (all R2_OS > 0, Clark-West p < 0.10)"


def run_model_search(pipe: MacroPipeline, out_dir: str | Path | None = None, lockbox: bool = False,
                     force: bool = False) -> SearchResult:
    cfg = pipe.cfg
    data, g = build_dataset(pipe)
    data = data.rename(columns={"next": "y"})
    feats = [f for f in g["features"] if data[f].notna().sum() > 0]
    lock = pd.Timestamp(cfg.evaluation["lockbox_start"])
    alpha = float(cfg.evaluation.get("ridge_alpha", 10.0))
    month_end_label = data.index + pd.offsets.MonthEnd(1)
    dev = data[month_end_label < lock]
    hist_var = data["y"].shift(1).rolling(VAR_WINDOW, min_periods=24).var()   # known at t (excludes y_t)

    pred = recursive_forecasts(dev, feats, alpha, MIN_TRAIN)
    names = [c for c in pred.columns if c != "y"]
    results = {n: evaluate(pred, n, hist_var) for n in names}
    chosen, why = select(results)
    report = {"generated_at": datetime.now(timezone.utc).isoformat(), "model_version": cfg.model_version,
              "design": {"target": "next-month KSE-100 log return (month-end closes)", "min_train_months": MIN_TRAIN,
                         "dev_oos": [str(pred.index.min().date()), str(pred.index.max().date())],
                         "lockbox_start": str(lock.date()), "features": [f[2:] for f in feats], "gamma": GAMMA},
              "dev_results": results, "selected": chosen, "selection_reason": why}

    lb_pred = None
    if lockbox:
        marker = cfg.root / "data" / "model_search_lockbox.json"
        if marker.exists() and not force:
            raise RuntimeError(f"lock-box already used ({marker}); results are final")
        full = data[data["y"].notna()]
        lb_pred = recursive_forecasts(full, feats, alpha, int((full.index < lock).sum()))
        lb_names = sorted({"hist_mean", "rules", "rules_ols", chosen})
        report["lockbox"] = {"period": [str(lb_pred.index.min().date()), str(lb_pred.index.max().date())],
                             "results": {n: evaluate(lb_pred, n, hist_var) for n in lb_names}}
        marker.write_text(json.dumps({"run_at": report["generated_at"], "selected": chosen}), encoding="utf-8")

    out = SearchResult(report, pred)
    od = Path(out_dir) if out_dir else cfg.root / "reports" / "model_search"
    od.mkdir(parents=True, exist_ok=True)
    out.path_json, out.path_md = od / "model_search.json", od / "model_search.md"
    out.path_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    out.path_md.write_text(render_md(report), encoding="utf-8")
    pred.to_csv(od / "dev_predictions.csv")
    if lb_pred is not None:
        lb_pred.to_csv(od / "lockbox_predictions.csv")
    return out


def _f(x, fmt="{:+.3f}") -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else fmt.format(x)


def _table(res: dict) -> list[str]:
    L = ["| model | n | R2_OS | Clark-West p | IC | IC 90% CI | hit | CER gain (%/yr) |", "|---|---|---|---|---|---|---|---|"]
    for k, v in sorted(res.items(), key=lambda kv: -(kv[1].get("r2_os") if kv[1].get("r2_os") is not None else -9)):
        ci = v["ic_ci90"]
        L.append(f"| {k} | {v['n']} | {_f(v.get('r2_os'), '{:+.2%}')} | {_f(v.get('cw_p'), '{:.3f}')} | {_f(v['ic'])} | "
                 f"[{_f(ci[0])}, {_f(ci[1])}] | {v['hit']:.2f} | {_f(v.get('cer_gain_pct'), '{:+.2f}')} |")
    return L


def render_md(r: dict) -> str:
    d = r["design"]
    L = ["# Macro model search (literature models vs rules)", "", f"Generated {r['generated_at']} - {r['model_version']}", "",
         (f"Target: {d['target']}. Development out-of-sample: {d['dev_oos'][0]} to {d['dev_oos'][1]} "
         f"(expanding window, {d['min_train_months']} initial months). Lock-box from {d['lockbox_start']}."), "",
         f"**Selected:** {r['selected']} - {r['selection_reason']}", "", "## Development period", ""]
    L += _table(r["dev_results"])
    if "lockbox" in r:
        L += ["", f"## Lock-box (run once): {r['lockbox']['period'][0]} to {r['lockbox']['period'][1]}", ""]
        L += _table(r["lockbox"]["results"])
    return "\n".join(L) + "\n"
