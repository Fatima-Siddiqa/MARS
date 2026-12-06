"""Pre-registered training and evaluation (docs/forensics_preregistration.md).

Run from backend/:  python -m scripts.forensics_train
"""
import platform
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from app.agents.forensics import model as M
from app.agents.forensics.features import ML_BANK, ML_CORP, build_panel
from app.agents.forensics.rules import rule_severity_frame, score_from
from app.agents.forensics.simulate import SCHEMES, simulate
from app.ingestion.prices import load_benchmark, load_stock
from app.ingestion.statements import STATEMENTS_DIR

KINDS = ["logit", "forest", "gbt"]
TEST_SEED = 12345            # test manipulations use a different seed from training ones
N_BOOT, BOOT_P, MIN_WINS = 2000, 0.90, 5
VAL = ("2023-06-01", "2024-12-31")   # validation window only; 2025+ is locked
HORIZON = 20


def auc(y, s) -> float:
    s = np.asarray(s, float)
    m = ~np.isnan(s)
    y = np.asarray(y)[m]
    return float(roc_auc_score(y, s[m])) if len(np.unique(y)) == 2 else float("nan")


def choose_kind(corp: pd.DataFrame) -> tuple[str, dict]:
    """Company-grouped CV on non-Pakistani companies only."""
    d = corp[corp["country"] != "Pakistan"].reset_index(drop=True)
    res = {}
    for kind in KINDS:
        fold = []
        for tr, te in GroupKFold(5).split(d, groups=d["key"]):
            m = M.Manipulation(kind).fit(d.iloc[tr].reset_index(drop=True))
            sim = simulate(d.iloc[te].reset_index(drop=True), SCHEMES, TEST_SEED)
            fold.append(auc(sim["y"], m.prob(sim)))
        res[kind] = {"mean_auc": float(np.mean(fold)), "sd": float(np.std(fold))}
    return max(res, key=lambda k: res[k]["mean_auc"]), res


def _company_scores(corp: pd.DataFrame, kind: str, t: str) -> pd.DataFrame:
    """T1-T3 scores of one held-out PSX company, plus percentiles of its rows."""
    with threadpool_limits(1):
        train = corp[corp["key"] != t].reset_index(drop=True)
        foreign = corp[corp["country"] != "Pakistan"].reset_index(drop=True)
        sim = simulate(corp[corp["key"] == t].reset_index(drop=True), SCHEMES, TEST_SEED)
        out = sim[["key", "period", "y", "scheme", "m_score", "tata"]].copy()
        out["f_rule"] = rule_severity_frame(sim, False)
        pair = M.fit_pair(train, ML_CORP, kind)
        out["clf_t1"], out["if_t1"] = pair["clf"].prob(sim), pair["if"].score(sim)
        out["clf_pct"], out["if_pct"] = pair["clf"].percentile(sim), pair["if"].percentile(sim)
        out["clf_t2"] = M.Manipulation(kind).fit(foreign).prob(sim)
        out["if_t2"] = M.Anomaly(ML_CORP).fit(foreign).score(sim)
        for s in SCHEMES:
            m3 = M.Manipulation(kind, [x for x in SCHEMES if x != s]).fit(train)
            use = out["scheme"].isin([s, "none"])
            out.loc[use, f"t3_{s}"] = m3.prob(sim[use])
    return out


def held_out_scores(corp: pd.DataFrame, kind: str) -> pd.DataFrame:
    """T1, T2 and T3 scores for every (real and manipulated) row of every PSX non-bank company."""
    psx = sorted(corp.loc[corp["country"] == "Pakistan", "key"].unique())
    return pd.concat(joblib.Parallel(n_jobs=-2)(
        joblib.delayed(_company_scores)(corp, kind, t) for t in psx), ignore_index=True)


def t3_table(d: pd.DataFrame) -> dict:
    res = {}
    for s in SCHEMES:
        x = d[d["scheme"].isin([s, "none"])]
        res[s] = {"classifier_unseen": auc(x["y"], x[f"t3_{s}"]),
                  "classifier_seen": auc(x["y"], x["clf_t1"]),
                  "m_score": auc(x["y"], x["m_score"]), "f_rule": auc(x["y"], x["f_rule"]),
                  "isolation_forest": auc(x["y"], x["if_t1"])}
    res["mean"] = {k: float(np.mean([res[s][k] for s in SCHEMES])) for k in res[SCHEMES[0]]}
    return res


def pooled_by_company(d: pd.DataFrame, col: str) -> dict:
    return {t: round(auc(g["y"], g[col]), 4) for t, g in d.groupby("key")}


def boot_diff(d: pd.DataFrame, a: str, b: str, seed: int = 0) -> tuple[float, list[float]]:
    """P(AUC_a > AUC_b) and 90% interval of the difference, resampling companies."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in d.groupby("key")]
    diffs = []
    for _ in range(N_BOOT):
        s = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        diffs.append(auc(s["y"], s[a]) - auc(s["y"], s[b]))
    return float(np.mean(np.array(diffs) > 0)), [float(x) for x in np.percentile(diffs, [5, 95])]


def recall_at_fpr(d: pd.DataFrame, col: str, fpr: float = 0.10) -> float:
    neg, pos = d.loc[d["y"] == 0, col].dropna(), d.loc[d["y"] == 1, col].dropna()
    return float((pos > np.quantile(neg, 1 - fpr)).mean())


def adopt(d: pd.DataFrame, col: str) -> dict:
    comps = {c: auc(d["y"], d[c]) for c in ("m_score", "f_rule")}
    best = max(comps, key=comps.get)
    per = {c: pooled_by_company(d, c) for c in (col, "m_score", "f_rule")}
    wins = sum(per[col][t] > max(per["m_score"][t], per["f_rule"][t]) for t in per[col])
    p, ci = boot_diff(d, col, best)
    return {"auc": auc(d["y"], d[col]), "comparators": comps, "better_comparator": best,
            "company_auc": per, "companies_won": wins, "n_companies": len(per[col]),
            "bootstrap_p": p, "auc_diff_90ci": ci,
            "recall_at_10pct_fpr": {c: recall_at_fpr(d, c) for c in (col, "m_score", "f_rule")},
            "pass_1_and_2": bool(wins >= MIN_WINS and p >= BOOT_P)}


# --- real outcomes -----------------------------------------------------------------------------

def _real_scores(corp: pd.DataFrame, kind: str, t: str) -> pd.DataFrame:
    with threadpool_limits(1):
        tr, te = corp[corp["key"] != t].reset_index(drop=True), corp[corp["key"] == t].copy()
        te["clf"] = M.Manipulation(kind).fit(tr).prob(te)
        te["iforest"] = M.Anomaly(ML_CORP).fit(tr).score(te)
    return te


def oos_real_scores(corp: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Scores of the real rows from models that never saw that company."""
    d = pd.concat(joblib.Parallel(n_jobs=-2)(
        joblib.delayed(_real_scores)(corp, kind, t) for t in corp["key"].unique()))
    d["f_rule"] = rule_severity_frame(d, False)
    return d


def deterioration(d: pd.DataFrame) -> dict:
    """Trailing net income at +4 quarters below half of today's, or negative (from a profit)."""
    d = d.sort_values(["key", "period"]).copy()
    fut = d.groupby("key").apply(
        lambda g: pd.Series(
            [g.loc[(g["period"] - (p + pd.DateOffset(years=1))).abs() <= pd.Timedelta(days=20),
                   "ni"].max() for p in g["period"]], index=g.index),
        include_groups=False)
    d["ni_next"] = fut.droplevel(0) if isinstance(fut.index, pd.MultiIndex) else fut
    d = d[(d["ni"] > 0) & d["ni_next"].notna()]
    d["y"] = (d["ni_next"] < 0.5 * d["ni"]).astype(int)
    res = {}
    for name, g in {"all": d, "pakistan": d[d["country"] == "Pakistan"]}.items():
        res[name] = {"n": len(g), "events": int(g["y"].sum()),
                     "companies": int(g["key"].nunique()),
                     "companies_with_event": int(g.loc[g["y"] == 1, "key"].nunique()),
                     "auc": {c: auc(g["y"], g[c]) for c in ("m_score", "f_rule", "iforest",
                                                          "clf")}}
        if name == "all" and g["y"].sum():
            rng = np.random.default_rng(0)
            parts = [x for _, x in g.groupby("key")]
            for c in ("m_score", "f_rule", "iforest", "clf"):
                bs = []
                for _ in range(500):
                    s = pd.concat([parts[i] for i in rng.integers(0, len(parts), len(parts))])
                    bs.append(auc(s["y"], s[c]))
                res[name].setdefault("auc_90ci", {})[c] = [
                    float(x) for x in np.nanpercentile(bs, [5, 95])]
    return res


def validation_ic(corp: pd.DataFrame, bank: pd.DataFrame, kind: str,
                  use_clf: bool, use_if: bool) -> dict:
    """RQ5 direction check: rank IC on the validation window only. 2025+ returns are never read."""
    bench = load_benchmark()
    if bench is None:
        return {"status": "skipped: KSE-100 file missing"}
    bench = bench[bench.index <= VAL[1]]
    pk = pd.concat([corp[corp["country"] == "Pakistan"].assign(is_bank=False),
                    bank[bank["country"] == "Pakistan"].assign(is_bank=True)])
    prices = {}
    for t in pk["key"].unique():
        px = load_stock(t)
        if px is not None:
            prices[t] = px.loc[px.index <= VAL[1], "Close"]
    days = bench.index[(bench.index >= VAL[0])]
    ics = {"rule": [], "with_models": []}
    n_obs, cache = 0, {}
    for start in days[:-HORIZON:HORIZON]:
        pos = bench.index.get_loc(start)
        end = bench.index[pos + HORIZON]
        rows = []
        for t, px in prices.items():
            seen = pk[(pk["key"] == t) & (pk["available"] <= start)]
            hist = px[px.index <= start]
            fut = px[px.index <= end]
            if seen.empty or hist.empty:
                continue
            r = seen.sort_values("period").iloc[[-1]]
            is_bank = bool(r["is_bank"].iloc[0])
            f_rule = rule_severity_frame(r, is_bank)[0]
            f_model = f_rule
            if not is_bank and (use_clf or use_if):
                tr = corp[(corp["key"] != t) & (corp["available"] <= start)].reset_index(drop=True)
                if len(tr) >= M.MIN_ROWS["corp"]:
                    # training data changes only when new statements come out
                    ck = (t, len(tr))
                    if ck not in cache:
                        cache[ck] = M.fit_pair(tr, ML_CORP, kind)
                    add = 0.0
                    if use_clf:
                        add += model_severity(cache[ck]["clf"].percentile(r)[0])
                    if use_if:
                        add += model_severity(cache[ck]["if"].percentile(r)[0])
                    f_model = min(1.0, f_rule + min(0.25, add))
            ex = fut.iloc[-1] / hist.iloc[-1] - bench[end] / bench[start]
            rows.append((score_from(f_rule), score_from(f_model), ex))
        x = pd.DataFrame(rows, columns=["rule", "with_models", "ex"])
        n_obs += len(x)
        for c in ics:
            if len(x) >= 5 and x[c].nunique() > 1:
                ics[c].append(x[c].rank().corr(x["ex"].rank()))
    res = {"window": VAL, "n_dates": len(ics["rule"]), "n_obs": n_obs}
    rng = np.random.default_rng(0)
    for c, v in ics.items():
        v = np.array(v)
        bs = [rng.choice(v, len(v)).mean() for _ in range(N_BOOT)] if len(v) else [np.nan]
        res[c] = {"mean_ic": float(v.mean()) if len(v) else None,
                  "ci90": [float(q) for q in np.percentile(bs, [5, 95])]}
    return res


def model_severity(pct: float) -> float:
    """0 below the 95th percentile of peers, 0.10 at 95%, rising to 0.20 at 100%."""
    return 0.0 if pct < 0.95 else float(0.10 + 0.10 * (pct - 0.95) / 0.05)


def run(save: bool = True, log=print) -> dict:
    corp, bank = build_panel(False), build_panel(True)
    if corp.empty:
        raise SystemExit(f"No statements in {STATEMENTS_DIR}")
    log(f"non-bank rows {len(corp)} ({corp['key'].nunique()} companies), "
        f"bank rows {len(bank)} ({bank['key'].nunique()} companies)")
    kind, cv = choose_kind(corp)
    log(f"classifier chosen on non-PSX companies: {kind} {cv}")
    d = held_out_scores(corp, kind)
    clf, iso, t3 = adopt(d, "clf_t1"), adopt(d, "if_t1"), t3_table(d)
    best_cmp = max(t3["mean"]["m_score"], t3["mean"]["f_rule"])
    clf["pass_3"] = bool(t3["mean"]["classifier_unseen"] > best_cmp)
    clf["adopted"] = bool(clf["pass_1_and_2"] and clf["pass_3"])
    iso["adopted"] = iso["pass_1_and_2"]
    log(f"classifier AUC {clf['auc']:.3f} vs {clf['comparators']} "
        f"wins {clf['companies_won']}/{clf['n_companies']} p={clf['bootstrap_p']:.3f} "
        f"T3 {t3['mean']['classifier_unseen']:.3f} -> adopted={clf['adopted']}")
    log(f"isolation forest AUC {iso['auc']:.3f} wins {iso['companies_won']} "
        f"p={iso['bootstrap_p']:.3f} -> adopted={iso['adopted']}")
    real = oos_real_scores(corp, kind)
    report = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__},
        "data": {"nonbank_rows": len(corp), "nonbank_companies": int(corp["key"].nunique()),
                 "bank_rows": len(bank), "bank_companies": int(bank["key"].nunique()),
                 "psx_nonbank_rows": int((corp["country"] == "Pakistan").sum()),
                 "first_period": str(corp["period"].min().date()),
                 "last_period": str(corp["period"].max().date())},
        "features": {"corporate": ML_CORP, "bank": ML_BANK},
        "classifier_kind": kind, "classifier_cv_non_psx": cv,
        "classifier": clf, "isolation_forest": iso,
        "transfer_t2": {"classifier": auc(d["y"], d["clf_t2"]),
                        "isolation_forest": auc(d["y"], d["if_t2"])},
        "unseen_scheme_t3": t3,
        "adopted": {"classifier": clf["adopted"], "isolation_forest": iso["adopted"],
                    "bank_isolation_forest": False},
        # share of rows at or above the 95th percentile; nominal 0.05 on real statements
        "flag_rate_real_psx": {c: float((d.loc[d["y"] == 0, c] >= 0.95).mean())
                               for c in ("clf_pct", "if_pct")},
        "flag_rate_manipulated_psx": {c: float((d.loc[d["y"] == 1, c] >= 0.95).mean())
                                      for c in ("clf_pct", "if_pct")},
        "flag_rate_real_by_company": {
            t: {c: float((g[c] >= 0.95).mean()) for c in ("clf_pct", "if_pct")}
            for t, g in d[d["y"] == 0].groupby("key")},
        "real_outcomes": deterioration(real),
        "validation_rank_ic": validation_ic(corp, bank, kind, clf["adopted"], iso["adopted"]),
        "locked_test_read": False,
    }
    if save:
        M.save(M.fit_vintages(corp, bank, kind), report)
    return report
