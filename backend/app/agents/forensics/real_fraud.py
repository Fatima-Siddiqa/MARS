"""Test on real fraud labels: Bao, Ke, Li, Yu & Zhang (2020), Journal of Accounting Research 58(1).

Design fixed in docs/forensics_preregistration.md (amendment 3) before this ran.
Run from backend/:  python -m scripts.forensics_real_fraud
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from app.agents.forensics import model as M
from app.agents.forensics.features import (
    FLOWS,
    ML_CORP,
    ML_REAL,
    STOCKS,
    add_relative_growth,
    build_panel,
    indices,
)
from app.agents.forensics.rules import rule_severity_frame
from app.core.config import REPO_ROOT

DATA = REPO_ROOT / "data" / "raw" / "fraud_bao2020" / "data_FraudDetection_JAR2020.csv"
OUT_MD = REPO_ROOT / "docs" / "forensics_real_fraud.md"
OUT_JSON = REPO_ROOT / "data" / "processed" / "forensics" / "real_fraud_report.json"
TEST_YEARS = list(range(2003, 2009))   # as in Bao et al. (2020)
GAP = 2                                # train on years <= t - 2
RAW28 = ["act", "ap", "at", "ceq", "che", "cogs", "csho", "dlc", "dltis", "dltt", "dp", "ib",
         "invt", "ivao", "ivst", "lct", "lt", "ni", "ppegt", "pstk", "re", "rect", "sale", "sstk",
         "txp", "txt", "xint", "prcc_f"]
SCORES = {"m_score": "Beneish M (published coefficients)",
          "f_rule": "Rule severity F (our rules)",
          "if_shipped": "Isolation Forest (as shipped, no labels)",
          "clf_simulated": "Classifier trained on simulated manipulation (as shipped)",
          "rf_real_ours": "Random forest on real labels, our 16 features",
          "rf_real_raw28": "Random forest on real labels, Bao et al.'s 28 raw items"}


def load() -> pd.DataFrame:
    d = pd.read_csv(DATA)
    d = d.sort_values(["gvkey", "fyear"]).drop_duplicates(["gvkey", "fyear"]).reset_index(drop=True)
    return d


def to_base(d: pd.DataFrame) -> pd.DataFrame:
    """Bao columns -> our canonical base fields (annual values)."""
    b = pd.DataFrame(index=d.index)
    m = {"rev": "sale", "cogs": "cogs", "ni": "ni", "int": "xint", "dep": "dp", "ar": "rect",
         "inv": "invt", "ca": "act", "cash": "che", "ppe": "ppegt", "lti": "ivao", "ta": "at",
         "ap": "ap", "cl": "lct", "tl": "lt", "ltd": "dltt", "re": "re", "equity": "ceq"}
    for ours, theirs in m.items():
        b[ours] = d[theirs].astype(float)
    b["ebit"] = d["EBIT"] * d["at"]
    for f in set(STOCKS + FLOWS) - set(b.columns):
        b[f] = np.nan
    return b[STOCKS + FLOWS]


def balance_sheet_cfo(d: pd.DataFrame, prev: pd.DataFrame) -> pd.Series:
    """Operating cash flow = net income - accruals, with Beneish (1999) balance-sheet accruals."""
    acc = ((d["act"] - d["che"]) - (prev["act"] - prev["che"])
           - ((d["lct"] - d["dlc"] - d["txp"]) - (prev["lct"] - prev["dlc"] - prev["txp"]))
           - d["dp"])
    return d["ni"] - acc


def build(d: pd.DataFrame) -> pd.DataFrame:
    prev_row = d.groupby("gvkey").shift(1)
    consecutive = (d["fyear"] - prev_row["fyear"]) == 1
    prev_row = prev_row.where(consecutive)
    two_back = (d["fyear"] - d.groupby("gvkey")["fyear"].shift(2)) == 2
    prev2 = d.groupby("gvkey").shift(2).where(consecutive & two_back)
    cur, prev = to_base(d), to_base(prev_row.assign(gvkey=d["gvkey"]))
    cur["cfo"] = balance_sheet_cfo(d, prev_row)
    prev["cfo"] = balance_sheet_cfo(prev_row, prev2)
    feats = indices(cur, prev)
    out = pd.concat([d[["gvkey", "fyear", "misstate", "p_aaer"] + RAW28], cur,
                     prev.add_prefix("p_"), feats], axis=1)
    out = out[consecutive & out["ta"].gt(0) & out["p_ta"].gt(0)].copy()
    out["key"], out["country"], out["sector"] = out["gvkey"].astype(str), "USA", "us"
    out["period"] = pd.to_datetime(out["fyear"].astype(str) + "-12-31")
    out["imputed"], out["break"] = False, False
    out = add_relative_growth(out)
    from app.agents.forensics.features import beneish
    out["m_adj"] = beneish(out, out["sgi"] / out["sgi_med"])
    return out.reset_index(drop=True)


def auc(y, s) -> float:
    m = ~np.isnan(s)
    return float(roc_auc_score(y[m], s[m])) if len(np.unique(y[m])) == 2 else float("nan")


def recall_top(y, s, share=0.01) -> float:
    k = max(1, int(round(share * len(s))))
    top = np.argsort(-s)[:k]
    return float(y[top].sum() / max(1, y.sum()))


def run(log=print) -> dict:
    raw = load()
    d = build(raw)
    d["f_rule"] = np.nan
    test_mask = d["fyear"].isin(TEST_YEARS)
    d.loc[test_mask, "f_rule"] = rule_severity_frame(d[test_mask], False)
    log(f"usable company-years: {len(d)}; test rows {int(test_mask.sum())}, "
        f"test frauds {int(d.loc[test_mask, 'misstate'].sum())}")

    # Models exactly as shipped: trained on the 4-country statement panel, never on US fraud labels
    panel = build_panel(False)
    kind = M.load_report().get("classifier_kind", "forest")
    shipped_clf = M.Manipulation(kind).fit(panel)
    shipped_if = M.Anomaly(ML_CORP).fit(panel)

    rows = []
    for t in TEST_YEARS:
        te = d[d["fyear"] == t].copy()
        tr = d[d["fyear"] <= t - GAP].copy()
        serial = set(te.loc[te["misstate"] == 1, "p_aaer"].dropna())
        tr.loc[tr["p_aaer"].isin(serial), "misstate"] = 0
        te["clf_simulated"] = shipped_clf.prob(te)
        te["if_shipped"] = shipped_if.score(te)
        sc = M.PeerScaler(ML_CORP).fit(tr)
        rf = M.make_classifier("forest").set_params(n_jobs=-1)
        rf.fit(sc.transform(tr), tr["misstate"])
        te["rf_real_ours"] = rf.predict_proba(sc.transform(te))[:, 1]
        rf2 = M.make_classifier("forest").set_params(n_jobs=-1)
        rf2.fit(tr[RAW28].fillna(0).to_numpy(float), tr["misstate"])
        te["rf_real_raw28"] = rf2.predict_proba(te[RAW28].fillna(0).to_numpy(float))[:, 1]
        rows.append(te)
        log(f"{t}: train {len(tr)} rows ({int(tr['misstate'].sum())} fraud), "
            f"test {len(te)} ({int(te['misstate'].sum())} fraud)")
    test = pd.concat(rows, ignore_index=True)
    # identical rows for every method: Beneish needs its four key inputs
    test = test[test["m_score"].notna()].reset_index(drop=True)
    y = test["misstate"].to_numpy()

    per_year = {}
    for t, g in test.groupby("fyear"):
        yy = g["misstate"].to_numpy()
        per_year[int(t)] = {k: round(auc(yy, g[k].to_numpy(float)), 4) for k in SCORES}
    report = {
        "data": {"file": DATA.name, "company_years_usable": len(d), "test_rows": len(test),
                 "test_frauds": int(y.sum()), "fraud_share": float(y.mean())},
        "always_no_fraud_accuracy": float(1 - y.mean()),
        "auc_mean_of_years": {k: round(float(np.nanmean([per_year[t][k] for t in per_year])), 4)
                              for k in SCORES},
        "auc_pooled": {k: round(auc(y, test[k].to_numpy(float)), 4) for k in SCORES},
        "recall_top1pct": {k: round(recall_top(y, np.nan_to_num(test[k].to_numpy(float),
                                                                 nan=-np.inf)), 4)
                           for k in SCORES},
        "auc_by_year": per_year,
        "design": {"test_years": TEST_YEARS, "train_gap_years": GAP,
                   "serial_fraud_rule": "training labels of test-year fraud cases set to 0",
                   "cash_flow": "net income minus balance-sheet accruals (Beneish 1999)"},
        "shipped_classifier_kind": kind,
    }
    write(report)
    return report


def write(r: dict) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(r, indent=2), encoding="utf-8")
    d = r["data"]
    lines = [
        "# Forensics: test on real fraud labels (Bao et al., 2020)",
        "",
        "Generated by `python -m scripts.forensics_real_fraud`. Design fixed in advance: "
        "`docs/forensics_preregistration.md`, amendment 3.",
        "",
        f"Test years {r['design']['test_years'][0]}-{r['design']['test_years'][-1]}, "
        f"{d['test_rows']:,} US company-years, {d['test_frauds']} of them fraud "
        f"({d['fraud_share']:.2%}). Training uses years up to t-2.",
        "",
        f"**Why accuracy misleads:** always answering \"no fraud\" is "
        f"{r['always_no_fraud_accuracy']:.1%} accurate and finds no fraud at all.",
        "",
        "| Method | AUC (mean of years) | AUC (pooled) | Frauds found in top 1% of scores |",
        "| --- | --- | --- | --- |",
    ]
    for k, name in SCORES.items():
        lines.append(f"| {name} | {r['auc_mean_of_years'][k]:.3f} | {r['auc_pooled'][k]:.3f} | "
                     f"{r['recall_top1pct'][k]:.1%} |")
    lines += ["", "AUC by test year:", "", "| Year | " + " | ".join(SCORES) + " |",
              "| --- " * (len(SCORES) + 1) + "|"]
    for t, v in r["auc_by_year"].items():
        lines.append(f"| {t} | " + " | ".join(f"{v[k]:.3f}" for k in SCORES) + " |")
    lines += ["", "AUC 0.5 = random ranking, 1.0 = perfect. These are US companies; whether the "
              "result transfers to PSX is not tested here."]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- amendment 4: model trained on real labels -------------------------------------------------

VALIDATION_YEARS = list(range(2003, 2009))
FINAL_YEARS = list(range(2009, 2013))
KINDS = ["logit", "forest", "gbt"]
N_BOOT = 1000
OUT_MODEL_MD = REPO_ROOT / "docs" / "forensics_real_model.md"


def year_split(d: pd.DataFrame, t: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on years <= t-2 with the serial-fraud rule; test on year t."""
    te = d[d["fyear"] == t]
    tr = d[d["fyear"] <= t - GAP].copy()
    serial = set(te.loc[te["misstate"] == 1, "p_aaer"].dropna())
    tr.loc[tr["p_aaer"].isin(serial), "misstate"] = 0
    return tr, te


def predict_years(d: pd.DataFrame, years: list[int], kind: str) -> pd.DataFrame:
    out = []
    for t in years:
        tr, te = year_split(d, t)
        te = te[te["m_score"].notna()].copy()
        te["model"] = M.RealFraud(kind, ML_REAL).fit(tr).prob(te)
        out.append(te)
    return pd.concat(out, ignore_index=True)


def boot_p(test: pd.DataFrame, a: str, b: str, seed: int = 0) -> tuple[float, list[float]]:
    """Firm-cluster bootstrap: P(AUC_a > AUC_b) and 90% interval of the difference."""
    rng = np.random.default_rng(seed)
    idx = list(test.groupby("gvkey").indices.values())
    y = test["misstate"].to_numpy()
    sa, sb = test[a].to_numpy(float), test[b].to_numpy(float)
    diffs = []
    for _ in range(N_BOOT):
        take = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        diffs.append(auc(y[take], sa[take]) - auc(y[take], sb[take]))
    diffs = np.array(diffs)
    return float(np.mean(diffs > 0)), [float(x) for x in np.nanpercentile(diffs, [5, 95])]


def run_real_model(log=print, save: bool = True) -> dict:
    d = build(load())
    choice = {}
    for kind in KINDS:
        p = predict_years(d, VALIDATION_YEARS, kind)
        by_year = [auc(g["misstate"].to_numpy(), g["model"].to_numpy())
                   for _, g in p.groupby("fyear")]
        choice[kind] = round(float(np.mean(by_year)), 4)
        log(f"validation 2003-2008, {kind}: mean AUC {choice[kind]:.3f}")
    kind = max(choice, key=choice.get)

    test = predict_years(d, FINAL_YEARS, kind)            # the one-time final test
    y = test["misstate"].to_numpy()
    years = {}
    for t, g in test.groupby("fyear"):
        yy = g["misstate"].to_numpy()
        years[int(t)] = {"model": round(auc(yy, g["model"].to_numpy()), 4),
                         "m_score": round(auc(yy, g["m_score"].to_numpy(float)), 4),
                         "frauds": int(yy.sum()), "rows": len(g)}
    wins = sum(v["model"] > v["m_score"] for v in years.values())
    p, ci = boot_p(test, "model", "m_score")
    adopted = bool(p >= 0.90 and wins >= 3)
    m_top = np.nan_to_num(test["m_score"].to_numpy(float), nan=-np.inf)
    report = {
        "design": "docs/forensics_preregistration.md, amendment 4",
        "features": ML_REAL, "validation_mean_auc": choice, "chosen": kind,
        "final_test": {"years": FINAL_YEARS, "rows": len(test), "frauds": int(y.sum()),
                       "auc_model": round(auc(y, test["model"].to_numpy()), 4),
                       "auc_beneish": round(auc(y, test["m_score"].to_numpy(float)), 4),
                       "recall_top1pct_model": round(recall_top(y, test["model"].to_numpy()), 4),
                       "recall_top1pct_beneish": round(recall_top(y, m_top), 4),
                       "by_year": years, "years_better": wins,
                       "bootstrap_p_model_gt_beneish": round(p, 4), "auc_diff_90ci": ci},
        "adopted_for_psx": adopted,
        "simulation_models_downgraded": True,
        "final_model_trained_on": "fiscal years up to 2012" if adopted else None,
    }
    log(f"final test 2009-2012: model {report['final_test']['auc_model']:.3f} vs Beneish "
        f"{report['final_test']['auc_beneish']:.3f}, better in {wins}/4 years, P = {p:.3f} "
        f"-> adopted {adopted}")
    final = M.RealFraud(kind, ML_REAL).fit(d[d["fyear"] <= 2012]) if adopted else None
    if save:
        M.save_real(final, report)
        write_model_md(report)
    return report


def write_model_md(r: dict) -> None:
    f = r["final_test"]
    lines = [
        "# Forensics: model trained on real fraud labels",
        "",
        "Design fixed in advance: `docs/forensics_preregistration.md`, amendment 4. Generated by "
        "`python -m scripts.forensics_real_fraud --model`.",
        "",
        "## Model choice (2003-2008, mean AUC over years)",
        "",
        "| Model | Mean AUC |",
        "| --- | --- |",
    ]
    lines += [f"| {k} | {v:.3f} |" for k, v in r["validation_mean_auc"].items()]
    lines += ["", f"Chosen: **{r['chosen']}**.", "",
              f"## Final test, run once ({f['years'][0]}-{f['years'][-1]}, {f['rows']:,} "
              f"company-years, {f['frauds']} frauds)", "",
              "| | Model | Beneish M |", "| --- | --- | --- |",
              f"| AUC (pooled) | {f['auc_model']:.3f} | {f['auc_beneish']:.3f} |",
              f"| Frauds in top 1% | {f['recall_top1pct_model']:.1%} | "
              f"{f['recall_top1pct_beneish']:.1%} |", "",
              "| Year | Frauds | Model AUC | Beneish AUC |", "| --- | --- | --- | --- |"]
    lines += [f"| {t} | {v['frauds']} | {v['model']:.3f} | {v['m_score']:.3f} |"
              for t, v in f["by_year"].items()]
    lines += ["", f"Better than Beneish in {f['years_better']} of 4 years; bootstrap probability "
              f"{f['bootstrap_p_model_gt_beneish']:.3f} (90% interval of the AUC difference "
              f"{f['auc_diff_90ci'][0]:+.3f} to {f['auc_diff_90ci'][1]:+.3f}).", "",
              f"**Adopted for PSX: {'yes' if r['adopted_for_psx'] else 'no'}.** "
              "Rule: probability at least 0.90 and better in at least 3 of 4 years. Its accuracy "
              "on PSX cannot be measured, because there are no PSX fraud labels."]
    OUT_MODEL_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
