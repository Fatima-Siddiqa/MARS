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
