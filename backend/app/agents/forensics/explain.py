"""Template text, evidence and chart series. Every number comes from the computed row."""
import pandas as pd

from app.agents.forensics.features import M_COEF
from app.agents.forensics.rules import (
    M_FLAG,
    M_WATCH,
    Z_DISTRESS,
    Z_SAFE,
    Flag,
    rule_flags,
    score_from,
    severity,
)
from app.ingestion.statements import SOURCE, Company
from app.schemas.agent_output import Evidence

BENEISH_LABEL = {
    "dsri": "Receivables vs sales (DSRI)", "gmi": "Gross margin (GMI)",
    "aqi": "Asset quality (AQI)", "sgi": "Sales growth (SGI)", "depi": "Depreciation (DEPI)",
    "sgai": "Overheads (SGAI)", "tata": "Accruals (TATA)", "lvgi": "Leverage (LVGI)",
}
REFERENCE = {
    "m_score": "Beneish (1999), 8-variable model",
    "z2": "Altman Z'' emerging-market model (Altman, 2005)",
}
CORP_RATIOS = ["m_score", "m_adj", "z2", "tata", "cash_conv", "ar_gap", "inv_gap", "wc_acc",
               *[k for k in M_COEF if k != "tata"]]
BANK_RATIOS = ["loan_growth", "prov_rate", "allow_ratio", "d_allow", "release_share",
               "invgain_share", "equity_assets", "stb_assets", "window_dress", "loan_dep"]


def num(x, n: int = 4):
    return None if x is None or pd.isna(x) else round(float(x), n)


def pct(x, n: int = 1) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x * 100:.{n}f}%"


def ratios(r: pd.Series, is_bank: bool) -> dict:
    return {k: num(r[k]) for k in (BANK_RATIOS if is_bank else CORP_RATIOS)}


def beneish_parts(r: pd.Series) -> list[dict]:
    """Each index's push on M relative to the neutral value (1, or 0 accruals)."""
    out = []
    for k, w in M_COEF.items():
        neutral = 0.0 if k == "tata" else 1.0
        v = r[k]
        out.append({"key": k, "label": BENEISH_LABEL[k], "value": num(v, 3),
                    "effect": None if pd.isna(v) else round(float(w * (v - neutral)), 3)})
    return out


def _zone(v: float, kind: str) -> str:
    if pd.isna(v):
        return "n/a"
    if kind == "m":
        return "flag" if v > M_FLAG else "watch" if v > M_WATCH else "normal"
    return "distress" if v < Z_DISTRESS else "grey" if v < Z_SAFE else "safe"


def indicators(r: pd.Series, is_bank: bool, F: float, models: dict) -> list[dict]:
    """Label/value tiles for the UI."""
    if is_bank:
        out = [("Allowance / loans", pct(r["allow_ratio"])), ("Loan growth", pct(r["loan_growth"])),
               ("Equity / assets", pct(r["equity_assets"])),
               ("Short-term funding", pct(r["stb_assets"])),
               ("Loan spike (12m)", pct(r["window_dress"]))]
    else:
        out = [("Beneish M", f"{r['m_score']:.2f} ({_zone(r['m_score'], 'm')})"),
               ("Altman Z''", "n/a" if pd.isna(r["z2"])
                else f"{r['z2']:.2f} ({_zone(r['z2'], 'z')})"),
               ("Accruals / assets", pct(r["tata"])),
               ("Cash / profit", pct(r["cash_conv"], 0) if pd.notna(r["cash_conv"]) else "loss")]
    out.append(("Red-flag severity F", f"{F:.2f}"))
    if models.get("real_percentile") is not None and models["real_percentile"] == models[
            "real_percentile"]:
        out.append(("Fraud-model percentile", f"{int(models['real_percentile'] * 100)}"))
    if "anomaly_percentile" in models:
        out.append(("Anomaly percentile", f"{int(models['anomaly_percentile'] * 100)}"))
        if "manipulation_percentile" in models:
            out.append(("Manipulation percentile",
                        f"{int(models['manipulation_percentile'] * 100)}"))
    return [{"label": a, "value": b} for a, b in out]


def build_text(ticker: str, c: Company, r: pd.Series, flags: list[Flag], F: float, score: float,
               gates: dict) -> tuple[str, list[str], list[str]]:
    when = f"{r['fiscal']} ({r['period'].date()})"
    if not flags:
        lead = f"No forensic red flags in {ticker}'s statements for {when}."
    else:
        n = len(flags)
        lead = (f"{n} forensic red flag{'s' if n > 1 else ''} in {ticker}'s statements for {when}, "
                f"led by: {flags[0].label.lower()}.")
    tail = f" Combined severity is {F:.2f}, giving a score of {score:+.2f}."
    if gates["critical_flag"]:
        tail += " A critical flag is present, so the final call cannot be BUY."
    if not flags:
        tail += " The absence of red flags is only mildly positive."
    findings = [f"{f.label}: {f.detail}" for f in flags[:5]]
    if not findings:
        if c.is_bank:
            findings = [f"Allowance/loans {pct(r['allow_ratio'])}, equity/assets "
                        f"{pct(r['equity_assets'])}: no bank check was triggered"]
        else:
            findings = [f"Beneish M {r['m_score']:.2f} (cut-off {M_FLAG}), accruals "
                        f"{pct(r['tata'])} of assets, Altman Z'' {num(r['z2'], 2)}"]
    risks = [f.label for f in flags if f.severity >= 0.15 or f.critical]
    return lead + tail, findings, risks


def build_evidence(ticker: str, c: Company, r: pd.Series, flags: list[Flag],
                   models: dict) -> list[Evidence]:
    base = f"{c.stem}.xlsx, {r['fiscal']}, period end {r['period'].date()}"
    ev = []
    if c.is_bank:
        ev.append(Evidence(
            claim=f"Gross loans {r['loans']:,.0f}m, allowance {abs(r['allow']):,.0f}m, equity "
                  f"{r['equity']:,.0f}m, total assets {r['ta']:,.0f}m (PKR)",
            source_name=SOURCE, source_type="filing", excerpt=base))
    else:
        ev.append(Evidence(
            claim=f"Trailing-year revenue {r['rev']:,.0f}m, net income {r['ni']:,.0f}m, operating "
                  f"cash flow {r['cfo']:,.0f}m; receivables {r['ar']:,.0f}m, total assets "
                  f"{r['ta']:,.0f}m (PKR)",
            source_name=SOURCE, source_type="filing", excerpt=base))
        ev.append(Evidence(claim=f"Beneish M-score {r['m_score']:.2f} (cut-off {M_FLAG})",
                           source_name=REFERENCE["m_score"], source_type="computed", excerpt=base))
        if pd.notna(r["z2"]):
            ev.append(Evidence(claim=f"Altman Z'' {r['z2']:.2f} (distress below {Z_DISTRESS})",
                               source_name=REFERENCE["z2"], source_type="computed", excerpt=base))
    for f in flags:
        if f.kind == "rule" and f.code not in ("beneish", "beneish_watch", "altman_distress",
                                               "altman_grey"):
            ev.append(Evidence(claim=f.detail, source_name=SOURCE, source_type="computed",
                               excerpt=base))
    if "anomaly_percentile" in models:
        ev.append(Evidence(
            claim=f"Anomaly percentile {int(models['anomaly_percentile'] * 100)} against "
                  f"{models['n_train']} statements of {models['n_companies']} other companies",
            source_name="MARS Isolation Forest", source_type="model",
            excerpt=f"training cut-off {models['vintage']}; {ticker} excluded from training"))
    return ev


def text_evidence(rows: list[dict]) -> list[Evidence]:
    return [Evidence(claim=e["claim"], source_name=e["source_name"], source_type="filing",
                     excerpt=e["excerpt"]) for e in rows]


def data_warnings(r: pd.Series, c: Company, as_of: pd.Timestamp, models: dict) -> list[str]:
    out = []
    age = (as_of - r["period"]).days
    if age > 180:
        out.append(f"Latest usable statements are {age} days old (period end "
                   f"{r['period'].date()}); newer filings are not in the dataset")
    if bool(r["break"]) and not c.is_bank:
        out.append("Total assets jumped more than 20% in one quarter of the last year "
                   "(acquisition, demerger or new project): comparisons are less reliable")
    if bool(r["imputed"]):
        out.append("One quarter is blank in the source: trailing totals use the other three")
    if not c.is_bank and r["m_missing"] > 0:
        out.append(f"{int(r['m_missing'])} of 8 Beneish inputs are missing and set to neutral")
    if c.sector == "energy" and not c.is_bank:
        out.append("Energy-chain receivables include circular debt, which raises accruals without "
                   "implying manipulation")
    if not models:
        out.append("No trained model available for this date: rule-based result only")
    return out


def history(d: pd.DataFrame, is_bank: bool) -> list[dict]:
    """Rule-based history for the chart (models are point-in-time, so not back-filled)."""
    rows = []
    for _, r in d.iterrows():
        F = severity(rule_flags(r, is_bank))
        rows.append({"period": str(r["period"].date()), "F_rule": round(F, 3),
                     "score_rule": round(score_from(F), 3),
                     "m_score": None if is_bank else num(r["m_score"], 2),
                     "z2": None if is_bank else num(r["z2"], 2),
                     "allow_ratio": num(r["allow_ratio"], 4) if is_bank else None,
                     "equity_assets": num(r["equity_assets"], 4) if is_bank else None})
    return rows
