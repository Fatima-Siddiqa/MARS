"""Transparent rule-based flags and the asymmetric score s = 0.3 - 1.3F (methodology 4.3).

Severities are design priors: they are documented in docs/forensics_agent.md and never tuned on
returns. `critical` drives the synthesis gate (BUY capped at HOLD).
"""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

M_FLAG, M_WATCH = -1.78, -2.22          # Beneish (1999) 8-variable cut-off / conservative cut-off
Z_SAFE, Z_DISTRESS = 5.85, 4.15         # Altman Z'' with the 3.25 emerging-market constant
MODEL_CAP = 0.25                        # most that the trained models can add to F


@dataclass
class Flag:
    code: str
    label: str
    severity: float
    detail: str
    metrics: dict           # the numbers quoted in `detail`
    critical: bool = False
    kind: str = "rule"      # rule | model | text

    def dict(self) -> dict:
        return asdict(self)


def ok(*xs) -> bool:
    return all(x is not None and not pd.isna(x) for x in xs)


def corporate_flags(r: pd.Series) -> list[Flag]:
    out: list[Flag] = []
    # After an acquisition, demerger or reclassification, year-on-year indices compare two
    # different companies, so growth-based flags count half.
    k = 0.5 if bool(r.get("break", False)) else 1.0
    note = " (halved: the balance sheet changed structurally in the last year)" if k < 1 else ""

    if ok(r.m_score):
        adj = r.get("m_adj", np.nan)
        confirmed = not ok(adj) or adj > M_FLAG
        if r.m_score > M_FLAG:
            sev = 0.30 if confirmed else 0.15
            why = "" if confirmed else (
                f"; falls to {adj:.2f} once country-wide sales growth is removed, so counted half")
            # needs a second, independent sign before it can cap a BUY
            crit = bool(confirmed and k == 1 and ok(r.tata) and r.tata >= 0.05)
            out.append(Flag("beneish", "Beneish M-score above cut-off", sev * k,
                            f"M-score {r.m_score:.2f} is above {M_FLAG}{why}{note}",
                            {"m_score": r.m_score, "m_adjusted": adj}, critical=crit))
        elif r.m_score > M_WATCH:
            out.append(Flag("beneish_watch", "Beneish M-score in watch zone", 0.10 * k,
                            f"M-score {r.m_score:.2f} is between {M_WATCH} and {M_FLAG}{note}",
                            {"m_score": r.m_score}))
    if ok(r.tata):
        if r.tata >= 0.10:
            out.append(Flag("accruals_high", "Very high accruals", 0.20,
                            f"Accruals are {r.tata:.1%} of assets (limit 10%)", {"tata": r.tata}))
        elif r.tata >= 0.05:
            out.append(Flag("accruals", "High accruals", 0.10,
                            f"Accruals are {r.tata:.1%} of assets (limit 5%)", {"tata": r.tata}))
    if bool(r.get("cfo_neg_ni_pos", False)):
        out.append(Flag("cash_negative", "Profit without cash", 0.25,
                        "Net income is positive but operating cash flow is negative",
                        {"cfo": r.cfo, "ni": r.ni}))
    elif ok(r.cash_conv) and r.cash_conv < 0.5:
        out.append(Flag("cash_conversion", "Weak cash conversion", 0.15,
                        f"Operating cash flow is {r.cash_conv:.0%} of net income (limit 50%)",
                        {"cash_conv": r.cash_conv}))
    if ok(r.ar_gap) and r.ar_gap > 0.20:
        out.append(Flag("receivables", "Receivables outgrow sales", 0.10 * k,
                        f"Receivables grew {r.ar_gap * 100:.0f} points faster than sales{note}",
                        {"ar_gap": r.ar_gap}))
    if ok(r.inv_gap) and r.inv_gap > 0.20 and ok(r.inv, r.ta) and r.inv / r.ta > 0.02:
        out.append(Flag("inventory", "Inventory outgrows sales", 0.10 * k,
                        f"Inventory grew {r.inv_gap * 100:.0f} points faster than sales{note}",
                        {"inv_gap": r.inv_gap}))
    if ok(r.z2):
        if r.z2 < Z_DISTRESS:
            out.append(Flag("altman_distress", "Altman Z'' distress zone", 0.30,
                            f"Z'' {r.z2:.2f} is below {Z_DISTRESS}", {"z2": r.z2}))
        elif r.z2 < Z_SAFE:
            out.append(Flag("altman_grey", "Altman Z'' grey zone", 0.10,
                            f"Z'' {r.z2:.2f} is between {Z_DISTRESS} and {Z_SAFE}", {"z2": r.z2}))
    return out


def bank_flags(r: pd.Series) -> list[Flag]:
    out: list[Flag] = []
    if ok(r.d_allow) and r.d_allow < -0.15 and r.loan_growth > 0:
        out.append(Flag("allowance", "Loan-loss allowance thinning", 0.20,
                        f"Allowance/loans fell {-r.d_allow:.0%} in a year while loans grew "
                        f"{r.loan_growth:.0%}", {"d_allow": r.d_allow}))
    if ok(r.release_share) and r.release_share > 0.02:
        out.append(Flag("release", "Profit helped by provision releases", 0.15,
                        f"Provision releases are {r.release_share:.1%} of pre-tax profit",
                        {"release_share": r.release_share}))
    if ok(r.loan_growth) and r.loan_growth > 0.25:
        out.append(Flag("loan_growth", "Very fast loan growth", 0.10,
                        f"Gross loans grew {r.loan_growth:.0%} in a year (limit 25%)",
                        {"loan_growth": r.loan_growth}))
    if ok(r.window_dress) and r.window_dress > 0.15:
        out.append(Flag("window_dressing", "Quarter-end loan spike that reversed", 0.15,
                        f"Loans were {r.window_dress:.0%} above the neighbouring quarters at one "
                        "quarter end in the last year", {"window_dress": r.window_dress}))
    if ok(r.equity_assets) and r.equity_assets < 0.04:
        out.append(Flag("leverage", "Thin equity cushion", 0.15,
                        f"Equity is {r.equity_assets:.1%} of assets (limit 4%)",
                        {"equity_assets": r.equity_assets}))
    if ok(r.stb_assets) and r.stb_assets > 0.40:
        out.append(Flag("short_funding", "Heavy short-term borrowing", 0.10,
                        f"Short-term borrowing funds {r.stb_assets:.0%} of assets (limit 40%)",
                        {"stb_assets": r.stb_assets}))
    if ok(r.invgain_share) and r.invgain_share > 0.25:
        out.append(Flag("securities_gains", "Profit depends on securities gains", 0.10,
                        f"Securities gains are {r.invgain_share:.0%} of pre-tax profit",
                        {"invgain_share": r.invgain_share}))
    return out


def rule_flags(r: pd.Series, is_bank: bool) -> list[Flag]:
    return bank_flags(r) if is_bank else corporate_flags(r)


def severity(flags: list[Flag]) -> float:
    """F: rule + text severities, plus model severities capped at MODEL_CAP; overall cap 1."""
    base = sum(f.severity for f in flags if f.kind != "model")
    model = min(MODEL_CAP, sum(f.severity for f in flags if f.kind == "model"))
    return float(min(1.0, base + model))


def score_from(F: float) -> float:
    return float(np.clip(0.3 - 1.3 * F, -1, 1))


def rule_severity_frame(panel: pd.DataFrame, is_bank: bool) -> np.ndarray:
    """F_rule for every row of a panel (used in evaluation)."""
    return np.array([severity(rule_flags(r, is_bank)) for _, r in panel.iterrows()])
