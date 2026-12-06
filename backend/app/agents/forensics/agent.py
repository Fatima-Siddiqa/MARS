"""Financial Forensics agent. Owner: Mariam.

statements -> forensic ratios -> rule flags (Beneish, accruals, cash conversion, working capital,
Altman Z''; bank checks) + trained models (Isolation Forest, manipulation classifier; they add
severity only if the pre-registered evaluation adopted them) + audit-text flags
-> F (severity sum, capped at 1) -> s = 0.3 - 1.3F.
"""
import asyncio
from functools import lru_cache

import numpy as np
import pandas as pd

from app.agents.base import BaseAgent
from app.agents.forensics import explain
from app.agents.forensics import model as M
from app.agents.forensics.features import add_relative_growth, company_features
from app.agents.forensics.rules import (
    Z_DISTRESS,
    Flag,
    rule_flags,
    score_from,
    severity,
)
from app.agents.forensics.text import text_flags
from app.ingestion.statements import ALIASES, Company, available_companies, resolve
from app.schemas.agent_output import AgentName, AgentOutput, AgentStatus, Stance

IF_FLAG = 0.95
# Data-quality constants: design priors. docs/forensics_quality_sensitivity.md shows their effect.
QUALITY = {
    "shelf_life_days": 540,   # Ballou et al. (1998) "volatility": a statement this old is obsolete,
                              # because a newer annual report must exist by then
    "decay": 0.5,             # Ballou's exponent s; < 1 means slow decay at first
    "break": 0.7,             # total assets moved > 20% in one quarter of the last year
    "imputed": 0.85,          # one blank quarter filled from the other three
    "no_text": 0.9,           # no audit report on file
    "bank": 0.8,              # bank checks have no tested model behind them
    "text_only": 0.3,         # no statements on file: only the auditor's report was read
}
HISTORY = 12


@lru_cache(maxsize=4)
def _psx_panel(banks: bool) -> pd.DataFrame:
    frames = [company_features(c).reset_index() for c in available_companies("Pakistan")
              if c.is_bank == banks]
    if not frames:
        return pd.DataFrame()
    panel = pd.concat(frames, ignore_index=True)
    return panel if banks else add_relative_growth(panel)


def stance_of(score: float) -> Stance:
    return (Stance.BULLISH if score > 0.20 else Stance.BEARISH if score < -0.20
            else Stance.NEUTRAL)


def freshness(age_days: int, p: dict = QUALITY) -> float:
    """Timeliness = max(0, 1 - age / shelf life) ** s  (Ballou, Wang, Pazer & Tayi, 1998)."""
    return float(max(0.0, 1.0 - age_days / p["shelf_life_days"]) ** p["decay"])


def quality(r: pd.Series, c: Company, as_of: pd.Timestamp, has_text: bool,
            p: dict = QUALITY) -> dict:
    if c.is_bank:
        cols = ["loan_growth", "prov_rate", "d_allow", "equity_assets", "stb_assets",
                "window_dress", "invgain_share"]
    else:
        cols = ["dsri", "gmi", "aqi", "sgi", "depi", "sgai", "lvgi", "tata", "z2", "ar_gap"]
    q = {
        "coverage": float(r[cols].notna().mean()),
        "freshness": freshness((as_of - r["period"]).days, p),
        "comparability": p["break"] if bool(r["break"]) and not c.is_bank else 1.0,
        "completeness": p["imputed"] if bool(r["imputed"]) else 1.0,
        "text": 1.0 if has_text else p["no_text"],
        "bank_method": p["bank"] if c.is_bank else 1.0,
    }
    total = 1.0
    for v in q.values():
        total *= v
    return {**q, "quality": total}


def real_model_results(row: pd.DataFrame, peers: pd.DataFrame) -> tuple[dict, list[Flag]]:
    """Model trained on real US fraud labels (amendment 4). Percentile against the statements of
    the other PSX non-bank companies that were public by the same date."""
    rep, model = M.load_real_report(), M.load_real()
    if not rep or model is None:
        return {}, []
    prob = float(model.prob(row)[0])
    ref = np.sort(model.prob(peers)) if len(peers) else np.array([])
    pct = float(M.rank_in(ref, np.array([prob]))[0]) if len(ref) else float("nan")
    adopted = bool(rep.get("adopted_for_psx"))
    info = {"real_probability": round(prob, 4), "real_percentile": round(pct, 3),
            "real_adopted": adopted, "real_peer_statements": int(len(ref)),
            "real_drivers": model.drivers(row),
            "real_test_auc": rep.get("final_test", {}).get("auc_model")}
    flags = []
    if adopted and pct >= IF_FLAG:
        flags.append(Flag("real_fraud_model", "Resembles real fraud cases (trained model)",
                          _sev(pct), f"Fraud-model score above {int(pct * 100)}% of other PSX "
                          "statements", {"real_percentile": pct}, kind="model"))
    return info, flags


def model_results(row: pd.DataFrame, c: Company, as_of: pd.Timestamp,
                  peers: pd.DataFrame | None = None) -> tuple[dict, list[Flag]]:
    """Percentiles from the trained models, and flags for the adopted ones."""
    info, flags = {}, []
    if not c.is_bank and peers is not None:
        info, flags = real_model_results(row, peers)
    found = M.models_for(c.key, as_of)
    if found is None:
        return info, flags
    vintage, m = found
    adopted = M.load_report().get("adopted", {})
    # Amendment 4: on real US fraud both models scored at chance level, so they only inform.
    downgraded = bool(M.load_real_report().get("simulation_models_downgraded"))
    iso_adopted = (bool(adopted.get("bank_isolation_forest" if c.is_bank else "isolation_forest"))
                   and not downgraded)
    pct = float(m["if"].percentile(row)[0])
    info |= {"vintage": vintage, "n_train": m["n_train"], "n_companies": m["n_companies"],
             "anomaly_percentile": round(pct, 3), "anomaly_adopted": iso_adopted,
             "anomaly_drivers": m["if"].drivers(row)}
    if iso_adopted and pct >= IF_FLAG:
        flags.append(Flag("anomaly", "Unusual ratio pattern (Isolation Forest)",
                          _sev(pct), f"More unusual than {int(pct * 100)}% of peer statements",
                          {"anomaly_percentile": pct}, kind="model"))
    if m["clf"] is not None:
        cp, cprob = float(m["clf"].percentile(row)[0]), float(m["clf"].prob(row)[0])
        clf_adopted = bool(adopted.get("classifier")) and not downgraded
        info |= {"manipulation_percentile": round(cp, 3), "manipulation_score": round(cprob, 3),
                 "manipulation_adopted": clf_adopted}
        if clf_adopted and cp >= IF_FLAG:
            flags.append(Flag("manipulation", "Resembles manipulated statements (trained model)",
                              _sev(cp), f"Scores above {int(cp * 100)}% of unmodified peers",
                              {"manipulation_percentile": cp}, kind="model"))
    return info, flags


def _sev(pct: float) -> float:
    return float(0.10 + 0.10 * (pct - IF_FLAG) / (1 - IF_FLAG))


class ForensicsAgent(BaseAgent):
    name = AgentName.FORENSICS

    async def run(self, ticker: str, as_of: str | None = None) -> AgentOutput:  # type: ignore[override]
        if as_of is None:
            return await super().run(ticker)
        try:
            return await self.analyze(ticker, as_of)
        except Exception as exc:  # noqa: BLE001
            return AgentOutput(agent=self.name, ticker=ticker, status=AgentStatus.ERROR,
                               warnings=[f"{type(exc).__name__}: {exc}"])

    def _unavailable(self, ticker: str, why: str) -> AgentOutput:
        return AgentOutput(agent=self.name, ticker=ticker, status=AgentStatus.UNAVAILABLE,
                           warnings=[why])

    async def text_only(self, ticker: str, key: str, req: pd.Timestamp, why: str) -> AgentOutput:
        """No usable statements, but an annual report may be on file: report what the auditor's
        report says. A clean audit alone is not a positive signal, so the score is at most 0;
        a critical finding (going concern, adverse or qualified opinion) still counts in full."""
        flags, ev, twarn = await text_flags(key, req)
        if any("No audit report" in w for w in twarn):
            return self._unavailable(ticker, why)
        if any("not in this file" in w for w in twarn) and not flags:
            return self._unavailable(ticker, f"{why}; {twarn[0]}")
        flags = sorted(flags, key=lambda f: -f.severity)
        F = severity(flags)
        score = min(0.0, score_from(F))
        critical = any(f.critical for f in flags)
        docs = sorted({e["source_name"] for e in ev}) or ["the annual report on file"]
        if flags:
            lead = (f"Only {ticker}'s audit report could be checked: {len(flags)} finding"
                    f"{'s' if len(flags) > 1 else ''}, led by: {flags[0].label.lower()}.")
        else:
            lead = (f"Only {ticker}'s audit report could be checked, and it raised no red flag "
                    "(no going-concern doubt, modified opinion, restatement or auditor change).")
        tail = (" The statement-based checks (Beneish, Altman, bank checks) and the trained "
                "models were not run because no financial statements are on file.")
        if critical:
            tail += " A critical flag is present, so the final call cannot be BUY."
        return AgentOutput(
            agent=self.name, ticker=ticker, status=AgentStatus.DEGRADED,
            stance=stance_of(score), score=round(score, 4), confidence=QUALITY["text_only"],
            summary=lead + tail, key_findings=[f"{f.label}: {f.detail}" for f in flags[:5]],
            risks=[f.label for f in flags if f.severity >= 0.15 or f.critical],
            evidence=explain.text_evidence(ev), warnings=[why] + twarn,
            metrics={"version": "text-only", "F": round(F, 4), "flags": [f.dict() for f in flags],
                     "gates": {"critical_flag": critical, "altman_distress": False},
                     "documents": docs, "requested_date": str(req.date()),
                     "quality": {"text_only": QUALITY["text_only"]}},
        )

    async def analyze(self, ticker: str, as_of: str | None = None) -> AgentOutput:
        ticker = ticker.upper()
        req = pd.Timestamp(as_of).normalize() if as_of else pd.Timestamp.today().normalize()
        c = resolve(ticker)
        if c is not None and c.country != "Pakistan":
            return self._unavailable(ticker, f"{ticker} is not a PSX company")
        if c is None:
            return await self.text_only(ticker, ALIASES.get(ticker, ticker), req,
                                        f"No financial statements on file for {ticker}")
        panel = await asyncio.to_thread(_psx_panel, c.is_bank)
        d = panel[(panel["key"] == c.key)] if not panel.empty else panel
        if d.empty:
            return await self.text_only(ticker, c.key, req,
                                        "Statement files missing (data/raw/statements)")
        need = "loan_growth" if c.is_bank else "m_score"
        d = d[(d["available"] <= req) & d[need].notna()].sort_values("period")
        if d.empty:
            return await self.text_only(ticker, c.key, req,
                                        f"No usable statements were public by {req.date()}")

        row = d.iloc[[-1]]
        r = row.iloc[0]
        flags = rule_flags(r, c.is_bank)
        f_rule = severity(flags)
        peers = None
        if not c.is_bank:
            peers = panel[(panel["key"] != c.key) & (panel["available"] <= req)]
        models, mflags = await asyncio.to_thread(model_results, row, c, req, peers)
        tflags, tev, twarn = await text_flags(c.key, req)
        flags = sorted(flags + mflags + tflags, key=lambda f: -f.severity)
        F = severity(flags)
        score = score_from(F)
        q = quality(r, c, req, has_text=not any("No audit report" in w for w in twarn))

        distress = not c.is_bank and pd.notna(r["z2"]) and r["z2"] < Z_DISTRESS
        gates = {"critical_flag": any(f.critical for f in flags),
                 "altman_distress": bool(distress)}
        warnings = explain.data_warnings(r, c, req, models) + twarn
        status = (AgentStatus.DEGRADED if q["quality"] < 0.6 or not models else AgentStatus.OK)
        summary, findings, risks = explain.build_text(ticker, c, r, flags, F, score, gates)
        hist = explain.history(d.tail(HISTORY), c.is_bank)
        return AgentOutput(
            agent=self.name, ticker=ticker, as_of=r["period"].to_pydatetime(), status=status,
            stance=stance_of(score), score=round(score, 4), confidence=round(q["quality"], 4),
            summary=summary, key_findings=findings, risks=risks,
            evidence=explain.build_evidence(ticker, c, r, flags, models) + explain.text_evidence(
                tev),
            warnings=warnings,
            metrics={
                "version": "rules+models" if mflags or any(
                    M.load_report().get("adopted", {}).values()) else "rules",
                "company_type": "bank" if c.is_bank else "non-bank",
                "F": round(F, 4), "F_rule": round(f_rule, 4),
                "flags": [f.dict() for f in flags], "gates": gates,
                "indicators": explain.indicators(r, c.is_bank, F, models),
                "ratios": explain.ratios(r, c.is_bank),
                "beneish_parts": None if c.is_bank else explain.beneish_parts(r),
                "models": models, "quality": {k: round(v, 3) for k, v in q.items()},
                "period": str(r["period"].date()), "fiscal_quarter": r["fiscal"],
                "public_from": str(r["available"].date()), "requested_date": str(req.date()),
                "history": hist, "horizon_days": 20,
            },
        )
