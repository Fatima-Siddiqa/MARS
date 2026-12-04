# ruff: noqa: E501
"""FX Impact Agent. Owner: Fatima.

Question it answers: how exposed is THIS company to the Pakistani rupee, what is the rupee doing
now, and what does that imply for the stock? (The macro agent covers the rupee as a market-wide
factor; this agent is company-specific, so synthesis should not double count the two.)

Pipeline
    SBP daily FX (PKR per unit) + PSX prices + KSE-100 + company FX profile
    -> FX state for the company's currency basket (1m / 3m / 12m move, volatility, z, regime)
    -> market-implied exposure: weekly augmented market model, Newey-West s.e. (3-year window)
    -> blended with the profile prior by precision weighting
    -> impact = exposure x 3-month basket move -> score tanh(impact / 3%)
    -> stance: bullish / bearish only in a rupee-stress regime with a clear exposure, else neutral
    -> scenarios (+-5%, +10% rupee moves) and rupee-driven volatility
    -> confidence = overall walk-forward reliability (regime-neutral) x exposure certainty x data quality
       (the FX regime is reported for context only; regime weighting is the synthesis agent's job)
    -> fact sheet -> local LLM report verified against the facts (template fallback) -> AgentOutput

No model is trained to forecast returns: on this data such a signal had no out-of-sample skill
(docs/fx_agent.md). The exposure regression is estimated, not trained, and only uses past data.
"""

from __future__ import annotations

import time

import pandas as pd

from app.agents.base import BaseAgent
from app.agents.fx import core, report, scoring
from app.agents.fx.profiles import get_profile
from app.agents.fx.state import STRESS
from app.agents.technical.agent import reference_date
from app.agents.technical.conformal import vol_20d
from app.core.config import get_settings
from app.ingestion.fx import load_fx
from app.ingestion.prices import fetch_prices, load_benchmark
from app.schemas.agent_output import AgentName, AgentOutput, AgentStatus

CHART_DAYS = 500


def _r(x, n=4):
    return None if x is None or pd.isna(x) else round(float(x), n)


def build_risks(rd: core.Reading, risk_pct: float | None, profile, quality: dict) -> list[str]:
    st, e = rd.state, rd.exposure
    out = []
    if st.regime == STRESS:
        out.append("The rupee is in a stress regime; exposure estimates are least stable in such periods.")
    if (e.gamma_market is not None and profile.expected_sign and abs(e.t_market or 0) >= 1.0
            and (e.gamma_market > 0) != (profile.expected_sign > 0)):
        out.append("The stock's past price behaviour disagrees with the business-model direction of its FX exposure.")
    if e.stability is not None and e.stability < 0.75:
        out.append(f"The sign of the exposure has changed across rolling windows (same sign {e.stability:.0%} of the time).")
    if risk_pct is not None and risk_pct >= 5:
        out.append(f"About {risk_pct:.1f}% a year of the stock's volatility is attributable to the rupee.")
    if not profile.has_statement:
        out.append("The exposure profile is a business-model hypothesis, not yet checked against annual-report figures.")
    if quality["fx_freshness"] < 1 or quality["stock_freshness"] < 1:
        out.append("Some input data is stale relative to the analysis date.")
    return out or ["No specific FX risk stands out at the current rupee move."]


class FxAgent(BaseAgent):
    name = AgentName.FX

    async def run(self, ticker: str, as_of: str | None = None, report_mode: str | None = None) -> AgentOutput:  # type: ignore[override]
        start = time.perf_counter()
        try:
            out = await self.analyze(ticker, as_of, report_mode)
        except Exception as exc:  # noqa: BLE001  one failing agent must never crash an analysis
            out = AgentOutput(agent=self.name, ticker=ticker, status=AgentStatus.ERROR,
                              warnings=[f"{type(exc).__name__}: {exc}"])
        out.latency_ms = int((time.perf_counter() - start) * 1000)
        return out

    async def analyze(self, ticker: str, as_of: str | None = None, report_mode: str | None = None) -> AgentOutput:  # type: ignore[override]
        settings = get_settings()
        mode = report_mode or settings.fx_report_mode
        ticker = ticker.upper()
        fx = load_fx()
        if fx is None:
            return AgentOutput(agent=self.name, ticker=ticker, status=AgentStatus.UNAVAILABLE,
                               warnings=["No SBP exchange-rate file in data/raw/fx (see docs/fx_agent.md)"])
        try:
            df = await fetch_prices(ticker)
        except FileNotFoundError as exc:
            return AgentOutput(agent=self.name, ticker=ticker, status=AgentStatus.UNAVAILABLE, warnings=[str(exc)])
        bench = load_benchmark()
        if bench is None or bench.empty:
            return AgentOutput(agent=self.name, ticker=ticker, status=AgentStatus.UNAVAILABLE,
                               warnings=["KSE-100 benchmark file missing: exposure needs the market return"])
        req, ref_mode = reference_date(df.index[-1], as_of)
        df, bench = df[df.index <= req], bench[bench.index <= req]
        if len(df) < 30:
            return AgentOutput(agent=self.name, ticker=ticker, status=AgentStatus.UNAVAILABLE,
                               warnings=["Too little price history on or before the requested date"])

        profile = get_profile(ticker)
        basket = profile.basket(list(fx.columns))
        weekly = core.prepare_weekly(df["Close"], bench, fx, basket)
        rd = core.read(profile, weekly, fx, basket, req)
        if rd is None:
            return AgentOutput(agent=self.name, ticker=ticker, status=AgentStatus.UNAVAILABLE,
                               warnings=["Too little exchange-rate history on or before the requested date"])
        e, st = rd.exposure, rd.state
        warnings: list[str] = []
        q = scoring.quality(e, st.last_date, df.index[-1], req, profile.basis)
        if q["fx_freshness"] < 1:
            warnings.append(f"Stale data: last exchange rate {st.last_date}, requested {req.date()}")
        if q["stock_freshness"] < 1:
            warnings.append(f"Stale data: last stock price {df.index[-1].date()}, requested {req.date()}")
        card = scoring.load_card()
        rel = scoring.reliability_for(card, st.regime)
        conf = scoring.confidence(rel["value"], rd.certainty["value"], q["quality"])
        status = AgentStatus.OK
        if card is None:
            status = AgentStatus.DEGRADED
            warnings.append("FX reliability not evaluated yet (confidence 0). Run: python -m scripts.fx_walkforward")
        if e.gamma_market is None:
            status = AgentStatus.DEGRADED
            warnings.append(f"Only {e.n_weeks} weeks of joint history: exposure comes from the profile prior alone")
        if profile.basis in ("none", "sector_default"):
            warnings.append(f"No company FX profile for {ticker}: using {profile.basis.replace('_', ' ')}")

        risk_pct = scoring.fx_risk_pct(e, st)
        scen = scoring.scenarios(e)
        range90 = scoring.scenario_ranges(e, card, vol_20d(df["Close"]), ticker)
        risks = build_risks(rd, risk_pct, profile, q)
        ctx = report.FactContext(ticker, profile, rd, df.index[-1], q, rel, card, risks, warnings, risk_pct, scen, range90)
        facts = report.build_facts(ctx)
        draft = await report.make_report(ctx, facts, mode)
        ev = report.evidence_from_facts(facts, draft, req)
        if draft.notes and draft.source == "template" and not draft.pending:
            warnings.append(draft.notes[-1])

        f = fx[fx.index <= req].tail(CHART_DAYS)
        chart = [{"time": str(i.date()), **{c: _r(f.at[i, c], 4) for c in basket if c in f}} for i in f.index]
        indicators = [
            {"label": "FX regime", "value": st.regime},
            {"label": "PKR per USD", "value": f"{st.level_usd:.2f}" if st.level_usd else "n/a"},
            {"label": "Rupee vs basket, 3m", "value": f"{st.chg_3m:+.1f}%" if st.chg_3m is not None else "n/a"},
            {"label": "FX exposure (blended)", "value": f"{report.sg(e.gamma)} ± {e.se:.2f}"},
            {"label": "Market-implied exposure", "value": f"{report.sg(e.gamma_market)} (t {report.sg(e.t_market, 1)})" if e.gamma_market is not None else "n/a"},
            {"label": "If PKR weakens 10%", "value": f"{report.sg(scen[-1]['impact_pct'])}%"},
            {"label": "Exposure certainty", "value": f"{rd.certainty['value']:.2f}"},
        ]
        if range90:
            for sc in range90["scenarios"]:
                if sc["pkr_move_pct"] in (0.0, 5.0):
                    what = "rupee steady" if sc["pkr_move_pct"] == 0 else "rupee 5% weaker"
                    indicators.append({"label": f"90% range, 20d vs KSE-100 ({what})",
                                       "value": f"{sc['low_pct']:+.1f}% to {sc['high_pct']:+.1f}%"})
        metrics = {
            "version": "fx-exposure-v1",
            "requested_date": str(req.date()),
            "reference_date_mode": ref_mode,
            "regime": st.regime,
            "fx_state": st.as_dict(),
            "exposure": e.as_dict(),
            "impact_pct": _r(rd.impact_pct),
            "certainty": rd.certainty,
            "scenarios": scen,
            "range_90": range90,
            "fx_risk_pct": _r(risk_pct, 3),
            "profile": {
                "sector": profile.sector, "expected_sign": profile.expected_sign, "basis": profile.basis,
                "channels": profile.channels, "basket": basket, "statement": profile.statement,
                "statement_net": profile.statement_net,
            },
            "quality": q,
            "confidence_parts": {"reliability": round(rel["value"], 4), "reliability_source": rel["source"],
                                 "regime": st.regime, "regime_skill": rel["regime_skill"],
                                 "exposure_certainty": rd.certainty["value"], "data_quality": q["quality"]},
            "reliability": card,
            "indicators": indicators,
            "chart": chart,
            "report": draft.meta(facts),
        }
        return AgentOutput(
            agent=self.name, ticker=ticker, as_of=req.to_pydatetime(), status=status,
            stance=rd.stance, score=round(rd.score, 4), confidence=round(conf, 4),
            summary=draft.summary, key_findings=draft.key_findings, risks=draft.risks,
            evidence=ev, warnings=warnings, metrics=metrics,
        )
