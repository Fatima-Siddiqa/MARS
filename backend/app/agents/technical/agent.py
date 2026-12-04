"""Historical Price & Technical Agent. Owner: Fatima.

Pipeline (model path)
    load+clean prices -> indicators -> robust expanding z-scores (16 oriented features)
    -> trained, calibrated Random Forest -> P(AVOID/HOLD/BUY) vs KSE-100 over ~20 trading days
    -> stance = the model's own class prediction (argmax), score / probabilities
    -> confidence = measured out-of-sample reliability (overall walk-forward skill, regime-neutral)
       x data quality. The current KSE regime is reported for context only: regime weighting of
       agents is the synthesis agent's job, so it is not applied here as well.
    -> occlusion drivers -> fact sheet -> LLM report (Ollama) verified against the facts
       (template fallback) -> AgentOutput.

Fallback path: if the trained artifact is missing or a stock has too little history for all 16
features, the old rule score is used and the output says so (status DEGRADED + warning).
The rule-based family scores are still returned in `metrics.families` as descriptive context.
"""

import time

import numpy as np
import pandas as pd

from app.agents.base import BaseAgent
from app.agents.technical import conformal, explain, model, report, scoring
from app.agents.technical.features import (
    FAMILIES,
    FEATURE_COLS,
    compute_raw,
    family_scores,
    feature_scores,
    rule_score,
)
from app.agents.technical.regime import regime_at
from app.core.config import get_settings
from app.ingestion.prices import dataset_end_date, fetch_prices, load_benchmark, sanity_warnings
from app.schemas.agent_output import AgentName, AgentOutput, AgentStatus, Stance

CHART_DAYS = 250
RAW_KEYS = [
    "close",
    "sma20",
    "sma50",
    "sma200",
    "rsi14",
    "macd_hist",
    "adx14",
    "atr_pct",
    "bb_pctb",
    "vol20",
    "vol_pctile",
    "drawdown_252",
    "mom_12_1",
    "ret_6m",
    "rs_3m",
    "rs_6m",
]


def reference_date(stock_last: pd.Timestamp, as_of: str | None) -> tuple[pd.Timestamp, str]:
    """The date the analysis is 'as of' and how it was chosen. An explicit as_of always wins."""
    if as_of:
        return pd.Timestamp(as_of).normalize(), "requested"
    settings = get_settings()
    mode = "per_stock" if settings.technical_demo_mode else settings.technical_reference_date
    if mode == "per_stock":
        return stock_last, "per_stock"
    if mode == "data_end":
        end = dataset_end_date()
        return (end, "data_end") if end is not None else (pd.Timestamp.today().normalize(), "today")
    if mode == "today":
        return pd.Timestamp.today().normalize(), "today"
    return pd.Timestamp(mode).normalize(), "fixed"


def _r(x, n=4):
    return None if pd.isna(x) else round(float(x), n)


def _driver_rows(items: list[dict], key: str, last: pd.Series) -> list[dict]:
    return [
        {
            "feature": d["feature"],
            "reading": report.reading(d["feature"], d["value"]),
            "raw": report.raw_text(d["feature"], last),
            "value": round(d["value"], 3),
            "effect": round(d[key], 4),
        }
        for d in items
    ]


class TechnicalAgent(BaseAgent):
    name = AgentName.TECHNICAL

    async def run(
        self,
        ticker: str,
        as_of: str | None = None,  # type: ignore[override]
        report: str | None = None,
    ) -> AgentOutput:
        """`report`: template | auto | llm | refresh (default: settings.technical_report_mode)."""
        start = time.perf_counter()
        try:
            out = await self.analyze(ticker, as_of, report)
        except Exception as exc:  # noqa: BLE001  one failing agent must never crash an analysis
            out = AgentOutput(
                agent=self.name,
                ticker=ticker,
                status=AgentStatus.ERROR,
                warnings=[f"{type(exc).__name__}: {exc}"],
            )
        out.latency_ms = int((time.perf_counter() - start) * 1000)
        return out

    async def analyze(
        self,
        ticker: str,
        as_of: str | None = None,  # type: ignore[override]
        report_mode: str | None = None,
    ) -> AgentOutput:
        settings = get_settings()
        mode = report_mode or settings.technical_report_mode
        ticker = ticker.upper()
        try:
            df = await fetch_prices(ticker)
        except FileNotFoundError as exc:
            return AgentOutput(
                agent=self.name, ticker=ticker, status=AgentStatus.UNAVAILABLE, warnings=[str(exc)]
            )
        req, ref_mode = reference_date(df.index[-1], as_of)
        df = df[df.index <= req]
        if len(df) < 2:
            return AgentOutput(
                agent=self.name,
                ticker=ticker,
                status=AgentStatus.UNAVAILABLE,
                warnings=["No price history on or before the requested date"],
            )
        bench = load_benchmark()
        warnings = sanity_warnings(df)
        if bench is not None:
            bench = bench[bench.index <= req]
        regime = regime_at(bench, df.index[-1])
        if bench is None or bench.empty:
            warnings.append("KSE-100 benchmark missing: relative-strength family skipped")
            bench = None

        raw = compute_raw(df, bench)
        scores = feature_scores(raw, last_only=True).iloc[[-1]]
        fam_s = family_scores(scores).iloc[-1]
        rule = rule_score(family_scores(scores)).iloc[-1]
        rule = 0.0 if pd.isna(rule) else float(rule)
        last = raw.iloc[-1]
        n_days = len(df)
        n_feat = int(scores.notna().sum(axis=1).iloc[0])
        fam = {k: (None if pd.isna(v) else float(v)) for k, v in fam_s.items()}
        fam_clean = {k: v for k, v in fam.items() if v is not None}

        fresh = scoring.freshness(df.index[-1], req)
        q = scoring.quality(n_days, last["no_trade_20"], fresh)
        if fresh < 1:
            warnings.append(f"Stale data: last price {df.index[-1].date()}, requested {req.date()}")

        # ------------------------------------------------------------------ model or fallback
        bundle, card = model.load_bundle(), model.load_card()
        x = scores.iloc[0][FEATURE_COLS]
        pred = None
        if bundle is not None and x.notna().all():
            pred = model.predict(bundle, x.to_numpy(float))
        elif bundle is None:
            warnings.append(
                f"Trained model unavailable ({model.LOAD_ERROR}); using the rule-based "
                "fallback. Run: python -m scripts.train_technical_model"
            )
        else:
            warnings.append(
                f"Only {n_feat}/{len(FEATURE_COLS)} features available (short history): "
                "using the rule-based fallback"
            )

        status = AgentStatus.OK
        if n_days < 252 or n_feat < 12 or pred is None:
            status = AgentStatus.DEGRADED
            if n_days < 252:
                warnings.append(
                    f"Limited history ({n_days} days): only {n_feat}/14 features available"
                )

        chart = raw.tail(CHART_DAYS).join(df[["Open", "High", "Low", "Volume"]])
        chart_rows = [
            {
                "time": str(i.date()),
                "open": _r(r.Open, 2),
                "high": _r(r.High, 2),
                "low": _r(r.Low, 2),
                "close": _r(r.close, 2),
                "volume": float(r.Volume),
                "sma20": _r(r.sma20, 2),
                "sma50": _r(r.sma50, 2),
                "sma200": _r(r.sma200, 2),
                "rsi14": _r(r.rsi14, 1),
                "macd_hist": _r(r.macd_hist, 4),
            }
            for i, r in chart.iterrows()
        ]
        metrics = {
            "families": {k: _r(v) for k, v in fam.items()},
            "feature_scores": {k: _r(v) for k, v in scores.iloc[0].items()},
            "indicators": {k: _r(last[k]) for k in RAW_KEYS},
            "quality": {k: round(v, 3) for k, v in q.items()},
            "no_trade_days_20": round(float(last["no_trade_20"]) * 20),
            "families_used": [f for f in FAMILIES if fam.get(f) is not None],
            "history_days": n_days,
            "requested_date": str(req.date()),
            "reference_date_mode": ref_mode,
            "regime": regime,
            "chart": chart_rows,
        }
        risks_base = explain.build_risks(last, fresh, n_days, fam_clean)

        if pred is None:  # ------------------------------------------------ rule fallback
            conf = scoring.agreement(list(fam.values())) * q["quality"]
            score, stance = rule, scoring.stance_of(rule)
            if n_feat == 0:
                stance, score, conf = Stance.NEUTRAL, 0.0, 0.0
            drivers = explain.top_drivers(scores.iloc[0]) if n_feat else []
            summary, findings = explain.build_text(ticker, stance, score, fam_clean, drivers, last)
            ev = explain.build_evidence(ticker, last, drivers, df.index[-1]) if n_feat else []
            metrics.update(
                {
                    "version": "level2-rules-fallback",
                    "rule_score": round(rule, 4),
                    "agreement": round(scoring.agreement(list(fam.values())), 3),
                    "report": {
                        "source": "template",
                        "pending": False,
                        "verified": True,
                        "notes": ["Rule-based fallback; no trained model was used."],
                        "facts": [],
                        "citations": {},
                    },
                }
            )
            return AgentOutput(
                agent=self.name,
                ticker=ticker,
                as_of=df.index[-1].to_pydatetime(),
                status=status,
                stance=stance,
                score=round(score, 4),
                confidence=round(conf, 4),
                summary=summary,
                key_findings=findings,
                risks=risks_base,
                evidence=ev,
                warnings=warnings,
                metrics=metrics,
            )

        # ------------------------------------------------------------------ model path
        occ = model.occlusion(bundle, x.to_numpy(float))
        d_score = sorted(occ, key=lambda d: -abs(d["effect_score"]))[:3]
        d_move = sorted(occ, key=lambda d: -abs(d["effect_move"]))[:2]
        rel = model.reliability_for(card, regime, pred.margin)
        range90 = conformal.range_pct(
            bundle.get("conformal"),
            np.array([pred.probs[c] for c in model.CLASSES]),
            conformal.vol_20d(df["Close"]),
        )
        if range90 and card and card.get("conformal"):
            cfc = card["conformal"]
            own = (cfc.get("by_ticker") or {}).get(ticker)  # this stock's own back-tested coverage
            range90["coverage_measured"] = own["coverage"] if own else cfc.get("coverage")
            range90["coverage_n"] = own["n"] if own else cfc.get("n_oos", None)
            range90["coverage_scope"] = "this stock" if own else "all stocks"
        conf = scoring.model_confidence(rel["value"], q["quality"])
        ctx = report.FactContext(
            ticker=ticker,
            last_date=df.index[-1],
            n_days=n_days,
            stance=pred.stance,
            pred=pred,
            card=card,
            drivers_score=d_score,
            drivers_move=d_move,
            last=last,
            risks=risks_base,
            warnings=warnings,
            freshness=fresh,
            train_base=list(bundle["base_rates_train"]),
            regime=regime,
            range90=range90,
            reliability=rel,
        )
        facts = report.build_facts(ctx)
        draft = await report.make_report(ctx, facts, mode)
        ev = report.evidence_from_facts(facts, draft, df.index[-1])
        if draft.notes and draft.source == "template" and not draft.pending:
            warnings.append(draft.notes[-1])

        tail_base = (card or {}).get("tail", {}).get("tail_base_rate")
        metrics.update(
            {
                "version": "technical-rf-calibrated-v1",
                "recommendation": pred.call,
                "decision_rule": pred.decision,
                "model": {
                    "name": bundle["name"],
                    "trained_through": bundle["trained_through"],
                    "calibrated_on": bundle["calibrated_on"],
                    "probabilities": {k: round(v, 4) for k, v in pred.probs.items()},
                    "raw_probabilities": {k: round(v, 4) for k, v in pred.raw_probs.items()},
                    "base_rates": dict(
                        zip(
                            model.CLASSES,
                            (round(v, 4) for v in bundle["base_rates_train"]),
                            strict=True,
                        )
                    ),
                    "score_raw": round(pred.score_raw, 4),
                    "p_big_move": round(pred.p_big_move, 4),
                    "p_big_move_typical": tail_base,
                    "range_90": range90,
                    "decision_rule": pred.decision,
                    "margin": round(pred.margin, 4),
                    "thresholds": (
                        {
                            "bearish_below": round(pred.thresholds_scaled[0], 3),
                            "bullish_above": round(pred.thresholds_scaled[1], 3),
                        }
                        if pred.decision == "threshold"
                        else None
                    ),
                    "drivers_score": _driver_rows(d_score, "effect_score", last),
                    "drivers_move": _driver_rows(d_move, "effect_move", last),
                },
                "reliability": card,
                "confidence_parts": {
                    "model_reliability": round(rel["value"], 4),
                    "reliability_source": rel["source"],
                    "regime": regime,  # context only: it does not change the confidence
                    "regime_skill": rel["regime_skill"],
                    "conviction": rel["conviction"],
                    "overall_skill_index": round(model.skill_index(card), 4),
                    "data_quality": round(q["quality"], 3),
                },
                "report": draft.meta(facts),
            }
        )
        return AgentOutput(
            agent=self.name,
            ticker=ticker,
            as_of=df.index[-1].to_pydatetime(),
            status=status,
            stance=pred.stance,
            score=round(pred.score, 4),
            confidence=round(conf, 4),
            summary=draft.summary,
            key_findings=draft.key_findings,
            risks=draft.risks,
            evidence=ev,
            warnings=warnings,
            metrics=metrics,
        )
