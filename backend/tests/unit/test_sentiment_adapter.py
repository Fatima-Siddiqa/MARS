from datetime import UTC, datetime, timedelta

from app.agents.sentiment.agent import _map_output
from app.schemas.agent_output import AgentStatus, Stance

FRESH = {"last_refresh": datetime.now(UTC).isoformat(), "newest_article": "2026-10-15"}


def test_sentiment_output_maps_to_shared_contract():
    out = _map_output(
        {
            "ticker": "UBL",
            "as_of": "2026-10-15",
            "score": -0.55,
            "state": "Bearish",
            "quality": 0.42,
            "horizon_days": 20,
            "drivers": [{"name": "net_tone", "value": -0.2, "z": -2.0, "direction": "bearish"}],
            "evidence": [
                {
                    "title": "UBL reports results",
                    "outlet": "Dawn",
                    "url": "https://example.com",
                    "kind": "news",
                    "tone": -0.3,
                }
            ],
            "context": {
                "articles_in_window": 4,
                "effective_articles": 3.5,
                "window_days": 14,
                "model_confidence": 0.81,
                "scored_with": ["ProsusAI/finbert+lora@T=1.0"],
            },
            "flags": [],
            "scorer": ["finbert"],
            "model_version": "sentiment-news-1.0",
            "data_as_of": FRESH,
        },
        "UBL",
    )
    assert out.agent.value == "sentiment"
    assert out.stance == Stance.BEARISH
    assert out.score == -0.55
    assert out.confidence == 0.81  # FinBERT (LoRA) model confidence, not data coverage
    assert not any("LoRA" in w for w in out.warnings)
    assert out.status == AgentStatus.OK
    assert out.evidence[0].source_name == "Dawn"
    assert out.evidence[0].source_url == "https://example.com"
    assert out.metrics["quality"] == 0.42


def test_low_quality_marks_output_degraded():
    out = _map_output(
        {
            "ticker": "HUBC",
            "as_of": "2026-10-15",
            "score": 0.0,
            "state": "Neutral",
            "quality": 0.1,
            "context": {"articles_in_window": 1, "window_days": 14},
            "flags": ["low_coverage"],
            "scorer": ["finbert"],
            "evidence": [],
            "drivers": [],
        },
        "HUBC",
    )
    assert out.status == AgentStatus.DEGRADED
    assert any("interpret the score cautiously" in warning for warning in out.warnings)


def test_scores_without_lora_adapter_are_flagged():
    out = _map_output(
        {
            "ticker": "HBL",
            "as_of": "2026-11-26",
            "score": 0.1,
            "state": "Neutral",
            "quality": 0.6,
            "context": {"articles_in_window": 5, "window_days": 14, "model_confidence": 0.7,
                        "scored_with": ["ProsusAI/finbert@T=1.0"]},
            "flags": [],
            "scorer": ["finbert"],
            "evidence": [],
            "drivers": [],
        },
        "HBL",
    )
    assert any("LoRA" in w for w in out.warnings) and any("LoRA" in r for r in out.risks)


def test_stale_news_data_degrades_output():
    old = (datetime.now(UTC) - timedelta(days=5)).isoformat()
    base = {"ticker": "UBL", "as_of": "2026-10-15", "score": 0.3, "state": "Bullish",
            "quality": 0.8, "context": {"articles_in_window": 4}, "flags": [],
            "scorer": ["finbert"]}
    stale = _map_output({**base, "data_as_of": {"last_refresh": old}}, "UBL")
    assert stale.status == AgentStatus.DEGRADED
    assert any("stale" in w for w in stale.warnings)
    fresh = _map_output({**base, "data_as_of": FRESH}, "UBL")
    assert fresh.status == AgentStatus.OK
    assert fresh.metrics["data_as_of"] == FRESH


def test_llm_label_shown_in_evidence_and_missing_labels_warned():
    raw = {"ticker": "UBL", "as_of": "2026-10-15", "score": 0.3, "state": "Bullish",
           "quality": 0.8, "flags": [], "scorer": ["finbert", "llm"], "data_as_of": FRESH,
           "context": {"articles_in_window": 3, "tone_source": "llm",
                       "llm_labelled_articles": 2},
           "evidence": [{"title": "UBL profit up 20%", "outlet": "Dawn", "url": "https://x",
                         "tone": 1.0, "llm_label": "YES", "kind": "news"}]}
    out = _map_output(raw, "UBL")
    assert "LLM: YES for UBL's stock" in out.evidence[0].excerpt
    assert any("1 of 3 articles have no LLM label" in w for w in out.warnings)
    assert not any("Non-FinBERT" in w for w in out.warnings)


def test_political_context_is_shown_but_not_scored():
    raw = {
        "ticker": "HBL", "as_of": "2026-12-05", "score": 0.10, "state": "Neutral",
        "quality": 0.5, "evidence": [], "flags": [],
        "context": {"articles_in_window": 3, "window_days": 14},
        "data_as_of": FRESH,
        "political": {
            "included_in_score": False, "articles_in_window": 12, "net_tone": -0.31,
            "negative_share": 0.5, "state": "Negative",
            "top_headlines": [{"title": "Opposition announces nationwide protest",
                               "outlet": "Dawn", "url": "https://example.com/p", "tone": -0.6}],
        },
    }
    out = _map_output(raw, "HBL")
    assert out.score == 0.10
    assert out.metrics["political"]["included_in_score"] is False
    assert any("Political news climate" in f and "not part of the score" in f
               for f in out.key_findings)
    pol = [e for e in out.evidence if e.source_type == "political_news"]
    assert len(pol) == 1 and pol[0].source_url == "https://example.com/p"
