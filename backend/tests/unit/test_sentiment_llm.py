"""Target-aware LLM scorer and the engine's tone_source / aggregation options (no network)."""

import asyncio
from dataclasses import replace
from datetime import date

import pytest

from app.agents.sentiment.newsagent import config, llm_scorer
from app.agents.sentiment.newsagent.database import (
    create_database,
    insert_article,
    insert_entities,
)
from app.agents.sentiment.newsagent.engine import Engine


def test_parse_takes_first_label_and_flags_invalid():
    assert llm_scorer.parse("YES") == "YES"
    assert llm_scorer.parse("no.") == "NO"
    assert llm_scorer.parse("Unknown - mixed") == "UNKNOWN"
    assert llm_scorer.parse("It depends") == "INVALID"
    assert llm_scorer.TONE["INVALID"] == 0.0


def test_prompt_names_the_company_and_masking_removes_it():
    p = llm_scorer.prompt("Lucky Cement profit rises 30%", "LUCKY")
    assert "stock price of Lucky Cement Limited" in p
    assert "Headline: Lucky Cement profit rises 30%" in p
    m = llm_scorer.prompt("Lucky Cement's profit rises; LUCKY shares up", "LUCKY", masked=True)
    assert "Lucky" not in m and "LUCKY" not in m
    assert "the company profit rises; the company shares up" in m


def _db(tmp_path):
    conn = create_database(tmp_path / "news.db")
    rows = [("a1", "UBL profit up 40%", "2026-10-01T05:00:00+00:00", 0.9, 0.05),
            ("a2", "UBL fined by regulator", "2026-10-02T05:00:00+00:00", 0.1, 0.8)]
    for key, head, ts, pp, pn in rows:
        aid = insert_article(conn, {"url_key": key, "url": f"https://x/{key}", "source": "rss",
                                    "outlet": "Dawn", "headline": head, "title": head,
                                    "published_at": ts, "effective_at": ts})
        insert_entities(conn, aid, [{"entity_type": "ticker", "entity_id": "UBL",
                                     "relevance": 1.0, "matched_name": "UBL"}])
        conn.execute("INSERT INTO article_scores (article_id, p_pos, p_neg, p_neu, tone, "
                     "confidence, event_tags, event_adj, tone_adj, scorer, model_version) "
                     "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                     (aid, pp, pn, 1 - pp - pn, pp - pn, 0.9, "", 0.0, pp - pn, "finbert",
                      "finbert+lora"))
    conn.commit()
    return conn


def test_score_database_caches_and_never_resends(tmp_path, monkeypatch):
    conn = _db(tmp_path)
    sent = []

    async def fake(pairs, masked=False):
        sent.extend(pairs)
        return [("NO" if "fined" in h else "YES", "x") for h, _ in pairs]

    monkeypatch.setattr(llm_scorer, "score_pairs", fake)
    monkeypatch.setattr(llm_scorer, "model_name", lambda: "test-model")
    r = llm_scorer.score_database(conn, since="2026-01-01")
    assert r["scored"] == 2 and r["labels"] == {"YES": 1, "NO": 1}
    assert llm_scorer.score_database(conn, since="2026-01-01")["scored"] == 0  # cached
    assert len(sent) == 2


def test_engine_uses_llm_tone_for_company_news(tmp_path):
    conn = _db(tmp_path)
    ids = [r[0] for r in conn.execute("SELECT id FROM articles ORDER BY id")]
    # FinBERT says +0.85 and -0.70; the LLM says NO for both
    for aid in ids:
        conn.execute("INSERT INTO article_target_scores (article_id, ticker, model, "
                     "prompt_version, label, tone) VALUES (?, 'UBL', 'm', ?, 'NO', -1.0)",
                     (aid, config.DEFAULT_PARAMS.llm_prompt_version))
    conn.commit()
    d = date(2026, 10, 3)
    fin = Engine(conn, replace(config.DEFAULT_PARAMS, tone_source="finbert"))
    llm = Engine(conn, replace(config.DEFAULT_PARAMS, tone_source="llm"))
    key = ("ticker", "UBL")
    cutoff = __import__("app.agents.sentiment.newsagent.engine", fromlist=["x"]).cutoff_for(
        d, config.DEFAULT_PARAMS)
    assert fin.features(key, cutoff)["net_tone"] > -1.0
    assert llm.features(key, cutoff)["net_tone"] == pytest.approx(-1.0)
    assert "llm" in llm.scorers


def test_raw_tone_aggregation_uses_net_tone_directly(tmp_path):
    conn = _db(tmp_path)
    p = replace(config.DEFAULT_PARAMS, aggregation="raw_tone")
    eng = Engine(conn, p)
    d = date(2026, 10, 3)
    rows = eng.entity_series(("ticker", "UBL"), [date(2026, 10, 1), date(2026, 10, 2), d])
    assert rows[d]["raw_score"] == pytest.approx(rows[d]["net_tone"])
    assert rows[d]["n_sub"] == 3  # complete: quality is not penalised for missing z-scores


def test_score_pairs_requires_a_key(monkeypatch):
    monkeypatch.setattr(llm_scorer, "available", lambda: False)
    with pytest.raises(llm_scorer.LLMUnavailable):
        asyncio.run(llm_scorer.score_pairs([("h", "UBL")]))


def test_raw_tone_output_explains_score_with_net_tone(tmp_path):
    conn = _db(tmp_path)
    eng = Engine(conn, replace(config.DEFAULT_PARAMS, aggregation="raw_tone"))
    out = eng.output("UBL", date(2026, 10, 3))
    names = [d["name"] for d in out["drivers"]]
    assert names[0] == "net_tone" and out["drivers"][0]["z"] is None
    assert all(d["direction"] == "context" for d in out["drivers"][1:])


def test_network_timeout_is_retried(monkeypatch):
    import httpx

    calls = []

    async def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectTimeout("timeout")
        return "YES"

    async def no_sleep(_):
        return None

    monkeypatch.setattr(llm_scorer, "complete", flaky)
    monkeypatch.setattr(llm_scorer.asyncio, "sleep", no_sleep)
    out = asyncio.run(llm_scorer._ask("UBL profit up", "UBL", False, asyncio.Semaphore(1)))
    assert out[0] == "YES" and len(calls) == 2
