"""Regression tests for the sentiment news pipeline: cleaning, entity linking and the
aggregation engine. Cases are taken from real errors found in the live database
(Dec 2026): a market wrap linked to SYSTEMS/OGDCL drove SYSTEMS to -1.0 from 4 articles."""
import sqlite3
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest

from app.agents.sentiment.newsagent import cleaning, entities
from app.agents.sentiment.newsagent.config import DEFAULT_PARAMS
from app.agents.sentiment.newsagent.database import create_database
from app.agents.sentiment.newsagent.engine import Engine, cutoff_for


def _tickers(ents):
    return {e["entity_id"] for e in ents if e["entity_type"] == "ticker"}


# ---------------------------------------------------------------- cleaning
@pytest.mark.parametrize("headline", [
    "SYS Technical Analysis - Systems Ltd",
    "HUBC Company Profile - Hub Power Company Ltd",
    "OGDC - Company profile for Oil and Gas Development Company Ltd",
    "LUCK Company Announcements - Lucky Cement Ltd",
    "SYS Stock Discussion and Investor Sentiment - Systems Ltd",
    "OGDC Financial Results & Fundamentals - Oil and Gas Development Company Ltd",
    "HBL Competitors - Habib Bank Ltd",
])
def test_aggregator_template_pages_are_junk(headline):
    assert cleaning.is_junk(headline)


@pytest.mark.parametrize("headline", [
    "Lucky Cement credits final cash dividend of Rs. 5 per share",
    "HUBC declares Rs8.5 dividend as profit rises",
    "Strong fundamentals lift cement stocks",      # not a ticker-prefixed template
    "UBL financials beat expectations",
])
def test_real_headlines_are_not_junk(headline):
    assert not cleaning.is_junk(headline)


# ---------------------------------------------------------------- entity linking
def test_market_wrap_is_not_linked_to_companies_in_body():
    ents = entities.link_entities(
        "Equities end flat amid regional, political tensions",
        "Systems Limited, Oil and Gas Development Company and Engro Holdings traded "
        "in a narrow range at the PSX.",
        outlet_is_pk=True,
    )
    assert _tickers(ents) == set()
    assert {(e["entity_type"], e["entity_id"]) for e in ents} == {("market", "PSX")}


def test_company_in_market_headline_is_still_linked():
    ents = entities.link_entities("PSX approves listing application of Searle Pakistan",
                                  outlet_is_pk=True)
    assert _tickers(ents) == {"SEARL"}


def test_roundup_with_three_body_only_companies_is_unlinked():
    ents = entities.link_entities(
        "Middle of the week session review",
        "Lucky Cement, Pakistan Petroleum and Engro Holdings were among active names.",
        outlet_is_pk=True,
    )
    assert _tickers(ents) == set()


def test_foreign_headline_is_not_psx_market_news():
    ents = entities.link_entities(
        "India expected to overtake Japan as world's 4th largest economy in 2027: IMF",
        outlet_is_pk=True,
    )
    assert ents == []


@pytest.mark.parametrize("headline,ticker", [
    ("PPL's profit rises 18% to Rs16.9 billion", "PPL"),
    ("Engro Corp eyes acquisition of mobile tower business", "ENGROH"),
    ("HUBC declares Rs8.5 dividend as profit rises", "HUBC"),
])
def test_short_company_names_link(headline, ticker):
    assert ticker in _tickers(entities.link_entities(headline, outlet_is_pk=True))


@pytest.mark.parametrize("headline,outlet_pk", [
    ("Amazon.com, Inc. $AMZN Stake Reduced by Searle & CO.", False),
    ("Emma Searle: Do Patients Responding Well to Elranatamab Still Need Weekly Dosing?", False),
    ("Jon R. Searle Obituary (2026) - Grain Valley, MO", False),
])
def test_people_and_firms_named_searle_are_rejected(headline, outlet_pk):
    assert "SEARL" not in _tickers(entities.link_entities(headline, outlet_is_pk=outlet_pk))


def test_searle_pakistan_news_links():
    ents = entities.link_entities(
        "Searle Becomes First Pakistani Pharmaceutical Company to Register Manufacturing "
        "Facility in UAE", outlet_is_pk=True)
    assert _tickers(ents) == {"SEARL"}


def test_other_company_named_systems_limited_is_rejected():
    ents = entities.link_entities(
        "Enghouse Systems Limited reports quarterly results", "Toronto-listed firm",
        outlet_is_pk=False,
    )
    assert "SYSTEMS" not in _tickers(ents)


# ---------------------------------------------------------------- engine
def _db(tmp_path, items):
    """items: (entity_type, entity_id, effective_at, tone, p_neg, relevance)."""
    conn = create_database(tmp_path / "t.db")
    for i, (etype, eid, ts, tone, p_neg, rel) in enumerate(items, start=1):
        conn.execute(
            "INSERT INTO articles (id, url_key, url, source, kind, outlet, headline, "
            "published_at, effective_at, cluster_id) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (i, f"u{i}", f"u{i}", "test", "news", "Dawn", f"h{i}", ts.isoformat(),
             ts.isoformat(), i),
        )
        conn.execute("INSERT INTO article_entities VALUES (?,?,?,?,?)",
                     (i, etype, eid, rel, None))
        p_pos = max(0.0, tone) if p_neg is None else max(0.0, tone + p_neg)
        conn.execute(
            "INSERT INTO article_scores (article_id, p_pos, p_neg, p_neu, tone, tone_adj, "
            "scorer, model_version) VALUES (?,?,?,?,?,?,?,?)",
            (i, p_pos, p_neg or 0.0, 0.1, tone, tone, "finbert", "test+lora"),
        )
    conn.commit()
    return conn


def test_items_after_the_cutoff_are_ignored(tmp_path):
    d = date(2026, 3, 10)
    cut = cutoff_for(d, DEFAULT_PARAMS)
    conn = _db(tmp_path, [
        ("ticker", "HBL", cut - timedelta(hours=2), 0.5, 0.0, 1.0),
        ("ticker", "HBL", cut + timedelta(minutes=1), -0.9, 0.9, 1.0),
    ])
    f = Engine(conn).features(("ticker", "HBL"), cut)
    assert f["n_articles"] == 1 and f["net_tone"] == pytest.approx(0.5)


def test_z_score_floor_stops_tiny_moves_hitting_the_clip(tmp_path):
    eng = Engine(_db(tmp_path, []))
    flat_history = [0.0] * 100           # MAD = 0, as for most tickers' tone history
    assert abs(eng._z(flat_history + [0.06], 0.06)) < 1.0      # was +3.0 for HBL
    assert eng._z(flat_history + [1.0], 1.0) == DEFAULT_PARAMS.z_clip


def test_few_articles_cannot_give_an_extreme_score(tmp_path):
    eng = Engine(_db(tmp_path, []))
    srow = {"raw_score": -1.0, "n_eff": 3.5, "n_sub": 3, "agreement": 1.0,
            "last_article_at": datetime(2026, 11, 26, 9, tzinfo=UTC)}
    fin = eng.finalize("SYSTEMS", date(2026, 11, 26), srow, None,
                       {"raw_score": 0.0})
    # n/(n+k) = 3.5/6.5 -> at most ~0.54 of the stock's own signal
    assert -0.6 < fin["score"] < -0.5


def test_low_quality_call_is_neutral(tmp_path):
    eng = Engine(_db(tmp_path, []), replace(DEFAULT_PARAMS, min_quality_for_state=0.3))
    srow = {"raw_score": -1.0, "n_eff": 1.0, "n_sub": 3, "agreement": 1.0,
            "last_article_at": datetime(2026, 11, 26, 9, tzinfo=UTC)}
    fin = eng.finalize("SYSTEMS", date(2026, 11, 26), srow, None, {"raw_score": -0.9})
    assert fin["score"] < -0.2            # direction is still reported in the score
    assert fin["quality"] < 0.3
    assert fin["state"] == "Neutral" and "low_quality_neutral" in fin["flags"]


def test_no_news_anywhere_is_neutral_zero(tmp_path):
    eng = Engine(_db(tmp_path, []))
    fin = eng.finalize("PTCL", date(2026, 11, 26), None, None, None)
    assert fin["score"] == 0.0 and fin["state"] == "Neutral"
    assert "no_recent_news" in fin["flags"]


def test_engine_reads_real_schema(tmp_path):
    """Smoke test: a database built by create_database loads into the engine."""
    now = datetime(2026, 3, 10, 6, tzinfo=UTC)
    conn = _db(tmp_path, [("ticker", "UBL", now, 0.4, 0.05, 1.0)])
    assert isinstance(conn, sqlite3.Connection)
    out = Engine(conn).output("UBL", date(2026, 3, 10))
    assert out["context"]["articles_in_window"] == 1


# ---------------------------------------------------------------- political bucket
def _types(ents):
    return {(e["entity_type"], e["entity_id"]) for e in ents}


def test_political_feed_news_goes_only_to_the_political_bucket():
    # Mentions the IMF and the budget (market keywords): a political feed must still not
    # reach the market bucket, so it cannot change any stock score.
    ents = entities.link_article(
        "Opposition protests in National Assembly over IMF budget terms", "",
        outlet_is_pk=True, source="politics_dawn_pakistan")
    assert _types(ents) == {("political", "PK")}


def test_political_feed_item_without_political_keyword_is_dropped():
    ents = entities.link_article("Karachi commuters face traffic diversions for festival", "",
                                 outlet_is_pk=True, source="politics_dawn_pakistan")
    assert ents == []


def test_business_news_keeps_market_link_and_adds_political_context():
    ents = entities.link_article("PSX plunges 1,965 points amid political chaos", "",
                                 outlet_is_pk=True, source="dawn_business")
    assert _types(ents) == {("market", "PSX"), ("political", "PK")}


def test_company_news_is_not_tagged_political():
    ents = entities.link_article("Senate panel scrutinises fees paid to PTCL board members", "",
                                 outlet_is_pk=True, source="dawn_business")
    assert _types(ents) == {("ticker", "PTCL")}


def test_foreign_politics_is_not_pakistani_political_news():
    ents = entities.link_article("India's opposition protests in parliament over election", "",
                                 source="politics_google_2026-12-01")
    assert ents == []


def test_political_news_is_reported_but_never_changes_the_score(tmp_path):
    now = datetime(2026, 3, 10, 6, tzinfo=UTC)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    base = [("ticker", "UBL", now, 0.4, 0.05, 1.0), ("market", "PSX", now, 0.1, 0.1, 0.3)]
    without = Engine(_db(tmp_path / "a", base)).output("UBL", date(2026, 3, 10))
    political = [("political", "PK", now - timedelta(hours=h), -0.8, 0.85, 0.3)
                 for h in range(1, 6)]
    with_pol = Engine(_db(tmp_path / "b", base + political)).output("UBL", date(2026, 3, 10))
    assert with_pol["score"] == without["score"]
    assert with_pol["quality"] == without["quality"]
    assert without["political"]["articles_in_window"] == 0
    p = with_pol["political"]
    assert p["included_in_score"] is False and p["articles_in_window"] == 5
    assert p["state"] == "Negative" and len(p["top_headlines"]) == 3
