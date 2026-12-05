# ruff: noqa: E501
"""FX Impact agent: data parsing, exposure recovery, no look-ahead, regimes, verifier, contract."""

import json

import numpy as np
import pandas as pd
import pytest

from app.agents.fx import exposure as ex
from app.agents.fx import profiles, report, scoring
from app.agents.fx.agent import FxAgent
from app.agents.fx.state import APPRECIATION, CALM, STRESS, fx_state, regime_of, regime_series
from app.ingestion import fx as fxi
from app.ingestion import prices
from app.schemas.agent_output import AgentStatus, Stance

GAMMA_TRUE = 0.6


def _synthetic(n=1500, seed=3, gamma=GAMMA_TRUE, shock_at=None):
    """Business-day series: KSE, USD/PKR and a stock with a known FX exposure."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-01", periods=n)
    m = rng.normal(0.0003, 0.010, n)
    f = rng.normal(0.0002, 0.004, n)
    if shock_at is not None:
        f[shock_at : shock_at + 20] += 0.003  # ~6% depreciation in a month
    s = 1.0 * m + gamma * f + rng.normal(0, 0.008, n)
    kse = pd.Series(40000 * np.exp(np.cumsum(m)), idx)
    usd = pd.Series(150 * np.exp(np.cumsum(f)), idx)
    stock = pd.Series(100 * np.exp(np.cumsum(s)), idx)
    return kse, usd, stock


def _write_inputs(tmp_path, kse, usd, stock):
    # SBP EasyData long-format CSV
    rows = [{"Dataset Name": "Bank Floating", "Observation Date": d.strftime("%d-%b-%Y"), "Series Key": "K",
             "Series Display Name": "x", "Observation Value": v, "Unit": "PKR", "Observation Status": "Normal",
             "Observation Status Comment": "", "Sequence No.": 220,
             "Series name": "Daily Average Exchange rate of PAK Rupees per U.S. Dollar"} for d, v in usd.items()]
    (tmp_path / "fx").mkdir()
    pd.DataFrame(rows).to_csv(tmp_path / "fx" / fxi.CSV_NAME, index=False)
    raw = pd.DataFrame({"Date": stock.index, "Open": stock.values, "High": stock.values * 1.01,
                        "Low": stock.values * 0.99, "Close": stock.values, "Adj. Close": stock.values,
                        "Change": 0.0, "Volume": 100000})
    raw.sort_values("Date", ascending=False).to_csv(tmp_path / "TEST.csv", index=False)
    pd.DataFrame({"Date": kse.index.strftime("%d-%b-%Y"), "KSE 100 Index": kse.values}).to_csv(
        tmp_path / "kse.csv", index=False)


@pytest.fixture
def env(tmp_path, monkeypatch):
    kse, usd, stock = _synthetic(shock_at=1400)
    _write_inputs(tmp_path, kse, usd, stock)
    monkeypatch.setattr(prices, "PRICE_DIR", tmp_path)
    monkeypatch.setattr(prices, "BENCHMARK_PATH", tmp_path / "kse.csv")
    monkeypatch.setattr(fxi, "FX_DIR", tmp_path / "fx")
    monkeypatch.setattr(scoring, "CARD_PATH", tmp_path / "no_card.json")
    monkeypatch.setattr(report, "CACHE_DIR", tmp_path / "reports")
    prof = tmp_path / "profiles.json"
    prof.write_text(json.dumps({"companies": {"TEST": {"name": "Test Co", "sector": "Power Generation",
        "prior_sign": 1, "channels": ["USD-indexed tariff"], "currencies": {"USD": 1.0}, "statement": {}}},
        "sector_defaults": {}}))
    monkeypatch.setattr(profiles, "PROFILE_PATH", prof)
    return tmp_path, kse, usd, stock


# ------------------------------------------------------------------ data
def test_parse_csv_long_format(env):
    tmp, _, usd, _ = env
    w = fxi.parse_csv(tmp / "fx" / fxi.CSV_NAME)
    assert list(w.columns) == ["USD"] and len(w) == len(usd)
    assert w["USD"].iloc[-1] == pytest.approx(usd.iloc[-1])


def test_parse_archive_wide_format(tmp_path):
    dates = pd.bdate_range("2024-01-01", periods=3)
    top = [["State Bank of Pakistan", None, None, None, None], [None] * 5,
           ["Country", "Currency", *dates]]
    body = [["U.S.A.", "U.S. Dollar", 280.0, 281.0, 282.0], ["China", "Chinese Yuan", 39.0, 39.1, 39.2]]
    pd.DataFrame(top + body).to_excel(tmp_path / "a.xlsx", header=False, index=False)
    w = fxi.parse_archive(tmp_path / "a.xlsx")
    assert set(w.columns) == {"USD", "CNY"} and w["USD"].iloc[-1] == 282.0


# ------------------------------------------------------------------ exposure
def test_exposure_recovers_known_gamma():
    kse, usd, stock = _synthetic(n=2000, gamma=GAMMA_TRUE)
    e = ex.estimate(ex.weekly_log_returns(stock), ex.weekly_log_returns(kse), ex.weekly_log_returns(usd),
                    prior=(0.0, 10.0, "flat"))
    assert e.gamma_market == pytest.approx(GAMMA_TRUE, abs=0.25)
    assert e.t_market > 2 and e.beta_market == pytest.approx(1.0, abs=0.15)
    assert e.weight_market > 0.99  # flat prior -> market estimate dominates


def test_prior_pulls_noisy_estimate():
    kse, usd, stock = _synthetic(n=450, gamma=0.0, seed=9)  # short + no true exposure
    w = [ex.weekly_log_returns(x) for x in (stock, kse, usd)]
    e_flat = ex.estimate(*w, prior=(0.0, 10.0, "flat"))
    e_tight = ex.estimate(*w, prior=(0.5, 0.01, "tight"))
    assert e_tight.gamma == pytest.approx(0.5, abs=0.05) and e_tight.weight_market < 0.2
    assert abs(e_flat.gamma - e_flat.gamma_market) < 1e-3  # flat prior: market estimate dominates


def test_exposure_no_lookahead():
    kse, usd, stock = _synthetic(n=1500)
    w = [ex.weekly_log_returns(x) for x in (stock, kse, usd)]
    end = w[0].index[200]
    full = ex.estimate(*w, prior=(0.1, 0.25, "p"), end=end)
    cut = ex.estimate(*[s[s.index <= end] for s in w], prior=(0.1, 0.25, "p"))
    assert full.gamma == pytest.approx(cut.gamma) and full.se == pytest.approx(cut.se)


def test_short_history_uses_prior_only():
    kse, usd, stock = _synthetic(n=200)
    e = ex.estimate(*[ex.weekly_log_returns(x) for x in (stock, kse, usd)], prior=(0.1, 0.25, "p"))
    assert e.gamma_market is None and e.gamma == 0.1 and e.weight_market == 0.0


# ------------------------------------------------------------------ state / regime
def test_regime_rules():
    assert regime_of(2.5, 1.0, 0.5) == STRESS
    assert regime_of(0.5, 6.0, 0.5) == STRESS
    assert regime_of(-3.0, -1.0, -0.2) == APPRECIATION
    assert regime_of(0.3, 0.8, 0.4) == CALM


def test_state_detects_shock_and_matches_series():
    _, usd, _ = _synthetic(n=1500, shock_at=1400)
    fx = usd.to_frame("USD")
    day = usd.index[1425]
    st = fx_state(fx, {"USD": 1.0}, day)
    assert st.regime == STRESS and st.chg_1m > 2
    assert regime_series(fx).loc[day] == st.regime  # evaluation labels == live labels
    calm = fx_state(fx, {"USD": 1.0}, usd.index[900])
    assert calm.chg_1m is not None and calm.regime in (CALM, STRESS, APPRECIATION)


def test_state_no_lookahead():
    _, usd, _ = _synthetic(n=1500, shock_at=1400)
    fx = usd.to_frame("USD")
    day = usd.index[1000]
    assert fx_state(fx, {"USD": 1.0}, day).as_dict() == fx_state(fx[fx.index <= day], {"USD": 1.0}, day).as_dict()


# ------------------------------------------------------------------ profile + scoring
def test_profile_statement_prior():
    p = profiles.Profile("X", prior_sign=-1, statement={"usd_revenue_share": 0.6, "usd_cost_share": 0.2,
                                                       "fx_debt_share_of_debt": 0.2, "report_year": 2025})
    assert p.statement_net == pytest.approx(0.3) and p.expected_sign == 1  # report overrides hypothesis
    assert p.prior()[0] == pytest.approx(0.3) and "2025" in p.prior()[2]
    q = profiles.Profile("Y", prior_sign=-1)
    assert q.prior()[0] == pytest.approx(-profiles.SIGN_ONLY_PRIOR) and not q.has_statement
    # only one side disclosed (e.g. export share but no imported-cost share): unknown, keep the sign prior
    r = profiles.Profile("Z", prior_sign=1, statement={"usd_revenue_share": 0.86, "usd_cost_share": None})
    assert not r.has_statement and r.prior()[0] == pytest.approx(profiles.SIGN_ONLY_PRIOR)


def test_repo_profiles_cover_price_universe():
    data = json.loads((profiles.REPO_ROOT / "data" / "fx_exposure_profiles.json").read_text())
    assert set(prices.UNIVERSE) <= set(data["companies"])
    for c in data["companies"].values():
        assert c["prior_sign"] in (-1, 0, 1) and abs(sum(c["currencies"].values()) - 1) < 1e-9


def test_stance_needs_certainty_and_size():
    assert scoring.stance_of(0.8, 0.1, STRESS) == Stance.NEUTRAL
    assert scoring.stance_of(0.1, 0.9, STRESS) == Stance.NEUTRAL
    assert scoring.stance_of(-0.5, 0.5, STRESS) == Stance.BEARISH
    assert scoring.stance_of(0.5, 0.5, STRESS) == Stance.BULLISH
    # stance-v2: no directional call outside a rupee-stress regime
    assert scoring.stance_of(0.9, 0.9, CALM) == Stance.NEUTRAL
    assert scoring.stance_of(-0.9, 0.9, APPRECIATION) == Stance.NEUTRAL
    assert scoring.reliability_for(None, STRESS)["value"] == 0.0
    card = {"skill_index": 0.02, "n": 100, "by_regime": {STRESS: {"n": 50, "skill_shrunk": 0.05}}}
    # regime-neutral: the overall skill whatever the regime; the regime's skill is context only
    assert scoring.reliability_for(card, STRESS)["value"] == 0.02
    assert scoring.reliability_for(card, CALM)["value"] == 0.02
    assert scoring.reliability_for(card, STRESS)["regime_skill"] == {"value": 0.05, "n": 50, "used_in_confidence": False}
    assert scoring.reliability_for(card, CALM)["regime_skill"] is None


# ------------------------------------------------------------------ report verifier
def _facts():
    return [{"id": "E1", "kind": "exposure", "text": "Exposure +0.25 (t-statistic +2.1)."},
            {"id": "Q1", "kind": "reliability", "text": "Balanced accuracy 34% versus 33%."},
            {"id": "R1", "kind": "risk", "text": "Rupee stress."}]


def _obj(**over):
    o = {"stance": "neutral", "summary": "Exposure is +0.25 but the measured skill is weak overall.",
         "key_findings": [{"text": "Exposure +0.25.", "facts": ["E1"]}, {"text": "Accuracy 34%.", "facts": ["Q1"]}],
         "risks": [{"text": "Rupee stress.", "facts": ["R1"]}],
         "what_would_change_the_view": "A large rupee move would change this view."}
    o.update(over)
    return o


def test_verifier_accepts_and_rejects():
    assert report.verify(_obj(), _facts(), Stance.NEUTRAL, 0.0) == []
    assert report.verify(_obj(stance="bullish"), _facts(), Stance.NEUTRAL, 0.0)
    bad = report.verify(_obj(summary="Exposure is 0.75, weak skill, a made up number here."), _facts(), Stance.NEUTRAL, 0.0)
    assert any("not in the fact sheet" in p for p in bad)
    assert report.verify(_obj(summary="The stock will rise because the exposure is +0.25 and weak."),
                         _facts(), Stance.NEUTRAL, 0.0)
    no_caveat = _obj(summary="Exposure is +0.25 and the stock tracks the rupee closely overall.")
    assert report.verify(no_caveat, _facts(), Stance.NEUTRAL, 0.0)  # low reliability needs a caveat
    assert report.verify(no_caveat, _facts(), Stance.NEUTRAL, 0.5) == []


# ------------------------------------------------------------------ agent contract
async def test_agent_contract(env):
    _, kse, _, _ = env
    as_of = kse.index[1425].strftime("%Y-%m-%d")  # inside the synthetic depreciation shock
    out = await FxAgent().run("TEST", as_of, "template")
    assert out.status == AgentStatus.DEGRADED  # no evaluation card -> confidence 0
    assert out.confidence == 0.0 and -1 <= out.score <= 1
    assert out.metrics["regime"] == STRESS and out.metrics["exposure"]["gamma_market"] > 0
    assert out.score > 0  # positive exposure x rupee weakening
    assert out.evidence and "not a forecast" in out.summary and "not been back-tested" in out.summary
    assert len(out.metrics["scenarios"]) == 3 and out.metrics["indicators"]
    assert {f["id"] for f in out.metrics["report"]["facts"]} >= {"D1", "S2", "S4", "E1", "E3", "I1", "C1", "Q1"}


async def test_agent_uses_card_for_confidence(env, monkeypatch):
    tmp, kse, _, _ = env
    card = {"skill_index": 0.1, "n": 1000, "n_stocks": 1, "oos_period": "x", "bal_acc": {"value": 0.4, "chance": 0.3333, "ci": [0.35, 0.45]},
            "ic": {"value": 0.05, "ci": [0.01, 0.09]}, "by_regime": {STRESS: {"n": 400, "skill_shrunk": 0.2}}}
    p = tmp / "card.json"
    p.write_text(json.dumps(card))
    monkeypatch.setattr(scoring, "CARD_PATH", p)
    out = await FxAgent().run("TEST", kse.index[1425].strftime("%Y-%m-%d"), "template")
    assert out.status == AgentStatus.OK
    parts = out.metrics["confidence_parts"]
    assert parts["reliability"] == 0.1  # overall skill index, not the regime's 0.2
    assert parts["regime"] == out.metrics["regime"]
    assert out.confidence == pytest.approx(0.1 * parts["exposure_certainty"] * parts["data_quality"], abs=1e-3)


async def test_agent_unavailable_without_fx(env, monkeypatch):
    tmp, *_ = env
    monkeypatch.setattr(fxi, "FX_DIR", tmp / "missing")
    out = await FxAgent().run("TEST", None, "template")
    assert out.status == AgentStatus.UNAVAILABLE and "SBP" in out.warnings[0]


async def test_unknown_ticker_unavailable(env):
    out = await FxAgent().run("NOPE", None, "template")
    assert out.status == AgentStatus.UNAVAILABLE


async def test_llm_report_path_verified_and_cached(env, monkeypatch):
    """A well-behaved LLM answer is accepted, cited facts become evidence, and it is cached."""
    _, kse, _, _ = env
    from app.llm import client as llm

    calls = []

    async def fake_json(prompt, system=None, **kw):
        calls.append(prompt)
        stance = prompt.split("REQUIRED STANCE (copy exactly): ")[1].split("\n")[0]
        return json.dumps({
            "stance": stance,
            "summary": "The stock has moved with the rupee in the past, but this reading has not been "
                       "back-tested, so its reliability is limited.",
            "key_findings": [{"text": "The market-implied exposure is positive.", "facts": ["E1"]},
                             {"text": "The rupee is in a stress regime.", "facts": ["S4"]}],
            "risks": [{"text": "The profile is a hypothesis.", "facts": ["R1"]}],
            "what_would_change_the_view": "A change in the rupee trend would change this view.",
        })

    monkeypatch.setattr(llm, "complete_json", fake_json)
    as_of = kse.index[1425].strftime("%Y-%m-%d")
    out = await FxAgent().run("TEST", as_of, "llm")
    assert out.metrics["report"]["source"] in ("ollama", "llm") and out.metrics["report"]["verified"]
    assert any("fact E1" in (e.excerpt or "") for e in out.evidence)
    again = await FxAgent().run("TEST", as_of, "auto")
    assert again.metrics["report"]["cached"] and len(calls) == 1


async def test_llm_bad_numbers_fall_back_to_template(env, monkeypatch):
    _, kse, _, _ = env
    from app.llm import client as llm

    async def liar(prompt, system=None, **kw):
        stance = prompt.split("REQUIRED STANCE (copy exactly): ")[1].split("\n")[0]
        return json.dumps({"stance": stance, "summary": "Exposure is 9.99 and limited reliability overall.",
                           "key_findings": [{"text": "x 12.5", "facts": ["E1"]}, {"text": "y", "facts": ["S4"]}],
                           "risks": [{"text": "z", "facts": ["R1"]}],
                           "what_would_change_the_view": "Something would change this view later."})

    monkeypatch.setattr(llm, "complete_json", liar)
    out = await FxAgent().run("TEST", kse.index[1425].strftime("%Y-%m-%d"), "llm")
    assert out.metrics["report"]["source"] == "template"
    assert any("LLM report unavailable" in w for w in out.warnings)


def test_scenario_ranges_are_centred_on_exposure_and_scale_with_volatility():
    from types import SimpleNamespace

    e = SimpleNamespace(gamma=0.4)
    card = {"conformal": {"q_latest": 1.6, "target_coverage": 0.9, "coverage": 0.9, "horizon_days": 20}}
    r = scoring.scenario_ranges(e, card, 0.05)  # 5% 20-day volatility -> half-width 8.0%
    s5 = next(s for s in r["scenarios"] if s["pkr_move_pct"] == 5.0)
    assert s5["centre_pct"] == 2.0 and s5["low_pct"] == -6.0 and s5["high_pct"] == 10.0
    wide = scoring.scenario_ranges(e, card, 0.10)["scenarios"][0]
    assert wide["high_pct"] - wide["low_pct"] == 2 * (r["scenarios"][0]["high_pct"] - r["scenarios"][0]["low_pct"])
    assert scoring.scenario_ranges(e, None, 0.05) is None
    assert scoring.scenario_ranges(e, card, None) is None
