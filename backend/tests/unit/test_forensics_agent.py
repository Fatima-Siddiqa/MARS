"""Forensics agent tests. Synthetic statements only, so they run in CI without the dataset."""
import numpy as np
import pandas as pd
import pytest

from app.agents.forensics import agent as A
from app.agents.forensics import model as M
from app.agents.forensics import text as T
from app.agents.forensics.features import (
    FLOWS,
    M_COEF,
    M_CONST,
    ML_CORP,
    add_relative_growth,
    base_frame,
    beneish,
    company_features,
    indices,
    trailing_year,
)
from app.agents.forensics.rules import (
    MODEL_CAP,
    Flag,
    bank_flags,
    corporate_flags,
    score_from,
    severity,
)
from app.agents.forensics.simulate import SCHEMES, manipulate, simulate, split_panel
from app.ingestion import statements as S
from app.schemas.agent_output import AgentStatus, Stance

PERIODS = pd.date_range("2021-06-30", periods=20, freq="QE")


def make_q(seed=0, growth=0.02, ar_jump=1.0, cfo_ratio=1.2, year_end_month=6):
    """A plain, internally consistent company: 20 quarters, quarterly flows."""
    rng = np.random.default_rng(seed)
    g = (1 + growth) ** np.arange(20) * (1 + rng.normal(0, 0.01, 20))
    rev = 1000 * g
    q = pd.DataFrame({"rev": rev, "cogs": 0.7 * rev, "sga": 0.1 * rev, "ni": 0.1 * rev,
                      "ebit": 0.15 * rev, "int": -0.01 * rev, "cfo": cfo_ratio * 0.1 * rev,
                      "dep": 0.05 * rev, "capex": -0.06 * rev}, index=PERIODS)
    for k in ("nii", "prov", "pbt", "invgain"):
        q[k] = np.nan
    ta = 5000 * g
    stocks = {"ar": .12, "inv": .10, "ca": .40, "cash": .10, "ppe": .45, "lti": .05, "ta": 1.0,
              "ap": .08, "cl": .20, "tl": .45, "ltd": .15, "re": .30, "equity": .55}
    for k, w in stocks.items():
        q[k] = w * ta
    q.loc[PERIODS[-1], "ar"] *= ar_jump
    for k in ("loans", "allow", "deposits", "stb"):
        q[k] = np.nan
    q["cf_annual"] = q["dep_annual"] = False
    q["year_end"] = q.index.month == year_end_month
    q["fiscal"] = "Q1"
    q["available"] = q.index + pd.to_timedelta(np.where(q["year_end"], 120, 60), unit="D")
    q.index.name = "period"
    return q


def panel(n=8, **kw):
    sectors = ["energy", "power", "health", "technology"]
    frames = []
    for i in range(n):
        c = S.Company(f"T{i}", "Pakistan" if i < 2 else "India", "x", sectors[i % 4])
        frames.append(company_features(c, make_q(seed=i, growth=0.01 + 0.005 * i, **kw))
                      .reset_index())
    d = pd.concat(frames, ignore_index=True).dropna(subset=["m_score"]).reset_index(drop=True)
    return add_relative_growth(d)


# --- data rules -------------------------------------------------------------------------------

def test_trailing_year_imputes_one_gap_but_not_two():
    s = pd.Series([10.0, 10, np.nan, 10, np.nan, 10])
    ttm, imp = trailing_year(s)
    assert ttm.iloc[3] == 40 and imp.iloc[3]
    assert np.isnan(ttm.iloc[4]) and not imp.iloc[4]


def test_annual_cash_flow_is_not_summed():
    q = make_q()
    q["cf_annual"] = q["dep_annual"] = True
    q.loc[q.index.month != 6, ["cfo", "dep", "capex"]] = np.nan
    b = base_frame(q)
    last_june = q.index[q.index.month == 6][-1]
    assert b.loc[last_june, "cfo"] == q.loc[last_june, "cfo"]


def test_impossible_values_are_blanked_not_used():
    """Regression: Searle's derived Q4 depreciation was negative and faked a red flag."""
    q = make_q()
    q.loc[PERIODS[7], "dep"] = -650.0
    q.loc[PERIODS[9], "capex"] = 40.0
    out = S.clean(q)
    assert np.isnan(out.loc[PERIODS[7], "dep"]) and np.isnan(out.loc[PERIODS[9], "capex"])
    assert out["dep"].notna().sum() == 19 and q.loc[PERIODS[7], "dep"] == -650.0


def test_structural_break_is_detected():
    q = make_q()
    q.loc[PERIODS[-2]:, "ta"] *= 1.4
    assert base_frame(q)["break"].iloc[-1] and not base_frame(make_q())["break"].iloc[-1]


def test_every_psx_alias_resolves():
    for t in ["LUCKY", "SYSTEMS", "OGDCL", "SEARL", "HBL", "PTCL"]:
        assert S.resolve(t) is not None
    assert S.resolve("NOSUCH") is None


def test_fatima_23_companies_resolve_to_psx_with_banks_marked():
    banks = {"ABL", "AKBL", "BAFL", "HBL", "MCB", "MEBL", "UBL"}
    tickers = ["ABL", "AKBL", "BAFL", "EFERT", "ENGROH", "FFC", "HBL", "HUBC", "INDU", "LUCK",
               "MARI", "MCB", "MEBL", "NESTLE", "OGDC", "PAKT", "PPL", "PSO", "PTC", "SAZEW",
               "SEARL", "SYS", "UBL"]
    for t in tickers:
        c = S.resolve(t)
        assert c is not None and c.country == "Pakistan", t
        assert c.is_bank == (t in banks), t
    assert len({S.resolve(t).key for t in tickers}) == 23
    assert S.resolve("NESTLE").key == "NESTLE"   # not Nestlé Malaysia


# --- formulas ---------------------------------------------------------------------------------

def test_beneish_neutral_company():
    o = pd.DataFrame([{k: (0.0 if k == "tata" else 1.0) for k in M_COEF}])
    expected = M_CONST + sum(w for k, w in M_COEF.items() if k != "tata")
    assert beneish(o).iloc[0] == pytest.approx(expected)
    assert expected == pytest.approx(-2.48, abs=0.01)


def test_altman_z2_by_hand():
    c, p = split_panel(panel(1))
    r = indices(c, p).iloc[-1]
    x = c.iloc[-1]
    z = (3.25 + 6.56 * (x.ca - x.cl) / x.ta + 3.26 * x.re / x.ta + 6.72 * x.ebit / x.ta
         + 1.05 * x.equity / x.tl)
    assert r.z2 == pytest.approx(z)


def test_receivable_jump_raises_m_and_flags():
    c = S.Company("T", "Pakistan", "x", "power")
    clean = company_features(c, make_q()).iloc[-1]
    bad = company_features(c, make_q(ar_jump=2.5)).iloc[-1]
    assert bad.m_score > clean.m_score
    codes = {f.code for f in corporate_flags(bad)}
    assert "receivables" in codes and "beneish" in codes
    assert not corporate_flags(clean)


def test_no_look_ahead_in_features():
    q = make_q()
    c = S.Company("T", "Pakistan", "x", "power")
    full, cut = company_features(c, q), company_features(c, q.iloc[:15])
    pd.testing.assert_series_equal(full["m_score"].iloc[:15], cut["m_score"], check_freq=False)


# --- score ------------------------------------------------------------------------------------

def test_asymmetric_score():
    assert score_from(0) == pytest.approx(0.3)
    assert score_from(1) == pytest.approx(-1.0)


def test_models_alone_cannot_turn_bearish():
    fl = [Flag("a", "a", 0.2, "", {}, kind="model"), Flag("b", "b", 0.2, "", {}, kind="model")]
    assert severity(fl) == MODEL_CAP
    assert A.stance_of(score_from(severity(fl))) == Stance.NEUTRAL


def test_severity_is_capped_at_one():
    assert severity([Flag(str(i), "", 0.4, "", {}) for i in range(5)]) == 1.0


def test_break_halves_growth_flags():
    c = S.Company("T", "Pakistan", "x", "power")
    r = company_features(c, make_q(ar_jump=2.5)).iloc[-1]
    normal = {f.code: f.severity for f in corporate_flags(r)}
    r2 = r.copy()
    r2["break"] = True
    halved = {f.code: f for f in corporate_flags(r2)}
    assert halved["beneish"].severity == pytest.approx(normal["beneish"] / 2)
    assert not halved["beneish"].critical


def test_bank_flags_use_bank_checks_only():
    r = pd.Series({"d_allow": -0.3, "loan_growth": 0.3, "release_share": 0.05,
                   "window_dress": 0.26, "equity_assets": 0.03, "stb_assets": 0.5,
                   "invgain_share": 0.3})
    codes = {f.code for f in bank_flags(r)}
    assert codes == {"allowance", "release", "loan_growth", "window_dressing", "leverage",
                     "short_funding", "securities_gains"}
    assert bank_flags(pd.Series({k: np.nan for k in r.index})) == []


# --- simulator --------------------------------------------------------------------------------

@pytest.mark.parametrize("scheme", SCHEMES)
def test_simulated_entries_balance(scheme):
    c, _ = split_panel(panel(3))
    m = manipulate(c, scheme, np.random.default_rng(0))
    gap = (m.ta - c.ta) - ((m.tl - c.tl) + (m.equity - c.equity))
    assert gap.abs().max() < 1e-6
    assert (m.ni >= c.ni - 1e-9).all()


def test_simulation_is_reproducible_and_keeps_originals():
    d = panel(3)
    a, b = simulate(d, SCHEMES, 7), simulate(d, SCHEMES, 7)
    pd.testing.assert_frame_equal(a, b)
    assert (a["y"] == 0).sum() == len(d)


def test_simulator_does_not_touch_the_input():
    d = panel(2)
    before = d.copy()
    simulate(d, SCHEMES, 1)
    pd.testing.assert_frame_equal(d, before)


# --- models -----------------------------------------------------------------------------------

def test_scaler_handles_missing_and_unknown_sector():
    d = panel(4)
    sc = M.PeerScaler(ML_CORP).fit(d)
    x = d.head(2).copy()
    x["sector"] = "never seen"
    x["dsri"] = np.nan
    z = sc.transform(x)
    assert np.isfinite(z).all() and (z[:, ML_CORP.index("dsri")] == 0).all()


def test_anomaly_ranks_an_extreme_row_highest():
    d = panel(8)
    m = M.Anomaly(ML_CORP).fit(d).calibrate(d)
    odd = d.tail(1).copy()
    odd[ML_CORP] = 4.0            # far outside every peer ratio
    assert m.percentile(odd)[0] > 0.95 and m.drivers(odd)


def test_classifier_separates_simulated_rows_of_an_unseen_company():
    d = panel(8)
    m = M.Manipulation("logit").fit(d[d["key"] != "T1"].reset_index(drop=True))
    sim = simulate(d[d["key"] == "T1"].reset_index(drop=True), ["fictitious_sales"], 99)
    p = m.prob(sim)
    assert p[sim["y"] == 1].mean() > p[sim["y"] == 0].mean()


def test_percentile_reference_is_out_of_fold():
    """Regression: an in-sample reference flagged 40% of real statements instead of about 5%."""
    d = panel(6)
    seen = []

    def spy(tr, te):
        assert not set(tr["key"]) & set(te["key"])
        seen.append(set(te["key"]))
        return np.zeros(len(te))

    assert len(M.out_of_fold_ref(spy, d)) == len(d)
    assert set().union(*seen) == set(d["key"])
    assert M.rank_in(np.arange(10.0), np.array([99.0]))[0] < 1


def test_models_for_never_uses_a_later_vintage(monkeypatch):
    fake = {(v, "HUBC"): {"v": v} for v in M.VINTAGES}
    monkeypatch.setattr(M, "load_models", lambda: fake)
    assert M.models_for("HUBC", pd.Timestamp("2024-06-30")) is None
    assert M.models_for("HUBC", pd.Timestamp("2025-06-30"))[0] == "2024-12-31"
    assert M.models_for("HUBC", pd.Timestamp("2026-11-25"))[0] == "2026-09-30"


def test_unadopted_models_add_nothing(monkeypatch):
    d = panel(4)
    m = M.fit_pair(d, ML_CORP, "logit")
    monkeypatch.setattr(M, "models_for", lambda t, a: ("2025-12-31", m))
    c = S.Company("T0", "Pakistan", "x", "energy")
    row = d.tail(1).copy()
    row[ML_CORP] = 4.0
    monkeypatch.setattr(M, "load_real_report", lambda: {})
    monkeypatch.setattr(M, "load_real", lambda: None)
    monkeypatch.setattr(M, "load_report", lambda: {"adopted": {}})
    info, flags = A.model_results(row, c, pd.Timestamp("2026-01-01"))
    assert info["anomaly_percentile"] > 0.95 and flags == []
    monkeypatch.setattr(M, "load_report", lambda: {"adopted": {"isolation_forest": True}})
    _, flags = A.model_results(row, c, pd.Timestamp("2026-01-01"))
    assert [f.code for f in flags] == ["anomaly"]
    # amendment 4: chance-level on real fraud, so information only
    monkeypatch.setattr(M, "load_real_report", lambda: {"simulation_models_downgraded": True})
    info, flags = A.model_results(row, c, pd.Timestamp("2026-01-01"))
    assert flags == [] and info["anomaly_adopted"] is False


def test_real_fraud_model_flags_only_when_adopted(monkeypatch):
    from app.agents.forensics.features import ML_REAL
    d = panel(8).assign(misstate=0)
    d.loc[d.index[-6:], "misstate"] = 1
    d.loc[d.index[-6:], "tata"] = 0.6           # frauds have high accruals in this toy data
    model = M.RealFraud("logit", ML_REAL).fit(d)
    monkeypatch.setattr(M, "load_real", lambda: model)
    monkeypatch.setattr(M, "models_for", lambda t, a: None)
    c = S.Company("T0", "Pakistan", "x", "energy")
    row = d.tail(1).copy()
    peers = d[d["key"] != "T0"].head(40)
    monkeypatch.setattr(M, "load_real_report", lambda: {"adopted_for_psx": False})
    info, flags = A.model_results(row, c, pd.Timestamp("2026-01-01"), peers)
    assert info["real_percentile"] > 0.95 and flags == []
    monkeypatch.setattr(M, "load_real_report", lambda: {"adopted_for_psx": True})
    _, flags = A.model_results(row, c, pd.Timestamp("2026-01-01"), peers)
    assert [f.code for f in flags] == ["real_fraud_model"] and flags[0].kind == "model"
    bank = S.Company("B0", "Pakistan", "x", "bank")
    assert A.model_results(row, bank, pd.Timestamp("2026-01-01"), peers) == ({}, [])


# --- audit text -------------------------------------------------------------------------------

AUDIT = ("We draw attention to note 3. These conditions indicate the existence of a material "
         "uncertainty that casts significant doubt about the company's ability to continue as a "
         "going concern. Our responsibility is to conclude on whether a material uncertainty "
         "exists related to going concern.")


def test_pattern_flags_quote_the_document():
    hits = dict(T.pattern_flags(AUDIT))
    assert hits["going_concern"] in T.normalise(AUDIT)


def test_standard_audit_wording_is_not_a_flag():
    clean = ("We conclude on the appropriateness of the going concern basis and whether a material "
             "uncertainty exists that may cast significant doubt on going concern. "
             "In our opinion the statements give a true and fair view. There was no restatement of "
             "prior periods.")
    assert T.pattern_flags(clean) == []


def test_subsidiary_going_concern_in_notes_is_not_a_flag():
    # Searle 2026: the auditor's opinion is clean; a subsidiary's going-concern doubt sits in a note
    report = ("Independent Auditor's Report To the members. In our opinion the statements give a "
              "true and fair view. The engagement partner on the audit resulting in this "
              "independent auditor's report is Mr. X. "
              "Notes to the financial statements. MyCart reported a net loss and its current "
              "liabilities exceeded its current assets. These indicators raise significant doubt "
              "about the Company's ability to continue as a going concern.")
    assert T.pattern_flags(report) == []
    in_report = report.replace("The engagement partner", "We draw attention to note 2. These "
                               "conditions raise significant doubt about the Company's ability "
                               "to continue as a going concern. The engagement partner")
    assert [c for c, _ in T.pattern_flags(in_report)] == ["going_concern"]


def test_real_report_layouts_from_2025_filings():
    # PDF ligatures must not hide a finding
    for word in ("qualiﬁed", "quali/f_ied"):
        rep = (f"Auditors' Report to the Members. Basis for {word} opinion. We were unable to "
               "obtain the records. The engagement partner on the audit is Mr. X.")
        assert [c for c, _ in T.pattern_flags(rep)] == ["qualified_opinion"]
    # sustainability figures restated before the auditor's report are not a financial restatement
    esg = ("Sustainability. Liner and thread figures for 2024 restated to correct calculation "
           "error. Independent Auditor's Report. In our opinion the statements give a true and "
           "fair view. The engagement partner on the audit is Mr. X. Notes. Figures are "
           "unchanged from last year in all material respects.")
    assert T.pattern_flags(esg) == []
    assert [c for c, _ in T.pattern_flags(esg.replace("Figures are unchanged", "Comparatives "
            "were restated to correct a prior period error. Figures are unchanged"))] == [
        "restatement"]
    # no heading survived extraction (PTCL 2025): text before the closing line is the report
    no_head = ("Directors' report in Urdu: Emphasis of Matter. " + "x " * 13000 +
               "In our opinion the statements give a true and fair view. The engagement partner "
               "on the audit resulting in this independent auditor's report is Mr. X.")
    assert T.pattern_flags(no_head) == []
    # report listed on the contents page only (Mari, PPL 2025): opinion checks are not run on the
    # rest of the book, and the caller is told
    contents_only = ("Contents. Independent Auditors' Report 284. Chairman's review. A material "
                     "uncertainty exists that casts significant doubt on the customer's ability to "
                     "continue as a going concern.")
    assert T.auditor_sections(contents_only) == "" and T.pattern_flags(contents_only) == []


async def test_missing_auditor_report_is_a_warning(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "FILINGS_DIR", tmp_path)
    (tmp_path / "MARI").mkdir()
    (tmp_path / "MARI" / "2025-10-28_annual.txt").write_text(
        "Contents. Independent Auditors' Report 284. Statement of Financial Position 286.",
        encoding="utf-8")
    flags, _, warn = await T.text_flags("MARI", pd.Timestamp("2025-11-01"))
    assert flags == [] and "not in this file" in warn[0]


def test_invented_llm_quotes_are_rejected():
    items = [{"code": "going_concern", "quote": "The company will certainly go bankrupt soon."},
             {"code": "made_up", "quote": "These conditions indicate the existence of a material"},
             {"code": "going_concern", "quote": "conditions indicate the existence of a material"}]
    assert [c for c, _ in T.verified(items, AUDIT)] == ["going_concern"]
    assert T.verified({"not": "a list"}, AUDIT) == []


async def test_filing_is_used_only_from_its_date(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "FILINGS_DIR", tmp_path)
    (tmp_path / "HUBC").mkdir()
    (tmp_path / "HUBC" / "2026-10-01_annual.txt").write_text(AUDIT, encoding="utf-8")
    flags, _, warn = await T.text_flags("HUBC", pd.Timestamp("2026-09-30"))
    assert flags == [] and "No audit report" in warn[0]
    flags, ev, _ = await T.text_flags("HUBC", pd.Timestamp("2026-10-02"))
    assert any(f.code == "going_concern" and f.critical for f in flags) and ev[0]["excerpt"]


# --- agent ------------------------------------------------------------------------------------

@pytest.fixture
def fake_agent(monkeypatch, tmp_path):
    c = S.COMPANIES["HUBC"]

    def build(banks):
        if banks:
            return pd.DataFrame()
        d = add_relative_growth(company_features(c, make_q(ar_jump=2.5)).reset_index())
        return d.assign(m_adj=beneish(d, d["sgi"] / d["sgi_med"]))

    monkeypatch.setattr(A, "_psx_panel", build)
    monkeypatch.setattr(M, "load_models", lambda: {})
    monkeypatch.setattr(M, "load_report", lambda: {})
    monkeypatch.setattr(M, "load_real_report", lambda: {})
    monkeypatch.setattr(M, "load_real", lambda: None)
    monkeypatch.setattr(T, "FILINGS_DIR", tmp_path)
    return A.ForensicsAgent()


async def test_agent_output_contract(fake_agent):
    o = await fake_agent.run("HUBC", "2026-11-25")
    assert o.status == AgentStatus.DEGRADED          # rules only, no trained model
    assert o.score == pytest.approx(score_from(o.metrics["F"]), abs=1e-3)
    assert 0 <= o.confidence <= 1 and o.evidence and o.metrics["flags"]
    assert any("No trained model" in w for w in o.warnings)
    o.model_dump_json()                               # must be serialisable


async def test_agent_respects_publication_lag(fake_agent):
    # the last quarter ends 2026-03-31 and is public 60 days later
    before = await fake_agent.run("HUBC", "2026-05-29")
    after = await fake_agent.run("HUBC", "2026-05-31")
    assert before.metrics["period"] == "2025-12-31" and after.metrics["period"] == "2026-03-31"


async def test_agent_is_deterministic(fake_agent):
    a, b = [await fake_agent.run("HUBC", "2026-11-25") for _ in range(2)]
    assert a.score == b.score and a.metrics == b.metrics


async def test_unknown_ticker_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "FILINGS_DIR", tmp_path)
    assert (await A.ForensicsAgent().run("MEBL")).status == AgentStatus.UNAVAILABLE


async def test_no_statements_but_audit_report_gives_text_only_result(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "FILINGS_DIR", tmp_path)
    (tmp_path / "ABL").mkdir()
    clean = ("Independent Auditor's Report. In our opinion the statements give a true and fair "
             "view. The engagement partner on the audit is Mr. X.")
    (tmp_path / "ABL" / "2026-04-30_annual.txt").write_text(clean, encoding="utf-8")
    out = await A.ForensicsAgent().run("ABL", "2026-12-01")
    # a clean audit alone is not bullish; the summary says what was not checked
    assert out.status == AgentStatus.DEGRADED and out.score == 0.0
    assert out.stance == Stance.NEUTRAL and out.confidence == A.QUALITY["text_only"]
    assert out.metrics["version"] == "text-only" and "not run" in out.summary
    (tmp_path / "ABL" / "2026-04-30_annual.txt").write_text(
        clean.replace("The engagement partner", AUDIT + " The engagement partner"),
        encoding="utf-8")
    out = await A.ForensicsAgent().run("ABL", "2026-12-01")
    assert out.metrics["gates"]["critical_flag"] and out.score < -0.2
    assert out.stance == Stance.BEARISH and out.evidence[0].excerpt


def test_freshness_follows_ballou():
    assert A.freshness(0) == 1.0
    assert A.freshness(135) == pytest.approx(0.75 ** 0.5)          # a quarter of the shelf life
    assert A.freshness(100) > A.freshness(300) > A.freshness(500) > 0
    assert A.freshness(540) == 0.0 and A.freshness(2000) == 0.0    # obsolete, never negative


def test_base_fields_cover_the_loader():
    assert set(FLOWS) == set(S.FLOWS_IS) | set(S.FLOWS_CF)


# --- real-fraud mapping (Bao et al. 2020 data) -------------------------------------------------

def test_balance_sheet_cash_flow_matches_beneish_accruals():
    from app.agents.forensics.real_fraud import balance_sheet_cfo
    cur = pd.DataFrame({"act": [150.0], "che": [20.0], "lct": [80.0], "dlc": [10.0], "txp": [5.0],
                        "dp": [7.0], "ni": [30.0]})
    prev = pd.DataFrame({"act": [120.0], "che": [15.0], "lct": [70.0], "dlc": [8.0], "txp": [4.0]})
    # accruals = (130 - 105) - (65 - 58) - 7 = 11, so cash flow = 30 - 11 = 19
    assert balance_sheet_cfo(cur, prev).iloc[0] == pytest.approx(19.0)


def test_accruals_are_capped():
    c, p = split_panel(panel(1))
    c = c.copy()
    c.loc[c.index[-1], "ni"] = c["ta"].iloc[-1] * 50
    assert indices(c, p)["tata"].max() == 1.0
