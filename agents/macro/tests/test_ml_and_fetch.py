import numpy as np
import pandas as pd
import pytest

from macro_agent.fetch_open import parse_bis_xru, parse_gem, parse_imf_monthly, parse_pink_sheet
from macro_agent.ml_research import HORIZON_END, folds, make_targets, market_monthly, run_ml_research


# ---------------------------------------------------------------------------------------- open-data parsers
def test_parse_gem_monthly_to_month_end_and_drops_nulls():
    payload = [{"page": 1}, [{"date": "2024M02", "value": 23.1}, {"date": "2024M01", "value": None},
                             {"date": "2023", "value": 30.0}, {"date": "2023M12", "value": 29.7}]]
    df = parse_gem(payload)
    assert df["obs_date"].dt.strftime("%Y-%m-%d").tolist() == ["2023-12-31", "2024-02-29"]
    assert df["value"].tolist() == [29.7, 23.1]


def test_parse_bis_monthly_to_month_end():
    text = "FREQ,TIME_PERIOD,OBS_VALUE\nM,2026-07,280.1\nM,2026-08,277.56\n"
    df = parse_bis_xru(text)
    assert df["obs_date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-07-31", "2026-08-31"]


def test_parse_imf_keeps_monthly_only():
    text = "COUNTRY,FREQUENCY,TIME_PERIOD,OBS_VALUE\nPAK,A,2021,9.9\nPAK,M,2021-M11,10.5\nPAK,M,2021-M12,11.3\n"
    df = parse_imf_monthly(text)
    assert len(df) == 2 and df["obs_date"].iloc[-1] == pd.Timestamp("2021-12-31")


def test_parse_pink_sheet_finds_gold_column(tmp_path):
    rows = [["World Bank Commodity Price Data", None, None], [None, "Crude oil, Brent", "Gold"],
            [None, "($/bbl)", "($/troy oz)"], ["2024M01", 80.1, 2034.0], ["2024M02", 83.5, 2023.5]]
    f = tmp_path / "pink.xlsx"
    pytest.importorskip("openpyxl")
    pd.DataFrame(rows).to_excel(f, sheet_name="Monthly Prices", header=False, index=False)
    df = parse_pink_sheet(f)
    assert df["value"].tolist() == [2034.0, 2023.5]
    assert df["obs_date"].iloc[0] == pd.Timestamp("2024-01-31")


# ---------------------------------------------------------------------------------------- ML research design
def test_skip_label_shares_no_month_with_information_at_t():
    km = pd.Series([100.0, 110.0, 121.0, 133.1], index=pd.date_range("2020-01-31", periods=4, freq="ME"))
    t = make_targets(km)
    # row t=Jan: next = Feb/Jan, skip = Mar/Feb (starts after the decision month ends)
    assert t["next"].iloc[0] == pytest.approx(np.log(110 / 100))
    assert t["skip"].iloc[0] == pytest.approx(np.log(121 / 110))
    assert t["mom1"].iloc[1] == pytest.approx(np.log(110 / 100))


def test_market_monthly_from_daily_takes_month_end_value():
    d = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2024-01-02", "2024-01-31", "2024-02-15"]))
    m = market_monthly(d)
    assert m.tolist() == [2.0, 3.0] and m.index[0] == pd.Timestamp("2024-01-31")


@pytest.mark.parametrize("target", list(HORIZON_END))
def test_folds_purge_so_training_labels_end_before_test(target):
    idx = pd.date_range("2010-01-31", periods=100, freq="ME")
    h = HORIZON_END[target]
    seen = []
    for tr, te in folds(idx, initial=40, test=12, horizon_end=h):
        assert tr.max() + h < te.min()          # label of the last training row is observed before testing starts
        seen.extend(te)
    assert seen == list(range(40, 100))         # every later month is tested exactly once


def test_ml_research_runs_end_to_end_on_demo_data(pipe, tmp_path):
    pytest.importorskip("xgboost")
    res = run_ml_research(pipe, out_dir=tmp_path, initial=36, test=12)
    r = res.report["targets"]["skip"]["results"]
    assert {"rules_raw", "ridge_features", "xgb_mono_features", "ar1"} <= set(r)
    assert r["hist_mean"]["ic"] is None and r["hist_mean"]["r2_oos"] == pytest.approx(0.0)
    assert (tmp_path / "ml_research.md").exists()
    # no forecast is made for a month whose label would reach the lock-box
    lock = pd.Timestamp(pipe.cfg.evaluation["lockbox_start"])
    assert (res.predictions.index + pd.offsets.MonthEnd(2) < lock)[res.predictions[("skip", "actual")].notna()].all()


# ---------------------------------------------------------------------------------------- model search
def test_clark_west_detects_a_real_predictor_and_not_noise():
    from macro_agent.model_search import clark_west
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    y = 0.5 * x + rng.normal(size=400)
    bench = np.zeros(400)
    assert clark_west(y, bench, 0.5 * x) < 0.01
    assert clark_west(y, bench, rng.normal(scale=0.5, size=400)) > 0.10


def test_selection_keeps_rules_when_nothing_is_significant():
    from macro_agent.model_search import select
    res = {"hist_mean": {"r2_os": 0.0}, "rules": {"ic": 0.2},
           "pca1": {"r2_os": 0.02, "cw_p": 0.30, "cer_gain_pct": 5.0},
           "ridge": {"r2_os": -0.10, "cw_p": 0.01, "cer_gain_pct": 1.0}}
    assert select(res)[0] == "rules"
    res["pca1"]["cw_p"] = 0.05
    assert select(res)[0] == "pca1"


def test_recursive_forecasts_do_not_look_ahead():
    """Changing future rows must not change an earlier forecast."""
    pytest.importorskip("xgboost")
    from macro_agent.model_search import recursive_forecasts
    rng = np.random.default_rng(1)
    idx = pd.date_range("2010-01-31", periods=90, freq="ME")
    d = pd.DataFrame({"f_a": rng.normal(size=90), "f_b": rng.normal(size=90), "rule_score": rng.normal(size=90),
                      "mom1": rng.normal(size=90), "y": rng.normal(size=90)}, index=idx)
    p1 = recursive_forecasts(d, ["f_a", "f_b"], 10.0, 60)
    d2 = d.copy()
    d2.iloc[75:, :] = 99.0
    p2 = recursive_forecasts(d2, ["f_a", "f_b"], 10.0, 60)
    cols = [c for c in p1.columns if c not in ("y", "rules")]
    pd.testing.assert_frame_equal(p1.iloc[:15][cols], p2.iloc[:15][cols])


# ---------------------------------------------------------------------------------------- per-stock evaluation
def _toy_market(n=400, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2016-07-01", periods=n)
    kse = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), idx)
    prices = pd.DataFrame({t: 50 * np.exp(np.cumsum(rng.normal(0, 0.015, n))) for t in ("AAA", "BBB", "CCC")}, index=idx)
    return kse, prices


def test_decisions_are_20_days_apart_and_outcomes_do_not_overlap():
    from macro_agent.stock_eval import HORIZON, decision_panel
    kse, prices = _toy_market()
    p = decision_panel(kse, prices)
    dates = sorted(p["date"].unique())
    pos = kse.index.get_indexer(dates)
    assert set(np.diff(pos)) == {HORIZON}
    ends = p.drop_duplicates("date").sort_values("date")
    assert (ends["label_end"].iloc[:-1].to_numpy() <= ends["date"].iloc[1:].to_numpy()).all()
    row = p.iloc[0]
    i = kse.index.get_loc(row["date"])
    exp = prices[row["ticker"]].iloc[i + HORIZON] / prices[row["ticker"]].iloc[i] - kse.iloc[i + HORIZON] / kse.iloc[i]
    assert row["y"] == pytest.approx(exp)


def test_market_state_uses_only_past_data():
    from macro_agent.stock_eval import market_state
    kse, _ = _toy_market()
    a = market_state(kse)
    b = market_state(kse.where(kse.index <= kse.index[300], kse * 3))
    pd.testing.assert_series_equal(a.iloc[:301], b.iloc[:301])


def test_methods_train_only_on_outcomes_finished_before_the_block():
    pytest.importorskip("xgboost")  # optional `ml` extra, not installed in CI
    from macro_agent import stock_eval as se
    kse, prices = _toy_market(n=1500)
    p = se.decision_panel(kse, prices)
    pills = ["monetary", "inflation"]
    rng = np.random.default_rng(0)
    for c in pills:
        p[f"mkt_{c}"] = rng.uniform(-1, 1, len(p))
        p[f"adj_{c}"] = p[f"mkt_{c}"]
    p["sector"], p["rules"] = "x", 0.0
    start = sorted(p["date"].unique())[40]
    a = se.run_methods(p, pills, [(str(start.date()), "2030-01-01")])
    q = p.copy()
    q.loc[q["label_end"] >= start, "y"] = 99.0          # outcomes not yet observed at the block start
    b = se.run_methods(q, pills, [(str(start.date()), "2030-01-01")])
    np.testing.assert_allclose(a["sector_beta"], b["sector_beta"])
    np.testing.assert_allclose(a["gbt_constrained"], b["gbt_constrained"], rtol=1e-6)


def test_adoption_needs_three_better_years_and_bootstrap():
    from macro_agent.stock_eval import adoption
    rows = []
    rng = np.random.default_rng(1)
    for d in pd.date_range("2022-01-31", "2026-06-30", freq="ME"):
        y = rng.normal(size=10)
        for i in range(10):
            rows.append({"date": d, "ticker": f"T{i}", "y": y[i], "rules": rng.normal(), "good": y[i] + rng.normal(scale=0.5)})
    t = pd.DataFrame(rows)
    assert adoption(t, "good")["adopted"]
    t["noise"] = rng.normal(size=len(t))
    assert not adoption(t, "noise")["adopted"]
