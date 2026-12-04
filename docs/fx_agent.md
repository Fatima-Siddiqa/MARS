# FX Impact Agent

Owner: Fatima. Code: `backend/app/agents/fx/`. Data: `backend/app/ingestion/fx.py`,
`data/fx_exposure_profiles.json`. Evaluation: `backend/scripts/fx_walkforward.py`.

**Question it answers:** how exposed is *this company* to the rupee, what is the rupee doing now,
and what does that imply for the stock? The macro agent already scores the rupee (30/90-day
depreciation, volatility) as a **market-wide** factor. This agent is **company-specific**: it
estimates each stock's own sensitivity. Synthesis should treat the two as related signals and
must not count the rupee twice.

## Data setup (raw data is gitignored)

Put the SBP files in `data/raw/fx/` (override the folder with `MARS_FX_DIR`):

| File | What | Source |
|---|---|---|
| `sbp_bfer_daily.csv` | EasyData export "Bank Floating Daily Average Exchange Rates (PKR per National Currency)": USD, EUR, CNY, AED | SBP EasyData |
| `BFER_Daily_Arch.xlsx` | SBP archive workbook, 27 currencies (optional, merged in; the CSV wins where both have a value) | SBP |

The agent also uses the stock files and `data/raw/KSE_100_index.csv`, the same files as the
technical agent. Values are PKR per unit of foreign currency, so **positive change = rupee weaker**.

## Pipeline

```
SBP daily FX + PSX prices + KSE-100 + company profile (data/fx_exposure_profiles.json)
 -> FX state of the company's currency basket: 1m / 3m / 12m change, 1m volatility (+ percentile),
    robust z of the 1m move, FX regime (stress / appreciation / calm)
 -> market-implied exposure: weekly (Wed-Wed) augmented market model
        r_stock = a + b * r_KSE100 + g * r_FX + e        Newey-West(4) s.e., last 260 weeks (min 78)
    + depreciation-shock term (weeks with the rupee >1% weaker) + rolling 2-year sign stability
 -> blended exposure = precision-weighted mix of g and the profile prior
 -> impact (%) = blended exposure x 3-month basket move;  score = tanh(impact / 3%)
 -> stance: bullish/bearish only if |score| >= 0.20 AND exposure certainty >= 0.30, else neutral
 -> scenarios (rupee -5%, +5%, +10%) with 95% ranges; rupee-driven volatility
 -> confidence = overall walk-forward reliability (regime-neutral) x exposure certainty x data quality
 -> fact sheet -> local LLM report (Ollama), verified against the facts -> AgentOutput
```

`app/agents/fx/core.py` is the single code path that the live agent and the walk-forward evaluation
both call, so the evaluation measures exactly what the user sees.

### Why no trained forecasting model

Before building, we tested whether a rupee signal (exposure x recent rupee move) predicts the next
4 weeks' return relative to the KSE-100 on the 10 PSX stocks (2016-2026): rank IC 0.001
(p = 0.94). The walk-forward evaluation below confirms this on the shipped design. Training a
classifier on FX features would fit noise. The agent therefore *measures* exposure (a regression
estimated on past data only, re-estimated every run) and reports its measured reliability honestly.
This matches the literature: in recent panel evidence the flow-oriented link (currency moves driving
stock prices) does not hold. Any future trained component must beat this baseline on the same
walk-forward protocol.

### Company profiles (`data/fx_exposure_profiles.json`)

* `prior_sign` (+1 gains / -1 loses / 0 mixed when the rupee weakens) and `channels`: the team's
  **business-model hypotheses** (`basis: analyst_hypothesis`). They are not measured numbers.
* `currencies`: the basket weights (e.g. UBL USD 0.8 + AED 0.2).
* `statement` block: **fill this from the latest annual report** and set `basis: annual_report`:
  `usd_revenue_share`, `usd_cost_share`, `fx_debt_share_of_debt` (fractions 0-1),
  `fx_gain_loss_pct_pbt` (exchange gain/loss / profit before tax), `report_year`, `source_url`.
  Then net FX share = revenue share - cost share - 0.5 x FX-debt share becomes the prior (s.e. 0.15)
  instead of the sign-only prior (+-0.10, s.e. 0.25), and data quality rises from 0.85 to 1.0.
* Tickers without an entry fall back to the sector default (sector from `data/ticker_map.csv`).

### Confidence

```
confidence       = reliability x exposure certainty x data quality          (regime-neutral)
reliability      = OVERALL walk-forward skill index of the FX stance, (bal_acc - 1/3) / (2/3), on the
                   SAME target as the technical agent (20-trading-day excess return vs KSE-100 /
                   trailing vol, AVOID < -0.5 < HOLD < +0.5 < BUY), all FX regimes pooled, floored
                   at 0. No evaluation file -> 0 (status DEGRADED).
regime skill     = the same skill per FX regime, shrunk towards the overall value by
                   n / (n + 200 stock-weeks). Reported in confidence_parts.regime_skill for context
                   (used_in_confidence = false); NOT used in the number.
exposure certainty = precision x sign agreement x sign stability
                   precision = t^2 / (t^2 + 4) of the blended exposure (0.5 at |t| = 2)
                   sign agreement = 1 if the market estimate has the profile's sign, 0.5 if not
                   stability = share of the last 8 rolling 2-year windows with the same sign
data quality     = FX freshness x stock freshness x history (weeks / 156, max 1) x profile basis
                   (annual_report 1.0, hypothesis 0.85, sector default 0.7, none 0.6)
```

The LLM never sets or changes the confidence.

**Why regime-neutral (changed Dec 2026).** MARS weights agents by market regime in the synthesis
agent. If this agent also scaled its confidence by its skill in the current FX regime, the regime
would count twice. So the confidence answers only "how reliable is this agent overall, how sure is
the exposure estimate, and how good is the data?"; the per-regime skill is evidence the synthesis
agent may use when it sets its own regime weights. The technical agent follows the same rule.

## Evidence (walk-forward, `python -m scripts.fx_walkforward`)

2017-12-13 to 2026-10-28, 6,879 stock-weeks, 23 PSX stocks (13 of them with ~5 years of prices),
95% moving-block bootstrap intervals. Previous run (10 stocks, 4,370 stock-weeks) in brackets:

| Measure | Value | 95% interval | Established? |
|---|---|---|---|
| Balanced accuracy of the FX stance (chance 0.333) | 0.333 (0.337) | 0.322 - 0.343 | no |
| Skill index (= the reliability the confidence uses) | **0.000** (0.006) | | |
| Rank IC, score vs 20-day relative return | +0.012 (+0.036) | -0.026 - +0.058 | no |
| Exposure direction, next week, rupee move > 0.5% | 51.7% (51.7%) | 49.0% - 53.9% | no |
| Non-neutral stances | 11.5% of stock-weeks (17.5%) | | |

| FX regime | n | Balanced acc. | Regime skill (shrunk, context only) |
|---|---|---|---|
| PKR stress | 1,689 | 0.345 | 0.016 |
| PKR calm | 4,702 | 0.331 | 0.000 |
| PKR appreciation | 488 | 0.311 | 0.000 |

**Reading:** the FX agent is a *risk-context* agent, not a return signal. Its stance has no
measurable skill at predicting the next month's relative return (balanced accuracy at chance), so
its regime-neutral confidence is **0** and the synthesis agent should give its stance no weight.
The only regime with a hint of skill is rupee stress (0.016), which is evidence the synthesis agent
can weigh when it sets regime weights. The agent's useful outputs for users are the exposure
estimate, the scenarios (e.g. "if the rupee weakens 10%") and the rupee-driven volatility. Legitimate ways to raise reliability: fill the annual-report
profiles, add more stocks, test longer horizons. Validate each with this same script.

## Running

From `backend/`:

```
python -m scripts.fx_walkforward          # writes data/processed/fx/fx_card.json (+ panel csv), ~1 min
pytest tests/unit/test_fx_agent.py        # 19 tests
uvicorn app.main:app --reload
```

* API: `GET /agents/fx/{ticker}?as_of=YYYY-MM-DD&report=auto|llm|refresh|template` and
  `GET /agents/fx/_meta/status` (FX data range, evaluation loaded, Ollama reachable).
* The "as of" date follows `TECHNICAL_REFERENCE_DATE` (shared with the technical agent, default
  `data_end`) so both agents analyse the same day. `FX_REPORT_MODE` (auto | llm | template) works
  like `TECHNICAL_REPORT_MODE`: `auto` returns a cached LLM report or the template immediately;
  `report=llm` asks Ollama to write it now (cached afterwards, in `data/processed/fx/reports/`).
* Frontend: the FX card now calls the live endpoint. `NEXT_PUBLIC_USE_MOCK_FX=true` restores mock data.

## Known limitations / to do

* Profiles are hypotheses until the annual-report block is filled (most important next step).
* SBP data is published monthly. As of Dec 2026 the archive workbook (`BFER_Daily_Arch.xlsx`, from
  sbp.org.pk/economic-data, all 23 currencies) runs to 2026-11-30 and the EasyData CSV to 2026-10-30;
  the loader merges them (CSV wins where both have a value). Refresh the workbook each month, or
  re-export the EasyData CSV (Datasets > Bank Floating Daily Average Exchange Rates (PKR per National
  Currency) > Download Available Dataset > no series selected > Download Long Format). Stale FX data
  lowers data quality on recent dates.
* Weekly SBP *interbank* averages; the open-market rate (and its gap to interbank, a stress signal)
  is not included.
* The FX regime is this agent's own definition (`app/agents/fx/state.py`). When the team's regime
  layer is final, align the thresholds and re-run the evaluation so reliability is measured on the
  same regimes the synthesis agent uses.
