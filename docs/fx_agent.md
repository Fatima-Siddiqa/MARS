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
 -> stance (v2): bullish/bearish only in a PKR STRESS regime AND |score| >= 0.20 AND exposure
    certainty >= 0.30; neutral in calm / appreciation regimes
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
  The report-based prior is only formed when **both** the revenue and the cost side are disclosed.
  A missing side means unknown, not zero: otherwise Systems (86% export revenue, undisclosed foreign
  costs) would get a prior of +0.86, far above its measured exposure of about +0.35.
* Tickers without an entry fall back to the sector default (sector from `data/ticker_map.csv`).

#### What the FY2025 annual reports gave (filled Dec 2026)

All 23 reports were read (`data/raw/annual_reports/`, gitignored). Each profile's `statement` block
records the figures, the PDF page each came from, and a note. Annual reports rarely state the
imported share of costs, so only two companies have both sides:

| Ticker | FX revenue share | FX cost share | Net (prior) | Market-estimated exposure (median, walk-forward) |
|---|---|---|---|---|
| LUCK | 0.264 (exports) | 0.386 (imported coal) | -0.12 | -0.18 |
| PTCL | 0.086 (international) | 0.105 (foreign operator charges) | -0.02 | -0.09 |

Both report-based priors have the same sign as the market estimate and a similar size. The others keep
the sign prior, with their figures stored as evidence:
* SYS: 86% export revenue.
* HUBC: 57% USD-indexed capacity revenue; debt is passed through the tariff.
* SEARL: 9% exports.
* PAKT: 10% exports.
* NESTLE: 2.5% exports.
* SAZEW: about 0% exports.
* PSO: exposure is passed through import-parity pricing.
* Banks: net USD open positions, which SBP caps at a small share of equity.
* E&Ps, fertilizer and autos: no split is disclosed.

Caveat: the FY2025 figures are applied to every walk-forward date, which is a mild look-ahead.

Effect on the walk-forward: none worth reporting.

| Measure | Before | After |
|---|---|---|
| Skill index | 0.0031 | 0.0024 |
| Balanced accuracy | 0.3354 | 0.3349 |
| 90% range coverage | 0.9069 | 0.9066 |
| PTCL coverage | 0.864 | 0.862 |
| LUCK coverage | 0.922 | 0.922 |

The profiles add documented evidence and raise LUCK's and PTCL's data quality. They do not add forecasting skill.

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

## Decision rule (stance-v2, Dec 2026)

**What changed.** The agent now takes a side (bullish / bearish) only when the rupee is in a
**stress** regime (1-month move > 2%, 3-month > 5%, or robust z > 2 weaker). In calm and
appreciation regimes it says neutral and shows the exposure and the scenario table. The size and
certainty gates (|score| >= 0.20, certainty >= 0.30) are the unchanged v1 values; nothing was tuned.
In stress the 3-month rupee move is positive, so bullish = clearly positive exposure (gains when the
rupee weakens) and bearish = clearly negative exposure. The regime decides *whether* the agent
calls; the confidence stays regime-neutral.

**Why.** FX exposure cannot forecast returns on its own: it says how a stock moves *when* the rupee
moves (Adler & Dumas 1984; Jorion 1990), and short-horizon rupee moves are hard to forecast (Meese &
Rogoff 1983). Exploratory tests on the walk-forward panel (Dec 2026, 6,879 stock-weeks):

| Test | Result (95% block-bootstrap interval) |
|---|---|
| Exposure x realised next-20-day rupee move gets the sign of the excess return (rupee move > 1%) | 55.6% (53.1 - 58.4), chance 50% |
| Same as a score vs the agent's target (perfect rupee forecast) | rank IC +0.045 (+0.008 - +0.092) |
| v1 score (exposure x past 3-month rupee move) vs target | rank IC +0.013 (-0.026 - +0.059) |
| Stress weeks: clearly positive exposure, next-20-day excess return vs other stocks | +1.8% (+0.6 - +3.3) |
| Stress weeks: clearly negative exposure, next-20-day max drawdown vs other stocks | 2.6 pts deeper (-4.3 - -1.1) |

Exposure is real but small, and outside stress the rupee barely separates PSX stocks, so calls there
were guesses. **Caveat:** the stress-only rule was chosen after seeing these 2017-2026 results, so the
walk-forward figures below are not a clean hold-out test of the *choice* of rule (the estimates
inside it are still out of sample). All stress weeks fall in 2017-2023; 2024-2026 were calm, so the
agent is currently neutral on every stock, which is the intended behaviour.

## Evidence (walk-forward, `python -m scripts.fx_walkforward`)

2017-12-13 to 2026-10-28, 6,879 stock-weeks, 23 PSX stocks (13 of them with ~5 years of prices),
95% moving-block bootstrap intervals. Stance-v1 (calls in every regime) in brackets:

| Measure | Value | 95% interval | Established? |
|---|---|---|---|
| Balanced accuracy of the FX stance (chance 0.333) | 0.335 (0.333) | 0.326 - 0.345 | no |
| Skill index (= the reliability the confidence uses) | **0.003** (0.000) | | |
| Rank IC, score vs 20-day relative return | +0.012 (+0.012) | -0.026 - +0.058 | no |
| Exposure direction, next week, rupee move > 0.5% | 51.7% | 49.0% - 53.9% | no |
| Non-neutral stances | 7.0% of stock-weeks (11.5%) | | |
| **BUY calls** (289): outperformed (z > 0.5) vs other stocks on the same dates | **31.1% vs 22.2%**, edge +8.9 pts | +0.5 - +19.2 | **yes** |
| BUY calls: outcome z vs other stocks on the same dates | +0.23 | +0.07 - +0.48 | yes |
| AVOID calls (191): underperformed vs other stocks on the same dates | 22.5% vs 24.3%, edge -1.8 pts | -10.4 - +8.6 | no |

| FX regime | n | Balanced acc. | Regime skill (shrunk, context only) |
|---|---|---|---|
| PKR stress | 1,689 | 0.345 | 0.017 |
| PKR calm | 4,702 | 0.333 | 0.000 |
| PKR appreciation | 488 | 0.333 | 0.001 |

**Reading:** in rupee stress, the BUY calls (clearly positive exposure) beat the other stocks on the
same dates; the AVOID calls did not (their risk effect, deeper drawdowns, shows up in the
exploratory table, not in the 3-class outcome). Balanced accuracy and therefore the skill index stay
near chance because the agent is neutral 93% of the time and balanced accuracy scores every neutral
week as a prediction. The skill index remains the confidence's reliability so that all agents are on
one scale for synthesis; the call-level hit rates (`fx_card.json` -> `calls`) are the honest figure
to show users ("when this agent says BUY in rupee stress, the stock beat its peers 31% of the time
vs 22%"). Other useful outputs: the exposure estimate, the scenarios and the rupee-driven volatility.
Legitimate ways to raise reliability: fill the annual-report profiles, add more stocks, test longer
horizons. Validate each with this same script.

## 90% scenario ranges (conformal prediction, added Dec 2026)

The confidence is a track-record weight for synthesis and stays low (above). Users also get an
uncertainty statement whose stated level is checked out of sample: **"if the rupee moves s% over the
next 20 trading days, the stock's return relative to the KSE-100 will be within this range, 90% of
the time"** (`metrics.range_90`, fact G1, indicators, and a line under the confidence bar for the
"rupee 5% weaker" case). Scenarios: rupee steady, 5% stronger, 5% weaker, 10% weaker.

```
residual    r = |excess log return over 20d - exposure x rupee-basket log move over the same 20d|
                / (60-day daily vol x sqrt(20))
q           = split-conformal 90% quantile of r over the previous 2 years of COMPLETED stock-weeks
              (labels ended >= 35 days before the date; 23 stocks pooled)
range (%)   = exposure x s  +-  q x today's 20-day volatility x 100
```

`q` is fitted separately in 4 volatility groups (quartiles of 20-day volatility in the calibration
window; Mondrian conformal, Vovk 2012), and users see **this stock's own back-tested coverage**.

Walk-forward check (`scripts.fx_walkforward`, part 3; 6,635 stock-weeks, 2018-07 to 2026-10):

| | One width (before) | Volatility groups (shipped) |
|---|---|---|
| Coverage, all stocks | 90.4% | **90.7%** (95% CI 88.9% - 92.3%) |
| Calmest / 2nd / 3rd / most volatile quarter | 83.1% / 90.6% / 92.2% / 94.8% | 90.6% / 90.7% / 90.1% / 91.2% |
| Weeks with a rupee move > 2% (n = 1,308) | 88.7% | 88.4% |
| By year | | 87.2% (2023) to 96.0% (2026) |
| Half-width (vol units), with exposure / without FX information | 1.500 / 1.502 | 1.505 / 1.502 |

Per stock (shown on the bar as "Range accuracy"): from SAZEW 79.1%, NESTLE 85.9%, PTCL and SYS
86.4% to PAKT 95.9% and MCB 97.7%; HBL 90.6%. Each rests on 177-434 overlapping stock-weeks, so
differences of a few points between stocks are within noise.

Reading: the 90% is true on average and within every volatility group. The exposure barely narrows
the range: most of a stock's 20-day move is not caused by the rupee, which is the exchange-rate
exposure puzzle again. The live `q` is calibrated on the last 2 years (currently 2024-10 to 2026-10,
a calm rupee); if a stress period starts, coverage should be re-checked by re-running the
walk-forward. Adaptive conformal inference (Gibbs & Candes 2021) is the next step if per-year
coverage must be tighter. References: Vovk, Gammerman & Shafer 2005; Vovk 2012; Angelopoulos & Bates
2021.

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
