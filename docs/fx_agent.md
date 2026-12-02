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
 -> confidence = reliability(current FX regime) x exposure certainty x data quality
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
confidence       = reliability(FX regime) x exposure certainty x data quality
reliability      = walk-forward skill index of the FX stance, (bal_acc - 1/3) / (2/3), on the SAME target
                   as the technical agent (20-trading-day excess return vs KSE-100 / trailing vol,
                   AVOID < -0.5 < HOLD < +0.5 < BUY), per FX regime, shrunk towards the overall value
                   by n / (n + 200 stock-weeks), floored at 0. No evaluation file -> 0 (status DEGRADED).
exposure certainty = precision x sign agreement x sign stability
                   precision = t^2 / (t^2 + 4) of the blended exposure (0.5 at |t| = 2)
                   sign agreement = 1 if the market estimate has the profile's sign, 0.5 if not
                   stability = share of the last 8 rolling 2-year windows with the same sign
data quality     = FX freshness x stock freshness x history (weeks / 156, max 1) x profile basis
                   (annual_report 1.0, hypothesis 0.85, sector default 0.7, none 0.6)
```

The LLM never sets or changes the confidence.

## Evidence (walk-forward, `python -m scripts.fx_walkforward`)

2017-12-13 to 2026-06-10, 4,370 stock-weeks, 10 PSX stocks, 95% moving-block bootstrap intervals:

| Measure | Value | 95% interval | Established? |
|---|---|---|---|
| Balanced accuracy of the FX stance (chance 0.333) | 0.337 | 0.324 - 0.352 | no |
| Skill index | 0.006 | | |
| Rank IC, score vs 20-day relative return | +0.036 | -0.020 - +0.088 | no |
| Exposure direction, next week, rupee move > 0.5% | 51.7% | 49.0% - 54.2% | no |
| Non-neutral stances | 17.5% of stock-weeks | | |

| FX regime | n | Balanced acc. | Reliability used (shrunk) |
|---|---|---|---|
| PKR stress | 1,572 | 0.348 | 0.021 |
| PKR calm | 2,438 | 0.331 | 0.000 |
| PKR appreciation | 360 | 0.322 | 0.000 |

**Reading:** the FX agent is a *risk-context* agent, not a return signal. Its confidence is ~0 in
calm and appreciation regimes and small in rupee-stress regimes. That is the right input for the
regime-aware synthesis: give the FX agent weight only when the rupee is under stress. Its most
useful outputs for users are the exposure estimate, the scenarios (e.g. "if the rupee weakens 10%")
and the rupee-driven volatility. Legitimate ways to raise reliability: fill the annual-report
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
* Stock files end 2026-07-14/15 (LUCK, SYS 2026-05-29) while FX runs to 2026-10-30: refresh prices.
* Weekly SBP *interbank* averages; the open-market rate (and its gap to interbank, a stress signal)
  is not included.
* The FX regime is this agent's own definition (`app/agents/fx/state.py`). When the team's regime
  layer is final, align the thresholds and re-run the evaluation so reliability is measured on the
  same regimes the synthesis agent uses.
