# Agent 5: Sector & Fundamental Comparison

## As built (December 2026)

The agent turns a PSX ticker into a **BUY / HOLD / AVOID** call with a confidence, a model fair
value per share with a range, financial ratios compared with PSX sector peers, and a cited
official source for every figure. Data is **official PSX data only**; no LLM and no third-party
data are used. Deterministic Python. Decision support only. The original design specification
is kept unchanged at the end of this document.

### 1. Pipeline

```
official PSX data -> point-in-time snapshot -> ratios -> PSX sector peers
   -> valuation model (trained on all PSX companies) -> valuation gap -> BUY/HOLD/AVOID
   -> calibrated confidence (track record + model agreement + abstention) -> AgentOutput
```

| Step | Code (`backend/app/agents/fundamentals/`) | What it does |
|---|---|---|
| Data | `data/psx_official.py`, `data/auto_extract.py`, `data/validate_official.py` | PSX company pages, filing PDFs and their dates; automatic reading of new filings; arithmetic checks. Details: `docs/fundamentals_data.md` |
| Prices | `app/ingestion/psx_eod.py` | Official PSX daily market summaries (unadjusted closes) |
| Snapshot | `data/loader.py` | What was public on the valuation date (section 2) |
| Ratios | `features.py` | Bank and non-bank ratio sets, each with formula and sources or a reason when missing |
| Peers | `peers.py` | Same PSX sector code and company type, priced on the date (all of PSX, ~460 companies) |
| Model | `valuation/dataset.py`, `train.py`, `predict.py` | Training set, walk-forward training, prediction with range and SHAP |
| Call | `valuation/calibrate.py`, `agent.py` | Gap -> BUY/HOLD/AVOID; threshold calibrated on later returns |
| Confidence | `valuation/confidence.py` | Measured track record, model agreement, abstention (section 6) |
| Agent / API | `agent.py`, `api.py` | `AgentOutput`; `/agents/fundamentals/{ticker}`, `/{ticker}/analysis`, `/model` |
| Refresh | `pipeline.py`, `backend/scripts/refresh_fundamentals.cmd` | Daily automatic refresh at 19:00 (section 8) |

The app's symbols LUCKY, OGDCL, SYSTEMS and PTC are mapped to the official PSX symbols LUCK,
OGDC, SYS and PTCL (`agent.resolve_ticker`).

### 2. Data and point-in-time rules

- **Sources:** PSX company pages (annual and quarterly income lines, EPS, listed shares, filing
  dates) for all listed companies; balance sheets and year-to-date income keyed from the filed
  PDF reports for the 14 reference companies; official PSX daily closes.
- **Point in time:** only facts with `published_at` on or before the valuation date exist;
  restatements are new versions and never leak backwards; a filed report beats the company page
  for the same fact.
- **Units:** all money in PKR millions (original units kept). Trailing twelve months (TTM) from
  discrete quarters or year-to-date + last annual - prior year-to-date. When the latest quarters
  cannot be combined (the PSX page lacks the prior-year quarters), the loader steps back period by
  period down to the latest **fiscal-year (annual) figure**, which is always a true twelve-month
  value and is what the model is trained on; a warning names the period used. Nothing older than
  the latest annual report is used.
- **Missing is not zero:** anything that cannot be computed is `None` with a reason, shown as
  "n/a" in the app.
- **Same amount, different names:** PSX pages report "total income" where filings report
  "revenue". The loader checks the data: if both agree (within 1%) on every period where both
  exist, periods missing for one are taken from the other, and the TTM method says so; if they
  ever differ, they stay separate. (ENGROH, listed 2025: its PSX quarters for 2026 sum exactly to
  the filed nine-month revenue, so its FY2025 total income completes the TTM.)
- **No valuation possible:** if no twelve-month profit or no recent price exists, the call is
  **NO CALL** (stance neutral, confidence 0, so synthesis gives it no weight) rather than a HOLD
  that would look like a view. Coverage on 5 Dec 2026 (354 companies): 336 valued (313 HOLD,
  12 BUY, 11 AVOID; 49 of them on the latest annual figures) and 18 NO CALL, because their PSX
  company pages publish sales and EPS but no profit after tax (e.g. AIRLINK, TOWL, SIBL).
- **Stale data:** a price older than 7 days is not used (the call is then NO CALL with a
  warning); a balance sheet older than 200 days is flagged.
- **Validation:** `validate_official` checks assets = liabilities + equity, equity = its
  components, share capital vs PSX share count, year-to-date profit = sum of PSX quarters, and
  that dates are consistent. Values that fail go to a review queue instead of being used.

### 3. Ratios and peers

Common (all companies): P/E (TTM), P/B, earnings yield, ROE, ROA, liabilities / assets,
earnings growth. Banks add: advances / deposits, investments / deposits, equity / assets,
cost / income, net interest income / assets, markup growth. Non-banks add: P/S, net margin,
debt / equity, net debt / equity, cash / assets, revenue growth. (13 ratios each.)

Peers are all PSX companies with the same PSX sector code and company type (bank / non-bank),
with a price on the valuation date, excluding the company itself. Each ratio is shown against
the peer median; fewer than 3 peers is reported as a weak peer group.

### 4. Valuation model

- **Training data:** one sample per PSX company per published fiscal year (fiscal years
  2022-2026; 1,422 company-years from 399 companies at the 3 Dec 2026 retrain), observed on the first trading
  day after PSX published the figures.
- **Target:** log(market cap) minus the market's median log P/E on that day. The model learns
  value *relative to the market's typical multiple*, so the PSX re-rating of 2024-2026 (median
  P/E 5.9 in mid-2023, 11.3 in mid-2025) is not learned as a year effect.
- **Features:** revenue and profit levels, loss flag, net margin, revenue and profit growth, bank
  flag, PSX sector. No price-based feature, so the model cannot copy the answer.
- **Candidates:** sector median P/E baseline (no fitting), Ridge regression, gradient-boosted
  trees (scikit-learn HistGradientBoosting).
- **Evaluation:** walk-forward by year: each test year is predicted by a model trained only on
  earlier years. The simplest candidate within 5% of the best test error is chosen, and a fitted
  model must also beat the baseline.

| candidate | test company-years | MAE (log) | median abs. error | R² |
|---|---|---|---|---|
| sector P/E baseline | 1,131 | 0.934 | 81% | 0.53 |
| Ridge | 1,131 | 0.665 | 69% | 0.81 |
| **gradient-boosted trees (chosen)** | 1,131 | **0.588** | **61%** | **0.85** |

Fair value per share = exp(prediction + market level) / shares. The 80% range comes from the
model's own test errors. The app and synthesis also show a **conformal 90% interval**: split conformal on the model's
out-of-sample log errors up to the locked-period cutoff, with coverage measured walk-forward on
development data and then on the locked test period (section 7a; radii in
`models/conformal_intervals.json`, written by `python -m app.agents.fundamentals.evaluation.publish`). Companies in a sector where past
coverage fell short get a risk note. Explanations use SHAP (effect of each input against a typical PSX
company). If no model value can be formed, a transparent peer baseline (peer median P/E, or
P/B for banks and loss-makers, times the company's own figure) is used and labelled as such.

### 5. BUY / HOLD / AVOID

`gap = fair value / price - 1`. With threshold T: **BUY** if gap ≥ T, **AVOID** if
gap ≤ 1/(1+T) - 1 (the same distance in log terms), otherwise **HOLD**.
`score = log(1+gap) / (2·log(1+T))`, clipped to [-1, 1], and 0 when a signal is withheld.

T is calibrated (`valuation/calibrate.py`) on 845 out-of-sample company-years: the stock's
return over the next 126 trading days (about six months) minus the median return of all listed
PSX companies over the same days.

| valuation-gap tercile | n | mean 6-month excess return | hit rate |
|---|---|---|---|
| low gap (expensive) | 282 | -2.2% | 44% |
| middle | 281 | +0.4% | 43% |
| high gap (cheap) | 282 | +6.3% | 51% |

Rank correlation (Spearman IC) between gap and later excess return: **+0.10 (p = 0.004)**.
Chosen **T = 50%** (the widest BUY-AVOID spread of the tested thresholds).

### 6. Confidence: calibrated track record with abstention

Full method and validation: `docs/fundamentals_confidence.md`. In short:

1. **Track record.** For a live call, take the *k* out-of-sample company-years with the same
   model-agreement status and the closest valuation gap. The neighbourhood sizes are chosen
   from the data by walk-forward Brier score at every rebuild, separately for the HOLD record
   (180 on 3 Dec 2026) and for BUY / AVOID signals (90), because the directional evidence sits
   in the tails and wide neighbourhoods blur it. Confidence = the share of them where
   the stated call was right over the next six months, with a 95% Wilson interval.
   BUY is right if the excess return > 0, AVOID if < 0, HOLD if |excess| < 18.4% (the median, so
   chance = 50%).
2. **Model agreement (valuation uncertainty).** The sector P/E baseline, Ridge and the trees
   each value the company. If they disagree on whether the price is above or below fair value,
   the valuation is uncertain. Out of sample, the gap predicts returns when the models agree
   (IC +0.18, n = 458) and not when they disagree (IC -0.02, n = 387).
3. **Abstention.** BUY / AVOID is issued only if the models agree and the one-sided 95% lower
   bound of the track record is above the chance rate. Otherwise the call is HOLD, and the
   withheld signal and the reason are shown ("Why this confidence" box in the app).
4. **Validation (walk-forward, 2025-2026, 483 calls):** stated 52.6% vs actually right 59.8%
   (cautious, not overstated); issued AVOID 65% right (chance 56%); issued BUY 47% right
   (chance 44%); withheld signals would have been right 50%, so abstaining lost nothing.
   Across the whole PSX universe on 3 Dec 2026: 14 BUY, 9 AVOID (stocks 82-91% above fair
   value), the rest HOLD.

Why all calls are currently HOLD: nine companies are priced close to fair value; five (HUBC, UBL,
MEBL, MCB, ENGROH) have AVOID signals whose track record (53-54% right) is not clearly above
chance (54%). Every quantity in this decision except the 95% risk tolerance is re-estimated
from the data daily, so BUY / AVOID calls appear on their own when the evidence supports them.
The app shows the reason under the call ("price close to fair value" / "AVOID signal
withheld").

The confidence is therefore a measured frequency ("x of n similar past cases were right"), not
a hand-made score.

| Element | Peer-reviewed backing |
|---|---|
| Valuation uncertainty as disagreement between alternative intrinsic-value estimates | Golubov & Konstantinidi (2026), *The Accounting Review* 101(4) |
| Checking confidence for calibration, including conditionally | Allen, Burnello & Ziegel (2026), *International Journal of Forecasting* |
| Acting on the distribution of outcomes rather than a point forecast | Baruník, Hronec & Tobek (2026), *International Journal of Forecasting* 42(4) |
| Reject option (abstain when evidence is weak) | Chow (1970), *IEEE Transactions on Information Theory* 16(1) |

### 7. Output

The shared `AgentOutput` (contract unchanged): `stance` bullish / neutral / bearish = BUY /
HOLD / AVOID (NO CALL = neutral with confidence 0), `score`, `confidence`, summary (track-record
sentence, then the two intervals), key findings, risks (including a withheld signal and sectors
whose intervals under-covered), evidence with PSX sources, and `metrics` (`call`, `gap`,
`valuation`, ratios, peers, calibration, `confidence_method`, `track_record`, `intervals`,
`return_interval`, data dates). Example lines:

- "Fair value PKR 54.70–928.57 (90% interval; historical coverage 89.8% on 412 development cases
  and 94.4% on 675 later test cases)."
- "6-month return vs the PSX market: -9.3% for the 30 most similar past cases (90% interval
  -46.6% to +54.0%; historical coverage 94.9% on 394 test cases)."

### 7a. Rigorous evaluation (December 2026)

Protocol fixed in advance in `docs/fundamentals_evaluation/evaluation_plan.md`; every number is
produced by re-runnable code and every run is in `experiments_log.csv`. The most recent 12 months
(observations after 20 May 2025) were locked and read once, with frozen code (commit `4a4700e`).

| | Development (to May 2025) | Locked test (after May 2025) |
|---|---|---|
| Monthly IC of gap vs 6-month excess return | +0.093 (12 months, NW p 0.023) | +0.102 (7 months, all positive) |
| Raw BUY hit rate vs chance | 57.8% vs 46.3% (45 calls) | 50.7% vs 51.3% (69) |
| Raw AVOID hit rate vs chance | 67.9% vs 53.3% (28) | 61.5% vs 49.0% (52, p 0.047) |
| Agent BUY / AVOID (after the track-record gate) | 0 / 0 calls | 6 of 11 / 4 of 9 right: not above chance |
| Fair-value 90% interval coverage | 89.8% (412) | 94.4% (675) |
| Fair-value 80% interval coverage | 77.7% (412) | 86.1% (675) |
| 6-month return 90% interval coverage | not testable (10 cases) | 94.9% (394) |

Reading: the valuation gap carries a small, consistent signal about later returns, but single
BUY / AVOID calls are not reliably better than chance, so the agent's honest default is HOLD with
wide, verified intervals. Over-coverage in the test period comes from calmer markets (median
absolute 6-month excess return 0.165 vs 0.205), not leakage. Reports:
`phase1_results.md`, `phase2_results.md`, `final_results.md` in `docs/fundamentals_evaluation/`.

### 8. Running and automation

```bash
cd backend
python -m app.agents.fundamentals.pipeline               # daily refresh (add --full for whole market)
python -m app.agents.fundamentals.valuation.train        # retrain + test report
python -m app.agents.fundamentals.valuation.calibrate    # recalibrate the threshold
python -m app.agents.fundamentals.valuation.confidence   # rebuild track record + validation
python -m app.agents.fundamentals.evaluation.phase1      # evaluation on development data
python -m app.agents.fundamentals.evaluation.phase2      # conformal intervals, development data
python -m app.agents.fundamentals.evaluation.publish     # write the tested intervals for the app
uvicorn app.main:app --reload                            # GET /agents/fundamentals/HBL
```

The pipeline runs daily at 19:00 (Windows Task Scheduler task "MARS fundamentals refresh"):
prices, company pages of the reference companies, the whole market weekly, automatic reading of
new filings (text PDFs directly, scanned PDFs with Tesseract OCR; only values that pass the
arithmetic checks are used, the rest go to `review_queue.csv`), validation, retraining and
recalibration when new annual figures arrive or the model is older than 30 days, and the
confidence track record. A failing step does not stop the others. Log:
`data/processed/fundamentals/refresh_log.jsonl`. Task settings (set 3 Dec 2026 after runs were being
skipped): a missed 19:00 run starts as soon as the computer is available, runs on battery,
waits for a network connection, retries up to 3 times every 30 minutes, and stops after 3 hours.
It runs while the user is logged in (running logged-off needs the Windows password stored in the
task: Task Scheduler > Properties > "Run whether user is logged on or not"). The task runs the script through
`conhost.exe --headless`, so no console window appears (closing that window used to kill the
refresh). Price files are written atomically (temporary file, then swap), and each refresh first
rebuilds any empty or unreadable price file from the cached PSX daily downloads
(`psx_eod.repair`). The API server caches prices and models, so
restart it after a refresh.

### 9. Limitations

- Model features are income-statement lines only (PSX pages publish no balance sheets for all
  companies); balance sheets are keyed only for the 14 reference companies.
- Single-company fair values are uncertain (median error 61%); read the call with its range and
  confidence.
- Short return history (2024-2026); confidence intervals are wide and calibration by bin is noisy.
- BUY / AVOID calls showed no reliable edge on the locked test period (section 7a).
- Intervals give coverage over all companies, not per sector; sectors with short coverage get a
  risk note. The return-interval reference cases end with the last evaluated outcomes (published
  5 Dec 2026) and are not refreshed by the daily pipeline.
- Survivorship: the training universe contains only companies still listed.
- PSX closes are not dividend-adjusted; windows with a one-day fall over 40% are excluded.
- Historical share counts are profit / reported EPS.
- ENGROH's growth ratios compare FY2025 with FY2024 as published on PSX (about -96% / -97%),
  which reflects its 2025 restructuring rather than an operating decline.
- No portfolio backtest with transaction costs or survivorship controls.


---

# Original design specification (kept for reference)

## Agent 5: Sector & Fundamental Comparison

Point-in-time financial ratios, PSX peer comparison, and a model-implied value per share with SHAP
explanations. Deterministic Python only (no LLM). It never issues BUY/HOLD/AVOID: its `AgentOutput` is
neutral with confidence 0, so the synthesis layer gives it zero weight until you decide how to use it.

All backend code is in `backend/app/agents/fundamentals/` (it replaces the placeholder `agent.py`).
The zip has `new_files/` (copy over the project) and `edited_existing_files/` (8 small edits that link
Agent 5 into MARS; listed at the end).

### Run it

From `backend/` (venv active): `pip install shap scipy yfinance pytest`, then

    uvicorn app.main:app --reload --port 8000

From `frontend/` in a second terminal: `npm run dev`, open **http://localhost:3000/company**, and pick a
company in the header search box. With no data you see "Financial statements are not available" and a
**Gather data** button.

### Data gathering (follows the methodology)

| Guideline | How it is handled |
|---|---|
| Prefer official PSX filings | **Official import** (below) is the preferred path; Yahoo is a convenience fallback. |
| `published_at` must be the real publication date | Official rows must carry it (import is strict). Yahoo rows get an **estimated** date (period end + 60 days quarterly / 90 annual), flagged in the data, in `data_coverage.estimated_publication_dates` and in a warning on every result. Official rows **supersede** estimated rows for the same fact. |
| Restatements never overwrite history | A changed figure is stored as a **new version** (`is_restated=True`, dated the day first observed, or its own filing date for official rows). Earlier valuation dates keep seeing the original number. |
| Source URL / identifier, retrieval timestamp | Every row has `source`, `source_ref` (document URL or id) and `retrieved_at`. |
| PSX sector and industry | Sector from `data/ticker_map.csv`; **industry, official listing and delisting dates** come from an optional `universe.csv` (below). |
| Shares, corporate actions | Yahoo share counts and splits only. Bonus/rights issues need official `corporate_actions.csv`; without it the split/bonus consistency check cannot catch them (reported on every collection). |
| Missing values are not zero | Missing lines stay missing and are listed in the collection report. |
| Units normalised, originals kept | Everything is converted to PKR millions; the reported value and unit are kept. |

#### Gather from the app or command line (needs internet on the server)

The page's **Gather data** / **Gather peer data** buttons collect the company and its same-sector peers
and reload the analysis. Same from the command line:

    python -m app.agents.fundamentals.data.collector --tickers HBL UBL --with-sector-peers
    python -m app.agents.fundamentals.data.collector --all-mapped

#### Import official filings (preferred)

Key statements from PSX filings into a CSV with the columns below and import it (strict: rows without a
real `published_at` or a `source_ref`, or marked "estimated", are **rejected and counted**, never defaulted):

    python -m app.agents.fundamentals.data.collector --import-statements official_filings.csv

`ticker, line_item, value, unit, period_start, period_end, published_at, source, source_ref`
(optional: `period_kind, retrieved_at, is_restated, version`). Cumulative year-to-date figures are fine.
Valid `line_item` names and units: `data/normalization.py`. Prices come from the existing price files.

Other files in `data/raw/fundamentals/` (git-ignored) that you can provide yourself:

| file | columns |
|---|---|
| `universe.csv` | symbol, company_name, sector, industry, yahoo_symbol, listed_from, delisted_on. Adds PSX industry, official listing/**delisting** dates and extra peers beyond `ticker_map.csv`. |
| `corporate_actions.csv` | ticker, ex_date, action (`split`/`bonus`/`rights`/`dividend`), share_multiplier, source |
| `shares.csv` | ticker, as_of, shares_outstanding, unit, source, source_ref |

#### Limits of the Yahoo fallback

Few recent periods (not enough to train a model), estimated filing dates, sparse bank-specific lines,
no bonus/rights issues, no delisted companies. Not tested against live Yahoo from the build environment
(no internet there): row labels are in `data/collector.py` (`INCOME_MAP` etc.); a label that does not match
shows as a missing line in the collection report rather than being guessed. Run it once and read the report.

### What you see without a trained model

With too little history there is nothing to train on, so the agent serves ratios, peer comparison and the
**transparent peer baseline** (median peer P/B x book equity), labelled `peer_baseline` / "No trained
model". It is never presented as a fitted model and has no prediction interval or SHAP. To train real
models you need years of quarterly statements for dozens of companies (official import), then:

    python -m app.agents.fundamentals.valuation.evaluate     # trains, evaluates, saves models + report

Report: `fundamentals/reports/evaluation_report.{json,md}` (currently `data_unavailable`, because no
statements exist in the repository; nothing is claimed).

#### Demo data (to see every feature, including a trained model and SHAP)

    python -m app.agents.fundamentals.demo_data
    # then start the API with the two environment variables it prints

Invented numbers, labelled "(synthetic demo)", written to `data/demo`; not PSX data. Delete when finished.

### Endpoints (all accept `?valuation_date=YYYY-MM-DD`; default = latest price date)

    GET  /agents/fundamentals/{ticker}              shared AgentOutput contract
    GET  /agents/fundamentals/{ticker}/analysis     full analysis (used by the page)
    GET  /agents/fundamentals/{ticker}/metrics | /peers | /valuation | /explanation
    GET  /agents/fundamentals/evaluation            saved evaluation report
    POST /agents/fundamentals/{ticker}/collect      gather statements (company + sector peers)
    GET  /agents/fundamentals/{ticker}/collect      collection job status

### Tests

    # backend (from backend/): existing 18 + 151 new
    pytest

    # frontend (from frontend/): one-time install of the test tooling
    npm i -D vitest@3 jsdom @testing-library/react @testing-library/dom @testing-library/jest-dom
    npx vitest run
    # optional, against a running backend (real HTTP):
    FUNDAMENTALS_LIVE_API=1 NEXT_PUBLIC_API_URL=http://127.0.0.1:8000 npx vitest run

### How it works (short)

1. Statements are filtered to `published_at <= valuation date`; restatements are separate versions.
2. Cumulative YTD figures become discrete quarters, then TTM. Ratios are null (with a reason) when
   inputs are missing or denominators are zero/negative. Banks and non-banks use separate pipelines.
3. Peers: same industry, else sector, same company type, listed on the date, PSX only; the target is
   excluded from its own median.
4. Model: predicts log market cap from fundamentals only (no price, multiples, technicals, sentiment,
   macro). Walk-forward selection; the latest 20% of dates is an untouched test block. Candidates: peer
   P/B baseline, Ridge, gradient-boosted trees; the simplest competitive one wins and replaces the
   baseline only if it also beats it on the test block.
5. Value per share = exp(prediction) / shares outstanding; gap = (implied - price) / price.

### Limitations

- No real PSX evaluation exists yet (no statements in the repository, no internet in the build environment).
- No portfolio backtest: it needs survivorship controls (delisted names) the data does not have.
- No neural network: far too few independent PSX companies.
- Net interest margin needs an `earning_assets` line; otherwise it is reported unavailable.

### Edits to existing files (`edited_existing_files/`)

| file | change |
|---|---|
| `backend/app/main.py` | includes the Agent 5 router |
| `backend/pyproject.toml` | adds `scipy`, `shap`, `yfinance`; test path for the new tests |
| `frontend/app/company/page.tsx` | shows the Agent 5 panel under the existing placeholder |
| `frontend/lib/api.ts`, `lib/types.ts`, `components/agents/AgentCard.tsx`, `AgentDetailModal.tsx`, `AgentGrid.tsx` | the Specialist Agents card for fundamentals is live (never mocked) and shows "No directional call" with data coverage instead of a signal/confidence |
