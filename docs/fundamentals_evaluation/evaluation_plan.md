# Fundamentals agent: evaluation plan

Status: **APPROVED 5 Dec 2026** (written 3 Dec 2026, before any Phase 1-3 results were
computed). After approval this file is frozen; any change needs the owner's approval and is
recorded in the change log at the bottom.

Scope: evaluation of the existing valuation model (not changed in this task), its BUY / HOLD /
AVOID calls, and new conformal prediction intervals.

## 1. Data and units of evaluation

| Item | Definition |
|---|---|
| Case | One company-year from `training_set.csv`: annual figures published on PSX, observed on the first trading day after publication (`obs_date`) |
| Prediction for a case | Walk-forward out-of-sample: the valuation model is trained only on cases with `obs_date` before the test period (Section 6) |
| Valuation gap | `gap_log = predicted log relative market cap − actual log relative market cap` (log of fair value / price) |
| Evaluation date | `obs_date` |
| Prices | Official PSX daily closes, **unadjusted, price-only** (no dividends) |

## 2. Return horizon and benchmark

- **Horizon:** 126 trading days (~6 months).
- **Entry:** the close of the trading day **after** `obs_date`. (Today the code enters at the
  `obs_date` close, the same close used to compute the gap; entering one day later removes any
  same-close advantage. Proposed change, see Section 9, Q2.)
- **Exit:** the close 126 trading days after entry.
- **Excess return:** `log(exit / entry) − benchmark`, where **benchmark** = median log return of
  all PSX-listed companies with a price at both entry and exit (equal-weight median; both legs
  price-only, so they are consistent; neither includes dividends).
- **Corporate actions:** a window containing a one-day fall over 40% is excluded. PSX circuit
  breakers stop ordinary daily moves well before 40%, so such a fall can only be a corporate
  action (bonus/split) on unadjusted prices. Smaller bonus issues are not caught and remain as
  noise. The number of excluded windows is reported.

## 3. Threshold rule (BUY / HOLD / AVOID)

- Raw call: BUY if `gap_log ≥ log(1+T)`, AVOID if `gap_log ≤ −log(1+T)`, otherwise HOLD.
- `T` is chosen from the grid {10%, 15%, 20%, 25%, 30%, 40%, 50%, 60%, 75%, 100%} as the value
  with the largest mean excess-return spread (BUY − AVOID), requiring ≥ 20 cases on each side,
  **using only cases whose outcome was known before the test period** (Section 6).
- The abstention rule (models must agree; one-sided 95% Wilson lower bound of the track record
  above chance) and the neighbourhood sizes are also fitted only on earlier data.

## 4. Definition of a correct call

`τ` = median |excess return| of the calibration cases available at the time (not of the test cases).

| Call | Correct if |
|---|---|
| BUY | excess return > 0 |
| AVOID | excess return < 0 |
| HOLD | |excess return| < τ (chance ≈ 50% by construction) |

Chance rate for BUY / AVOID = share of calibration cases with excess > 0 / < 0.

## 5. Statistical tests

| Question | Test |
|---|---|
| Are BUY / AVOID hit rates above chance? | Hit rate with a two-sided 95% Wilson interval, and a one-sided exact binomial test against the chance rate (α = 0.05) |
| Does the gap predict excess returns? | Spearman correlation between gap and excess return **within each calendar month** that has ≥ 10 cases; test the mean monthly IC = 0 with a t-test using Newey-West standard errors, lag 5 (6-month returns overlap across monthly periods). Number of months reported. Pooled IC reported for reference only |
| How much of R² is just size? | R² of log relative market cap (current metric), R² of log(market cap / revenue) for companies with revenue > 0, and the partial R² after regressing out log revenue (size) |
| Accuracy vs coverage | For T in the grid and confidence cut-offs {none, 50%, 55%, 60%, 65%}, each fixed on earlier data: hit rate with Wilson 95% interval vs share of cases receiving a BUY / AVOID call; chance rate marked |
| Interval coverage | Share of cases whose realised value falls inside the interval, with a 95% Wilson interval. **Under-coverage** = Wilson upper bound below the nominal level. Reported overall, by year, by PSX sector group, and bank vs non-bank (groups with < 30 cases reported but not judged), plus median interval width |

## 6. Walk-forward protocol and leakage controls

- **Outcome embargo:** a past case may be used to calibrate a decision on date d only if its
  outcome window ended before d (exit date < d). Without this, cases from late in one year
  "know" returns that occur during the next year.
- Threshold `T`, `τ`, chance rates, neighbourhood sizes and conformal quantiles: all refitted at
  each test step from embargoed past cases only.
- **Point-in-time figures:** training rows must use the statement version published by
  `obs_date` (today the training set uses the latest version, which can include later
  restatements; see Section 9, Q3).
- **Locked final test period:** cases with `obs_date` after a cutoff are held out. The cutoff lives
  in one config file; every training, calibration and tuning function asserts that it receives no
  case (and no outcome) after the cutoff. Unit-tested.

## 7. Conformal prediction intervals (Phase 2)

Levels: **80% and 90%**.

| Target | Score | Methods |
|---|---|---|
| (a) Fair value per share (log space) | `|log actual market cap − log predicted|`: the interval says where the market value of companies with these fundamentals falls; it is verified against observed market values | Split conformal (rolling, embargoed calibration set) and adaptive conformal inference (Gibbs & Candès, 2021) |
| (b) 6-month excess return | `|realised excess − predicted excess|`, predicted excess = median excess of the k nearest past cases by gap | Same |

Coverage is measured walk-forward on cases never used in calibration. Wide intervals are acceptable;
under-coverage is not.

Interpretation note (for the app text): a 90% fair-value interval means "in past tests, 90% of
companies' market values fell inside intervals built this way". It is a statement about the
model's error, not a promise about future prices.

## 8. Reporting rules

- Every number comes from re-runnable code; every run is logged to `experiments_log.csv`
  (parameters, date, metrics), including failed and worse runs; rows are never deleted.
- Results that look too good (hit rate > 75%, or coverage more than 5 percentage points above
  nominal) are treated as possible leakage and investigated before reporting.
- Phase 3 runs once on the locked period with frozen code (git commit hash recorded); every
  metric is reported, including those that got worse.

## 9. Open questions for approval

- **Q1 (locked period).** Evaluable cases: 845 (obs 2024-01 to 2026-05).
  - 12-month lock (obs after 2025-05-20): 394 locked, 451 for development (2024 to mid-2025);
    model training rows before the cutoff: 747. The lock is concentrated: 258 of 394 cases fall
    in Sep-Oct 2025 (one annual-results season).
  - 6-month lock (after 2025-11-20): 109 locked (too few: about ±9 percentage points on a hit
    rate, and only about 10-15 BUY/AVOID calls), 736 for development.
  - **Recommendation: 12 months.**
  - **Integrity caveat:** aggregate results for 2025-26 were already viewed while the current
    threshold, abstention rule and neighbourhood sizes were designed. A historical lock is
    therefore not fully unseen. The only fully clean test is prospective (freeze now, log calls
    daily, score them as 6-month outcomes mature from June 2027).
- **Q2.** Change the entry price to the close of the day after `obs_date` (Section 2)?
- **Q3.** Rebuild the training set with point-in-time statement versions (Section 6)? This changes
  the data the model sees, not the model itself. Impact is small: only 2 of 4,820 annual facts
  have a restated version.
- **Q4 (survivorship, cannot be fixed with current data).** The training universe is the companies
  in today's PSX daily file: none of the 399 training companies has stopped trading, while 105
  symbols in the price files stopped trading before June 2026 (some are rights letters or other
  non-company securities). Their financial pages are not collected, so delisted companies are
  missing. This will be stated as a limitation; results may be optimistic.

## Change log

| Date | Change | Approved by |
|---|---|---|
| 2026-12-03 | Draft written | - |
| 2026-12-05 | Approved with the recommended answers: Q1 12-month lock (obs_date after 2025-05-20), caveat accepted that 2025-26 aggregates were already viewed; Q2 entry at the next day's close; Q3 point-in-time statement versions; Q4 survivorship stated as a limitation | Owner (Aneeqa) |
