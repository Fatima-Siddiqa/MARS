# Financial Forensics agent

Owner: Mariam. Code: `backend/app/agents/forensics/`, loader `backend/app/ingestion/statements.py`.
Tests and the adoption rule were fixed before training: see `forensics_preregistration.md`
(with two amendments for a calibration bug and bad source data).

## Pipeline
1. Read quarterly balance sheet, income statement and cash flow (xlsx).
2. Join by publication date: period end + 60 days, or + 120 days at fiscal year end.
3. Trailing-12-month flows, compared with the same quarter a year earlier.
4. Rule flags -> trained-model flags -> audit-text flags.
5. F = sum of severities (models together at most 0.25; total at most 1). Score s = 0.3 - 1.3F.

## Rules and severities (design priors, not tuned)
| Flag | Trigger | Severity |
|---|---|---|
| Beneish M | > -1.78 (half if it disappears once country-wide sales growth is removed) | 0.30 |
| Beneish watch | -2.22 to -1.78 | 0.10 |
| Accruals / assets | >= 5% / >= 10% | 0.10 / 0.20 |
| Cash conversion | CFO below 50% of profit / CFO negative with a profit | 0.15 / 0.25 |
| Receivables, inventory | grow > 20 points faster than sales | 0.10 each |
| Altman Z'' (with 3.25 constant) | 4.15 to 5.85 grey / below 4.15 distress | 0.10 / 0.30 |
| Bank: allowance thinning | allowance/loans down > 15% while loans grow | 0.20 |
| Bank: provision release; loan spike; thin equity | > 2% of profit; > 15%; < 4% of assets | 0.15 each |
| Bank: loan growth; short-term funding; securities gains | > 25%; > 40%; > 25% | 0.10 each |
| Audit text | adverse 0.50, going concern 0.40, qualified 0.35, restatement 0.20, auditor resigned 0.15, emphasis 0.10 | |

Beneish, receivables and inventory severities are halved after a structural break (assets move more
than 20% in a quarter). Gates for synthesis: `metrics.gates.critical_flag`, `altman_distress`.

## Trained models
- **Isolation Forest** (200 trees) on 16 peer-relative ratios (10 for banks).
- **Manipulation classifier**: random forest chosen by company-grouped CV on non-PSX companies
  (logit 0.888, forest 0.924, gradient boosting 0.920). Trained on real statements plus six simulated
  manipulation schemes with balanced entries.
- A company is never in the training set of its own models. Vintages: end 2024, end 2025,
  30 Sep 2026. Percentiles use out-of-fold peer scores.

## Results (final run; labels are simulated)
| PSX non-banks, company held out | Classifier | Isolation Forest | Beneish M | Rules F |
|---|---|---|---|---|
| AUC | 0.796 | 0.661 | 0.601 | 0.614 |
| AUC, trained on foreign companies only | 0.778 | 0.628 | | |
| AUC, scheme never seen in training (mean) | 0.697 | | | |
| Detection at 10% false alarms | 44% | 20% | 21% | 19% |
| Real PSX rows flagged (nominal 5%) | 5.8% | 11.7% | | |
| PSX companies beating both comparators | 8 of 8 | 5 of 8 | | |

- Validation rank IC (Jun 2023 to Dec 2024, 19 dates): rules +0.099 [0.004, 0.190], with models
  +0.099 [0.004, 0.189]. **The models add no return information.** Under the RQ5 return criterion
  they would not be adopted on this evidence; they are adopted only under the detection criterion.
- Real deterioration (9 events in 3 companies; 4 events in 1 PSX company): too few to conclude. The
  classifier's AUC is 0.61 overall with a 90% interval of 0.28 to 0.92.
- For unseen schemes the classifier does not beat the best rule on channel stuffing (0.617 vs
  0.626) or inventory inflation (0.634 vs 0.667).
- The locked Phase B returns (2025 onward) were not read.

## Retrained on 23 PSX companies, 6 Dec 2026
Same code, same pre-registered adoption rules, re-run after statements for 13 more PSX companies were
added (statements to 30 Sep 2026; PSX non-banks held out: 16 instead of 8). The table above is the
pre-registered run and stays as it was; this is a second run on more data, not a replacement.

| PSX non-banks, company held out | Classifier | Isolation Forest | Beneish M | Rules F |
|---|---|---|---|---|
| AUC | 0.827 | 0.667 | 0.651 | 0.635 |
| AUC, trained on foreign companies only | 0.817 | 0.650 | | |
| AUC, scheme never seen in training (mean) | 0.717 | | | |
| Detection at 10% false alarms | 53% | 24% | 24% | 19% |
| Real PSX rows flagged (nominal 5%) | 7.8% | 9.7% | | |
| PSX companies beating both comparators | 15 of 16 | 12 of 16 | | |
| Bootstrap P(better than best comparator) | 1.00 | 0.71 | | |
| **Adopted** | **yes** | **no** (needs P >= 0.9) | | |

- The classifier holds up on twice as many held-out companies (AUC difference vs the best comparator
  +0.14 to +0.20, 90% interval). For unseen schemes it still does not beat the best rule on channel
  stuffing (0.670 vs 0.738), inventory inflation (0.667 vs 0.676) or under-depreciation (0.587 vs 0.598).
- The Isolation Forest no longer passes: its edge over Beneish M is not consistent across the 16
  companies (difference -0.03 to +0.06).
- Effect on the agent: none on scores. Since amendment 4 both simulation-trained models only inform
  (their percentiles are shown; they raise no flags), and only the real-fraud model adds severity.
  The retrain gives the 13 new companies their own held-out percentiles.
- Validation rank IC (Jun 2023 to Dec 2024, 12 dates, 131 company-dates): rules +0.012
  [-0.102, +0.126], with models the same. With 23 companies the rules' small return signal seen on
  10 companies (+0.099) is not confirmed; the agent remains a risk screen, not a return signal.
- Real deterioration: 8 events in 4 companies (3 in 2 PSX companies), still too few to conclude.
- Models: `data/processed/forensics/models.joblib` (6 Dec 2026). The 10-company models and report are
  kept in `data/processed/forensics_backup_2026-12-06_pre23/`.

## Test on real fraud (Bao et al., 2020), 3 Dec 2026
Pre-registered (amendment 3). 27,467 US company-years in 2003-2008, 231 confirmed frauds; models
trained only on earlier years. Full table: `docs/forensics_real_fraud.md`.

| Method | AUC (pooled) | Frauds in top 1% |
|---|---|---|
| Beneish M | 0.561 | 1.3% |
| Our rule severity F | 0.453 | 0.9% |
| Isolation Forest, as shipped | 0.472 | 1.7% |
| Classifier trained on simulated manipulation, as shipped | **0.506** | 2.2% |
| Random forest trained on real labels, our 16 ratios | 0.585 | 4.8% |
| Random forest trained on real labels, 28 raw items | 0.669 | 2.2% |

**Reading:** the simulation-trained classifier, which scored AUC 0.80 on simulated manipulation, is
no better than chance on real fraud. Simulated schemes did not teach it what real fraud looks like.
Beneish M carries a weak real signal (0.56). A model trained on real labels does better (0.59-0.67).
The raw-item model uses dollar amounts, so it cannot be applied to PKR statements; the 16-ratio model
can, but has not been tested on PSX. Recommendation: the simulation-trained models should not add
severity to the score; this needs the supervisor's decision.

### Why rule severity F is below chance on real fraud (checked 6 Dec 2026)
Per-rule fire rates on the 2003-2008 test years (30,602 company-years, 237 frauds):

| Rule | Fires on frauds | Fires on others | Ratio |
|---|---|---|---|
| altman_distress | 20.3% | 38.6% | 0.52 |
| altman_grey | 13.1% | 16.2% | 0.81 |
| accruals / accruals_high | 5.5% / 8.0% | 5.0% / 7.0% | 1.09 / 1.15 |
| beneish / beneish_watch | 17.3% / 16.0% | 15.0% / 12.1% | 1.16 / 1.33 |
| receivables / inventory | 22.4% / 13.5% | 19.3% / 11.4% | 1.16 / 1.19 |
| cash_conversion / cash_negative | 3.8% / 8.9% | 3.0% / 4.7% | 1.25 / 1.88 |

Every manipulation rule points the right way; Altman does not. Z'' measures bankruptcy risk, and
the frauds here are mostly large, healthy-looking firms (median total assets 673 vs 155). F without
altman_distress: AUC 0.523 (with it 0.451). Planned for FYP-2: keep Altman distress as the separate
synthesis gate (`metrics.gates.altman_distress`) and remove it from the manipulation severity F.

## Model trained on real fraud labels (amendment 4), 3 Dec 2026
Chosen on 2003-2008 (logistic regression 0.689, gradient boosting 0.646, random forest 0.626), then
tested **once** on 2009-2012 (16,409 US company-years, 89 frauds):

| | Real-fraud model | Beneish M |
|---|---|---|
| AUC | **0.703** | 0.538 |
| Better in | 4 of 4 years | |
| Bootstrap probability, 90% interval of the difference | 0.999, +0.085 to +0.241 | |

Passed the pre-registered rule, so it is **used for PSX**: it adds severity when a statement scores
above the 95th percentile of the other PSX companies' statements (cap 0.25 for all models together).
Its largest weights: soft assets (+0.78 per robust-z unit, as in Dechow et al., 2011), retained
earnings / assets (+0.24), relative sales growth (+0.23). The agent shows which ratios pushed each
score up. Neither model caught a fraud in its top 1% of 2009-2012 scores (89 frauds among 16,409),
so it is a ranking aid, not a detector.

The Isolation Forest and the simulation-trained classifier now only inform (amendment 4).

**PSX caveat:** OGDC is flagged (96th percentile) mainly because of soft assets, i.e. very large
receivables. In Pakistan's energy chain these come from circular debt, not manipulation; the agent
already warns about this. Its PSX accuracy cannot be measured without PSX fraud labels.

## Data quality (the `confidence` field)
The `confidence` field holds the data quality q from methodology 4.4, not the chance that the verdict
is right. q is the product of six factors:

| Factor | Value |
|---|---|
| Coverage | share of the needed ratios available |
| Freshness | max(0, 1 - age / 540 days) ** 0.5, the timeliness form of Ballou, Wang, Pazer & Tayi (1998) |
| Structural break (non-banks) | 0.7 |
| One blank quarter filled in | 0.85 |
| No audit report on file | 0.9 |
| Bank | 0.8 |

The dimensions follow Wang & Strong (1996) and Pipino, Lee & Wang (2002). The values are design
priors. `docs/forensics_quality_sensitivity.md` moves each one down and up: no change moves any
company-month across the synthesis thresholds (0.2 and 0.3), and the order of companies by q stays
similar (rank correlation 0.87 to 1.00).

## Run
```
cd backend
python -m scripts.forensics_train        # about 30 min; writes data/processed/forensics/
uvicorn app.main:app --reload            # GET /agents/forensics/{ticker}?as_of=YYYY-MM-DD
```
Restart the backend after training. Without trained files the agent runs on rules only.

## Known limits
- No labelled fraud cases; 10 PSX companies, 2 of them banks; statements end 31 Mar 2026.
  The trained models and the pre-registered evaluation use these 10.
- Dec 2026: statements for 13 more PSX companies were added (ABL, AKBL, BAFL, MCB, MEBL,
  EFERT, FFC, INDU, MARI, NESTLE, PAKT, PSO, SAZEW; to 30 Sep 2026). The models were retrained on
  all 23 on 6 Dec 2026 (see "Retrained on 23 PSX companies").
- History is as restated by the provider, not as first reported.
- No annual reports are on file, so audit-text checks have not run on real documents.
