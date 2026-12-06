# Forensics agent: pre-registration

Written before any model was trained or any result was seen. Owner: Mariam.

## Data
- Supplied quarterly statements, 40 companies (10 each in Pakistan, India, Malaysia, USA).
- Usable from period end + 60 days (interim) or + 120 days (fiscal year end). 60 days for every
  quarter, as in methodology 4.2, would be look-ahead for audited year-end accounts.
- No labelled fraud cases exist in the data. Labels below are **simulated manipulations**.

## Models
1. **Rules (reference):** Beneish M, accruals, cash conversion, working-capital drift, Altman Z''
   (non-banks); provisioning, loan growth, window dressing, leverage and securities gains (banks).
2. **Isolation Forest** on peer-relative ratios, unsupervised, separate for banks and non-banks.
   A company is never in the training set of the model that scores it.
3. **Supervised manipulation classifier** (non-banks). Positives are real statements changed with
   balanced double entries by six schemes: fictitious credit sales, channel stuffing, expense
   capitalisation, inventory overstatement, under-depreciation, hidden expenses/payables. Size is
   drawn uniformly from 2% to 15% of sales (under-depreciation: 30% to 80% of depreciation).
   Candidates: L2 logistic regression, random forest, gradient-boosted trees. The candidate is
   chosen by company-grouped cross-validated AUC on **non-Pakistani companies only**.

## Tests
- **T1 leave-one-PSX-company-out:** train on all other companies, test on the held-out one.
- **T2 cross-market transfer:** train on India, Malaysia and USA only, test on Pakistan.
- **T3 unseen scheme:** as T1, but the tested scheme is also removed from training.
- Rule comparators: Beneish M (continuous) and the rule-based severity F_rule.
- AUC differences use a company-cluster bootstrap (2,000 draws).

## Adoption rule (fixed in advance)
A model contributes to the score only if, on PSX companies:
1. T1 AUC is higher than **both** comparators for at least 5 of the 8 non-bank PSX companies, and
2. the bootstrap probability that its AUC exceeds the better comparator is at least 0.90, and
3. for the classifier, the mean T3 (unseen scheme) AUC also exceeds the better comparator.

A model that fails is still shown as information but adds **zero** severity. Because the labels are
simulated, adopted models together can add at most 0.25 severity, so a model alone can never make
the agent Bearish (0.3 - 1.3 x 0.25 = -0.025).

The bank Isolation Forest cannot be tested on two PSX banks and is **not adopted**.

## Return check (RQ5)
Rank IC against 20-day excess return is reported on the validation window only (Jun 2023 to
Dec 2024). The locked Phase B test (Jan 2025 to 31 Aug 2026) is **not** read. No parameter is
tuned on returns.

## Real-outcome check
Do the scores rank later accounting deterioration (trailing net income falls by more than half or
turns negative within the next four quarters)? Reported, not used for tuning or adoption.

## Design priors (not tuned)
Flag severities, thresholds, winsorising limits, and s = 0.3 - 1.3F from methodology 4.3.

## Amendment 1 (after the first run)
The first run compared a company's model score with the **in-sample** scores of the training
companies. That flagged 40% of real PSX statements at the "95th percentile" (classifier; 18% for
the Isolation Forest). The reference is now **out-of-fold by company** for both models. Models,
features, schemes, thresholds and the adoption rule are unchanged, and the adoption tests use raw
scores, which this does not affect. The fix was made after seeing first-run results, including the
validation rank IC (rules +0.102, with models +0.129); the percentile-based numbers from that run
are superseded.

## Amendment 2 (after the second run): data errors
Inspecting SEARL's live result showed that its cash-flow depreciation is negative in fiscal Q4 2024
and Q4 2025 (-654m and -714m), which is impossible; PPL (Q3 2024) and PTCL (Q4 2022) have the same
fault. These quarters are derived as year minus nine months and break after a reclassification.
Depreciation now comes from the income statement ("D&A For EBITDA") where it covers the company, and
negative depreciation and positive quarterly capex are blanked. The sweep covered all 40 companies
and the rule is applied to all of them. Everything is retrained; the adoption rule is unchanged.
Second-run numbers, superseded: classifier AUC 0.801, Isolation Forest AUC 0.672, validation rank IC
rules +0.102, with models +0.107.

## Amendment 3 (3 Dec 2026, before any run): test on real fraud labels
Data: Bao, Ke, Li, Yu & Zhang (2020), *Journal of Accounting Research* 58(1), public file
`data_FraudDetection_JAR2020.csv`: 146,045 US company-years (fiscal 1990-2014), 964 labelled fraud
(SEC enforcement releases). Kept in `data/raw/fraud_bao2020/`, not committed.

Mapping to our fields: sale, cogs, rect, invt, act, che, ppegt, ivao, at, ap, lct, lt, dltt, re, ceq,
dp, ni, xint; EBIT = ratio x assets. The file has no operating cash flow and no SG&A, so accruals use
the original balance-sheet form of Beneish (1999): change in (current assets - cash) minus change in
(current liabilities - current debt - taxes payable) minus depreciation; cash flow = net income -
accruals; the SG&A index is set to neutral.

Design (following Bao et al. 2020): test years 2003-2008; for test year t, train on years up to t-2
(the two-year gap allows for frauds revealed later); training fraud labels that belong to a fraud
case also present in the test year (same `p_aaer`) are set to 0 (serial-fraud rule).

Scores compared on identical test rows: Beneish M; rule severity F_rule (rules that need cash flow
from operations use the balance-sheet version); the simulation-trained classifier exactly as shipped
(trained on the 4-country panel, never on US fraud labels); the Isolation Forest as shipped; and a
random forest trained on the real labels with our 16 features. Metric: AUC per test year and pooled,
and recall in the top 1% of scores; plain accuracy is reported only to show why it misleads.

Decision: this run is a report, not an adoption test. The PSX agent changes only if the supervisor
decides so after seeing it, because US fraud labels may not transfer to PSX.

## Amendment 4 (3 Dec 2026, after the real-fraud test, before any of the runs below)
Finding that triggers it: on real US fraud (amendment 3) the simulation-trained classifier scored AUC
0.506 and the Isolation Forest 0.472, i.e. chance level, while a random forest trained on real labels
scored 0.585 to 0.669.

1. **Both simulation/unsupervised models stop adding severity** to the PSX score (shown as information
   only). This is a conservative change: it can only remove flags. To be confirmed by the supervisor.
2. **New candidate: a model trained on real fraud labels**, using only scale-free ratios that can be
   computed from both the US data and PSX statements: dsri, gmi, aqi, sgi_rel, depi, lvgi, tata, wc_acc,
   ar_gap, inv_gap, ap_gap, d_soft, d_roa, d_cfo, plus soft_assets, reoa, ebit_ta, roa, dch_rec,
   dch_inv, ch_cs (definitions in `real_fraud.py`). Raw dollar amounts are excluded because they cannot
   be applied to PKR statements.
3. **Model choice on 2003-2008 only** (already seen): logistic regression, random forest, gradient-
   boosted trees; pick the highest mean AUC over those years (train on years up to t-2).
4. **Final test once on 2009-2012**, never used before (2013-2014 have too few detected frauds). Same
   gap and serial-fraud rules. Compared with Beneish M on identical rows.
5. **Adoption for PSX** if, on 2009-2012, its pooled AUC beats Beneish M with a firm-cluster bootstrap
   probability of at least 0.90 **and** it beats Beneish in at least 3 of the 4 years. If adopted, it is
   refit on all years up to 2012 and its PSX flags use the same 95th-percentile rule and the 0.25 cap,
   with percentiles taken against the other PSX companies' statements. Its PSX accuracy cannot be
   measured (no PSX fraud labels); this is reported as a limitation.
