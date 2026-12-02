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
