# Sentiment agent: completion results (December 2026)

Plan and decision rules: `docs/sentiment_completion_plan.md`. They were fixed before any result
below was produced. Every run is in `experiments_log.csv`. The numbers are copied from the JSON
files in this folder: `insample.json`, `scorer_comparison.json` and `holdout.json`.

## 1. Which tone scorer: FinBERT+LoRA (S1) or the target-aware LLM (S2)

The test set is the 150-headline human gold set. S1 is the production FinBERT with the PSX LoRA
adapter. S2 is `openai/gpt-oss-120b`, given the Lopez-Lira & Tang question ("good or bad for
the stock price of {company} in the short term?"). S3 is S2 with the company names masked.

| Scorer | n | Accuracy | Macro-F1 |
|---|---|---|---|
| S1 FinBERT+LoRA | 150 | 0.787 | 0.795 |
| S2 LLM, target-aware | 150 | 0.727 | 0.735 |
| S3 LLM, names masked | 150 | 0.700 | 0.695 |

- **S2 vs S1.** The bootstrap 95% interval of the macro-F1 difference S2 − S1 is
  [−0.141, +0.020], from 2,000 resamples with seed 0. It includes zero.
- **The rule.** S2 replaces S1 only if the lower bound is above zero. It is not, so
  **S1 stays the production scorer.**
- **S3 vs S1.** The interval is [−0.195, −0.014].
- **S2 vs S3 agreement.** S2 and S3 give the same label on 89% of headlines.
- **Invalid answers.** There were none.

**Results by period.** The split is the LLM's training cutoff, June 2024.

| Headline date | n | S1 macro-F1 | S2 macro-F1 | S3 macro-F1 |
|---|---|---|---|---|
| Before July 2024 (inside the LLM's training window) | 47 | 0.791 | 0.798 | 0.647 |
| July 2024 on (after the cutoff) | 103 | 0.790 | 0.670 | 0.691 |

- **Where S2 does well.** S2 only matches S1 on news that falls inside its training window.
  That is the look-ahead pattern described by Sarkar & Vafa (2025) and He et al. (2025).
- **What S2 gets wrong.** Its main error is calling neutral headlines positive: 33 of the 64
  neutral headlines.
- **What S1 gets wrong.** Its main error is calling positive headlines neutral: 18 of the 50
  positive headlines.

**Caveat.** The gold set was also the test set used when the LoRA adapter was chosen. That may
favour S1 slightly. The size of S2's shortfall after the cutoff suggests the conclusion would
not change.

## 2. How the stock signal is aggregated: z-score (A0) or raw tone (A1)

This was decided in-sample only: FinBERT+LoRA scores, the 10 tracked companies, 2021–2023,
7,376 stock-days and 739 trading days. The target is the next-day trade return: open(d+1) to
close(d+h), with the universe average subtracted. Values are the mean daily rank IC, with the
Newey-West t in brackets.

| Aggregation | 1-day IC | 5-day IC |
|---|---|---|
| A0 z-score (previous production) | 0.0108 (t 0.88) | −0.0241 (t −1.12) |
| A1 raw tone | 0.0251 (t 2.04) | 0.0034 (t 0.15) |

The rule is: pick the higher in-sample 1-day IC. **Raw tone was chosen.**

## 3. Hold-out B: run once, 2026-10-08 to 2026-11-27

This period was not used for any choice. It has 36 scored trading days (the last day with a
5-day return is 2026-11-27) and the 10 companies: 360 stock-days, 329 of them with news in the
window. Returns are official PSX daily opens and closes. A window with a one-day move above 40%
is dropped as a corporate action.

| Version | 1-day IC | 5-day IC |
|---|---|---|
| Previous production (FinBERT, z-score) | 0.031 (t 0.55) | −0.051 (t −0.90) |
| **New production (FinBERT, raw tone)** | 0.034 (t 0.61) | −0.057 (t −1.10) |

**States, 1-day.** The base rate of an above-average stock is 50.8%.

| Version | Bullish: n, hit rate, mean excess | Bearish: n, hit rate, mean excess |
|---|---|---|
| Previous production | 71, 45.1%, −24 bp | 58, 48.3%, −1 bp |
| New production | 128, 49.2%, −4.5 bp | 10, 30.0%, +12 bp |

### What this shows

- **No hold-out evidence that the signal predicts returns.** Both versions have a small
  positive 1-day IC and a negative 5-day IC, and none of these is statistically significant.
- **Low power.** Seven weeks across 10 stocks cannot confirm or reject an IC of about 0.02–0.03,
  which is the size of the in-sample effect.
- **Raw tone vs z-score.** Raw tone is not worse than z-score on the hold-out, and it is
  slightly better on the 1-day IC, but the gap is well within noise.
- **States lean bullish under raw tone.** Most news tone is positive, so raw tone gives 128
  Bullish states against 10 Bearish. The Bullish states did no better than the base rate.
- **What the agent should claim.** It reports what the news says, together with its quality and
  freshness. It should not present the state as a return forecast.
- **No tuning on the hold-out.** These results were not used to change the state threshold or
  anything else. Doing so would use up the hold-out.

## 3b. Retraining the adapter on the filtered labels

The rule was fixed beforehand (plan change log). The candidate `data/models/ft_filtered` uses the same
script, base model, settings and seed as `ft1`, but is trained on `train_mix.csv`: the LLM
labels minus the 111 that the cross-fit filter flagged (867 train / 152
validation). Both adapters scored the same 150 gold headlines (`training/scripts/compare_adapters.py`,
output `adapter_comparison.json`).

| Adapter | Accuracy | Macro-F1 | F1 positive / negative / neutral |
|---|---|---|---|
| `ft1` (production, unfiltered labels) | 0.787 | 0.795 | 0.719 / 0.892 / 0.774 |
| `ft_filtered` (filtered labels) | 0.760 | 0.770 | 0.674 / 0.892 / 0.745 |

- **Difference:** the 95% interval of macro-F1(filtered − ft1) is [−0.070, +0.019]. It
  includes zero, so by the rule **`ft1` stays in production**. The two adapters give the same
  label on 92% of headlines.
- **Against plain FinBERT:** the filtered adapter is still clearly better (0.770 vs 0.670;
  interval of the gain [+0.025, +0.175]).
- **Reading:** removing the flagged LLM labels did not help. The filter removes some useful
  examples along with the noisy ones, and with only ~1,000 labels that costs more than it
  gains. Better labels (human, more negatives) are more likely to help than filtering.

## 4. Not run

- **Test A (2024-07 to 2026-10-07): return IC of S1 vs S2.** Not run. It was report-only (it
  could not change the scorer, which the gold-set rule had already decided) and needs LLM labels
  for about 2,190 company-article pairs. The Groq free tier allows about 1,000 requests a day, so
  this takes 2-3 days; labelling was stopped at 80 pairs because of the project deadline. To run
  it later:
  1. `python -m app.agents.sentiment.newsagent.llm_scorer --since 2024-07-01` (resumes; repeat
     daily until nothing is pending).
  2. `python -m app.agents.sentiment.newsagent.completion_eval testA --aggregation raw_tone`.
- **LLM labels for hold-out news.** There are none (0 of 216 pairs). The LLM scorer is not in
  production, so the daily pipeline skips it.

## 5. Production configuration that results

`newsagent/config.py`: `tone_source="finbert"`, `aggregation="raw_tone"`. Everything else is
unchanged: half-life 3 days, window 14 days, shrinkage k = 3, state threshold 0.20, minimum
quality 0.30 for a state, and the 11:00 UTC decision cutoff.
