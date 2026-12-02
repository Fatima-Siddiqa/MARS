# Technical agent: which model, and on what basis

**Decision:** ship a **Random Forest with calibrated probabilities**
(`python -m scripts.train_technical_model`). Keep logistic regression as the
interpretable baseline, and keep the rule score as the fallback when the artifact is missing.

**Honest one-line description for the report:** a weak signal that beats chance by a small margin.
It has **no demonstrated up-vs-down skill**, and on the 23-stock dataset the "big move" signal seen
on 10 stocks is no longer established. The agent's `confidence` is low by construction.

Dataset (Nov 2026): 23 PSX stocks. The original 10 (HBL, HUBC, OGDC, UBL, PPL, PTCL, SEARL, LUCK,
SYS, ENGROH) have ~10 years (2016-2026, extended to 2026-11-27); 13 were added with ~5 years
(ABL, AKBL, BAFL, EFERT, FFC, INDU, MARI, MCB, MEBL, NESTLE, PAKT, PSO, SAZEW; 2021-11-29..2026-11-27).
The 13 new stocks lose their first ~443 rows to feature warm-up (200-day SMA + 252-observation
z-scores), so they enter the panel from about mid-2023.

---

## 1. The selection basis (declared before looking at the winner)

| # | Criterion | Why it matters |
|---|-----------|----------------|
| 1 | Beats random (paired block-bootstrap CI above 0) | Rules out luck. |
| 2 | Above chance in **most folds and both KSE regimes** | One good year is not a model. |
| 3 | Probabilities no worse than "always predict the historical frequencies" (log-loss / Brier) | The agent publishes probabilities, so they must be honest. |
| 4 | BUY/AVOID calls beat base rates, spread CI excludes 0 | A recommendation must be right more often than chance. |
| 5 | Stable across seeds | Otherwise the choice is a coin flip. |
| 6 | **Beats a trivial baseline ladder** (prior-only, one-feature ATR) | A model must add something a single indicator does not. |
| 7 | Explainable and cheap to deploy | The agent must justify itself and run per request. |

## 2. Scorecard (`scripts.walk_forward_compare`, 23 stocks: 4 yearly folds, test 2022-10-30..2026-10-29, 18,476 out-of-sample rows, 3 seeds, 1,000 block-bootstrap draws)

| Model | Pooled bal. acc. [95% CI] | Beats random | Folds > 0.333 | Seed std | Log-loss vs prior | Previous run (10 stocks) |
|---|---|---|---|---|---|---|
| LSTM (seq=30) | 0.359 [0.334, 0.384] | YES | 4 of 4 | 0.002 | worse | 0.357, rejected |
| **Random Forest** | **0.357** [0.335, 0.381] | YES | 3 of 4 (fold 2 = 0.333) | 0.001 | raw worse; **no diff after calibration** | 0.381, selected |
| ANN (1 hidden layer) | 0.354 [0.330, 0.377] | YES | 4 of 4 | 0.006 | worse | 0.360 |
| Logistic Regression | 0.348 [0.325, 0.368] | **no** | 4 of 4 (fold 2 = 0.334) | n/a | worse, still worse after calibration | 0.371 |
| MLP (deep) | 0.348 [0.325, 0.370] | no | 3 of 4 | 0.005 | worse | 0.355 |
| XGBoost | 0.345 [0.333, 0.358] | YES (barely) | 4 of 4 (three at 0.334-0.336) | 0.000 | worse | 0.343 |

Per-fold balanced accuracy (mean over seeds):

| Model | 2022-23 | 2023-24 | 2024-25 | 2025-26 |
|---|---|---|---|---|
| Random Forest | 0.341 | 0.333 | 0.378 | 0.363 |
| LSTM | 0.388 | 0.353 | 0.349 | 0.378 |
| Logistic Regression | 0.400 | 0.334 | 0.339 | 0.359 |

What the table shows:

* **No model is statistically better than logistic regression** (every "vs LR" CI includes 0).
  All the top models sit within about 0.01 of each other, well inside the noise.
* **Every model's raw probabilities are worse than the prior** (log-loss and Brier). Only the
  calibrated Random Forest gets back to "no different from the prior" (log-loss diff CI
  [-0.006, +0.022], Brier [-0.005, +0.015]). Calibrated logistic regression stays worse.
* **The LSTM is now nominally the best** (it was rejected on 10 stocks). It is not significantly
  better than RF or LR, has no calibrated probabilities in this pipeline, and is harder to explain,
  so it does not displace RF. Report it as a finding: more data helped the sequence model most.
* Accuracy fell for every model relative to the 10-stock run. Two changes happened at once (13 new
  stocks and a test window shifted 4.5 months later, 86% of it in a KSE uptrend), and this run does
  not separate them.

**Why RF is still the choice:** it passes criteria 1 and 5, is the only candidate whose calibrated
probabilities are no worse than the prior (criterion 3), and is cheap to explain by occlusion
(criterion 7). It fails criterion 4 (section 3) and is only at chance in one fold, so the claim
is "RF is the best-supported choice among models that are all weak and within noise of each other",
not "RF is the best model".

## 3. What the model actually predicts (production card, `scripts.train_technical_model`, 18,853 rows)

| Question | 23 stocks: AUC [95% CI] | 10 stocks (previous) |
|---|---|---|
| Can it tell a **big move** (BUY or AVOID class) from a normal one (HOLD)? | 0.517 [0.475, 0.554] | 0.56 [0.53, 0.60] |
| Among big moves, can it tell **up from down**? | 0.497 [0.461, 0.530] | 0.50 [0.46, 0.54] |
| ATR% alone, big-vs-normal | 0.576 | 0.61 |
| Logistic on 2 volatility features, big-vs-normal | 0.535 [0.495, 0.571] | 0.569 |

* **Direction is a coin flip**, as before. BUY calls were right 28.6% of the time vs a 25.8% base
  rate, AVOID calls 26.1% vs 24.8%; the BUY-minus-AVOID spread CI [-0.010, +0.147] includes 0;
  rank IC is -0.048 (t = -1.26).
* **The volatility signal weakened.** On 10 stocks the forest separated big from normal moves
  (AUC 0.56, CI above 0.5). On 23 stocks its CI includes 0.5, while ATR% alone still reaches 0.58.
  The forest is no longer capturing the volatility mean-reversion it found before.
* Balanced accuracy of the shipped argmax stance: **0.361** [0.339, 0.381], skill index **0.042**
  (was 0.385 and 0.077).

## 4. How the agent uses the model

```
16 oriented features -> Random Forest -> raw and calibrated P(AVOID, HOLD, BUY)
stance     = argmax of the raw (class-weighted) probabilities: BUY / HOLD / AVOID
score      = (p_buy - p_avoid) of the raw probabilities / scale, clipped to [-1, 1]
p_big_move = 1 - calibrated p_hold
confidence = model reliability x data quality
             model reliability = overall walk-forward skill index of the argmax stance,
                                 (balanced accuracy - 1/3) / (2/3), all regimes pooled
                                 (regime-neutral: regime weighting is the synthesis agent's job)
             data quality      = history x activity x freshness
```

* **Why not the probability as confidence?** A forest that is 55% sure of HOLD is mostly repeating
  the base rate (~51%). Synthesis is a confidence-weighted average, so an inflated confidence would
  give a weak signal real power. Measured out-of-sample reliability keeps it honest.
* Calibration is fitted on the **12 months before the period being predicted**, never on test data,
  exactly as in the walk-forward evaluation.
* Details of the stance rule and the confidence formula: `docs/technical_agent_reliability.md`.

## 5. Suggested wording for the report

> The technical agent uses a calibrated Random Forest trained on 16 price-derived features from 23
> PSX stocks, selected through expanding-window walk-forward validation (four yearly folds,
> 2022-2026, 18,476 out-of-sample stock-days) against logistic regression, XGBoost, an ANN, an MLP
> and an LSTM. Differences among the top models were within bootstrap noise (balanced accuracy
> 0.345-0.359 against a chance level of 0.333); the forest was chosen because it was the only
> candidate whose calibrated probabilities were no worse than the historical base rates, and for
> its stability and explainability. Out of sample the model beats chance (balanced accuracy 0.361,
> 95% CI 0.339-0.381) but shows no directional skill (AUC 0.50, CI 0.46-0.53). A volatility signal
> found on the original 10 stocks (AUC 0.56) did not hold on the larger universe (0.52, CI
> 0.48-0.55). We therefore treat the agent as a weak input and expose its measured reliability
> (skill index 0.042) as its confidence.

## 6. Limits and next steps

* 23 stocks (13 with 5 years), four test years, one market: treat all numbers as indicative.
* Not yet separated: is the drop from the 10-stock results caused by the new stocks or by the later
  test window? Re-run `walk_forward_compare` on the original 10 only over the same folds to find out.
* The daily score has no direction edge. Options that are honest improvements, not tuning: a
  volatility-targeted label, a longer horizon, cross-sectional ranking, or using ATR% directly for
  `p_big_move`. All need the same walk-forward test before any claim.
* Re-run `python -m scripts.train_technical_model` whenever the price files change; the model card
  (and therefore the confidence) updates with it.
