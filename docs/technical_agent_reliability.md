# Technical agent: rules vs trained model, stance rule, confidence, reference date

Owner: Fatima. Evidence script: `python -m scripts.rule_vs_model_walkforward` (run from `backend/`).
Model card: `python -m scripts.train_technical_model`. All numbers below are pooled out-of-sample over
4 yearly walk-forward test blocks (2022-10-31..2026-10-29, 18,853 stock-days, 23 PSX stocks), with
95% moving-block bootstrap CIs (500 draws, 20-date blocks). Nothing is tuned on a test block.
Previous figures (10 stocks, 9,804 stock-days, test 2022-06..2026-06) are shown for comparison.

## 1. Question: rule-based or trained model?

Target: 20-trading-day excess return vs KSE-100 / trailing volatility, AVOID < -0.5 < HOLD < +0.5 < BUY.
Chance balanced accuracy = 0.333. Base rates: AVOID 24%, HOLD 51%, BUY 25%.

| Contender | Balanced acc. of calls (CI) | Directional edge (CI) | 10 stocks: bal. acc. |
|---|---|---|---|
| **RF argmax (shipped)** | **0.361 (0.339-0.381)** | 0.015 (-0.019-0.044) | 0.385 |
| Rule argmax (class-balanced logistic on rule score) | 0.352 (0.330-0.372) | 0.011 (-0.024-0.040) | 0.330 |
| Rule fixed +-0.20 (old fallback) | 0.348 (0.327-0.368) | -0.005 (-0.073-0.070) | 0.340 |
| Rule + calibrated thresholds | 0.337 (0.314-0.357) | 0.034 (-0.022-0.080) | 0.321 |
| Random score | 0.331 (0.325-0.338) | 0.001 (-0.017-0.017) | 0.338 |
| RF old threshold rule (calibrated score, 30% coverage) | 0.323 (0.311-0.337) | **-0.054 (-0.102 to -0.006)** | 0.323 |

Directional edge = P(called class) - P(opposite class), averaged over BUY and AVOID calls. It is
zero for a signal that only spots big moves in either direction.

Paired differences (same resamples):
* RF argmax - Rule argmax: balanced acc. +0.008 (-0.017 to +0.038), directional edge +0.004
  (-0.035 to +0.050). **No difference.** On 10 stocks the RF was better (+0.055, CI above 0);
  that advantage did not survive the larger universe.
* RF threshold rule - Rule thresholds: the rule is better on direction (direction AUC -0.066,
  CI -0.107 to -0.019); the RF is better on big-move AUC (+0.046, CI 0.019 to 0.075). Neither
  matters for the shipped agent, which uses the argmax.

Probabilities (calibrated):

| | Brier (prior-only 0.631) | Diff vs prior (CI) | Big-move AUC (CI) | 10 stocks: big-move AUC |
|---|---|---|---|---|
| RF calibrated | 0.636 | -0.005 to +0.017 (no diff) | 0.517 (0.475-0.554) | 0.564 |
| Rule calibrated | 0.640 | -0.002 to +0.019 (no diff) | 0.469 (0.440-0.500) | 0.485 |
| Logistic on 2 volatility features | 0.629 | -0.008 to +0.002 (no diff) | 0.535 (0.495-0.571) | 0.569 |
| ATR% alone | - | - | 0.576 | 0.610 |

RF vs the 2-feature volatility logistic: no difference on Brier, log-loss or big-move AUC.

**Decision.** Keep the trained model (Random Forest) and its class prediction as the stance, but
state plainly that on 23 stocks it is **not distinguishable from the rule-based argmax**: both beat
chance by a small margin and neither has a directional edge. The RF is kept because its calibrated
probabilities are no worse than the prior and the confidence is measured on exactly this decision.
Keep the four rule families as the explanation layer (what drives the reading), not as the
decision. A 2-feature volatility logistic regression matches the RF's probabilities and is the
simplest candidate for `p_big_move` in a later iteration.

## 2. Why the stance rule changed (unchanged conclusion)

The skill index in the model card is measured on the RF's argmax class prediction. The agent used
to issue its stance from a different rule (threshold on the calibrated score at 30% coverage). That
rule has **no** out-of-sample skill: balanced acc. 0.323 (below chance) on both datasets, and on 23
stocks a significantly *negative* directional edge. The stance and the confidence would describe
two different decisions. The stance *is* the argmax, so confidence measures the decision the user
sees. The old rule is still evaluated and written to the card as `calls_threshold_rule`.

Note for readers: the RF is trained with balanced class weights, so its argmax names BUY / AVOID
more often (65% of days) than the calibrated odds suggest. The calibrated probabilities remain the
better guide to how likely each outcome is; the stance is the model's class call.

## 3. Confidence

```
confidence = reliability [x conviction factor, once established] x data quality
reliability  = overall skill index of the shipped stance, (balanced acc. - 1/3) / (2/3),
               measured walk-forward over ALL regimes pooled (currently 0.042)
data quality = history (n/252, max 1) x activity (1 - no-trade share, 20d) x freshness
freshness    = 1.0 (<=3 business days old) | 0.5 (<=10) | 0.2 (older)
```

**The confidence is regime-neutral (changed Dec 2026).** MARS weights agents by market regime in
the synthesis agent. If the technical agent also scaled its confidence by its skill in the current
regime, the regime would count twice, and with two different regime definitions (this agent's
KSE-100 trend vs the team's PKR / inflation / SBP regimes). So the confidence answers only "how
reliable is this agent, measured out of sample, and how good is today's input data?"; the regime
question is answered once, by the synthesis agent.

* The skill per regime is still measured and returned for context, never used in the number:
  `confidence_parts.regime_skill` = {value, n, used_in_confidence: false}, and the full table in
  `metrics.reliability.reliability.by_regime`. The synthesis agent may use it as evidence when it
  sets its own regime weights. It is shrunk towards the overall value by n / (n + 1000):

  | Regime (KSE-100 vs 200d SMA) | n | Skill | Shrunk (reported) | 10 stocks: shrunk |
  |---|---|---|---|---|
  | Downtrend | 2,675 | 0.055 | 0.051 | 0.089 |
  | Uptrend | 16,178 | 0.040 | 0.040 | 0.073 |
  | Overall | 18,853 | 0.042 | - | 0.077 |

* Conviction (top minus second raw probability, split at the calibration-block median) is
  computed: strong calls 0.053, weak 0.034, difference CI -0.028 to +0.059, so **not
  established** (as on 10 stocks). It is reported (`confidence_parts.conviction`) but does not
  change the number. The training script re-tests it on every retrain and the agent uses it
  automatically once the CI is above zero.
* The regime definition lives in `app/agents/technical/regime.py`. It now only labels the
  context shown to the user and the per-regime evaluation tables.
* Literature basis for each part: track-record reliability (Bates & Granger 1969; AdaBoost-style
  accuracy weights), small-sample shrinkage n / (n + k) (Buhlmann credibility, 1967), and
  multiplicative discounting for unreliable inputs (Shafer 1976). Regime-dependent weighting of
  sources (Elliott & Timmermann 2005) belongs to the synthesis agent.

**Why it is low, and why that is correct.** 1.0 would mean perfect prediction; 0 means guessing.
Technical-only forecasts of 20-day relative returns sit near the bottom of that scale. Adding 13
stocks narrowed the confidence intervals but lowered the measured skill (0.077 -> 0.042): more data
gave a more precise, and smaller, estimate. The synthesis agent should normalise agent weights
(w_i / sum w), so what matters is that all agents report reliability on the same out-of-sample
scale. Legitimate ways to raise it are more skill (other horizons, volume / sector-relative
features, regime as an input), each validated with this same walk-forward protocol.

## 3b. 90% range (conformal prediction, added Dec 2026)

The confidence above is a track-record weight for the synthesis agent and is low by construction.
Users also get an uncertainty statement whose stated level is checked: a **90% range for the
20-trading-day return relative to the KSE-100** (`metrics.model.range_90`, fact M4, shown under the
confidence bar and in the reliability panel). Code: `app/agents/technical/conformal.py`.

```
target         z = 20-day excess return / (60-day daily vol x sqrt(20))      (the model's label)
centre         m = calibrated P(class) x mean z of that class in the calibration block
score          s = |z - m| on the 12-month calibration block (the probability calibrator's block)
half-width     q = ceil((n+1)(1-0.10))/n quantile of s                         (split conformal)
range (%)      [m - q, m + q] x today's 20-day volatility x 100
```

**Volatility groups (Mondrian conformal, Vovk 2012).** With one width for all rows, scaling by
volatility left calm stocks under-covered and volatile ones over-covered. The half-width q is now
fitted separately in 4 groups (quartiles of 20-day volatility in the calibration block), and the
user sees **this stock's own back-tested coverage**, not the pooled figure.

Walk-forward check (same 4 folds, 18,853 stock-days; nothing fitted on test data):

| | One width (before) | Volatility groups (shipped) |
|---|---|---|
| Coverage, all stocks | 90.3% | **90.7%** (95% CI 88.3% - 93.0%) |
| Calmest quarter of rows | 84.2% | 91.6% |
| 2nd / 3rd quarter | 90.1% / 91.2% | 89.8% / 90.6% |
| Most volatile quarter | 95.1% | 90.6% |
| Coverage per test year | | 81.1%, 89.0%, 90.8%, 96.1% |
| Median width | 28.7 pts | 29.5 pts |

Per stock (shown on the bar as "Range accuracy"), groups fitted: from PTCL 79.4%, NESTLE 81.5%,
SAZEW 82.6% to MEBL 95.7%, BAFL and MCB 98.7%; HBL 90.5%. The groups fixed the volatility pattern
but not every stock: some stocks have fatter or thinner tails than their volatility suggests.
That is why the bar shows each stock's own figure. Each per-stock figure rests on 400-1,000
overlapping 20-day windows (about 12-50 independent months), so differences of a few points
between stocks are within noise.

Reading: the stated 90% is true on average and within every volatility group, so it can be shown
to users without inflating anything. The ranges are wide and the model barely narrows them versus no
model, which is the same finding as the skill index in another form. Coverage varies by year
(81.1% in 2022-23), because the data are not exchangeable (overlapping 20-day labels, changing
volatility); adaptive conformal inference (Gibbs & Candes 2021) is the documented next step if
per-year coverage must be tighter. References: Vovk, Gammerman & Shafer 2005; Vovk 2012
(conditional validity, Mondrian conformal); Angelopoulos & Bates 2021; Gibbs & Candes 2021.

Note: the stance is the raw argmax, while the range centre uses the calibrated probabilities, so a
BUY stance can come with a centre slightly below 0 (e.g. HBL in Dec 2026: centre -0.3%). This is the same
raw-vs-calibrated difference described in section 2.

## 4. Reference ("as of") date

`TECHNICAL_REFERENCE_DATE` (env / `.env`) is used when a request gives no `as_of`:

| Value | Meaning |
|---|---|
| `data_end` (default) | latest price date across the stock files = dataset snapshot |
| `today` | real current date (live data) |
| `per_stock` | each stock at its own last date (never stale; demos) |
| `YYYY-MM-DD` | fixed date |

An explicit `?as_of=` always wins. `TECHNICAL_DEMO_MODE=true` still works and means `per_stock`.

Dataset check (30 Nov 2026): all 23 stock files end 2026-11-27 and the KSE-100 file ends
2026-11-25. With `data_end` (2026-11-27) every stock is fresh (freshness 1.0). The last ~20 trading
days have no label yet (the target needs 20 days ahead), so the newest test block ends 2026-10-29.
