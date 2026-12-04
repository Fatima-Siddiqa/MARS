# Fundamentals agent: calibrated confidence

Status: 3 December 2026. Owner: Aneeqa. Code: `backend/app/agents/fundamentals/valuation/confidence.py`.
Rebuild: `python -m app.agents.fundamentals.valuation.confidence` (also runs daily in
`app.agents.fundamentals.pipeline`). Report: `data/processed/fundamentals/models/confidence_report.md`.

## Why it changed

The old confidence multiplied hand-set factors (ratio coverage × model fit × evidence × peers ×
margin). The model-fit factor alone capped it near 0.55, and the number did not mean
"x% of such calls were right", so it could be neither checked nor trusted. The new
confidence is a measured frequency.

## Method

The rules below were fixed before looking at the validation results.

1. **Track record (calibration).** For a live call, take the *k* out-of-sample company-years
   (walk-forward predictions from `train.py`, made by a model that never saw that year) that
   share the stock's model-agreement status and have the closest valuation gap. Confidence =
   the share of them where the stated call turned out right over the next 126 trading days
   (about 6 months), with a 95% Wilson interval:
   - BUY right: excess return over the PSX market > 0
   - AVOID right: excess return < 0
   - HOLD right: |excess return| < 18.4% (the median absolute 6-month excess, so chance = 50%)
2. **Valuation uncertainty from model agreement.** The sector-P/E baseline, ridge and gradient
   boosting models each give a fair value. If they put the price on different sides of fair
   value, the valuation is uncertain.
3. **Abstention.** BUY / AVOID is issued only if the models agree and the one-sided 95% Wilson
   lower bound of the track record is above the chance rate for that direction. Otherwise the
   call is HOLD and the withheld signal and the reason are shown.
4. **Neighbourhood size *k* chosen from the data.** Candidates 30, 45, 60, 90, 120, 180. For
   each, the track record of year Y is built from earlier years only and its stated confidence is
   scored against what happened (Brier score); the lowest score wins. It is re-chosen at every
   daily rebuild, so it adapts as history grows. On 3 Dec 2026 the data chose **k = 180** (Brier
   0.249 vs 0.253 for 60 and 0.260 for 30): hit rates change little with the gap, so wider,
   larger samples predict outcomes better than narrow ones. 180 is the largest size the history
   allows (each scored year needs 2k earlier cases).
5. **A separate neighbourhood for BUY / AVOID signals.** *k* above is chosen over all calls,
   and most calls are HOLD, which favours wide neighbourhoods. Wide neighbourhoods blur the
   tails, where the signal lives: among agreeing-model cases, stocks priced more than 63% above
   fair value underperformed 67% of the time (n = 58), but those 33–50% above only 53% (n = 57,
   chance 54%). So a BUY / AVOID signal is judged on its own *k_signal* nearest cases, chosen
   (candidates 20–180) by the Brier score of the estimated hit rate against whether past
   directional signals came true, earlier years only. On 3 Dec 2026 the data chose
   **k_signal = 90** (Brier 0.257 vs 0.259 for 60 and 0.262 for 30). The HOLD record keeps *k*.
6. **Validation.** Walk-forward: the track record used for year Y contains only earlier years,
   and *k* and *k_signal* for year Y are themselves chosen only from years before Y (nested;
   for 2025 only 2024 exists, so both fall back to 60 and the 2026 test is the first that
   exercises the selection).

The agent's `score` keeps the valuation-gap formula and is 0 when a signal is withheld.
P(outperform) from the neighbours did not beat the base rate in validation (Brier 0.256 vs
0.249), so it is reported but not used as the score.

## Literature (peer-reviewed, 2026)

| Element | Paper |
|---|---|
| Valuation uncertainty as the spread of alternative intrinsic-value estimates (here: three models) | Golubov, A. & Konstantinidi, T. (2026). An accounting-based measure of valuation uncertainty. *The Accounting Review* 101(4), 231–261. doi:10.2308/tar-2023-0399. Free accepted manuscript: City Research Online, eprint 36883 |
| Confidence must be checked for calibration, also conditionally (by group / year), not only on average | Allen, S., Burnello, J. & Ziegel, J. (2026). Assessing the conditional calibration of interval forecasts using decompositions of the interval score. *International Journal of Forecasting* |
| Acting on the predicted distribution of returns rather than a point forecast | Baruník, J., Hronec, M. & Tobek, O. (2026). Forecasting stock return distributions around the globe with quantile neural networks. *International Journal of Forecasting* 42(4), 1298–1313 |
| Reject option (abstain when the evidence is weak) | Chow, C. K. (1970). On optimum recognition error and reject tradeoff. *IEEE Transactions on Information Theory* 16(1) (foundational; no 2026 source) |

## Evidence

845 out-of-sample company-years (2024–2026) with a full 6-month forward window.

Does the valuation gap predict 6-month excess returns? (Spearman IC)

| Cases | n | IC | p |
|---|---|---|---|
| All | 845 | +0.100 | 0.004 |
| Models agree | 458 | **+0.178** | <0.001 |
| Models disagree | 387 | −0.017 | 0.742 |

When the three models disagree, the gap carries no information, which supports withholding
calls in that case.

Walk-forward validation (test years 2025 and 2026, 483 calls):

| | Result |
|---|---|
| Mean stated confidence vs actually right | 52.6% vs **59.8%** (cautious, not overstated) |
| Issued AVOID | 37 calls, **65% right** (chance 56%); 41 calls / 61% with a single *k* |
| Issued BUY | 34 calls, 47% right (chance 44%): no reliable edge in 2025–26 |
| HOLD | 411 calls, 61% right (chance 50%) |
| Withheld signals | 199, would have been right 50% (48% where models agree): abstaining lost nothing |
| By year | 2025: 53% stated / 57% right; 2026: 51% / 69% |

Reliability by confidence bin is not monotone (60–70% bin: 57% right, n = 82), which is
expected with one to two years of history; it should be re-checked as the track record grows.

## Current outputs (3 Dec 2026, prices of 2 Dec)

Whole PSX universe (354 companies): **14 BUY, 9 AVOID**, the rest HOLD (before the separate
signal neighbourhood: 4 BUY, 0 AVOID). AVOIDs are issued only for stocks priced 82–91% above
fair value (63% of their 90 nearest past cases underperformed). 60 companies have no model
value because PSX has not published enough profit figures to form a trailing twelve months.

The 14 reference companies are all HOLD with confidence 49–54%:

| Why HOLD | Companies | Evidence |
|---|---|---|
| Price close to fair value | HBL, LUCK, OGDC, PPL, PTCL, SEARL, SYS, FFC, PSO | the model sees no large mispricing |
| AVOID signal withheld (gap -44% to -51%, models agree) | HUBC, UBL, MEBL, MCB, ENGROH | 54–57% of their 90 nearest past signals underperformed; one-sided 95% lower bound below the 54% chance rate |

In validation, HOLDs where the signal was withheld stayed within the HOLD band 63% of the time
(n = 70), as often as genuine fair-value HOLDs (61%, n = 213): they behaved like HOLDs, while
issued AVOIDs averaged -10.6% vs the market.

## Why this is the honest answer to "why is everything HOLD?"

- BUY calls had no edge in 2025–26 (45% right vs 44% chance); AVOID calls had a modest one
  (61% vs 56%). The gate issues a call only when the edge is statistically clear.
- Nothing about this is fixed by hand: the call threshold (±50%), the HOLD band (18.4%), the
  chance rates, the neighbourhood sizes (180 for HOLD, 90 for BUY / AVOID) and the model-agreement check are all re-estimated
  from the data at every daily rebuild. Only the risk tolerance (one-sided 95%) is a stated
  convention.

## Limitations

- Short history (2024–2026); intervals are wide and calibration by bin is noisy.
- PSX closes are not dividend-adjusted; windows with a one-day fall over 40% are excluded.
- The call threshold (±50%) was calibrated on all out-of-sample years, so the 2025–26
  validation is not fully independent of it.
- *k* sits at the largest size the history allows; it can grow as more years complete.
