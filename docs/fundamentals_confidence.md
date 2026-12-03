# Fundamentals agent: calibrated confidence

Status: 2 December 2026. Owner: Aneeqa. Code: `backend/app/agents/fundamentals/valuation/confidence.py`.
Rebuild: `python -m app.agents.fundamentals.valuation.confidence` (also runs daily in
`app.agents.fundamentals.pipeline`). Report: `data/processed/fundamentals/models/confidence_report.md`.

## Why it changed

The old confidence multiplied hand-set factors (ratio coverage × model fit × evidence × peers ×
margin). The model-fit factor alone capped it near 0.55, and the number did not mean
"x% of such calls were right", so it could be neither checked nor trusted. The new
confidence is a measured frequency.

## Method

The rules below were fixed before looking at the validation results.

1. **Track record (calibration).** For a live call, take the 60 out-of-sample company-years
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
4. **Validation.** Walk-forward: the track record used for year Y contains only earlier years.

The agent's `score` keeps the valuation-gap formula and is 0 when a signal is withheld.
P(outperform) from the neighbours did not beat the base rate in validation (Brier 0.257 vs
0.249), so it is reported but not used as the score.

## Literature (peer-reviewed, 2026)

| Element | Paper |
|---|---|
| Valuation uncertainty as the spread of alternative intrinsic-value estimates (here: three models) | Golubov, A. & Konstantinidi, T. (2026). An accounting-based measure of valuation uncertainty. *The Accounting Review* 101(4), 231–261. doi:10.2308/tar-2023-0399. Free accepted manuscript: City Research Online, eprint 36883 |
| Confidence must be checked for calibration, also conditionally (by group / year), not only on average | Allen, S., Burnello, J. & Ziegel, J. (2026). Assessing the conditional calibration of interval forecasts using decompositions of the interval score. *International Journal of Forecasting* |
| Acting on the predicted distribution of returns rather than a point forecast | Baruník, J., Hronec, M. & Tobek, O. (2026). Forecasting stock return distributions around the globe with quantile neural networks. *International Journal of Forecasting* 42(4), 1298–1313 |
| Reject option (abstain when the evidence is weak) | Chow, C. K. (1970). On optimum recognition error and reject tradeoff. *IEEE Transactions on Information Theory* 16(1) (foundational; no 2026 source) |

## Evidence

850 out-of-sample company-years (2024–2026) with a full 6-month forward window.

Does the valuation gap predict 6-month excess returns? (Spearman IC)

| Cases | n | IC | p |
|---|---|---|---|
| All | 850 | +0.109 | 0.001 |
| Models agree | 470 | **+0.188** | <0.001 |
| Models disagree | 380 | −0.007 | 0.897 |

When the three models disagree, the gap carries no information, which supports withholding
calls in that case.

Walk-forward validation (test years 2025 and 2026, 487 calls):

| | Result |
|---|---|
| Mean stated confidence vs actually right | 54.0% vs **60.2%** (cautious, not overstated) |
| Issued AVOID | 37 calls, **65% right** (chance 54%) |
| Issued BUY | 76 calls, 49% right (chance 46%): no reliable edge in 2025–26 |
| HOLD | 374 calls, 62% right (chance 50%) |
| Withheld signals | 174, would have been right 52% |
| By year | 2025: 54% stated / 58% right; 2026: 52% / 70% |

Reliability by confidence bin is not monotone (60–70% bin: 55% right, n = 118), which is
expected with one to two years of history; it should be re-checked as the track record grows.

## Current outputs (2 Dec 2026)

All 10 reference stocks are HOLD with confidence 47–63%. AVOID signals for UBL, SYS and HUBC
are withheld: 58–60% of similar past cases were right, which is not clearly above the 54%
chance rate with 60 cases. OGDC and PPL have disagreeing valuation models.

## Limitations

- Short history (2024–2026); intervals are wide and calibration by bin is noisy.
- PSX closes are not dividend-adjusted; windows with a one-day fall over 40% are excluded.
- The call threshold (±50%) was calibrated on all out-of-sample years, so the 2025–26
  validation is not fully independent of it.
- 60 neighbours is a fixed choice, not tuned.
