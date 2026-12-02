# Model search: literature return-forecasting models vs the rule-based macro score

Status: research result (2026-10-27), run on the feature set before PKR/reserves moved to the FX agent (see `methodology_alignment.md`). **Decision: the rules stay in production.** The best candidate (PCA1) won
the development period but was not confirmed on the one-time lock-box test. Reproduce with:

```bash
macro-agent fetch-open && macro-agent refresh   # fresh data/macro.db
macro-agent model-search                        # development period only (repeatable)
macro-agent model-search --lockbox              # lock-box: already used once on 2026-10-27, refused if repeated
```

## Data
All real. Daily KSE-100 closes 2010-01 to 2026-10 (SBP EasyData export, checked against known closes: 62,451 at
end-2023, 115,127 at end-2024) give clean month-end returns, so the skip-month workaround from `ml_prototype.md`
is no longer needed. Remittances now come from SBP EasyData (TS_GP_BOP_WR_M.WR0340, 1972-07 to 2026-09; FY25 total
USD 38.3bn). Still missing: current account. Other series: see `data/drop/SOURCES.md`.

## Design (fixed before results were seen)
- Target: next-month KSE-100 log return. Inputs at month-end *t*: the agent's own as-of oriented feature scores.
- Every model re-estimated monthly on an expanding window using only labels observed by *t* (tested: changing
  future rows does not change earlier forecasts). 60-month initial window; development out-of-sample 2015-01 to 2025-05.
- Metrics: R2_OS vs the historical mean with the Clark & West (2007) test; Spearman IC with block-bootstrap CI;
  hit rate; certainty-equivalent return gain (mean-variance investor, risk aversion 3, weight 0-1.5).
- Selection rule: highest R2_OS among models with R2_OS > 0 and Clark-West p < 0.10; otherwise keep the rules.
- Lock-box (2025-07 to 2026-09, 15 months): run once, for the selected model only.

## Development results (125 months, 2015-01 to 2025-05)
| model | literature | R2_OS | CW p | IC | CER gain %/yr |
|---|---|---|---|---|---|
| **pca1** (1st principal component) | Ludvigson & Ng 2007; Neely et al. 2014 | **+2.33%** | **0.019** | +0.167 | +6.14 |
| combo_mean_ct | Campbell & Thompson 2008 | +0.54% | 0.209 | +0.003 | +2.41 |
| pca2 | as pca1 | +0.28% | 0.041 | +0.124 | +5.79 |
| combo_median / dmsfe / trimmed / mean | Rapach, Strauss & Zhou 2010 | -0.3% to -1.6% | > 0.5 | about 0 | +0.6 to +3.5 |
| rules_ols (rule score, calibrated) | | -1.84% | 0.692 | -0.249 | +2.22 |
| ar1 | | -2.87% | 0.908 | -0.167 | -2.32 |
| ridge | | -13.9% | 0.117 | +0.073 | +7.15 |
| kitchen_sink (all-predictor OLS) | Welch & Goyal 2008 | -24.7% | 0.142 | +0.049 | +5.53 |
| xgb_mono | | -49.8% | 0.225 | +0.110 | +1.84 |
| **rules** (raw score, ranking only) | | n/a | n/a | **+0.188** [+0.05, +0.34] | n/a |

Sub-periods: everything that works, works from 2019 (pca1 R2_OS -1.5% in 2015-18 vs +4.0% in 2019-25; rules IC
0.00 vs +0.30). PC1 changed meaning over time: an oil / inflation / rupee factor before 2019, a **monetary-easing
factor** after (rate cuts, cooling inflation and rising remittances are bullish). Its forecasts correlate 0.46 with
the rule score.

## Lock-box (run once, 2025-07 to 2026-09, 15 months)
| model | R2_OS | CW p | IC |
|---|---|---|---|
| pca1 | -1.86% | 0.587 | -0.225 |
| rules_ols | -0.85% | 0.944 | -0.368 |
| rules (ranking) | n/a | n/a | -0.311 |

Not confirmed. The rules were also wrong: bearish almost every month while the KSE-100 rallied from about 125k
to 168k. With 15 months nothing is statistically conclusive either way.

## Interpretation for the report
1. Most textbook models (forecast combinations, kitchen sink, ridge, XGBoost) do **not** beat the historical mean on
   PSX data, matching Welch & Goyal (2008). Complex models lose most (estimation error on ~100-185 rows).
2. A one-factor diffusion index (PCA1) is the only model with a significant development-period gain, but it is
   unstable (its loadings change) and failed the lock-box test, so adopting it would be data snooping
   (13 models were compared; p = 0.019 does not survive a Bonferroni correction).
3. The rule score ranks months as well as any model (IC +0.19) without fitting anything, which is why it remains the
   production signal; its weakness is calibration, not ranking.
4. Predictability is concentrated in 2019-2025 (the inflation and rate-cycle period), supporting a regime-aware
   synthesis rather than a fixed macro weight.

## Next steps
1. Add the current account (SBP EasyData, monthly) and daily PKR/USD; re-run `model-search` (development only).
2. Re-test pca1 against the rules as new months arrive (a fresh lock-box from 2026-10 onward).
3. Hand the 2019+ / pre-2019 finding to the regime layer (Aneeqa).
