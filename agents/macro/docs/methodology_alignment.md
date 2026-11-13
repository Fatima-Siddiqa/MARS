# Macro agent: alignment with the MARS methodology (v4) and per-stock evaluation

Status: 2026-11-13. Implements the macro-agent items of `MARS_Research_Gap_Objectives_Questions_and_Methodology_revised_v4`,
`MARS_Per_Agent_Model_Plan` and the "Strengthening the macro agent" section of the literature-positioning review.
**Decision: the rule-based agent stays in production; no trained model met the pre-registered adoption rule.**

## Changes to the live agent
| Change | Source | What it does |
|---|---|---|
| One owner per variable | Methodology 4.2 | PKR/USD and reserves features (`pkr_dep_30d`, `pkr_dep_90d`, `pkr_vol_30d`, `reserves_chg_3m`) are no longer scored by Macro (the FX agent owns them), so one shock is not counted twice in synthesis. They are still computed as context for the regime layer. The PKR critical-input gate was removed. |
| Inflation penalty above 11% | Methodology 4.3 | `cpi_level` has a hinge: above 11% its oriented score is capped at -(CPI - 11)/10, so CPI of 21% or more gives -1. Below 11% nothing changes (no dilution). |
| Stress-index inputs | Methodology 4.2 / 4.5 | New context series from FRED: US 10-year yield (DGS10), broad dollar index (DTWEXBGS), VIX (VIXCLS). New context features: Brent in PKR, real policy rate, 3-month changes in US yields and the dollar, VIX level. All exposed as z-score flags in `regime_inputs()`; never scored. |
| Universe | Methodology 4.2 | Sector map now covers the ten project stocks (ENGROH, HBL, HUBC, LUCK, OGDC, PPL, PTCL, SEARL, SYS, UBL). |

The external pillar now holds only current account (data still missing) and remittances. Scored features: 10.

## Per-stock evaluation (`macro-agent stock-eval`), methodology 4.8 Phase A
Design fixed in `macro_agent/stock_eval.py` before the test ran: one decision per stock every 20 KSE-100 trading days;
target = 20-day return in excess of the KSE-100; train Jul 2016 - Dec 2020, validate 2021, test Jan 2022 - Aug 2026
with annual expanding refits; training rows only if their outcome ended before the block. Models are trained on each
stock's excess return minus its own training mean, and predict without an intercept, so they can rank stocks only
through macro inputs (not past average performance). Tests check the 20-day spacing, no look-ahead in the market
state and in training, and the adoption rule.

Methods: **rules** (sector-adjusted agent score); **sector_beta** (ridge regressions of excess return on the five
market pillar scores per sector, each stock shrunk to its sector with weight n/(n+60), deviation capped at 0.02;
review move 2); **gbt_constrained** (gradient-boosted trees pooled over stocks on sector-adjusted pillars with
monotone economic-sign constraints plus sector indicators; methodology 4.3, review move 5).

### Test results (run once; 55 decision dates, 548 stock decisions)
| method | cross-sectional rank IC | 90% CI | pooled IC | hit | top-3 minus bottom-3 (20d) |
|---|---|---|---|---|---|
| rules | -0.015 | [-0.09, +0.06] | -0.008 | 0.50 | -1.28% |
| sector_beta | **+0.066** | [-0.02, +0.13] | +0.075 | 0.53 | +0.76% |
| gbt_constrained | -0.062 | [-0.13, -0.02] | -0.033 | 0.50 | -0.90% |

RQ5 adoption rule (better in >= 3 of 5 test years and bootstrap P >= 0.90):
| model | years better | bootstrap P | adopted |
|---|---|---|---|
| sector_beta | 4 / 5 (2022 +0.28 vs +0.01; 2023, 2024, 2026 better; 2025 worse) | 0.85 | **no** (just below 0.90) |
| gbt_constrained | 0 / 5 | 0.09 | no |

By market state (evaluation-only proxy: KSE-100 vs its 200-day average and 13-week return; the RO2 HMM is not built):
| state | obs | rules IC | sector_beta IC | gbt IC |
|---|---|---|---|---|
| Bear | 120 | -0.058 | **+0.225** [+0.06, +0.33] | +0.005 |
| Neutral | 70 | +0.062 | **+0.205** [+0.18, +0.38] | -0.002 |
| Bull | 358 | -0.015 | -0.015 | -0.096 |

Validation 2021 (reported only, nothing tuned): rules -0.160, sector_beta +0.140, gbt +0.030.

Effective sample: the market macro score has AR(1) = 0.87, so 55 decision dates are worth about **4 independent
dates**; there were **9 distinct macro episodes** in the test period. On every test date the rules gave (almost) the
same score to all ten stocks.

## What this means
1. **Macro rules cannot rank stocks.** Once PKR is owned by FX, the only cross-sectional difference left in the rules
   is the oil-producer sign flip, so their cross-sectional IC is about zero. This confirms the review's point that
   macro is systematic: it moves the index, not the gap between stocks.
2. **Sector betas are the right channel and the strongest candidate.** They beat the rules in 4 of 5 years and are
   clearly informative in Bear and Neutral markets (IC +0.21 to +0.23), not in Bull markets. This supports H2
   ("Macro is stronger in Bear periods") and the review's advice to use macro as a regime-dependent tilt.
   They narrowly miss the bootstrap bar (P = 0.85 < 0.90), so under the pre-registered rule they are **not adopted**.
3. **The constrained trees lose** (0 of 5 years), as the per-agent model plan expected for low-frequency macro data.
4. **Power is very low** (about 4 effective independent dates), so all results are directional evidence.

## Not done here (other components)
- Macro as a conditioner of other agents, and the "macro as scorer vs regime input only" ablation: need the Synthesis
  agent (Iteration 3). `regime_inputs()` already exposes the stress components.
- The HMM regime layer (RO2): the market state above is an evaluation-only proxy.
- Current account, PIB yields and a current T-bill series: SBP EasyData exports still needed (see `data/drop/SOURCES.md`).
- `docs/model_search.md` (market-level model search) used the earlier feature set that still scored PKR and reserves.
