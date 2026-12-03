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

## Data update, 1 Dec 2026: SBP EasyData exports
Four manual exports were added (`data/manual/sbp_<series>_<SERIES KEY>.csv`):

| Series | SBP key | Coverage used |
|---|---|---|
| Current account balance (monthly) | TS_GP_BOP_BPM6SUM_M.P00010 | Jul 2013 to Oct 2026 |
| 3-month T-bill cut-off yield (per auction) | TS_GP_BAM_SIRTBIL_AH.TB0010 | Jul 2004 to Oct 2026, replacing the IMF series that ended Dec 2021 |
| 5-year PIB cut-off yield (per auction) | TS_GP_BAM_SIRPIBS_AH.PIB0020 | Dec 2000 to Oct 2026 |
| SBP policy (target) rate | TS_GP_IR_SIRPR_AH.SBPOL0030 | May 2015 to Oct 2026 (unchanged start: the definition changed in 2015) |

Code changes: SBP exports now replace the open-source version of the same series; when a series switches
source, only the newest source is read (older rows stay in `macro_raw` as history); a new context feature
`term_spread` (5-year PIB minus 3-month T-bill) feeds the regime stress flags (methodology 4.5), never the score.

Effect (walk-forward, same design and code, only the data differs; `reports/macro_eval_20261201_*`):

| | Before | After |
|---|---|---|
| Full agent, out-of-sample rank correlation (non-overlapping) | +0.060 (p = 0.50) | **+0.156 (p = 0.08)** |
| Policy-rate-only baseline | +0.255 (p = 0.01) | +0.255 (p = 0.01) |
| Live data quality on 30 Sep 2026 | 0.49 | 0.75 |

Per-stock validation (2021) was rerun: rules -0.160, sector betas +0.170, constrained GBT +0.094. The locked
tests (per-stock test 2022-2026 and the model-search lock-box) were **not** rerun: they were used once, on the
earlier data, and stay as reported above.

Reading: the missing data was holding the agent back, but the full agent still does not beat the simple
policy-rate baseline at market level. Switching to the policy-rate rule after seeing this would be data snooping,
so it is reported, not adopted. It supports using Macro mainly through the policy-rate channel and as a regime
input in synthesis.

## Unseen-cycle check, 2006-2009 (planned 3 Dec 2026, before running)
Every Macro test so far used 2011 or later. The World Bank monthly KSE-100 index (GEM, already downloaded
on 20 Oct 2026) starts in Sep 2006, so Oct 2006 - Nov 2009 (boom, the 2008 crash and recovery) has
never been used by any Macro evaluation.

- **Data:** policy rate before 25 May 2015 = SBP reverse-repo rate (SBPOL0010) minus 0.5, because the
  target rate was set 0.5 below the reverse repo when it started; all other series as in the live agent.
  Built in a temporary copy of the database; the live database is not changed.
- **Scores:** the live agent as committed (no change), the policy-rate-only baseline and the flat-feature
  baseline, each at every month end.
- **Target:** next month's change in the monthly KSE-100 index (a monthly average, so it is smoothed).
- **Metrics:** Spearman rank correlation with a block bootstrap 90% interval (blocks of 6 months), hit
  rate of the sign, and mean next-month return by the agent's state. A sensitivity run drops Sep-Dec 2008,
  when the KSE price floor froze trading.
- **Use:** robustness evidence only (about 38 months). No weight, feature or rule is changed because of it.

### Result (run once, 3 Dec 2026; `macro-agent history-check`, `reports/history_check_2006_2009.json`)
| Oct 2006 - Nov 2009, 38 months | Rank correlation with next month | 90% CI | Hit rate when not Neutral |
|---|---|---|---|
| **Full agent (live rules, unchanged)** | **+0.47** | [+0.15, +0.74] | 0.89 (9 Bearish months) |
| Policy rate only | +0.29 | [-0.12, +0.58] | 0.63 |
| All features, no pillars | +0.44 | [+0.12, +0.70] | 0.91 |
| Naive trend: last month's change (sanity check, added after the plan) | +0.19 | [-0.28, +0.48] | |

Next-month KSE-100 change after a **Bearish** month: **-5.2%** on average (9 months); after a Neutral month:
+1.4% (29). Without the Sep-Dec 2008 price-floor months the agent still scores +0.41 [+0.10, +0.78].

Reading: on a cycle it never saw, including the 2008 crash, the live agent ranked the next month well and
its Bearish calls preceded falls. Here the full agent beats the policy-rate-only rule, unlike 2015-2025,
which suggests the extra pillars help in a crisis (in 2008 oil, inflation and the external position all worsened together); this is a reading, not a tested claim.
Caveats: 38 months, a smoothed monthly-average index, and no current-account data before 2013. This is
robustness evidence for the rules; nothing was changed because of it.

## Fresh test for sector betas, 2013-2015 (planned 3 Dec 2026, before the price data exists here)
Sector betas beat the rules in 4 of 5 per-stock test years (2022-2026) but missed the bootstrap bar
(P = 0.85 < 0.90). Re-running that test would be unfair, so a period never used by any per-stock test
is added: daily prices for the ten stocks, Jan 2010 - Jun 2016 (to be supplied).

- **Unchanged models and settings:** `rules` and `sector_beta` exactly as in `stock_eval.py`
  (20-day horizon, one decision every 20 KSE-100 trading days, ridge alpha, shrinkage K = 60, beta cap
  0.02, excess return over the KSE-100). Nothing is tuned on the new period.
- **Design:** train from Jan 2010; test years 2013, 2014 and 2015, each predicted by a model refit on all
  earlier years whose outcomes ended before the test year (same purge rule). A stock enters only once it
  has a year of prices. Policy rate before May 2015 = reverse repo minus 0.5 (as in the 2006-2009 check).
- **Adoption rule (fixed now):** sector betas replace the rules for per-stock Macro scores if, over the
  8 test years pooled (2013-2015 new plus 2022-2026 already reported), they beat the rules in **at least
  6 of 8 years** and the bootstrap probability that their mean yearly IC is higher is **at least 0.90**
  (same bootstrap method as `stock_eval.py`, applied to the pooled decision dates). Otherwise the rules
  stay and both tests are reported.
- **Run once.** The result is reported whatever it is.

### Result (run once, 4 Dec 2026; `macro-agent stock-eval-fresh`, `reports/stock_eval/stock_eval_fresh_2013_2015.*`)
Prices: Yahoo Finance adjusted close (agrees with the supplied files on daily moves where they overlap,
correlation 0.93-0.99). Seven stocks: HBL, LUCK, OGDC, PPL, PTCL, SEARL, UBL (HUBC and ENGRO are not on
Yahoo; SYS starts in 2015).

| 2013-2015 | Cross-sectional IC | 90% CI |
|---|---|---|
| **Rules (live agent)** | **+0.150** | **[+0.043, +0.248]** |
| Sector betas | -0.050 | [-0.152, +0.071] |
| Constrained GBT | +0.048 | [-0.077, +0.126] |

Pooled over 8 test years, sector betas were better in 4 (2022, 2023, 2024, 2026) and worse in all three
new years (2013 +0.006 vs +0.158, 2014 +0.014 vs +0.195, 2015 -0.176 vs +0.092); bootstrap P = 0.29.
**Not adopted; the rules stay.**

Reading: in 2013-2015 the rules ranked stocks well, unlike 2022-2026. That period includes the 2014-15
oil crash, and the rules reverse the oil signal for OGDC and PPL, so they could tell oil producers from
the rest; in 2022-2026 the rules gave almost the same score to every stock. Sector betas, which looked
promising on 2022-2026, did not hold up on a fresh period. Both results are reported.
