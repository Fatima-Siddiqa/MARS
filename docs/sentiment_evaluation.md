# Sentiment & News agent: approach, fixes and point-in-time evaluation

Status: 5 December 2026. Owner: Aneeqa. Code: `backend/app/agents/sentiment/newsagent/`.

## 1. Approach and literature

The agent scores each news item by its **implication for the named company's stock**,
aggregates the item scores into a daily company score, and is evaluated against **later
market-adjusted returns under strict point-in-time conditions**.

| Design choice | Backing (peer-reviewed) |
|---|---|
| Score news by its effect on the named firm's stock; test the aggregate against next-day and short-horizon returns | Lopez-Lira & Tang (2026), *Can ChatGPT forecast stock price movements? Return predictability and large language models*, **Journal of Financial Economics** 184, 104335 |
| No look-ahead: only items published before the decision time; a fixed, later test period; prefer a small local model over querying a large LLM whose training data may contain the outcome | He, Lv, Manela & Wu (2026), *Chronologically consistent large language models*, **Journal of Financial Economics** 185, 104374 |
| Fine-tuned FinBERT-class encoder as the scorer; dictionary and LLM baselines | Kirtac & Germano (2024), *Sentiment trading with large language models*, **Finance Research Letters** 62, 105227 |
| Corporate disclosure text carries return-relevant information beyond dictionaries (basis for using PSX filings) | Siano (2025), *The News in Earnings Announcement Disclosures: Capturing Word Context Using LLM Methods*, **Management Science** 71(11) |

Free full texts: Lopez-Lira & Tang (SSRN 4412788 / arXiv 2304.07619), He et al.
(arXiv 2502.21206; replication code on Mendeley Data), Kirtac & Germano (accepted
manuscript in LSE Research Online / UCL Discovery).

Pipeline: RSS + Google News + PSX announcements -> cleaning and junk filter -> entity
linking (ticker 1.0 headline / 0.5 body, sector and market buckets 0.3) -> near-duplicate
clustering -> FinBERT (ProsusAI/finbert + PSX LoRA adapter, test macro-F1 0.79 vs 0.67)
-> credibility x relevance x recency-weighted features (net tone, tone change, negative
share) -> robust z-scores -> shrinkage toward sector/market -> score in [-1, 1], quality,
Bullish/Neutral/Bearish.

Since the December 2026 completion work (section 5) the stock score is the recency-weighted
**raw net tone** instead of the z-score combination; shrinkage, quality and states are
unchanged.

### FinBERT fine-tuning data (what the production adapter was actually trained on)

| Item | Detail |
|---|---|
| Base model | ProsusAI/finbert (BERT pre-trained on financial news; 3 classes) |
| Method | LoRA, r = 16, alpha 16, on the attention query/value layers plus the classifier; AdamW lr 2e-4; class-weighted cross-entropy; up to 8 epochs, early stopping on validation macro-F1 (patience 2); seed 1. Script: `training/scripts/finetune_finbert_labelled.py` |
| Headlines | 1,283 PSX-related headlines (news and PSX announcements, 2018-2026) drawn from the agent's own database: `data/training/labelling_prelabelled.csv` |
| Labels | **All produced by an LLM assistant** (`labelled_by = assistant`), not by a person. No human labels were used in training |
| Split | Gold set (150) = the whole test set; the rest grouped so near-duplicate headlines never straddle splits: 961 train / 169 validation |
| Training class balance | 589 neutral, 333 positive, **39 negative** (negatives are rare) |
| Test (gold) set | 150 headlines labelled by one person (`data/training/gold.csv`): 64 neutral, 50 positive, 36 negative. No second annotator, so no inter-annotator agreement |
| Result on gold | macro-F1 0.795 (accuracy 0.787) vs 0.670 for untouched FinBERT; 95% interval of the gain [+0.044, +0.202] (`data/models/ft1/metrics.json`) |

Built but **not** used for `ft1`: `crossfit_filter.py` (flags 111 LLM labels that a
cross-fitted model disagrees with confidently) and `build_training_set.py` (human labels
first, then the unflagged LLM labels: `train_mix.csv`, 1,019 rows). The human sheet
`active_sheet.csv` was generated but never filled in, and has been deleted. A retrain on `train_mix.csv` (`data/models/ft_filtered`) scored
macro-F1 0.770 vs 0.795 for `ft1` (95% interval of the difference [−0.070, +0.019]), so `ft1`
stays; see `sentiment_evaluation/completion_results.md` section 3b. `ft2`, `ft3` and `mix1` are earlier
experiments with no saved metrics; they are kept only in the local `data/snapshots/old_runs` and not used.

## 2. Problems found in the live outputs and what was changed

| Problem (live DB, 26 Nov 2026) | Fix |
|---|---|
| Market wraps with no company in the headline ("Equities end flat amid regional, political tensions") were linked to every company named in the body; this one drove SYSTEMS and OGDCL Bearish | `entities.py`: any headline about the market (PSX, KSE-100, stocks, equities, bourse, investor confidence...) only links companies named in the headline; round-ups naming 3+ companies only in the body go to the market bucket; market wraps never feed sector buckets |
| Aggregator template pages scored as news ("SYS Technical Analysis - Systems Ltd", "HUBC Company Profile ...") | `cleaning.py`: `SEO_PAGE` junk filter (ticker-prefixed, case-sensitive) |
| Foreign stories counted as PSX market / sector news ("India expected to overtake Japan ...: IMF", "Nasdaq slides ...") | `entities.py`: foreign-market headlines without a Pakistan term are not bucketed |
| Short company names missing, so real news was unlinked or relied on body matches ("PPL's profit rises 18%", "Engro Corp ...", "HUBC declares Rs8.5 dividend") | `companies.csv`: aliases PPL, Engro Corp, HUBC, Searle, Oil & Gas Development Company |
| The short alias "Searle" (added above) matched obituaries, people ("Emma Searle") and a US firm ("Searle & CO."), giving SEARL -0.58 Bearish on the 1 Dec refresh | SEARL now requires Pakistan / pharma context (full names "Searle Company", "Searle Pakistan" count as context); the "preceded by another proper noun" guard rejects personal names. "HBL Competitors - ..." template pages added to the junk filter |
| Robust z-scores blew up: most days have no clear news, so the MAD of tone is ~0 and an HBL tone of +0.06 became z = +3 (the clip) | `engine.py`: scale floor `z_scale_floor = 0.15` (~0.7 sd of a typical ticker's daily tone) |
| Shrinkage switched off completely once n_eff >= k, so 4 articles produced SYSTEMS = -1.00 | `engine.py`: continuous shrinkage, weight n/(n+k) on the stock's own signal |
| Directional calls on very thin evidence | `engine.py`: stance is Neutral when quality < 0.30 (flag `low_quality_neutral`); the score still shows the direction |

Applied to the stored articles with `python -m app.agents.sentiment.newsagent.relink`
(FinBERT scores unchanged; a DB snapshot is written first): 58 of 6,257 articles changed,
23 template pages removed, 14 foreign stories un-bucketed, 6 market round-ups moved from
companies to the market bucket, and several PPL / Searle / OGDCL stories gained their
correct company link.

Effect on the 26 Nov 2026 outputs: SYSTEMS -1.00 Bearish -> -0.25 Neutral (one real
article left, flagged low coverage); HBL +0.29 Bullish -> -0.04 Neutral (the +0.06 tone
no longer maps to z = +3); OGDCL -0.47 Bearish -> -0.07 Neutral. Tickers with plenty of
news (ENGROH, HUBC, LUCKY) keep their Bullish calls.

Tests: `backend/tests/unit/test_sentiment_pipeline.py` (21 cases, built from these real
errors: junk pages, market wraps, round-ups, foreign headlines, short names, the
"Enghouse Systems Limited" guard, look-ahead cutoff, z floor, shrinkage bound, low-quality
Neutral). Full backend suite: 83 passed; ruff clean.

## 3. Point-in-time evaluation

`python -m app.agents.sentiment.newsagent.evaluate` (daily scores cached; `--no-cache`
to recompute, ~18 min).

- Signal for day d uses only items effective before d 11:00 UTC (after the PSX close),
  through the same engine the API uses.
- Targets: `react_1d` = close(d) -> close(d+1) minus KSE-100 (the initial reaction, which
  Lopez-Lira & Tang treat as non-tradable); `trade_1d`, `trade_5d` = open(d+1) ->
  close(d+h), minus the same-day mean of the 10-stock universe (the KSE-100 file has no
  open prices).
- Periods fixed before looking at results: in-sample 2021-2023; **test 2024-01-01 to
  2026-10-07** (end of the benchmark file). Nothing was tuned on the test period.
- Metrics: mean daily cross-sectional Spearman IC with Newey-West t; hit rate of
  Bullish/Bearish calls minus the base rate ("edge").
- Baselines: raw recency-weighted FinBERT tone (no z-scores or shrinkage), 20-day
  momentum, always-Neutral (edge 0 by construction).

### Results

Mean daily IC (Newey-West t):

| Signal | In-sample react_1d | In-sample trade_1d | In-sample trade_5d | **Test react_1d** | **Test trade_1d** | **Test trade_5d** |
|---|---|---|---|---|---|---|
| Agent score | 0.015 (1.23) | 0.009 (0.69) | -0.027 (-1.24) | 0.002 (0.11) | -0.006 (-0.41) | -0.040 (-1.79) |
| Raw FinBERT tone | 0.023 (1.87) | **0.029 (2.27)** | 0.006 (0.29) | 0.004 (0.33) | 0.001 (0.09) | -0.009 (-0.42) |
| 20-day momentum | 0.017 (1.23) | 0.029 (2.08) | 0.022 (0.94) | -0.008 (-0.57) | -0.010 (-0.66) | -0.015 (-0.62) |

Directional calls, test period (`trade_1d`): Bullish 745 calls, hit 45.5%, edge -0.6 pp;
Bearish 442 calls, hit 52.5%, edge -1.3 pp.

### Old vs new version (same FinBERT+LoRA scores, same evaluation)

"Old" = the original engine (git HEAD) on the database snapshot taken before re-linking;
the two middle rows swap one change at a time. Mean daily IC (Newey-West t), test 2024+:

| Version | react_1d | trade_1d | trade_5d | Bullish / Bearish calls | Edge Bullish / Bearish (trade_1d) |
|---|---|---|---|---|---|
| Old (old links + old engine) | -0.004 (-0.30) | -0.012 (-0.86) | -0.037 (-1.65) | 2,015 / 1,104 | -0.9 pp / +0.2 pp |
| Old links + new engine | 0.001 (0.06) | -0.005 (-0.39) | -0.042 (-1.89) | 747 / 435 | -0.8 pp / -1.6 pp |
| New links + old engine | -0.004 (-0.26) | -0.011 (-0.85) | -0.036 (-1.58) | 2,002 / 1,116 | -0.7 pp / +0.4 pp |
| **New (new links + new engine)** | 0.002 (0.11) | -0.006 (-0.41) | -0.040 (-1.79) | 745 / 442 | -0.6 pp / -1.3 pp |

In-sample 2021-2023 (trade_1d): old 0.014 (t 1.08), new 0.009 (t 0.69); raw FinBERT tone
0.029 (t 2.27) in both.

Reading: no version predicts returns (all |t| < 2), so predictive accuracy neither
improved nor got worse. The link fixes change about 60 of 6,000+ articles and barely move
the aggregate numbers; their value is in individual calls (SYSTEMS, OGDCL, SEARL). The
engine change cuts directional calls by about 62% (3,119 to 1,187) at the same
(zero) edge, so the old version's extra calls came from the z-score blow-ups and carried
no information.

### Interpretation

1. **Out of sample, no signal predicts PSX returns at 1 or 5 days**, the agent included.
   This is reported as found. It is consistent with Lopez-Lira & Tang (2026), who show
   news-based return predictability declining as markets absorb news faster, and with the
   wider evidence that media-sentiment effects are not robust across samples.
2. **In-sample, the simple FinBERT tone was the best signal** (IC 0.029, t = 2.27 for the
   tradable next-day return), and the agent's z-score/shrinkage layer weakened it. Because
   this comes from the in-sample period, it is a legitimate reason to simplify the
   aggregation in the next iteration (planned feature ablation), but the change must then
   be judged on new data, since the 2024+ results have now been seen.
3. The agent's 5-day IC is negative in both periods (t = -1.24 and -1.79), a weak hint of
   short-term reversal after news. It is not significant and is noted, not used.
4. The value of the agent in MARS is therefore **explanatory** (which news, which
   direction, how much coverage), not a stand-alone trading signal. Its score enters
   synthesis with its quality and confidence, and low-evidence calls are now Neutral.

## 4. Limitations

- 10 tickers: low statistical power; cross-sectional ICs are noisy.
- Returns mix the adjusted FYP price files with unadjusted PSX closes after mid-2026.
- The LoRA training headlines span 2018-2026, so headline classification is partly
  in-sample for the test period (labels are sentiment, not returns, so this is not return
  look-ahead).
- Entity-linking rules were written after inspecting the live database; they were not
  chosen using returns.
- Training labels were LLM-generated (no human labels in training); agreement of those LLM
  labels with the 150-headline human gold set is 70.7%. The gold set has a single annotator.
- Only 39 negative headlines in training.
- The gold set is both the adapter's test set and the set used to compare scorers, so it is
  not a fresh test for those later choices.

## 5. Completion work (December 2026)

Plan and rules: `docs/sentiment_completion_plan.md` (fixed before any new result). Full results:
`docs/sentiment_evaluation/completion_results.md`. Production is now FinBERT+LoRA tone with
raw-tone aggregation. Status:

| Step | Status |
|---|---|
| Target-aware LLM scorer (Lopez-Lira & Tang prompt, cached per article/company/model/prompt; `newsagent/llm_scorer.py`) | Built, unit-tested and run on the gold set; **not adopted** (see below) |
| Gold-set comparison S1 / S2 / S3 (`newsagent/scorer_eval.py`) | **Done**: macro-F1 S1 0.795, S2 0.735, S3 0.695; 95% interval of S2 − S1 is [−0.141, +0.020], so S1 (FinBERT+LoRA) stays |
| Aggregation choice, in-sample 2021-2023 (`completion_eval insample`) | **Done**: raw tone IC 0.025 (t 2.04) vs z-score 0.011 (t 0.88); rule selects raw tone |
| Test A (LLM vs FinBERT, 2024-07 to 2026-10-07) | Not run (report-only; S2 already rejected) |
| Hold-out B (2026-10-08 to 2026-11-27), run once | **Done**: new production 1-day IC 0.034 (t 0.61), previous 0.031 (t 0.55); 5-day IC negative for both; nothing significant |
| `data_as_of` in the output, DEGRADED when the last refresh is over 2 days old | Done |
| Pipeline LLM step | Skipped in production (LLM not adopted); never blocks FinBERT |
| Daily scheduled task | Task definition in `backend/scripts/mars_sentiment_refresh_task.xml`; registering it needs the user's approval |

Original next-steps list (for reference):

1. Feature ablation and parameter tuning on 2021-2023 only (start from the raw tone signal).
2. Human gold set of ~500 headlines with two annotators and Cohen's kappa; relabel training
   data with a rubric built on Lopez-Lira & Tang's question ("good, bad or uncertain for
   [company]'s stock price").
3. Target-aware model input (`[company] [SEP] headline`), and compare base models:
   ProsusAI/finbert, Huang et al. FinBERT (*Contemporary Accounting Research*, 2023),
   ChronoBERT (He et al., 2026).
4. Parse PSX results and dividend filings into numeric surprises (Siano, 2025).
5. Restore the training scripts' source (only `.pyc` files remain) and record metrics for
   every run.
6. Server-side scheduled refresh, `data_as_of` in every output, DEGRADED on stale data.
