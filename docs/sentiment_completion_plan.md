# Sentiment agent: completion plan (fixed before any new result)

Written 5 Dec 2026, before any of the new scorers or settings below were run. Every rule here
was fixed in advance; deviations are logged at the end with the reason.

## 1. What the 2025+ literature says, and what it means here

| Finding | Source | Consequence for MARS |
|---|---|---|
| Asking an LLM whether a headline is good, bad or unknown **for the named company's stock** gives scores that predict returns; ability rises with model size; the predictability is shrinking as LLM use spreads | Lopez-Lira & Tang, *Can ChatGPT forecast stock price movements?*, J. Financial Economics (2026); latest arXiv revision Oct 2025 (2304.07619) | Add a **target-aware LLM scorer** using their prompt; expect weak return predictability and report it as found |
| LLMs beat fine-tuned encoders when sentiment must be judged **for a specific company** in a headline that names several | Muhammad & Rospocher, *Algorithms* 18(1):46 (2025); CLiC-it 2025 target-based benchmark; SILC-EFSA, COLING 2025 | Score each (article, company) pair, not the headline alone; FinBERT is headline-level |
| An LLM whose training data post-dates the news can "know" what happened (look-ahead bias); company names can also distract it | Sarkar & Vafa, *Lookahead bias in pretrained language models*, ICML 2025; He, Lv, Manela & Wu, *Chronologically consistent LLMs*, arXiv 2502.21206 (2025) / J. Financial Economics (2026); Gao, Jiang & Yan, arXiv 2512.23847 (2025); Glasserman & Lin, arXiv 2309.17322 (2023) | Use **Llama-3.3-70B (training data to Dec 2023)** and judge it only on news **from 2024 on**; run an entity-masked variant as a distraction check |
| FinBERT generalises poorly outside its pre-training domain and over-calls negative on neutral PSX news | Fine-tuning lightweight LLMs on heterogeneous financial text, arXiv 2512.00946 (2025); FinBERT vs DistilRoBERTa on PSX, *Spectrum of Engineering Sciences* (2025) | Keep the PSX LoRA FinBERT as the offline fallback, but compare it with the LLM on human labels |

## 2. Data periods

| Period | Dates (decision day) | Use |
|---|---|---|
| In-sample | 2021-01-01 to 2023-12-31 | Choosing the aggregation (FinBERT scores only: the LLM saw this period in training) |
| Test A | 2024-01-01 to 2026-10-07 | First out-of-sample test of the LLM scorer (after its training cutoff). The FinBERT agent's results here were already seen, so FinBERT changes are **not** judged here |
| Hold-out B | 2026-10-08 to the last day with 5-day returns | Never evaluated before. Judges every new choice, once |

## 3. Scorers compared

- S1: FinBERT + PSX LoRA (current production, `ProsusAI/finbert+lora@T=1.0`).
- S2: target-aware LLM, Groq `llama-3.3-70b-versatile`, temperature 0, Lopez-Lira & Tang prompt:
  "Is this headline good or bad for the stock price of {company} in the short term? Answer
  YES (good), NO (bad) or UNKNOWN." YES = +1, NO = -1, UNKNOWN = 0.
- S3: S2 with the company names in the headline replaced by "the company" (distraction check).

**Classification test:** the 150-headline human gold set (`backend/app/agents/sentiment/data/training/gold.csv`, labels per
company). Metrics: accuracy, macro-F1; 95% bootstrap interval (2,000 resamples) of the
macro-F1 difference S2 - S1.

**Decision rule (production scorer):** S2 becomes the primary scorer for company news if the
lower end of that interval is above 0. Otherwise S1 stays primary and S2 is not used.
FinBERT always remains the fallback when the LLM is unavailable.

## 4. Aggregation compared (in-sample only, FinBERT scores)

- A0: current engine (z-scores of tone, tone change and negative share, shrinkage).
- A1: recency-weighted net tone used directly as the stock signal, same shrinkage, same window,
  half-life, quality and state threshold (0.20). Motivated by the earlier in-sample result
  (raw tone IC 0.029, t 2.27 vs agent 0.009).

**Decision rule:** the aggregation with the higher in-sample mean daily IC on `trade_1d` is used.
Nothing else is tuned.

## 5. Return tests (reported, not used to choose)

Mean daily cross-sectional Spearman IC with Newey-West t (lag 1 for 1-day, 5 for 5-day), hit
rate of Bullish / Bearish vs base rate, on `trade_1d` and `trade_5d` (universe-demeaned;
`react_1d` where the KSE-100 file reaches). For Test A: S1 vs S2 tone under the chosen
aggregation. For Hold-out B: the final production configuration vs the previous one. With 10
companies and ~2 months, Hold-out B has very little power; that is stated, not hidden.

## 6. Production and operations

- New linked articles are scored by S2 when a Groq key is set (results cached per article,
  company, model and prompt version); otherwise FinBERT only, with a warning in the output.
- Output carries `data_as_of` (newest article and last refresh); status DEGRADED when the last
  refresh is more than 2 days old.
- Daily scheduled refresh (collect, link, score, LLM score), like the fundamentals task.

## 7. Integrity rules

Every number comes from re-runnable code; every run is appended to
`docs/sentiment_evaluation/experiments_log.csv` (never deleted); results that look too good
(IC > 0.10 or hit rate > 65% on returns, or gold accuracy > 95%) are investigated for leakage
before being reported.

## Change log

| Date | Change | Reason |
|---|---|---|
| 5 Dec 2026 | Plan written | - |
| 5 Dec 2026 (before any LLM result) | LLM = Groq `openai/gpt-oss-120b` (reasoning effort low, temperature 0) instead of `llama-3.3-70b-versatile`; Test A starts **2024-07-01** instead of 2024-01-01; the gold comparison reports headlines before / after 2024-07-01 separately | Llama-3.3-70B is no longer offered by Groq (404 for this key). gpt-oss-120b is the largest model available and has a published knowledge cutoff (June 2024), so only news from July 2024 is outside its training data |
| 5 Dec 2026 (before any result) | Test A and Hold-out B returns come from official PSX daily opens and closes (`data/raw/psx_eod/symbols`); windows with a one-day move above 40% are dropped as corporate actions. In-sample keeps the FYP price files + KSE-100 | The FYP price files on this branch end 14 Jul 2026 and the KSE-100 file on 7 Oct 2026, so neither covers Hold-out B |
| 5 Dec 2026 (before any result) | **Added: adapter retrain on the filtered labels.** Candidate `runs/ft_filtered` = same script, base model, hyperparameters and seed as `ft1` (LoRA r=16, lr 2e-4, 8 epochs, patience 2, seed 1), trained on `training/data/train_mix.csv` (the 1,130 LLM labels minus the 111 that the cross-fit filter flagged; no human labels exist outside the gold set), with the gold set as the whole test set. Rule: the candidate replaces `ft1` only if the paired bootstrap 95% interval (2,000 resamples) of gold macro-F1(candidate) − macro-F1(ft1) is entirely above zero; otherwise `ft1` stays. One run only; no tuning on the gold set. `runs/ft2`, `ft3`, `mix1` are earlier runs with no saved metrics and are not considered | The production adapter was trained on unfiltered LLM labels; the filter was built but never used. Caveat: the gold set was already used to report `ft1`, so it is not a fresh test for this choice |
| 5 Dec 2026 (before any result) | **Added: Test A LLM labels.** The LLM labels all linked news from 2024-07-01 over several days (free-tier limit); Test A is then run as planned (reported only; it cannot change the scorer, which section 3 already decided) | Requested to complete the optional comparison |
| 5 Dec 2026 (no Test A result seen) | **Test A dropped.** LLM labelling was stopped after 80 of ~2,190 pairs | Project deadline; the free tier allows ~1,000 requests a day, so labelling needs 2-3 days. Test A was report-only and could not change the scorer, which the gold-set rule had already decided |
