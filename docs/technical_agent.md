# Historical Price & Technical Agent

Owner: Fatima. Code: `backend/app/agents/technical/`. Data: `backend/app/ingestion/prices.py`.

## Data setup (raw data is gitignored)
Copy the 10 xlsx files from the dataset zip (`Pakistan/Stocks Data/`) into `data/raw/stocks/` and the
KSE-100 csv to `data/raw/KSE_100_index.csv`. Symbols: HBL HUBC OGDC UBL PPL PTCL SEARL(SERL.xlsx)
LUCK(Lucky Cement.xlsx) SYS(Systems Limited.xlsx) ENGROH. Env overrides: `MARS_PRICE_DIR`, `MARS_BENCHMARK_PATH`.

## Pipeline (trained-model path)
clean (dashes, Adj.Close, O/H/L scaling) -> indicators -> 16 oriented scores (robust expanding z,
clip +-3, /3; RSI zone and vol percentile mapped directly) -> **calibrated Random Forest** ->
P(AVOID/HOLD/BUY) for the next ~20 trading days vs KSE-100 -> stance = the model's own class
prediction (argmax of the raw class-weighted probabilities) -> confidence = measured
out-of-sample reliability (overall skill, regime-neutral) x data quality ->
occlusion drivers -> fact sheet -> **local-LLM report, verified against the facts** (template
fallback) -> AgentOutput.

Fallback: if `technical_model.joblib` is missing, or a stock has too little history for all 16
features, the previous rule score (4 family means, +-0.20 stance, agreement x quality) is used and
the output is `DEGRADED` with a warning. The family scores are still returned as descriptive context.

## Model, evidence and report
* Which model and why: `docs/technical_agent_model_selection.md`.
* Train + evaluate + write the model card: `python -m scripts.train_technical_model`
  (artifact `data/processed/technical/technical_model.joblib`, evidence `technical_model_card.json`).
* Model comparison used for the selection: `python -m scripts.walk_forward_compare`.
* Rules vs trained model on identical folds, stance rule, confidence and reference date:
  `docs/technical_agent_reliability.md` (`python -m scripts.rule_vs_model_walkforward`).
* LLM report setup (Ollama), commands, troubleshooting: `docs/technical_agent_llm_report.md`.
* API: `GET /agents/technical/{ticker}?as_of=&report=auto|llm|refresh|template` and
  `GET /agents/technical/_meta/status`.
* Honest status (23 stocks, Nov 2026): the model's class prediction beats chance by a small
  margin (balanced accuracy 0.361, CI 0.339-0.381; skill index 0.042) but has no up-vs-down
  skill (direction AUC 0.50), and the big-move signal seen on 10 stocks is no longer established
  (AUC 0.52, CI 0.48-0.55). Confidence is therefore low by design.
* "As of" date when a request gives none: `TECHNICAL_REFERENCE_DATE` (default `data_end` = the
  dataset snapshot, i.e. the latest stock price date; also `today`, `per_stock`, `YYYY-MM-DD`).
* `python -m scripts.technical_eval` (old rules-vs-GBT study) still works and writes only
  `evaluation_report.json` / `model.joblib`; it never touches the production artifact.

## Known deviations from the methodology doc
- z-score warm-up is 252 observations (not 36 months) so training can start ~2018.
- Sklearn `HistGradientBoostingClassifier` has no row subsampling (0.8 not applied).
- Business-day count approximates trading days for the freshness check.
