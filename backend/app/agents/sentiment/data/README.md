# Sentiment agent data

All data for the Sentiment & News agent is in this folder. The code finds it through
`newsagent/config.py` (`DATA_DIR`, `TRAINING_DATA_DIR`, `MODELS_DIR`, `EVAL_DIR`,
`SNAPSHOT_DIR`), so after cloning nothing needs to be set: no `.env` entry and no path changes.

| Path | What it is | Used by |
|---|---|---|
| `news.db` | SQLite database: articles (2018 to the last refresh), entity links, FinBERT + LoRA scores per article, LLM labels, refresh log | The website / API (the agent reads it on every request), the daily refresh, evaluations |
| `companies.csv`, `sectors.csv`, `market_keywords.csv`, `sources.csv` | The 23 tracked companies (the team list; the published evaluation covers the original 10) and their aliases, sectors, market keywords, news sources and their credibility | Entity linking, scoring |
| `political_keywords.csv` | Keywords for the political bucket (`political` / `PK`): Pakistani political and security news from the `politics_*` feeds, and business headlines that are political. **Context only**: reported in `metrics["political"]`, never part of a stock score, because FinBERT has not been evaluated on political headlines | Entity linking, agent output |
| `training/` | Labelled headlines for fine-tuning (`labelling_prelabelled.csv`, LLM-labelled), the 150-headline human gold set (`gold.csv`), the filtered training set (`train_mix.csv`, `cf/`) | Training and evaluation scripts |
| `models/ft1/` | **Production** LoRA adapter for ProsusAI/finbert, with its test metrics and train/val/test split | Scoring new news (`newsagent/polarity.py`) |
| `models/ft_filtered/` | Test metrics and split of the adapter retrained on the filtered labels (it did not beat `ft1`; its weights were deleted, retrain with `finetune_finbert_labelled.py --labels training/train_mix.csv`) | Comparison only |
| `evaluation/` | Point-in-time evaluation report (`eval_report.md` / `.json`); `cache/` and `eval_scores_cache.csv` are regenerable caches (git-ignored) | `newsagent/evaluate.py`, `newsagent/completion_eval.py` |
| `snapshots/` | Local database backups and old experiments (git-ignored, not needed to run anything) | `newsagent/relink.py` writes backups here |

## Running

- **Website / API:** just start the backend; the agent reads `news.db` here.
- **Refresh the news:** from `backend/`, run
  `python -m app.agents.sentiment.newsagent.pipeline --google-days 3 --psx-days 3`.
  This adds new articles and scores them. The first run downloads ProsusAI/finbert (~440 MB)
  from Hugging Face; the adapter is in `models/ft1`. The scheduled task
  `backend/scripts/mars_sentiment_refresh_task.xml` runs this every day at 19:30.
- **Use a different database** (for experiments only): set `MARS_SENTIMENT_DB_PATH` in `.env`.

## Not in this folder

The return evaluations also use share prices, which are shared with the other agents and are
not needed by the website. The 2021-2023 evaluation uses the stock price files and KSE-100 file read by
`app/ingestion/prices.py` (`data/raw/stocks/`, `data/raw/KSE_100_index.csv`). The 2024-2026
tests use the official PSX daily files in `data/raw/psx_eod/symbols/`, which the fundamentals
agent downloads (`app/agents/fundamentals/data/psx_official.py` on the fundamentals branch).
All of `data/raw/` is git-ignored, so these files are shared separately.
