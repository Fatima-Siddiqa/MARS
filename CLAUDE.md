# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

MARS turns a PSX (Pakistan Stock Exchange) ticker into an explainable BUY / HOLD / AVOID recommendation.
Six specialist agents run in parallel (fan-out); a synthesis step fuses their outputs (fan-in). It is a
decision-support tool only: it never places trades. Final Year Project with three members; each owns
specific agents (see the Ownership table in `README.md`) and builds the backend + frontend pieces for them.

## Commands

Backend (run from `backend/`, venv at repo-root `.venv/` or `backend/.venv/`):

```bash
pip install -e ".[dev]"                      # add ".[dev,sentiment-model]" for torch/transformers (FinBERT)
uvicorn app.main:app --reload                # API on :8000, docs at /docs
pytest                                       # all tests (testpaths set in pyproject.toml)
pytest tests/unit/test_technical_agent.py::test_name   # single test
ruff check .                                 # lint (CI runs exactly ruff + pytest)
alembic revision --autogenerate -m "msg" && alembic upgrade head
python -m scripts.run_technical HBL [--as-of 2026-07-14] [--chart]   # run one agent from CLI
python -m scripts.technical_eval             # technical walk-forward evaluation
python -m app.agents.sentiment.newsagent.pipeline --help   # news collect -> FinBERT score pipeline
python -m app.ingestion.psx_eod                            # refresh official PSX daily prices
python -m app.agents.fundamentals.data.psx_official        # official PSX fundamentals (--whole-market)
python -m app.agents.fundamentals.data.validate_official   # must report "ok": true
python -m app.agents.fundamentals.pipeline                 # full daily refresh (scheduled 19:00)
python -m app.agents.fundamentals.valuation.train          # retrain valuation model + test report
python -m app.agents.fundamentals.valuation.calibrate      # recalibrate BUY/HOLD/AVOID threshold
python -m app.agents.fundamentals.valuation.confidence     # track-record confidence + validation (docs/fundamentals_confidence.md)
python -m app.agents.fundamentals.data.auto_extract --check  # auto-reader accuracy vs keyed values
```

The fundamentals auto-reader needs `pdftotext`/`pdftoppm` (poppler) and Tesseract OCR
(`C:\Program Files\Tesseract-OCR`). Write files with `encoding="utf-8"`: the Windows default (cp1252)
corrupts non-ASCII characters.

Frontend (run from `frontend/`): `npm run dev` (:3000), `npm run lint`, `npm run build`. CI runs
`npm ci && npm run lint && npm run build`. There is no frontend test runner configured.

Macro service (separate package, run from `agents/macro/`): `pip install -e ".[dev]"`, `pytest`,
`macro-agent serve --port 8010` (the backend's macro adapter calls it), `macro-agent score --ticker OGDC`.

Full stack: `docker compose up --build` (Postgres + backend); `docker compose --profile ollama up` adds a local LLM.

## Architecture

**The shared contract is the core of the design.** Every agent returns `AgentOutput`
(`backend/app/schemas/agent_output.py`): stance, score in [-1, 1], confidence in [0, 1], summary,
key_findings, risks, `evidence` (every claim needs an `Evidence` source) and a free-form `metrics` dict
for agent-specific numbers / chart data. Synthesis and the frontend only consume this shape. Changing it
requires bumping `SCHEMA_VERSION`, updating `docs/agent_contract.md`, and approval from all three
members, so put new agent-specific data in `metrics` instead.

**Agent lifecycle.** Agents subclass `BaseAgent` (`app/agents/base.py`) and implement
`async analyze(ticker)`. Callers always use `run()`, which times the call and converts
`NotImplementedError` into `status=unavailable` and any other exception into `status=error`. This is the
graceful-degradation mechanism: one broken agent never breaks `/recommendation`. All agent instances
live in `app/agents/registry.py` (`AGENTS` dict keyed by `AgentName`); routes look agents up there.

**Request flow.** `GET /agents/{name}/{ticker}` (routes in `app/api/routes/agents/`) runs one agent.
`GET /recommendation/{ticker}` runs all agents with `asyncio.gather`, then
`app/synthesis/baseline_average.py` computes a confidence-weighted average (BUY >= 0.25, AVOID <= -0.25).
The baseline is kept permanently as the fallback and as the evaluation baseline for the planned
regime-aware synthesis. LangGraph orchestration (`app/orchestration/`) is planned but not built.

**Agent status:**
- `technical/`: built. Reads PSX OHLCV via `app/ingestion/prices.py`: the FYP xlsx files in
  `data/raw/stocks/` (adjusted, end mid-2026), extended with official unadjusted PSX daily closes from
  `app/ingestion/psx_eod.py` (`data/raw/psx_eod/eod.csv`). Supports `as_of`.
- `sentiment/`: built. `sentiment/agent.py` is the `AgentOutput` adapter; `sentiment/newsagent/` is a
  self-contained package (RSS/PSX ingestion, entity linking, dedup, FinBERT scoring, aggregation
  engine). The API request only *reads* pre-scored articles from SQLite `sentiment/data/news.db`
  (committed; `MARS_SENTIMENT_DB_PATH` overrides it for experiments); it never loads FinBERT. Scoring
  happens offline via `newsagent/pipeline.py` (scheduled daily at 19:30). All sentiment data (news.db,
  company/sector CSVs, training labels, LoRA adapters, evaluation outputs) lives in
  `sentiment/data/`, with paths in `newsagent/config.py` and a README there. Covers the team's 23
  companies (`sentiment/data/companies.csv`); the published evaluation covers the original 10.
  Scoring uses FinBERT with the fine-tuned PSX LoRA adapter merged in (`newsagent/polarity.py`; adapter
  at `sentiment/data/models/ft1/adapter`; override with `FINBERT_ADAPTER`). The stock score is the
  recency-weighted raw net tone (`aggregation="raw_tone"`); results and caveats are in
  `docs/sentiment_evaluation/completion_results.md`. Scores are labelled `ProsusAI/finbert+lora@T=1.0`
  and the agent warns if any article in the window was scored without LoRA. Confidence =
  relevance-weighted mean FinBERT top-class probability; coverage is `metrics["quality"]`.
  Political news (feeds `politics_*` in `newsagent/config.py`, keywords in
  `political_keywords.csv`) is linked only to a separate `political`/`PK` bucket and reported in
  `metrics["political"]` as context; it never enters `finalize()` or any stock score. Political-feed
  articles can never reach the market/sector buckets (`entities.link_article`). Back-fill history with
  `pipeline --political-since YYYY-MM-DD`.
- `macro/`: built as a thin HTTP adapter. The real logic is the standalone `agents/macro/` package
  (repo root, its own pyproject/tests), served on `MACRO_AGENT_URL` (default `http://localhost:8010`).
  If that service is not running, the macro agent degrades instead of failing.
- `fundamentals/`: built on `aneeqa/fundamentals-agent` (design + results: `docs/fundamentals_agent.md`;
  data: `docs/fundamentals_data.md`). Official PSX data only: standalone statements, `published_at`
  from dated PSX filings, point-in-time snapshots (`data/loader.py`), ratios, PSX-wide sector peers, a
  gradient-boosted valuation model trained on all PSX companies (`valuation/`, target = log market cap
  minus the market median log P/E) and a BUY/HOLD/AVOID call calibrated on later returns. The call is in
  `metrics["call"]`; stance/score/confidence carry the same decision. Model and data live in the
  git-ignored `data/` folder (rebuild with the pipeline). Do not merge the old `wip/fundamentals-agent`
  branch (unverified draft).
- `fx/`, `forensics/`: stubs that raise `NotImplementedError`.

**Backend services:**
- LLM calls go only through `app/llm/client.py`, which switches between Ollama and Groq via `LLM_PROVIDER`.
- Settings come from `app/core/config.py`, which reads the repo-root `.env`.
- The DB engine is lazy, so tests never need Postgres. The `analysis_runs` / `agent_results` tables exist but nothing writes to them yet.

**Data:** `data/raw/` and `data/processed/` are gitignored (only `data/ticker_map.csv` is committed),
so the agents that read local files need the files copied in by hand.

**Frontend** (Next.js 16 App Router, React 19, Tailwind 4):
- `lib/useAgents.ts` fetches each agent independently; every card has its own loading, error and retry state.
- `lib/api.ts` `fetchAgent()` decides, per agent, whether to call the live backend or `data/mock.ts`.
  Technical, sentiment, macro and fundamentals are live (all but technical are mocked when
  `NEXT_PUBLIC_USE_MOCK=true`); fx and forensics are mocked. The company page also shows
  `components/fundamentals/FundamentalsPanel.tsx` (reads `/agents/fundamentals/{ticker}/analysis`).
- Each live agent needs an adapter that maps the backend `AgentOutput` to the UI `AgentOutput` in
  `lib/types.ts` (see `lib/technical-adapter.ts`).
- `NEXT_PUBLIC_*` flags (`USE_MOCK`, `USE_MOCK_TECHNICAL`, `TECH_AS_OF`) are documented in
  `frontend/.env.example`; copy it to `.env.local`.
- The company page (`components/company/CompanyTechnicalView.tsx`) shows per-agent deep-dive views.
- The selected ticker is shared through `lib/ticker-context.tsx`.
- Read `frontend/AGENTS.md`: this Next.js version has breaking changes, so check `node_modules/next/dist/docs/` before writing Next.js code.

## Conventions

- Adding an agent:
  - Implement `analyze()` in `backend/app/agents/<name>/agent.py`.
  - Put data fetching in `app/ingestion/` and route LLM calls through `llm/client.py`.
  - Add tests in `backend/tests/unit/`, with fixtures in `tests/fixtures/`.
  - Add or extend a route in `app/api/routes/agents/` and include its router in `app/main.py`.
  - Add a frontend adapter in `lib/api.ts`.
- Git:
  - `main` is protected (PR + 1 approval + passing CI); `dev` is the integration branch.
  - Branch names: README says `feat/<area>-<short>`, but in practice members prefix branches with their own
    name (`aneeqa/...`, `fatima/...`, `mariam/...`).
  - New branches must not track `origin/dev`, or a plain `git push` goes to `dev`. Push with
    `git push -u origin <branch>`.
  - `frontend/.venv/` is a stray local Python venv; run `npm run lint` on project dirs if it reports errors there.
  - Never commit `.env` or raw data.
- Ruff: line length 100, target py311, rules E/F/I/UP.
