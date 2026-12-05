# Technical agent: running the local LLM report (Ollama)

The numbers (probabilities, score, stance, confidence, drivers) are computed by the model.
**The LLM only writes the text**, from a numbered fact sheet, and its output is checked before it is
shown. If Ollama is off or the text fails the checks, the page falls back to a template report and
says so. Nothing breaks.

```
price files -> features -> trained model -> FACT SHEET (D1, M1, T1, I1, R1, Q1 ...)
            -> Ollama writes JSON (cites fact ids)
            -> verifier: stance matches, ids exist, every number is in the fact sheet,
               no forecast wording, reliability caveat present   (1 retry, then template)
            -> cached on disk -> API -> UI
```

## 1. One-time setup

### a) Train the model artifact (about 2 to 4 minutes)

```powershell
cd "C:\Users\fatim\Documents\FYP 2026\MARS GitHub Repo\MARS\backend"
.\.venv\Scripts\Activate.ps1
python -m scripts.train_technical_model
```

This writes `data/processed/technical/technical_model.joblib` and `technical_model_card.json`, and
prints the out-of-sample model card. Use `--boot 1000` for tighter intervals (slower).
No new Python packages are needed.

### b) Install Ollama and pull a model (no API key, no account)

1. Install from <https://ollama.com/download> (Windows installer). It starts a background service
   on `http://localhost:11434` automatically.
2. Pull the model (about 4.7 GB, once):

```powershell
ollama pull llama3.1:8b
ollama list
```

3. Check the service responds:

```powershell
Invoke-RestMethod http://localhost:11434/api/tags
```

Model options (set `OLLAMA_MODEL`): `llama3.1:8b` (default, good JSON discipline), `qwen2.5:7b`
(similar quality), `llama3.2:3b` (faster on weak laptops, fails verification more often and then
falls back to the template). Without a GPU expect roughly 30 to 120 seconds per report the first
time (model loading plus generation); after that the result is cached.

### c) Environment variables

Add to the repo-root `.env` (all optional; these are the defaults except the last two):

```
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b
LLM_TIMEOUT_S=240
OLLAMA_NUM_CTX=4096
TECHNICAL_REPORT_MODE=auto
TECHNICAL_DEMO_MODE=true
```

* `TECHNICAL_REPORT_MODE`: `auto` (cached LLM report if present, otherwise answer instantly with
  the template; never blocks), `llm` (always wait for the LLM), `template` (never use the LLM).
* `TECHNICAL_DEMO_MODE=true`: your price files end in July 2026, so by default every stock is
  "stale" and confidence is cut. Demo mode analyses each stock at its own last date. Set it back to
  `false` once you have fresh data.
* Using Groq instead: `LLM_PROVIDER=groq` and `GROQ_API_KEY=...` (not needed for Ollama).

## 2. Run everything

Terminal 1, backend:

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --reload --port 8000
```

Terminal 2, frontend:

```powershell
cd frontend
npm run dev
```

Open <http://localhost:3000>, pick a stock, open **Company Analysis**. You will see the numbers and a
"Template text" badge within a second, then a spinner ("Writing the report with the local LLM"),
then the badge changes to **Local LLM · llama3.1:8b · numbers verified**.

Pre-generate every stock's report before a demo (so nothing waits on stage):

```powershell
cd backend
python -m scripts.generate_technical_reports               # all 23 stocks
python -m scripts.generate_technical_reports HBL UBL --refresh
```

## 3. Handy commands

```powershell
# is the model loaded and is Ollama reachable / is the model pulled?
Invoke-RestMethod http://localhost:8000/agents/technical/_meta/status | ConvertTo-Json -Depth 5

# fast answer (cached LLM report or template)
Invoke-RestMethod "http://localhost:8000/agents/technical/HBL"
# wait for the LLM to write it / force a rewrite
Invoke-RestMethod "http://localhost:8000/agents/technical/HBL?report=llm"
Invoke-RestMethod "http://localhost:8000/agents/technical/HBL?report=refresh"

# CLI without the web app
python -m scripts.run_technical HBL --report llm
pytest tests/unit -q
```

## 4. Troubleshooting

| Symptom | Meaning / fix |
|---|---|
| Badge stays "Template text", note says `ConnectError` | Ollama is not running. Start the Ollama app, or run `ollama serve`. |
| Note says model not found / `status` shows `model_installed: false` | Run `ollama pull llama3.1:8b` (or set `OLLAMA_MODEL` to a model in `ollama list`). |
| Note says `ReadTimeout` | The laptop is slow. Raise `LLM_TIMEOUT_S` (e.g. 400) or use a smaller model. |
| Note says `failed verification twice` | The model wrote a number or claim that is not in the facts. That is the safety net working. Try `qwen2.5:7b` or regenerate. |
| Warning "Trained model unavailable" and a rule-based result | Run `python -m scripts.train_technical_model`. |
| Warning "Stale data" and tiny confidence | Set `TECHNICAL_DEMO_MODE=true`, or load fresher prices. |
| Port 11434 busy | Another Ollama instance is running; close it or change `OLLAMA_BASE_URL`. |

## 5. What is guaranteed about the text

* The LLM never sees raw prices and never chooses the stance, probabilities or evidence.
* Every number in the text appears in the fact sheet; every finding cites fact ids (hover the grey
  tags in the UI to read the exact fact); forecasting phrases ("will rise", "you should buy") are
  rejected; the reliability caveat must be present while the directional signal is unproven.
* The sentence "not a forecast" is appended by code, not by the model.
* Reports are cached by a hash of the fact sheet + model name + prompt version, so they are reused
  until the data, the model or the prompt changes. Cached files live in
  `data/processed/technical/reports/`; delete the folder to clear them.
