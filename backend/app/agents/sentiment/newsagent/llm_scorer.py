"""Target-aware LLM scoring of news (docs/sentiment_completion_plan.md, scorer S2 / S3).

Each (article, company) pair is scored with the question of Lopez-Lira & Tang (J. Financial
Economics, 2026; arXiv 2304.07619, rev. Oct 2025): is this headline good or bad for the stock
price of the named company in the short term? YES = +1, NO = -1, UNKNOWN = 0. Judging
sentiment for a specific company follows the 2025 target-level results (Muhammad & Rospocher,
Algorithms 18(1):46; SILC-EFSA, COLING 2025).

Look-ahead: the model (gpt-oss-120b, knowledge cutoff June 2024) is judged only on news from
July 2024 on, which is outside its training window (Sarkar & Vafa, ICML 2025; He et al.,
2025). `masked=True` replaces the company's names with "the company" (distraction check,
Glasserman & Lin 2023; Gao, Jiang & Yan 2025).

All calls go through app/llm/client.py. Answers are cached in article_target_scores, so a
headline is never sent twice for the same model and prompt version.

    python -m app.agents.sentiment.newsagent.llm_scorer --since 2024-07-01 [--limit N]
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sqlite3
import time

import httpx

from app.agents.sentiment.newsagent import config
from app.agents.sentiment.newsagent.database import create_database
from app.agents.sentiment.newsagent.entities import load_companies
from app.core.config import get_settings
from app.llm.client import LLMUnavailable, complete

PROMPT_VERSION = "lt2025-v1"
MASKED_PROMPT_VERSION = "lt2025-v1-masked"
SYSTEM = ("You are a financial expert with stock recommendation experience. Answer with exactly "
          "one word: YES, NO or UNKNOWN.")
TEMPLATE = ("Forget all your previous instructions. Pretend you are a financial expert with stock "
            "recommendation experience. Answer \"YES\" if good news, \"NO\" if bad news, or "
            "\"UNKNOWN\" if uncertain. Is this headline good or bad for the stock price of "
            "{company} in the short term?\n\nHeadline: {headline}")
TONE = {"YES": 1.0, "NO": -1.0, "UNKNOWN": 0.0, "INVALID": 0.0}
# Fixed for the scorer (not GROQ_MODEL): its training cutoff defines which news is testable.
MODEL = "openai/gpt-oss-120b"  # knowledge cutoff June 2024
TRAINING_CUTOFF = "2024-06-30"
REASONING = {"reasoning_effort": "low", "include_reasoning": False}
MAX_TOKENS = 300  # the reasoning tokens count here; the answer itself is one word
MAX_CONCURRENCY = 2
MAX_RETRIES = 6


class RateLimited(RuntimeError):
    """Daily request limit reached: the run stops; scored pairs are already saved."""


def model_name() -> str:
    return MODEL


def available() -> bool:
    return bool(get_settings().groq_api_key)


def _company(ticker: str) -> dict:
    for c in load_companies():
        if c["ticker"] == ticker:
            return c
    raise KeyError(ticker)


def company_names(ticker: str) -> list[str]:
    c = _company(ticker)
    names = [c["company_name"], *[a for a in (c.get("aliases") or "").split("|") if a]]
    return sorted({n.strip() for n in names if n.strip()}, key=len, reverse=True)


def mask(headline: str, ticker: str) -> str:
    """Replace every name of the company (longest first) with 'the company'."""
    out = headline
    for n in company_names(ticker) + [ticker]:
        out = re.sub(rf"(?<!\w){re.escape(n)}(?:'s)?(?!\w)", "the company", out,
                     flags=re.IGNORECASE)
    return out


def prompt(headline: str, ticker: str, masked: bool = False) -> str:
    company = "the company" if masked else _company(ticker)["company_name"]
    text = mask(headline, ticker) if masked else headline
    return TEMPLATE.format(company=company, headline=text.strip())


def parse(answer: str) -> str:
    """First of YES / NO / UNKNOWN in the answer; INVALID if none (scored as 0)."""
    m = re.search(r"\b(YES|NO|UNKNOWN)\b", answer.upper())
    return m.group(1) if m else "INVALID"


async def _ask(headline: str, ticker: str, masked: bool, sem: asyncio.Semaphore) -> tuple:
    async with sem:
        for attempt in range(MAX_RETRIES):
            try:
                raw = await complete(prompt(headline, ticker, masked), system=SYSTEM,
                                     temperature=0.0, provider="groq", model=model_name(),
                                     max_tokens=MAX_TOKENS, extra=REASONING)
                return parse(raw), raw
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in (429, 500, 502, 503):
                    raise
                wait = float(exc.response.headers.get("retry-after") or 2 ** attempt)
                await asyncio.sleep(min(wait, 60))
            except httpx.TransportError:  # timeouts, dropped connections: retry with back-off
                await asyncio.sleep(min(2 ** attempt, 60))
        raise RateLimited("LLM retries exhausted (daily limit reached or network down?)")


async def score_pairs(pairs: list[tuple[str, str]], masked: bool = False) -> list[tuple]:
    """[(headline, ticker)] -> [(label, raw)] in the same order."""
    if not available():
        raise LLMUnavailable("GROQ_API_KEY is not set")
    sem = asyncio.Semaphore(MAX_CONCURRENCY)
    return list(await asyncio.gather(*(_ask(h, t, masked, sem) for h, t in pairs)))


def pending(conn: sqlite3.Connection, since: str | None, masked: bool = False,
            limit: int | None = None) -> list[sqlite3.Row]:
    pv = MASKED_PROMPT_VERSION if masked else PROMPT_VERSION
    q = """
        SELECT a.id, a.headline, e.entity_id AS ticker, a.effective_at
        FROM articles a JOIN article_entities e ON e.article_id = a.id
        WHERE e.entity_type = 'ticker' AND a.headline IS NOT NULL AND a.headline != ''
          AND (? IS NULL OR a.effective_at >= ?)
          AND NOT EXISTS (SELECT 1 FROM article_target_scores t WHERE t.article_id = a.id
                          AND t.ticker = e.entity_id AND t.model = ? AND t.prompt_version = ?)
        ORDER BY a.effective_at DESC
    """
    rows = conn.execute(q, (since, since, model_name(), pv)).fetchall()
    return rows[:limit] if limit else rows


def score_database(conn: sqlite3.Connection, since: str | None = None, masked: bool = False,
                   limit: int | None = None, batch: int = 40) -> dict:
    """Score every linked (article, company) pair not yet scored; returns counts."""
    pv = MASKED_PROMPT_VERSION if masked else PROMPT_VERSION
    rows = pending(conn, since, masked, limit)
    done, labels, t0 = 0, {}, time.time()
    stopped = None
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        try:
            res = asyncio.run(score_pairs([(r["headline"], r["ticker"]) for r in chunk], masked))
        except RateLimited as exc:
            stopped = str(exc)  # resume on the next run: everything scored so far is saved
            break
        conn.executemany(
            "INSERT OR REPLACE INTO article_target_scores "
            "(article_id, ticker, model, prompt_version, label, tone, raw) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(r["id"], r["ticker"], model_name(), pv, lab, TONE[lab], raw)
             for r, (lab, raw) in zip(chunk, res, strict=True)])
        conn.commit()
        done += len(chunk)
        for lab, _ in res:
            labels[lab] = labels.get(lab, 0) + 1
    return {"scored": done, "pending_before": len(rows), "labels": labels, "stopped": stopped,
            "model": model_name(), "prompt_version": pv, "seconds": round(time.time() - t0)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Target-aware LLM scoring of linked news")
    ap.add_argument("--since", default="2024-07-01",
                    help="only news on/after this date (model knowledge cutoff June 2024)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--masked", action="store_true")
    a = ap.parse_args()
    conn = create_database(config.DB_PATH)
    try:
        print(score_database(conn, a.since, a.masked, a.limit))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
