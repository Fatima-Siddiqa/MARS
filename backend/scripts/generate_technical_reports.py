"""Pre-generate (and cache) the LLM reports for every stock, so the demo never waits.

    python -m scripts.generate_technical_reports                       # all 10 stocks, latest data
    python -m scripts.generate_technical_reports --as-of 2026-07-14    # pin the analysis date
    python -m scripts.generate_technical_reports HBL UBL --refresh     # selected stocks, regenerate

Needs Ollama running with OLLAMA_MODEL pulled (see docs/technical_agent_llm_report.md).
Reports are cached in data/processed/technical/reports/ keyed by a hash of the fact sheet, so they
are reused until the data, the model or the prompt changes.
"""

import argparse
import asyncio
import time

from app.agents.technical.agent import TechnicalAgent
from app.ingestion.prices import FILE_ALIASES
from app.llm import client as llm

DEFAULT = ["HBL", "HUBC", "OGDC", "UBL", "PPL", "PTCL", "SEARL", "LUCK", "SYS", "ENGROH"]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers", nargs="*", default=DEFAULT)
    ap.add_argument("--as-of", default=None)
    ap.add_argument("--refresh", action="store_true", help="ignore cached reports")
    a = ap.parse_args()

    st = await llm.status()
    print(f"LLM: {st['provider']} / {st['model']}  reachable={st['reachable']}  {st['detail']}")
    if not st["reachable"] or st["model_installed"] is False:
        raise SystemExit("Fix the LLM setup first (docs/technical_agent_llm_report.md).")

    agent = TechnicalAgent()
    mode = "refresh" if a.refresh else "llm"
    for t in a.tickers:
        t = t.upper()
        if t not in FILE_ALIASES and t not in DEFAULT:
            print(f"  {t}: skipped (unknown ticker)")
            continue
        t0 = time.perf_counter()
        out = await agent.run(t, a.as_of, mode)
        r = out.metrics.get("report", {})
        print(
            f"  {t:7s} {r.get('source', '?'):8s} verified={r.get('verified')} "
            f"cached={r.get('cached')} attempts={r.get('attempts')} "
            f"{time.perf_counter() - t0:5.1f}s"
            + (
                f"  NOTE: {r['notes'][-1]}"
                if r.get("notes") and r.get("source") == "template"
                else ""
            )
        )


if __name__ == "__main__":
    asyncio.run(main())
