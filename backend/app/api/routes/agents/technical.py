from typing import Literal

from fastapi import APIRouter

from app.agents.registry import AGENTS
from app.agents.technical import model
from app.llm import client as llm
from app.schemas.agent_output import AgentName, AgentOutput

router = APIRouter(prefix="/agents/technical", tags=["agents"])


@router.get("/_meta/status")
async def technical_status() -> dict:
    """Is the trained model present, and is the local LLM (Ollama) reachable?"""
    bundle, card = model.load_bundle(), model.load_card()
    return {
        "model": {
            "loaded": bundle is not None,
            "error": model.LOAD_ERROR,
            "name": bundle["name"] if bundle else None,
            "trained_through": bundle["trained_through"] if bundle else None,
            "card_loaded": card is not None,
        },
        "llm": await llm.status(),
    }


@router.get("/{ticker}", response_model=AgentOutput)
async def run_technical(
    ticker: str,
    as_of: str | None = None,
    report: Literal["template", "auto", "llm", "refresh"] | None = None,
) -> AgentOutput:
    """`as_of` (YYYY-MM-DD) analyses the stock as of a past date; without it the date comes from
    TECHNICAL_REFERENCE_DATE (default data_end = the dataset's latest stock price date).

    `report`: auto = cached LLM report if it exists, else the template at once (never waits for the
    LLM); llm = generate with the local LLM now (cached afterwards); refresh = regenerate;
    template = never use the LLM. Default comes from TECHNICAL_REPORT_MODE (auto)."""
    return await AGENTS[AgentName.TECHNICAL].run(ticker.upper(), as_of, report)  # type: ignore[call-arg]
