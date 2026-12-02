from typing import Literal

from fastapi import APIRouter

from app.agents.fx import scoring
from app.agents.registry import AGENTS
from app.ingestion.fx import FX_DIR, load_fx
from app.llm import client as llm
from app.schemas.agent_output import AgentName, AgentOutput

router = APIRouter(prefix="/agents/fx", tags=["agents"])


@router.get("/_meta/status")
async def fx_status() -> dict:
    """Is the SBP FX data present, has the walk-forward evaluation been run, is Ollama reachable?"""
    fx, card = load_fx(), scoring.load_card()
    return {
        "fx_data": {
            "loaded": fx is not None,
            "folder": str(FX_DIR),
            "currencies": list(fx.columns) if fx is not None else [],
            "first": str(fx.index[0].date()) if fx is not None else None,
            "last": str(fx.index[-1].date()) if fx is not None else None,
        },
        "evaluation": {
            "loaded": card is not None,
            "oos_period": card.get("oos_period") if card else None,
            "skill_index": card.get("skill_index") if card else None,
        },
        "llm": await llm.status(),
    }


@router.get("/{ticker}", response_model=AgentOutput)
async def run_fx(
    ticker: str,
    as_of: str | None = None,
    report: Literal["template", "auto", "llm", "refresh"] | None = None,
) -> AgentOutput:
    """`as_of` (YYYY-MM-DD) analyses the stock as of a past date; without it the date follows
    TECHNICAL_REFERENCE_DATE (shared with the technical agent). `report`: auto | llm | refresh |
    template, default FX_REPORT_MODE (auto)."""
    return await AGENTS[AgentName.FX].run(ticker.upper(), as_of, report)  # type: ignore[call-arg]
