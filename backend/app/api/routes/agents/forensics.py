from fastapi import APIRouter

from app.agents.forensics.model import load_report
from app.agents.registry import AGENTS
from app.schemas.agent_output import AgentName, AgentOutput

router = APIRouter(prefix="/agents/forensics", tags=["agents"])


@router.get("/{ticker}", response_model=AgentOutput)
async def run_forensics(ticker: str, as_of: str | None = None) -> AgentOutput:
    """`as_of` (YYYY-MM-DD) uses only statements and models available on that date."""
    return await AGENTS[AgentName.FORENSICS].run(ticker.upper(), as_of)  # type: ignore[call-arg]


@router.get("/models/report")
async def model_report() -> dict:
    """Evaluation report written by scripts/forensics_train.py (empty if never trained)."""
    return load_report()
