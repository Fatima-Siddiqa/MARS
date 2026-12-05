from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    app_env: str = "development"
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:3000"

    database_url: str = "postgresql+psycopg://mars:mars@localhost:5432/mars"

    llm_provider: Literal["ollama", "groq"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    llm_timeout_s: float = 180.0  # a 7-8B model on CPU can need a minute or more per report
    ollama_num_ctx: int = 4096  # Ollama may default to 2048 and silently truncate long prompts
    llm_seed: int = 7  # fixed seed -> repeatable wording for the same fact sheet

    # Technical agent. "auto": use a cached LLM report if one exists, otherwise answer at once with
    # the template (never blocks on the LLM). "llm": always generate with the LLM.
    # "template": never use the LLM.
    technical_report_mode: Literal["auto", "llm", "template"] = "auto"
    # Demo/testing: when no as_of is given, analyse each stock at its own last data date so the
    # (real) staleness penalty does not hide everything else. Keep False in production.
    # Kept for backward compatibility: True is the same as TECHNICAL_REFERENCE_DATE=per_stock.
    technical_demo_mode: bool = False
    # Date the technical agent analyses "as of" when a request gives no as_of (it also drives the
    # freshness part of confidence):
    #   data_end   latest price date across the stock files = the dataset snapshot (default;
    #              right for an offline dataset: stocks that stop earlier ARE stale and say so)
    #   today      the real current date (use with live data)
    #   per_stock  each stock at its own last date (never stale; demos only)
    #   YYYY-MM-DD a fixed date, e.g. 2026-10-08
    technical_reference_date: str = "data_end"

    # FX Impact agent report mode (same meaning as technical_report_mode). The FX agent uses the
    # same reference ("as of") date rule as the technical agent so the two always line up.
    fx_report_mode: Literal["auto", "llm", "template"] = "auto"

    ticker_map_path: Path = REPO_ROOT / "data" / "ticker_map.csv"

    @field_validator("technical_reference_date")
    @classmethod
    def _check_reference_date(cls, v: str) -> str:
        v = v.strip().lower()
        if v in ("data_end", "today", "per_stock"):
            return v
        try:
            date.fromisoformat(v)
        except ValueError as exc:
            raise ValueError(
                "TECHNICAL_REFERENCE_DATE must be data_end, today, per_stock or YYYY-MM-DD"
            ) from exc
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
