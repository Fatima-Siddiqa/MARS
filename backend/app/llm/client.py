"""Single LLM wrapper. Provider chosen by LLM_PROVIDER env var (ollama | groq).

All agents call `complete()`; never call a provider SDK/API directly elsewhere.
"""
import httpx

from app.core.config import get_settings


class LLMUnavailable(RuntimeError):
    """The requested provider is not configured (e.g. no API key)."""


async def complete(
    prompt: str,
    system: str | None = None,
    temperature: float = 0.2,
    provider: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
    extra: dict | None = None,
) -> str:
    """provider / model override the LLM_PROVIDER / *_MODEL settings for one call."""
    s = get_settings()
    provider = provider or s.llm_provider
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    async with httpx.AsyncClient(timeout=120) as client:
        if provider == "groq":
            if not s.groq_api_key:
                raise LLMUnavailable("GROQ_API_KEY is not set")
            body = {"model": model or s.groq_model, "messages": messages,
                    "temperature": temperature}
            if max_tokens:
                body["max_tokens"] = max_tokens
            body.update(extra or {})
            r = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {s.groq_api_key}"},
                json=body,
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]

        r = await client.post(
            f"{s.ollama_base_url}/api/chat",
            json={
                "model": model or s.ollama_model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature},
            },
        )
        r.raise_for_status()
        return r.json()["message"]["content"]
