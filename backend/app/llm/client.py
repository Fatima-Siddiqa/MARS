
"""Single LLM wrapper. Provider chosen by LLM_PROVIDER env var (ollama | groq).

All agents call complete(); never call a provider SDK/API directly elsewhere.
"""

import httpx

from app.core.config import get_settings


class LLMUnavailable(RuntimeError):
    """The requested LLM provider is not configured or available."""


def active_model() -> str:
    """Return the model configured for the active provider."""
    s = get_settings()
    return s.groq_model if s.llm_provider == "groq" else s.ollama_model


async def complete(
    prompt: str,
    system: str | None = None,
    temperature: float = 0.2,
    provider: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
    extra: dict | None = None,
    *,
    json_mode: bool = False,
    seed: int | None = None,
    timeout: float | None = None,
) -> str:
    """Complete an LLM request with optional per-call provider/model overrides."""
    s = get_settings()
    provider = provider or s.llm_provider

    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]

    seed = getattr(s, "llm_seed", None) if seed is None else seed
    request_timeout = timeout or getattr(s, "llm_timeout_s", 120)

    async with httpx.AsyncClient(timeout=request_timeout) as client:
        if provider == "groq":
            if not s.groq_api_key:
                raise LLMUnavailable("GROQ_API_KEY is not set")

            body: dict = {
                "model": model or s.groq_model,
                "messages": messages,
                "temperature": temperature,
            }

            if seed is not None:
                body["seed"] = seed
            if max_tokens:
                body["max_tokens"] = max_tokens
            if json_mode:
                body["response_format"] = {"type": "json_object"}

            body.update(extra or {})

            response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {s.groq_api_key}"},
                json=body,
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]

        if provider != "ollama":
            raise LLMUnavailable(f"Unsupported LLM provider: {provider}")

        options: dict = {"temperature": temperature}
        if seed is not None:
            options["seed"] = seed

        num_ctx = getattr(s, "ollama_num_ctx", None)
        if num_ctx is not None:
            options["num_ctx"] = num_ctx
        if max_tokens:
            options["num_predict"] = max_tokens

        body = {
            "model": model or s.ollama_model,
            "messages": messages,
            "stream": False,
            "options": options,
        }

        if json_mode:
            body["format"] = "json"

        response = await client.post(
            f"{s.ollama_base_url}/api/chat",
            json=body,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]


async def complete_json(
    prompt: str,
    system: str | None = None,
    temperature: float = 0.1,
    **kw,
) -> str:
    """Complete an LLM request with JSON output requested."""
    return await complete(
        prompt,
        system,
        temperature,
        json_mode=True,
        **kw,
    )


async def status() -> dict:
    """Check provider availability and, for Ollama, model installation."""
    s = get_settings()

    out = {
        "provider": s.llm_provider,
        "model": active_model(),
        "reachable": False,
        "model_installed": None,
        "detail": "",
    }

    if s.llm_provider == "groq":
        out["reachable"] = bool(s.groq_api_key)
        out["detail"] = "" if s.groq_api_key else "GROQ_API_KEY is empty"
        return out

    try:
        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.get(f"{s.ollama_base_url}/api/tags")
            response.raise_for_status()

        names = [
            item.get("name", "")
            for item in response.json().get("models", [])
        ]

        out["reachable"] = True
        want = s.ollama_model
        out["model_installed"] = any(
            name == want or name.split(":")[0] == want
            for name in names
        )
        out["installed_models"] = names

        if not out["model_installed"]:
            out["detail"] = f"Model '{want}' not installed. Run: ollama pull {want}"

    except httpx.HTTPError as exc:
        out["detail"] = (
            f"Ollama not reachable at {s.ollama_base_url} "
            f"({type(exc).__name__})"
        )

    return out
