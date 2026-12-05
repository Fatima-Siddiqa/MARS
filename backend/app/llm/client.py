"""Single LLM wrapper. Provider chosen by LLM_PROVIDER env var (ollama | groq).

All agents call `complete()` / `complete_json()`; never call a provider SDK/API directly elsewhere.
`complete()` keeps its original signature; the extra options below are keyword-only additions.
"""

import httpx

from app.core.config import get_settings


class LLMUnavailable(RuntimeError):
    """The LLM could not be reached or returned something unusable (callers fall back)."""


def active_model() -> str:
    s = get_settings()
    return s.groq_model if s.llm_provider == "groq" else s.ollama_model


async def complete(
    prompt: str,
    system: str | None = None,
    temperature: float = 0.2,
    *,
    json_mode: bool = False,
    seed: int | None = None,
    max_tokens: int | None = None,
    timeout: float | None = None,
) -> str:
    s = get_settings()
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    seed = s.llm_seed if seed is None else seed
    try:
        async with httpx.AsyncClient(timeout=timeout or s.llm_timeout_s) as client:
            if s.llm_provider == "groq":
                body: dict = {
                    "model": s.groq_model,
                    "messages": messages,
                    "temperature": temperature,
                    "seed": seed,
                }
                if max_tokens:
                    body["max_tokens"] = max_tokens
                if json_mode:
                    body["response_format"] = {"type": "json_object"}
                r = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {s.groq_api_key}"},
                    json=body,
                )
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]

            options: dict = {"temperature": temperature, "seed": seed, "num_ctx": s.ollama_num_ctx}
            if max_tokens:
                options["num_predict"] = max_tokens
            body = {
                "model": s.ollama_model,
                "messages": messages,
                "stream": False,
                "options": options,
            }
            if json_mode:
                body["format"] = "json"
            r = await client.post(f"{s.ollama_base_url}/api/chat", json=body)
            if r.status_code >= 400:  # Ollama puts the real reason (e.g. out of memory) in the body
                try:
                    reason = r.json().get("error") or r.text
                except ValueError:
                    reason = r.text
                raise LLMUnavailable(
                    f"Ollama HTTP {r.status_code} for model '{s.ollama_model}': {reason[:300]}"
                )
            return r.json()["message"]["content"]
    except httpx.HTTPError as exc:
        raise LLMUnavailable(f"{type(exc).__name__}: {exc}") from exc


async def complete_json(
    prompt: str, system: str | None = None, temperature: float = 0.1, **kw
) -> str:
    """Same as `complete` but asks the provider for strict JSON output."""
    return await complete(prompt, system, temperature, json_mode=True, **kw)


async def status() -> dict:
    """Is the configured LLM reachable, and is the configured model installed? (Ollama only)."""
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
            r = await client.get(f"{s.ollama_base_url}/api/tags")
            r.raise_for_status()
        names = [m.get("name", "") for m in r.json().get("models", [])]
        out["reachable"] = True
        want = s.ollama_model
        out["model_installed"] = any(n == want or n.split(":")[0] == want for n in names)
        out["installed_models"] = names
        if not out["model_installed"]:
            out["detail"] = f"Model '{want}' not installed. Run: ollama pull {want}"
    except httpx.HTTPError as exc:
        out["detail"] = f"Ollama not reachable at {s.ollama_base_url} ({type(exc).__name__})"
    return out
