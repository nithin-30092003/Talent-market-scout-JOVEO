"""LLM factory. Provider and model come from .env, so the agent is provider-agnostic.

`structured(schema)` returns a runnable that must yield a validated Pydantic object.
It retries once on malformed output and, if LLM_FALLBACK_MODEL is set, falls back
to a second model. Tests monkeypatch these two functions with fakes.
"""
from functools import lru_cache

from langchain.chat_models import init_chat_model

from config.settings import settings


@lru_cache(maxsize=4)
def get_chat_model(model: str | None = None):
    return init_chat_model(
        model or settings.llm_model,
        model_provider=settings.llm_provider,
        temperature=0,
        max_tokens=8000,
        timeout=120,
        max_retries=2,   # network-level retries (429 / 5xx)
    )


def structured(schema):
    primary = get_chat_model().with_structured_output(schema).with_retry(stop_after_attempt=2)
    if settings.llm_fallback_model:
        fallback = get_chat_model(settings.llm_fallback_model).with_structured_output(schema)
        return primary.with_fallbacks([fallback])
    return primary


def tool_model(tools):
    """Same resilience as structured(): retry on errors (e.g. 503 overloaded), then the fallback model."""
    primary = get_chat_model().bind_tools(tools).with_retry(stop_after_attempt=2)
    if settings.llm_fallback_model:
        return primary.with_fallbacks([get_chat_model(settings.llm_fallback_model).bind_tools(tools)])
    return primary
