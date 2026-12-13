"""LLM access. The provider and model are settings in .env, so the same code
runs on Gemini, Claude or OpenAI.

Two entry points:
  structured(schema, messages)  -> a validated Pydantic object (retries + fallback model)
  tool_model(tools)             -> the chat model with tools bound (for the fetch agent)

Tests replace these with fakes through `set_overrides`.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Callable, TypeVar

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel

load_dotenv()

T = TypeVar("T", bound=BaseModel)

# Test hooks: when set, used instead of real models.
_structured_override: Callable[[type[BaseModel], list[Any]], BaseModel] | None = None
_tool_model_override: Callable[[list[Any]], Runnable] | None = None


def set_overrides(structured=None, tool_model=None) -> None:
    global _structured_override, _tool_model_override
    _structured_override = structured
    _tool_model_override = tool_model


@lru_cache(maxsize=4)
def _chat_model(provider: str, model: str):
    # temperature 0: we want the same parse / plan for the same request.
    # (Current Gemini models use fixed sampling and warn if a temperature is passed.)
    # Gemini 3 "thinks" by default, which made each call take 30-60 s. These calls are
    # parsing / extraction, so low reasoning effort keeps a live run to about a minute.
    if provider == "google_genai":
        extra = {"reasoning_effort": os.getenv("LLM_REASONING_EFFORT", "low")}
    else:
        extra = {"temperature": 0}
    return init_chat_model(model, model_provider=provider, timeout=60, max_retries=2, **extra)


def _main_model():
    return _chat_model(os.getenv("LLM_PROVIDER", "google_genai"), os.getenv("LLM_MODEL", "gemini-3.7-flash"))


def _fallback_model():
    provider = os.getenv("FALLBACK_PROVIDER") or os.getenv("LLM_PROVIDER", "google_genai")
    model = os.getenv("FALLBACK_MODEL")
    return _chat_model(provider, model) if model else None


def _validate(schema: type[T]) -> Callable[[Any], T]:
    """Raise on None / wrong type so with_retry and with_fallbacks kick in."""

    def check(result: Any) -> T:
        if isinstance(result, schema):
            return result
        if isinstance(result, dict):  # some providers return a dict
            return schema.model_validate(result)
        raise ValueError(f"Model did not return a valid {schema.__name__}: {result!r}")

    return check


def _structured_chain(model, schema: type[T]) -> Runnable:
    return (model.with_structured_output(schema) | RunnableLambda(_validate(schema))).with_retry(
        stop_after_attempt=2
    )


def structured(schema: type[T], messages: list[Any]) -> T:
    """Call the LLM and get back a validated `schema` instance.

    Main model is tried twice; if it still fails (malformed output, API error)
    the fallback model is tried twice. If everything fails the exception
    propagates and the calling node decides what to do.
    """
    if _structured_override is not None:
        return _structured_override(schema, messages)  # type: ignore[return-value]
    chain = _structured_chain(_main_model(), schema)
    fallback = _fallback_model()
    if fallback is not None:
        chain = chain.with_fallbacks([_structured_chain(fallback, schema)])
    return chain.invoke(messages)


def tool_model(tools: list[Any]) -> Runnable:
    """Chat model with tools bound; the model decides which calls to make."""
    if _tool_model_override is not None:
        return _tool_model_override(tools)
    main = _main_model().bind_tools(tools)
    fallback = _fallback_model()
    return main.with_fallbacks([fallback.bind_tools(tools)]) if fallback is not None else main
