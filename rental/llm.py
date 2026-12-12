"""Which chat model to use. Claude by default; Gemini with LLM_PROVIDER=google (the copilot
project already has a free Google AI Studio key). Returns None when no credentials are set, and
everything that uses an LLM has a path that works without one."""
from __future__ import annotations

import os
from functools import lru_cache

from langchain_core.language_models import BaseChatModel


def provider() -> str:
    return os.environ.get("LLM_PROVIDER", "anthropic").lower()


def configured() -> bool:
    if os.environ.get("LLM") == "off":
        return False
    if provider() == "google":
        return bool(os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"))
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    # `ant auth login` stores a profile the Anthropic SDK reads without any environment variable.
    return os.path.isdir(os.path.expanduser("~/.config/anthropic"))


@lru_cache(maxsize=1)
def chat_model() -> BaseChatModel | None:
    if not configured():
        return None
    if provider() == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=os.environ.get("LLM_MODEL", "gemini-3.5-flash"),
            google_api_key=os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"),
            max_output_tokens=4096,
        )
    from langchain_anthropic import ChatAnthropic

    from rental import tracing
    if tracing.enabled():
        # The Anthropic SDK emits its own OpenTelemetry span per request, and Langfuse picks up
        # every span; together with the LangChain callback each model call would be recorded
        # twice and its tokens counted twice. Keep the callback: it also has the agent and tools.
        os.environ.setdefault("ANTHROPIC_OPEN_TELEMETRY", "false")
    return ChatAnthropic(
        model=os.environ.get("LLM_MODEL", "claude-opus-5-5"),
        max_tokens=16000,
        output_config={"effort": os.environ.get("LLM_EFFORT", "medium")},
        # If the model declines a request, the API retries it on a fallback model it picks by
        # refusal category, instead of returning an empty answer.
        betas=["server-side-fallback-2026-07-01"],
        model_kwargs={"fallbacks": "default"},
        max_retries=3,
        default_request_timeout=120,
    )


def reset() -> None:
    chat_model.cache_clear()
