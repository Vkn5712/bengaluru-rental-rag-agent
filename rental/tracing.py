"""Langfuse tracing for LangChain runs. On when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are
set (plus LANGFUSE_BASE_URL for a self-hosted Langfuse); otherwise every call here is a no-op.
Each agent turn becomes one trace: the model calls (with token usage) and every tool call."""
from __future__ import annotations

import os


def enabled() -> bool:
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


def callbacks() -> list:
    if not enabled():
        return []
    from langfuse.langchain import CallbackHandler
    return [CallbackHandler()]


def flush() -> None:
    """Sends buffered spans. Short-lived processes must call it, or the last traces are lost."""
    if enabled():
        from langfuse import get_client
        get_client().flush()
