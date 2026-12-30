"""Refuse to run when hosted LangSmith tracing could be active.

``langchain-core`` installs the ``langsmith`` client as a dependency. It only sends data when tracing
is switched on through environment variables, so ARIES refuses to start a graph or experiment if any
of them is set. This keeps all traces local (``evaluation.tracing.recorder``).
"""

from __future__ import annotations

import os

TRACING_FLAGS = ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING", "LANGSMITH_TRACING_V2")
CREDENTIALS = ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")


class HostedTracingEnabled(RuntimeError):
    pass


def ensure_no_hosted_tracing(environ: dict | None = None) -> None:
    env = os.environ if environ is None else environ
    enabled = [k for k in TRACING_FLAGS if str(env.get(k, "")).strip().lower() in ("1", "true", "yes", "on")]
    keys = [k for k in CREDENTIALS if env.get(k)]
    if enabled or keys:
        raise HostedTracingEnabled(
            f"hosted tracing must stay off; unset {', '.join(enabled + keys)} (ARIES uses local trace files only)"
        )
