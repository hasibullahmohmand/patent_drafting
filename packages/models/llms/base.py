"""Minimal configuration and structured-output protocol for generative LLMs."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Protocol, Sequence, TypeVar

from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from packages.rag.database.connection import load_env

TModel = TypeVar("TModel", bound=BaseModel)


@dataclass(frozen=True)
class LLMConfig:
    """Environment-driven configuration placeholder for a future generative LLM."""

    provider: str = ""
    model: str = ""
    base_url: str | None = None
    temperature: float = 0.0
    max_tokens: int | None = None
    timeout_seconds: float = 120.0


class StructuredRunnable(Protocol[TModel]):
    """Callable structured-output interface returned by ``with_structured_output``."""

    def invoke(self, messages: Sequence[BaseMessage]) -> TModel: ...


class StructuredChatModel(Protocol):
    """Minimal chat-model boundary matching LangChain's ``with_structured_output``."""

    def with_structured_output(
        self, schema: type[TModel]
    ) -> StructuredRunnable[TModel]: ...


def load_llm_config(env_file: Path | str | None = None) -> LLMConfig:
    """Load optional ``LLM_*`` environment variables without selecting a model."""
    load_env(env_file)

    provider = os.environ.get("LLM_PROVIDER", "").strip()
    model = os.environ.get("LLM_MODEL", "").strip()
    raw_base_url = os.environ.get("LLM_BASE_URL", "").strip()
    base_url = raw_base_url or None

    raw_temp = os.environ.get("LLM_TEMPERATURE", "").strip()
    temperature = float(raw_temp) if raw_temp else 0.0

    raw_max_tokens = os.environ.get("LLM_MAX_TOKENS", "").strip()
    max_tokens = int(raw_max_tokens) if raw_max_tokens else None

    raw_timeout = os.environ.get("LLM_TIMEOUT_SECONDS", "").strip()
    timeout_seconds = float(raw_timeout) if raw_timeout else 120.0

    return LLMConfig(
        provider=provider,
        model=model,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
    )


def create_chat_model(config: LLMConfig | None = None) -> StructuredChatModel:
    """Factory stub until the generative LLM is selected in Phase 2.2."""
    resolved = config if config is not None else load_llm_config()
    raise NotImplementedError(
        "Generative LLM integration is intentionally deferred to Phase 2.2 "
        f"(configured provider={resolved.provider!r}, model={resolved.model!r}). "
        "Inject a StructuredChatModel implementation or wait for Phase 2.2 model selection."
    )
