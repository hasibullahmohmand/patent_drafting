"""Minimal configuration and structured-output protocol for generative LLMs."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Protocol, Sequence, TypeVar

from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from packages.rag.database.connection import load_env

TModel = TypeVar("TModel", bound=BaseModel)


def _parse_bool_env(raw: str, *, default: bool) -> bool:
    cleaned = raw.strip().lower()
    if not cleaned:
        return default
    if cleaned in {"1", "true", "yes", "on"}:
        return True
    if cleaned in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean environment value: {raw!r}")


@dataclass(frozen=True)
class LLMConfig:
    """Environment-driven configuration for a generative LLM backend."""

    provider: str = ""
    model: str = ""
    reasoning_effort: str | None = None
    base_url: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    timeout_seconds: float = 120.0
    max_retries: int = 2
    store: bool = False
    use_responses_api: bool = True


@dataclass(frozen=True)
class LLMCallRecord:
    """Telemetry snapshot captured for a single real structured LLM call."""

    requested_model: str
    returned_model: str | None
    schema_name: str
    reasoning_effort: str | None
    input_tokens: int | None
    output_tokens: int | None
    cached_input_tokens: int | None
    reasoning_tokens: int | None
    latency_seconds: float
    retry_count: int
    validation_failures: int
    estimated_cost_usd: float | None
    pricing_tier: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_model": self.requested_model,
            "returned_model": self.returned_model,
            "schema_name": self.schema_name,
            "reasoning_effort": self.reasoning_effort,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "latency_seconds": round(self.latency_seconds, 4),
            "retry_count": self.retry_count,
            "validation_failures": self.validation_failures,
            "estimated_cost_usd": (
                None
                if self.estimated_cost_usd is None
                else round(self.estimated_cost_usd, 6)
            ),
            "pricing_tier": self.pricing_tier,
        }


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

    raw_effort = os.environ.get("LLM_REASONING_EFFORT", "").strip().lower()
    reasoning_effort = raw_effort or None

    raw_base_url = os.environ.get("LLM_BASE_URL", "").strip()
    base_url = raw_base_url or None

    raw_temp = os.environ.get("LLM_TEMPERATURE", "").strip()
    temperature = float(raw_temp) if raw_temp else None

    raw_max_tokens = os.environ.get("LLM_MAX_TOKENS", "").strip()
    max_tokens = int(raw_max_tokens) if raw_max_tokens else None

    raw_timeout = os.environ.get("LLM_TIMEOUT_SECONDS", "").strip()
    timeout_seconds = float(raw_timeout) if raw_timeout else 120.0

    raw_retries = os.environ.get("LLM_MAX_RETRIES", "").strip()
    max_retries = int(raw_retries) if raw_retries else 2

    store = _parse_bool_env(os.environ.get("LLM_STORE", ""), default=False)
    default_use_responses = provider.lower() != "openrouter"
    use_responses_api = _parse_bool_env(
        os.environ.get("LLM_USE_RESPONSES_API", ""), default=default_use_responses
    )

    return LLMConfig(
        provider=provider,
        model=model,
        reasoning_effort=reasoning_effort,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        store=store,
        use_responses_api=use_responses_api,
    )


def create_chat_model(config: LLMConfig | None = None) -> StructuredChatModel:
    """Create a configured ``StructuredChatModel`` without silent model fallback."""
    resolved = config if config is not None else load_llm_config()
    provider = resolved.provider.strip().lower()

    if provider == "openai":
        from packages.models.llms.openai_adapter import create_openai_chat_model

        return create_openai_chat_model(resolved)

    if provider == "openrouter":
        from packages.models.llms.openrouter_adapter import create_openrouter_chat_model

        return create_openrouter_chat_model(resolved)

    raise NotImplementedError(
        f"Provider {resolved.provider!r} is not implemented yet "
        f"(model={resolved.model!r}). Supported providers: 'openai', 'openrouter'."
    )
