"""OpenAI Responses API adapter for structured outputs (GPT-6.1 Terra)."""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any, Sequence, TypeVar

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, SecretStr
from langchain_openai import ChatOpenAI   #can be used!!!!!!!!!!

from packages.models.llms.base import LLMCallRecord, LLMConfig, StructuredRunnable
from packages.rag.database.connection import load_env

TModel = TypeVar("TModel", bound=BaseModel)

DEFAULT_OPENAI_MODEL = "gpt-6.1-terra"
DEFAULT_REASONING_EFFORT = "medium"
ALLOWED_REASONING_EFFORTS = frozenset({"none", "low", "medium", "high", "xhigh", "max"})
LONG_CONTEXT_INPUT_THRESHOLD = 272_000

# Pricing per 1M tokens for gpt-6.1-terra (USD).
_GPT_6_1_TERRA_STANDARD_RATES = {
    "tier": "standard",
    "input_per_m": 1.00,
    "cached_input_per_m": 0.05,
    "output_per_m": 5.00,
}
_GPT_6_1_TERRA_LONG_CONTEXT_RATES = {
    "tier": "long_context",
    "input_per_m": 2.00,
    "cached_input_per_m": 0.05,
    "output_per_m": 7.50,
}


def _is_gpt_6_1_terra(model: str) -> bool:
    normalized = model.strip().lower()
    return normalized == DEFAULT_OPENAI_MODEL or normalized.startswith(
        f"{DEFAULT_OPENAI_MODEL}-"
    )


def estimate_openai_cost(
    model: str,
    *,
    input_tokens: int | None,
    output_tokens: int | None,
    cached_input_tokens: int | None = None,
) -> tuple[float | None, str | None]:
    """Estimate USD cost for ``gpt-6.1-terra`` without double-counting reasoning tokens.

    Reasoning tokens are already included in ``output_tokens`` by OpenAI's API.
    Returns ``(None, None)`` when token counts are missing or pricing is unknown.
    """
    if input_tokens is None or output_tokens is None:
        return None, None
    if not _is_gpt_6_1_terra(model):
        return None, None

    rates = (
        _GPT_6_1_TERRA_LONG_CONTEXT_RATES
        if input_tokens > LONG_CONTEXT_INPUT_THRESHOLD
        else _GPT_6_1_TERRA_STANDARD_RATES
    )
    cached = max(0, min(int(cached_input_tokens or 0), int(input_tokens)))
    uncached_input = max(0, int(input_tokens) - cached)
    output = max(0, int(output_tokens))

    cost_usd = (
        (uncached_input / 1_000_000.0) * rates["input_per_m"]
        + (cached / 1_000_000.0) * rates["cached_input_per_m"]
        + (output / 1_000_000.0) * rates["output_per_m"]
    )
    return cost_usd, str(rates["tier"])


def _resolve_openai_api_key(env_file: Path | str | None = None) -> str:
    """Resolve ``OPENAI_API_KEY`` from environment without ever exposing its value."""
    load_env(env_file)
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY is not set. Add OPENAI_API_KEY to your local .env file "
            "or export it in your shell before invoking the OpenAI provider."
        )
    return api_key


def _resolve_reasoning_effort(config: LLMConfig) -> str | None:
    effort = config.reasoning_effort.strip().lower() if config.reasoning_effort else None
    if effort is None and _is_gpt_6_1_terra(config.model):
        effort = DEFAULT_REASONING_EFFORT
    if effort is not None and effort not in ALLOWED_REASONING_EFFORTS:
        allowed = ", ".join(sorted(ALLOWED_REASONING_EFFORTS))
        raise ValueError(
            f"Unsupported reasoning_effort {effort!r} for model {config.model!r}. "
            f"Allowed values: {allowed}"
        )
    return effort


def _build_chat_openai_kwargs(
    config: LLMConfig,
    *,
    api_key: str,
) -> dict[str, Any]:
    """Build ``ChatOpenAI`` kwargs respecting reasoning/temperature API constraints."""
    model_name = config.model.strip()
    if not model_name:
        raise ValueError(
            "LLM_MODEL is required for provider 'openai' (no silent fallback). "
            f"Set LLM_MODEL={DEFAULT_OPENAI_MODEL} in .env or pass --model."
        )

    effort = _resolve_reasoning_effort(config)
    kwargs: dict[str, Any] = {
        "model": model_name,
        "api_key": SecretStr(api_key),
        "use_responses_api": config.use_responses_api,
        "store": config.store,
        "timeout": config.timeout_seconds,
        "max_retries": config.max_retries,
    }
    if config.base_url:
        kwargs["base_url"] = config.base_url
    if config.max_tokens is not None:
        kwargs["max_tokens"] = config.max_tokens
    if effort is not None:
        kwargs["reasoning"] = {"effort": effort}
    # GPT-6.1 Terra rejects sampling parameters (e.g. temperature) when reasoning is active.
    if config.temperature is not None and (effort is None or effort == "none"):
        kwargs["temperature"] = config.temperature
    return kwargs


def _extract_usage_and_model(raw_message: Any) -> tuple[str | None, int | None, int | None, int | None, int | None]:
    returned_model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None
    reasoning_tokens: int | None = None

    if raw_message is None:
        return None, None, None, None, None

    response_meta = getattr(raw_message, "response_metadata", None) or {}
    if isinstance(response_meta, dict):
        raw_model = response_meta.get("model_name") or response_meta.get("model")
        if raw_model:
            returned_model = str(raw_model)

    usage = getattr(raw_message, "usage_metadata", None) or {}
    if isinstance(usage, dict):
        raw_in = usage.get("input_tokens")
        raw_out = usage.get("output_tokens")
        if raw_in is not None:
            input_tokens = int(raw_in)
        if raw_out is not None:
            output_tokens = int(raw_out)

        in_details = usage.get("input_token_details") or {}
        if isinstance(in_details, dict) and in_details.get("cache_read") is not None:
            cached_input_tokens = int(in_details["cache_read"])

        out_details = usage.get("output_token_details") or {}
        if isinstance(out_details, dict) and out_details.get("reasoning") is not None:
            reasoning_tokens = int(out_details["reasoning"])

    return (
        returned_model,
        input_tokens,
        output_tokens,
        cached_input_tokens,
        reasoning_tokens,
    )


class _OpenAIStructuredRunnable:
    """Wrapper invoking ``ChatOpenAI`` structured output and recording telemetry."""

    def __init__(
        self,
        owner: OpenAIStructuredChatModel,
        schema: type[TModel],
        runnable: Any,
    ) -> None:
        self._owner = owner
        self._schema = schema
        self._runnable = runnable

    def invoke(self, messages: Sequence[BaseMessage]) -> TModel:
        start = time.perf_counter()
        validation_failures = 0
        raw_message: Any = None

        try:
            response = self._runnable.invoke(
                list(messages),
                config={"callbacks": []},
            )
            if isinstance(response, dict) and "raw" in response:
                raw_message = response.get("raw")
                parsing_error = response.get("parsing_error")
                parsed = response.get("parsed")
                if parsing_error is not None or parsed is None:
                    validation_failures = 1
                    raise ValueError(
                        f"Structured output parsing failed for {self._schema.__name__}: "
                        f"{parsing_error or 'parsed payload is None'}"
                    )
                try:
                    result = self._schema.model_validate(parsed)
                except Exception as exc:
                    validation_failures = 1
                    raise ValueError(
                        f"Structured output validation failed for {self._schema.__name__}: {exc}"
                    ) from exc
            else:
                result = self._schema.model_validate(response)
        finally:
            elapsed = time.perf_counter() - start
            (
                returned_model,
                input_tokens,
                output_tokens,
                cached_input_tokens,
                reasoning_tokens,
            ) = _extract_usage_and_model(raw_message)
            cost_usd, pricing_tier = estimate_openai_cost(
                returned_model or self._owner.config.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_input_tokens,
            )
            self._owner.call_records.append(
                LLMCallRecord(
                    requested_model=self._owner.config.model,
                    returned_model=returned_model,
                    schema_name=self._schema.__name__,
                    reasoning_effort=self._owner.effective_reasoning_effort,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cached_input_tokens=cached_input_tokens,
                    reasoning_tokens=reasoning_tokens,
                    latency_seconds=elapsed,
                    retry_count=0,
                    validation_failures=validation_failures,
                    estimated_cost_usd=cost_usd,
                    pricing_tier=pricing_tier,
                )
            )

        return result


class OpenAIStructuredChatModel:
    """OpenAI adapter implementing ``StructuredChatModel`` with telemetry capture."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        chat_model: Any | None = None,
        api_key: str | None = None,
    ) -> None:
        self.config = config
        self.effective_reasoning_effort = _resolve_reasoning_effort(config)
        self.call_records: list[LLMCallRecord] = []

        if chat_model is not None:
            self._chat_model = chat_model
            self.init_kwargs: dict[str, Any] = {}
        else:
            from langchain_openai import ChatOpenAI

            resolved_key = api_key if api_key is not None else _resolve_openai_api_key()
            kwargs = _build_chat_openai_kwargs(config, api_key=resolved_key)
            # Store non-secret kwargs snapshot for diagnostics/tests.
            self.init_kwargs = {k: v for k, v in kwargs.items() if k != "api_key"}
            self._chat_model = ChatOpenAI(**kwargs)

    def with_structured_output(
        self, schema: type[TModel]
    ) -> StructuredRunnable[TModel]:
        runnable = self._chat_model.with_structured_output(
            schema,
            method="json_schema",
            strict=True,
            include_raw=True,
        )
        return _OpenAIStructuredRunnable(self, schema, runnable)  # type: ignore[return-value]


def create_openai_chat_model(
    config: LLMConfig,
    *,
    env_file: Path | str | None = None,
) -> OpenAIStructuredChatModel:
    """Instantiate ``OpenAIStructuredChatModel`` using ``OPENAI_API_KEY`` from env."""
    if not config.model.strip():
        raise ValueError(
            "LLM_MODEL is required for provider 'openai' (no silent fallback). "
            f"Set LLM_MODEL={DEFAULT_OPENAI_MODEL} in .env or pass --model."
        )
    api_key = _resolve_openai_api_key(env_file=env_file)
    return OpenAIStructuredChatModel(config, api_key=api_key)
