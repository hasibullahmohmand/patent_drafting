"""OpenRouter Chat Completions adapter for structured outputs (OpenAI-compatible)."""

from __future__ import annotations

import os
from pathlib import Path
import re
import time
from typing import Any, Sequence, TypeVar

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, SecretStr

from packages.models.llms.base import LLMCallRecord, LLMConfig, StructuredRunnable
from packages.models.llms.openai_adapter import (
    ALLOWED_REASONING_EFFORTS,
    _extract_usage_and_model,
)
from packages.rag.database.connection import load_env

TModel = TypeVar("TModel", bound=BaseModel)

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3.5-super-vl:free"

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\r?\n?(.*?)\r?\n?```\s*$", re.DOTALL | re.IGNORECASE)


def _resolve_openrouter_api_key(env_file: Path | str | None = None) -> str:
    """Resolve ``OPENROUTER_API_KEY`` from environment without ever exposing its value."""
    load_env(env_file)
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY is not set. Add OPENROUTER_API_KEY to your local .env file "
            "or export it in your shell before invoking the OpenRouter provider."
        )
    return api_key


def _resolve_openrouter_headers(env_file: Path | str | None = None) -> dict[str, str]:
    """Resolve optional OpenRouter attribution headers from environment."""
    load_env(env_file)
    headers: dict[str, str] = {}
    site_url = os.environ.get("OPENROUTER_SITE_URL", "").strip()
    app_name = os.environ.get("OPENROUTER_APP_NAME", "").strip()
    if site_url:
        headers["HTTP-Referer"] = site_url
    if app_name:
        headers["X-Title"] = app_name
    return headers


def _resolve_openrouter_reasoning_effort(config: LLMConfig) -> str | None:
    effort = config.reasoning_effort.strip().lower() if config.reasoning_effort else None
    if effort is not None and effort not in ALLOWED_REASONING_EFFORTS:
        allowed = ", ".join(sorted(ALLOWED_REASONING_EFFORTS))
        raise ValueError(
            f"Unsupported reasoning_effort {effort!r} for model {config.model!r}. "
            f"Allowed values: {allowed}"
        )
    return effort


def _build_chat_openrouter_kwargs(
    config: LLMConfig,
    *,
    api_key: str,
    default_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build ``ChatOpenAI`` kwargs for OpenRouter's Chat Completions endpoint."""
    model_name = config.model.strip()
    if not model_name:
        raise ValueError(
            "LLM_MODEL is required for provider 'openrouter' (no silent fallback). "
            f"Set LLM_MODEL={DEFAULT_OPENROUTER_MODEL} in .env or pass --model."
        )

    effort = _resolve_openrouter_reasoning_effort(config)
    base_url = (config.base_url or DEFAULT_OPENROUTER_BASE_URL).strip()
    kwargs: dict[str, Any] = {
        "model": model_name,
        "api_key": SecretStr(api_key),
        "base_url": base_url,
        "use_responses_api": False,
        "timeout": config.timeout_seconds,
        "max_retries": config.max_retries,
    }
    if config.max_tokens is not None:
        kwargs["max_tokens"] = config.max_tokens
    if config.temperature is not None:
        kwargs["temperature"] = config.temperature
    # OpenAI SDK's Chat Completions API does not accept top-level ``reasoning``;
    # pass OpenRouter's unified reasoning parameter via ``extra_body``.
    if effort is not None:
        kwargs["extra_body"] = {"reasoning": {"effort": effort}}
    if default_headers:
        kwargs["default_headers"] = dict(default_headers)
    return kwargs


def _extract_openrouter_usage_and_model(
    raw_message: Any,
) -> tuple[str | None, int | None, int | None, int | None, int | None]:
    (
        returned_model,
        input_tokens,
        output_tokens,
        cached_input_tokens,
        reasoning_tokens,
    ) = _extract_usage_and_model(raw_message)

    if raw_message is None:
        return returned_model, input_tokens, output_tokens, cached_input_tokens, reasoning_tokens

    response_meta = getattr(raw_message, "response_metadata", None) or {}
    if isinstance(response_meta, dict):
        token_usage = response_meta.get("token_usage") or {}
        if isinstance(token_usage, dict):
            if input_tokens is None and token_usage.get("prompt_tokens") is not None:
                input_tokens = int(token_usage["prompt_tokens"])
            if output_tokens is None and token_usage.get("completion_tokens") is not None:
                output_tokens = int(token_usage["completion_tokens"])
            if cached_input_tokens is None:
                prompt_details = token_usage.get("prompt_tokens_details") or {}
                if isinstance(prompt_details, dict) and prompt_details.get("cached_tokens") is not None:
                    cached_input_tokens = int(prompt_details["cached_tokens"])
            if reasoning_tokens is None:
                completion_details = token_usage.get("completion_tokens_details") or {}
                if isinstance(completion_details, dict) and completion_details.get("reasoning_tokens") is not None:
                    reasoning_tokens = int(completion_details["reasoning_tokens"])

    return (
        returned_model,
        input_tokens,
        output_tokens,
        cached_input_tokens,
        reasoning_tokens,
    )


def estimate_openrouter_cost(
    model: str,
    *,
    raw_message: Any = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
) -> tuple[float | None, str | None]:
    """Return reported OpenRouter cost if present, ``(0.0, 'free')`` for ``:free`` models."""
    del input_tokens, output_tokens
    if raw_message is not None:
        response_meta = getattr(raw_message, "response_metadata", None) or {}
        if isinstance(response_meta, dict):
            reported = response_meta.get("cost")
            if reported is None:
                token_usage = response_meta.get("token_usage") or {}
                if isinstance(token_usage, dict):
                    reported = token_usage.get("cost")
            if isinstance(reported, (int, float)) and not isinstance(reported, bool):
                return float(reported), "openrouter_reported"

    if model.strip().lower().endswith(":free"):
        return 0.0, "free"
    return None, None


def _extract_raw_text(raw_message: Any) -> str:
    if raw_message is None:
        return ""
    content = getattr(raw_message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return ""


def _parse_json_fallback_from_raw(raw_message: Any, schema: type[TModel]) -> TModel | None:
    """Best-effort JSON validation from raw assistant text (e.g. code-fenced JSON)."""
    text = _extract_raw_text(raw_message).strip()
    if not text:
        return None

    fence_match = _CODE_FENCE_RE.match(text)
    candidate = fence_match.group(1).strip() if fence_match else text
    try:
        return schema.model_validate_json(candidate)
    except Exception:
        pass

    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end > start:
        try:
            return schema.model_validate_json(candidate[start : end + 1])
        except Exception:
            return None
    return None


def _format_openrouter_api_error(exc: Exception, *, model: str) -> str | None:
    """Extract safe upstream diagnostics (provider name, raw error) from OpenRouter API errors."""
    status_code = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    response = getattr(exc, "response", None)

    if body is None and response is not None:
        try:
            body = response.json()
        except Exception:
            body = None

    if not isinstance(body, dict):
        if status_code is None:
            return None
        return f"OpenRouter API error (HTTP {status_code}, model={model!r}): {exc}"

    err = body.get("error") if isinstance(body.get("error"), dict) else body
    meta = err.get("metadata") if isinstance(err.get("metadata"), dict) else {}
    provider_name = meta.get("provider_name")
    raw_detail = meta.get("raw")
    err_msg = err.get("message")
    code = status_code or err.get("code")

    if provider_name is None and raw_detail is None and status_code is None:
        return None

    parts = [f"OpenRouter API error (HTTP {code}, model={model!r}"]
    if provider_name:
        parts.append(f", provider={provider_name!r}")
    parts.append(f"): {err_msg or exc}")
    if raw_detail is not None:
        raw_text = str(raw_detail).strip()
        if raw_text:
            raw_snippet = raw_text[:500] + ("..." if len(raw_text) > 500 else "")
            parts.append(f" | upstream: {raw_snippet}")
    return "".join(parts)


class _OpenRouterStructuredRunnable:
    """Wrapper invoking OpenRouter ``ChatOpenAI`` structured output with telemetry."""

    def __init__(
        self,
        owner: OpenRouterStructuredChatModel,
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
            try:
                response = self._runnable.invoke(
                    list(messages),
                    config={"callbacks": []},
                )
            except Exception as exc:
                detailed = _format_openrouter_api_error(
                    exc, model=self._owner.config.model
                )
                if detailed is not None:
                    raise RuntimeError(detailed) from exc
                raise
            if isinstance(response, dict) and "raw" in response:
                raw_message = response.get("raw")
                parsing_error = response.get("parsing_error")
                parsed = response.get("parsed")
                if parsing_error is not None or parsed is None:
                    fallback = _parse_json_fallback_from_raw(raw_message, self._schema)
                    if fallback is not None:
                        result = fallback
                    else:
                        validation_failures = 1
                        raise ValueError(
                            f"Structured output parsing failed for {self._schema.__name__}: "
                            f"{parsing_error or 'parsed payload is None'}"
                        )
                else:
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
            ) = _extract_openrouter_usage_and_model(raw_message)
            cost_usd, pricing_tier = estimate_openrouter_cost(
                returned_model or self._owner.config.model,
                raw_message=raw_message,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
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


class OpenRouterStructuredChatModel:
    """OpenRouter adapter implementing ``StructuredChatModel`` with telemetry capture."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        chat_model: Any | None = None,
        api_key: str | None = None,
        default_headers: dict[str, str] | None = None,
    ) -> None:
        self.config = config
        self.effective_reasoning_effort = _resolve_openrouter_reasoning_effort(config)
        self.call_records: list[LLMCallRecord] = []

        if chat_model is not None:
            self._chat_model = chat_model
            self.init_kwargs: dict[str, Any] = {}
        else:
            from langchain_openai import ChatOpenAI

            resolved_key = api_key if api_key is not None else _resolve_openrouter_api_key()
            resolved_headers = (
                default_headers
                if default_headers is not None
                else _resolve_openrouter_headers()
            )
            kwargs = _build_chat_openrouter_kwargs(
                config,
                api_key=resolved_key,
                default_headers=resolved_headers,
            )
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
        return _OpenRouterStructuredRunnable(self, schema, runnable)  # type: ignore[return-value]


def create_openrouter_chat_model(
    config: LLMConfig,
    *,
    env_file: Path | str | None = None,
) -> OpenRouterStructuredChatModel:
    """Instantiate ``OpenRouterStructuredChatModel`` using ``OPENROUTER_API_KEY`` from env."""
    if not config.model.strip():
        raise ValueError(
            "LLM_MODEL is required for provider 'openrouter' (no silent fallback). "
            f"Set LLM_MODEL={DEFAULT_OPENROUTER_MODEL} in .env or pass --model."
        )
    api_key = _resolve_openrouter_api_key(env_file=env_file)
    headers = _resolve_openrouter_headers(env_file=env_file)
    return OpenRouterStructuredChatModel(config, api_key=api_key, default_headers=headers)
