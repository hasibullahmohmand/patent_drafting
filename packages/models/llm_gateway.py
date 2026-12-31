"""Policy-aware LLM Gateway with real OpenAI, Anthropic, Local, and Mock adapters (Package E)."""

import json
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ValidationError

from packages.governance.security import (
    DataClassification,
    GovernanceService,
    ProviderLocality,
    SecurityPolicyError,
    redact_personal_identifiers,
    sanitize_log_text,
)
from packages.models.errors import ModelError, RateLimitError

TModel = TypeVar("TModel", bound=BaseModel)

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def classify_endpoint_locality(base_url: str) -> ProviderLocality:
    """Strictly classify an HTTP endpoint: ONLY loopback hosts are LOCAL.

    Any remote host (Colab, ngrok, LAN/WAN IP, external domain) is classified as
    EXTERNAL_API so restricted/unknown patent data can never bypass GovernanceService.
    """
    parsed = urlparse(base_url.strip())
    host = (parsed.hostname or "").strip().lower()
    if host in _LOOPBACK_HOSTS:
        return ProviderLocality.LOCAL
    return ProviderLocality.EXTERNAL_API


@dataclass(frozen=True, slots=True)
class ImageAttachment:
    """Verified binary image attachment passed to vision-capable LLM providers."""

    media_type: str
    base64_data: str
    sha256: str
    label: str = ""


@dataclass(frozen=True, slots=True)
class LLMUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True, slots=True)
class LLMProviderSpec:
    provider_id: str
    model_id: str
    model_version: str
    locality: ProviderLocality
    max_input_tokens: int = 16000
    supports_vision: bool = False


@dataclass(frozen=True, slots=True)
class LLMRequest:
    prompt_version: str
    system_prompt: str
    user_prompt: str
    output_schema_name: str
    json_schema: dict[str, Any] | None = None
    images: tuple[ImageAttachment, ...] = ()
    max_output_tokens: int = 8192
    temperature: float = 0.0
    seed: int | None = None


@dataclass(frozen=True, slots=True)
class LLMResponse:
    provider_id: str
    model_id: str
    model_version: str
    prompt_version: str
    raw_json: str
    usage: LLMUsage = LLMUsage()
    is_mock: bool = False
    actual_provider: str | None = None
    estimated_cost_usd: float | None = None


class LLMProvider(Protocol):
    @property
    def spec(self) -> LLMProviderSpec: ...

    def generate_json(self, request: LLMRequest, *, timeout_seconds: float) -> LLMResponse: ...


class MockLLMProvider:
    """Deterministic mock LLM provider for offline testing and workflow verification."""

    def __init__(
        self,
        responses_by_schema: dict[str, dict[str, Any]] | None = None,
        *,
        supports_vision: bool = True,
    ) -> None:
        self._spec = LLMProviderSpec(
            provider_id="mock-llm",
            model_id="mock-structured-v1",
            model_version="1",
            locality=ProviderLocality.MOCK,
            supports_vision=supports_vision,
        )
        self._responses = dict(responses_by_schema or {})
        self.calls: list[LLMRequest] = []

    @property
    def spec(self) -> LLMProviderSpec:
        return self._spec

    def register_response(self, schema_name: str, payload: dict[str, Any]) -> None:
        self._responses[schema_name] = payload

    def generate_json(self, request: LLMRequest, *, timeout_seconds: float) -> LLMResponse:
        self.calls.append(request)
        payload = self._responses.get(request.output_schema_name)
        if payload is None:
            raise ModelError(
                f"MockLLMProvider has no fixture for schema '{request.output_schema_name}'."
            )
        return LLMResponse(
            provider_id=self._spec.provider_id,
            model_id=self._spec.model_id,
            model_version=self._spec.model_version,
            prompt_version=request.prompt_version,
            raw_json=json.dumps(payload, ensure_ascii=False),
            is_mock=True,
        )


class OpenAILLMProvider:
    """Real OpenAI Chat Completions JSON-Schema adapter over httpx."""

    def __init__(
        self,
        *,
        model_id: str | None = None,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        locality: ProviderLocality = ProviderLocality.EXTERNAL_API,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved_model = model_id or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self._api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self._base_url = base_url.rstrip("/")
        self._transport = transport
        self._spec = LLMProviderSpec(
            provider_id="openai" if locality == ProviderLocality.EXTERNAL_API else "local-openai",
            model_id=resolved_model,
            model_version="v1",
            locality=locality,
            supports_vision=True,
        )

    @property
    def spec(self) -> LLMProviderSpec:
        return self._spec

    def generate_json(self, request: LLMRequest, *, timeout_seconds: float) -> LLMResponse:
        if self._spec.locality == ProviderLocality.EXTERNAL_API and not self._api_key:
            raise ModelError("OPENAI_API_KEY is not configured.")

        response_format: dict[str, Any] = {"type": "json_object"}
        if request.json_schema is not None:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": request.output_schema_name,
                    "schema": request.json_schema,
                    "strict": False,
                },
            }

        if request.images:
            user_content: Any = [{"type": "text", "text": request.user_prompt}]
            for img in request.images:
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{img.media_type};base64,{img.base64_data}",
                        },
                    }
                )
        else:
            user_content = request.user_prompt

        payload = {
            "model": self._spec.model_id,
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
            "response_format": response_format,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        try:
            with httpx.Client(
                timeout=timeout_seconds,
                transport=self._transport,
            ) as client:
                resp = client.post(
                    f"{self._base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
        except httpx.HTTPError:
            raise ModelError("OpenAI HTTP request failed.") from None

        if resp.status_code == 429:
            raise ModelError("OpenAI rate limit exceeded (HTTP 429).")
        if resp.status_code >= 400:
            raise ModelError(f"OpenAI API returned HTTP {resp.status_code}.")

        try:
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            usage_raw = data.get("usage") or {}
            usage = LLMUsage(
                input_tokens=int(usage_raw.get("prompt_tokens", 0)),
                output_tokens=int(usage_raw.get("completion_tokens", 0)),
                total_tokens=int(usage_raw.get("total_tokens", 0)),
            )
            return LLMResponse(
                provider_id=self._spec.provider_id,
                model_id=str(data.get("model", self._spec.model_id)),
                model_version=self._spec.model_version,
                prompt_version=request.prompt_version,
                raw_json=content,
                usage=usage,
                is_mock=False,
            )
        except (KeyError, IndexError, TypeError, ValueError):
            raise ModelError("Unexpected OpenAI API response structure.") from None


class AnthropicLLMProvider:
    """Real Anthropic Messages JSON adapter over httpx."""

    def __init__(
        self,
        *,
        model_id: str | None = None,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com/v1",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved_model = model_id or os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")
        self._api_key = api_key if api_key is not None else os.getenv("ANTHROPIC_API_KEY", "")
        self._base_url = base_url.rstrip("/")
        self._transport = transport
        self._spec = LLMProviderSpec(
            provider_id="anthropic",
            model_id=resolved_model,
            model_version="2023-06-01",
            locality=ProviderLocality.EXTERNAL_API,
            supports_vision=True,
        )

    @property
    def spec(self) -> LLMProviderSpec:
        return self._spec

    def generate_json(self, request: LLMRequest, *, timeout_seconds: float) -> LLMResponse:
        if not self._api_key:
            raise ModelError("ANTHROPIC_API_KEY is not configured.")

        if request.images:
            msg_content: Any = [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": img.media_type,
                        "data": img.base64_data,
                    },
                }
                for img in request.images
            ]
            msg_content.append({"type": "text", "text": request.user_prompt})
        else:
            msg_content = request.user_prompt

        payload = {
            "model": self._spec.model_id,
            "max_tokens": request.max_output_tokens,
            "temperature": request.temperature,
            "system": request.system_prompt + "\nReturn strictly valid JSON only.",
            "messages": [{"role": "user", "content": msg_content}],
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
        }

        try:
            with httpx.Client(
                timeout=timeout_seconds,
                transport=self._transport,
            ) as client:
                resp = client.post(
                    f"{self._base_url}/messages",
                    headers=headers,
                    json=payload,
                )
        except httpx.HTTPError:
            raise ModelError("Anthropic HTTP request failed.") from None

        if resp.status_code == 429:
            raise ModelError("Anthropic rate limit exceeded (HTTP 429).")
        if resp.status_code >= 400:
            raise ModelError(f"Anthropic API returned HTTP {resp.status_code}.")

        try:
            data = resp.json()
            text_blocks = [
                blk["text"] for blk in data.get("content", []) if blk.get("type") == "text"
            ]
            content = "".join(text_blocks).strip()
            usage_raw = data.get("usage") or {}
            in_tok = int(usage_raw.get("input_tokens", 0))
            out_tok = int(usage_raw.get("output_tokens", 0))
            return LLMResponse(
                provider_id=self._spec.provider_id,
                model_id=str(data.get("model", self._spec.model_id)),
                model_version=self._spec.model_version,
                prompt_version=request.prompt_version,
                raw_json=content,
                usage=LLMUsage(
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=in_tok + out_tok,
                ),
                is_mock=False,
            )
        except (KeyError, IndexError, TypeError, ValueError):
            raise ModelError("Unexpected Anthropic API response structure.") from None


class LocalOpenAICompatibleLLMProvider(OpenAILLMProvider):
    """OpenAI-compatible runtime with strict loopback-only LOCAL classification.

    Remote GPU / Colab / hosted OpenAI-compatible URLs are automatically classified
    as ProviderLocality.EXTERNAL_API so GovernanceService blocks restricted data.
    """

    def __init__(
        self,
        *,
        model_id: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        device: str | None = None,
        max_vram_gb: float = 8.0,
        supports_vision: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved_base = base_url or os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
        resolved_model = model_id or os.getenv("LOCAL_LLM_MODEL", "qwen2.5:7b-instruct")
        resolved_key = api_key if api_key is not None else os.getenv("LOCAL_LLM_API_KEY", "")
        inferred_locality = classify_endpoint_locality(resolved_base)
        super().__init__(
            model_id=resolved_model,
            api_key=resolved_key,
            base_url=resolved_base,
            locality=inferred_locality,
            transport=transport,
        )
        self._spec = LLMProviderSpec(
            provider_id=(
                "local-openai"
                if inferred_locality == ProviderLocality.LOCAL
                else "remote-openai-compatible"
            ),
            model_id=resolved_model,
            model_version="v1",
            locality=inferred_locality,
            supports_vision=supports_vision,
        )
        self.device = device or os.getenv("LOCAL_LLM_DEVICE", "cuda")
        self.max_vram_gb = max_vram_gb


@dataclass(frozen=True, slots=True)
class OpenRouterModelInfo:
    """Verified metadata returned by OpenRouter GET /api/v1/models."""

    model_id: str
    name: str
    context_length: int
    prompt_price_usd: float
    completion_price_usd: float
    supports_structured_outputs: bool
    supports_response_format: bool
    supports_vision: bool
    input_modalities: tuple[str, ...] = ()

    @property
    def is_free(self) -> bool:
        return self.prompt_price_usd == 0.0 and self.completion_price_usd == 0.0


@dataclass(frozen=True, slots=True)
class OpenRouterKeyQuota:
    """Sanitized quota/rate-limit metadata returned by OpenRouter GET /api/v1/key."""

    label: str
    limit_usd: float | None
    limit_remaining_usd: float | None
    usage_usd: float
    is_free_tier: bool
    rate_limit_requests: int | None = None
    rate_limit_interval: str | None = None


@dataclass(frozen=True, slots=True)
class OpenRouterConfig:
    """Separated generator/judge configuration and hard budgets for OpenRouter."""

    generator_model: str = "z-ai/glm-5.3:free"
    judge_model: str = "nvidia/nemotron-3.5-super-vl:free"
    generator_parameters: dict[str, Any] = field(
        default_factory=lambda: {"temperature": 0.0, "max_output_tokens": 2048}
    )
    judge_parameters: dict[str, Any] = field(
        default_factory=lambda: {"temperature": 0.0, "max_output_tokens": 1024}
    )
    provider_preferences: dict[str, Any] = field(
        default_factory=lambda: {"allow_fallbacks": False, "require_parameters": True}
    )
    base_url: str = "https://openrouter.ai/api/v1"
    timeout_seconds: float = 45.0
    max_retries: int = 2
    backoff_seconds: float = 1.0
    request_budget: int = 50
    token_budget: int = 200_000
    allow_paid_models: bool = False
    allow_router_model: bool = False


def fetch_openrouter_models(
    *,
    base_url: str = "https://openrouter.ai/api/v1",
    only_free: bool = True,
    require_structured_outputs: bool = False,
    require_vision: bool = False,
    min_context_length: int = 0,
    timeout_seconds: float = 20.0,
    transport: httpx.BaseTransport | None = None,
) -> tuple[OpenRouterModelInfo, ...]:
    """Query OpenRouter public /models catalog and filter without guessing model IDs."""
    try:
        with httpx.Client(timeout=timeout_seconds, transport=transport) as client:
            resp = client.get(f"{base_url.rstrip('/')}/models")
    except httpx.HTTPError as exc:
        raise ModelError(
            f"OpenRouter catalog request failed: {sanitize_log_text(str(exc))}"
        ) from None
    if resp.status_code >= 400:
        raise ModelError(f"OpenRouter /models returned HTTP {resp.status_code}.")

    data = resp.json().get("data") or []
    results: list[OpenRouterModelInfo] = []
    for item in data:
        pr = item.get("pricing") or {}
        try:
            p_in = float(pr.get("prompt", "1"))
            p_out = float(pr.get("completion", "1"))
        except (TypeError, ValueError):
            continue
        sp = set(item.get("supported_parameters") or [])
        arch = item.get("architecture") or {}
        in_mods = tuple(str(m) for m in (arch.get("input_modalities") or ()))
        info = OpenRouterModelInfo(
            model_id=str(item.get("id", "")),
            name=str(item.get("name", "")),
            context_length=int(item.get("context_length") or 0),
            prompt_price_usd=p_in,
            completion_price_usd=p_out,
            supports_structured_outputs="structured_outputs" in sp,
            supports_response_format="response_format" in sp,
            supports_vision="image" in in_mods,
            input_modalities=in_mods,
        )
        if not info.model_id:
            continue
        if only_free and not info.is_free:
            continue
        if require_structured_outputs and not info.supports_structured_outputs:
            continue
        if require_vision and not info.supports_vision:
            continue
        if info.context_length < min_context_length:
            continue
        results.append(info)
    results.sort(key=lambda m: (not m.supports_structured_outputs, -m.context_length, m.model_id))
    return tuple(results)


def fetch_openrouter_key_quota(
    *,
    api_key: str | None = None,
    base_url: str = "https://openrouter.ai/api/v1",
    timeout_seconds: float = 15.0,
    transport: httpx.BaseTransport | None = None,
) -> OpenRouterKeyQuota:
    """Inspect current OpenRouter API key quota via GET /api/v1/key without exposing the secret."""
    resolved_key = api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY", "")
    if not resolved_key:
        raise ModelError("OPENROUTER_API_KEY is not configured.")
    try:
        with httpx.Client(timeout=timeout_seconds, transport=transport) as client:
            resp = client.get(
                f"{base_url.rstrip('/')}/key",
                headers={"Authorization": f"Bearer {resolved_key}"},
            )
    except httpx.HTTPError:
        raise ModelError("OpenRouter /key request failed.") from None
    if resp.status_code == 401:
        raise ModelError("OpenRouter API key is invalid or unauthorized (HTTP 401).")
    if resp.status_code == 402:
        raise ModelError("OpenRouter account requires credits (HTTP 402).")
    if resp.status_code == 429:
        raise ModelError("OpenRouter rate limit exceeded on /key (HTTP 429).")
    if resp.status_code >= 400:
        raise ModelError(f"OpenRouter /key returned HTTP {resp.status_code}.")

    body = resp.json().get("data") or {}
    rl = body.get("rate_limit") or {}
    return OpenRouterKeyQuota(
        label=str(body.get("label") or ""),
        limit_usd=float(body["limit"]) if body.get("limit") is not None else None,
        limit_remaining_usd=(
            float(body["limit_remaining"]) if body.get("limit_remaining") is not None else None
        ),
        usage_usd=float(body.get("usage") or 0.0),
        is_free_tier=bool(body.get("is_free_tier", True)),
        rate_limit_requests=(
            int(rl["requests"]) if rl.get("requests") is not None else None
        ),
        rate_limit_interval=str(rl["interval"]) if rl.get("interval") is not None else None,
    )


class SharedRequestBudget:
    """Thread-safe shared request, token, and cost budget across all outbound HTTP calls."""

    def __init__(
        self,
        *,
        max_requests: int = 120,
        max_tokens: int = 500_000,
        max_cost_usd: float = 0.0,
    ) -> None:
        self.max_requests = max_requests
        self.max_tokens = max_tokens
        self.max_cost_usd = max_cost_usd
        self.requests_used = 0
        self.tokens_used = 0
        self.cost_usd_used = 0.0
        self.unknown_cost_requests = 0
        self.exhausted = False
        self.requests_by_model: dict[str, int] = {}
        self._lock = threading.Lock()

    def reserve_request(self, *, model_id: str) -> None:
        with self._lock:
            if self.requests_used + 1 > self.max_requests:
                self.exhausted = True
                raise ModelError(
                    "Shared experiment request budget exhausted "
                    f"({self.requests_used}/{self.max_requests})."
                )
            if self.tokens_used >= self.max_tokens:
                self.exhausted = True
                raise ModelError(
                    "Shared experiment token budget exhausted "
                    f"({self.tokens_used}/{self.max_tokens})."
                )
            if self.cost_usd_used > self.max_cost_usd + 1e-9:
                self.exhausted = True
                raise ModelError(
                    "Shared experiment cost budget exhausted "
                    f"(${self.cost_usd_used:.4f}/${self.max_cost_usd:.4f})."
                )
            self.requests_used += 1
            self.requests_by_model[model_id] = self.requests_by_model.get(model_id, 0) + 1

    def record_response(self, *, tokens: int, cost_usd: float | None) -> None:
        with self._lock:
            self.tokens_used += max(0, int(tokens))
            if cost_usd is None:
                # Never pretend missing/unknown cost is verified zero cost!
                self.unknown_cost_requests += 1
            else:
                self.cost_usd_used += float(cost_usd)
                if self.cost_usd_used > self.max_cost_usd + 1e-9:
                    self.exhausted = True

    def consume(self, *, requests: int = 1, cost_usd: float = 0.0) -> None:
        """Backwards-compatible explicit consume helper for unit tests."""
        with self._lock:
            if self.requests_used + requests > self.max_requests:
                self.exhausted = True
                raise RuntimeError(
                    "Shared experiment request budget exhausted "
                    f"({self.requests_used}/{self.max_requests})."
                )
            if self.cost_usd_used + cost_usd > self.max_cost_usd + 1e-9:
                self.exhausted = True
                raise RuntimeError(
                    "Shared experiment cost budget exhausted "
                    f"(${self.cost_usd_used:.4f}/${self.max_cost_usd:.4f})."
                )
            self.requests_used += requests
            self.cost_usd_used += cost_usd

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_requests": self.max_requests,
                "requests_used": self.requests_used,
                "max_tokens": self.max_tokens,
                "tokens_used": self.tokens_used,
                "max_cost_usd": self.max_cost_usd,
                "cost_usd_used": round(self.cost_usd_used, 6),
                "unknown_cost_requests": self.unknown_cost_requests,
                "requests_by_model": dict(self.requests_by_model),
                "exhausted": self.exhausted,
            }


def _without_fence(content: str) -> str:
    """Models often wrap JSON in a Markdown code block."""
    match = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", content, re.DOTALL)
    return match.group(1) if match else content


def _retry_after(resp: httpx.Response) -> float | None:
    """Seconds the provider asks to wait: Retry-After, or the reset time in milliseconds."""
    headers = {k.lower(): v for k, v in resp.headers.items()}
    try:
        body = resp.json()["error"]["metadata"]["headers"]
        headers = {**{str(k).lower(): v for k, v in body.items()}, **headers}
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    try:
        if "retry-after" in headers:
            return max(0.0, float(headers["retry-after"]))
        if "x-ratelimit-reset" in headers:
            return max(0.0, float(headers["x-ratelimit-reset"]) / 1000 - time.time())
    except (TypeError, ValueError):
        pass
    return None


class OpenRouterLLMProvider:
    """OpenRouter Chat Completions adapter with strict free-model, budget, and governance guards."""

    def __init__(
        self,
        *,
        model_id: str,
        api_key: str | None = None,
        base_url: str = "https://openrouter.ai/api/v1",
        provider_preferences: dict[str, Any] | None = None,
        request_budget: int = 50,
        token_budget: int = 200_000,
        allow_paid_models: bool = False,
        allow_router_model: bool = False,
        supports_vision: bool = False,
        transport: httpx.BaseTransport | None = None,
        shared_budget: SharedRequestBudget | None = None,
    ) -> None:
        cleaned_model = model_id.strip()
        if not cleaned_model:
            raise ModelError("OpenRouter model_id must not be empty.")
        if cleaned_model == "openrouter/free" and not allow_router_model:
            raise ModelError(
                "'openrouter/free' is restricted to smoke tests; pass allow_router_model=True "
                "or pin a specific free model ID for scientific experiments."
            )
        if (
            not allow_paid_models
            and cleaned_model != "openrouter/free"
            and not cleaned_model.endswith(":free")
        ):
            raise ModelError(
                f"Paid OpenRouter model '{cleaned_model}' is blocked unless "
                "allow_paid_models=True is explicitly authorized."
            )
        self._api_key = api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY", "")
        self._base_url = base_url.rstrip("/")
        prefs = dict(provider_preferences or {"allow_fallbacks": False})
        # Only providers that neither store the documents nor train on them.
        prefs.setdefault("data_collection", "deny")
        if not allow_paid_models:
            prefs["allow_fallbacks"] = False
        self._provider_preferences = prefs
        self._request_budget = request_budget
        self._token_budget = token_budget
        self._requests_used = 0
        self._tokens_used = 0
        self._transport = transport
        self._shared_budget = shared_budget
        self._spec = LLMProviderSpec(
            provider_id="openrouter",
            model_id=cleaned_model,
            model_version="v1",
            locality=ProviderLocality.EXTERNAL_API,
            supports_vision=supports_vision,
        )

    @property
    def spec(self) -> LLMProviderSpec:
        return self._spec

    @property
    def requests_used(self) -> int:
        return self._requests_used

    @property
    def tokens_used(self) -> int:
        return self._tokens_used

    def generate_json(self, request: LLMRequest, *, timeout_seconds: float) -> LLMResponse:
        if not self._api_key:
            raise ModelError(
                "OPENROUTER_API_KEY is not configured. Define it in local ignored .env."
            )
        if self._requests_used >= self._request_budget:
            raise ModelError(
                "OpenRouter request budget exhausted "
                f"({self._requests_used}/{self._request_budget})."
            )
        if self._tokens_used >= self._token_budget:
            raise ModelError(
                f"OpenRouter token budget exhausted ({self._tokens_used}/{self._token_budget})."
            )

        response_format: dict[str, Any] = {"type": "json_object"}
        if request.json_schema is not None:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": request.output_schema_name,
                    "schema": request.json_schema,
                    "strict": False,
                },
            }

        if request.images:
            user_content: Any = [{"type": "text", "text": request.user_prompt}]
            for img in request.images:
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{img.media_type};base64,{img.base64_data}",
                        },
                    }
                )
        else:
            user_content = request.user_prompt

        payload: dict[str, Any] = {
            "model": self._spec.model_id,
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
            "response_format": response_format,
            "provider": self._provider_preferences,
            "usage": {"include": True},
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        if request.seed is not None:
            payload["seed"] = request.seed

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
            "X-Title": "patent-drafting-dev-eval",
        }

        def _post() -> httpx.Response:
            if self._shared_budget is not None:
                self._shared_budget.reserve_request(model_id=self._spec.model_id)
            self._requests_used += 1
            try:
                with httpx.Client(timeout=timeout_seconds, transport=self._transport) as client:
                    return client.post(
                        f"{self._base_url}/chat/completions", headers=headers, json=payload
                    )
            except httpx.TimeoutException:
                raise ModelError("OpenRouter request timed out.") from None
            except httpx.HTTPError:
                raise ModelError("OpenRouter HTTP request failed.") from None

        resp = _post()
        if resp.status_code == 400 and request.json_schema is not None and "schema" in (
            resp.text.lower()
        ):
            # Some models refuse parts of JSON Schema; then the schema goes into the prompt.
            # A refused request costs nothing, and the answer is validated either way.
            del payload["response_format"]
            payload["messages"][0]["content"] += (
                "\n\nReturn only one JSON object that follows this JSON schema:\n"
                + json.dumps(request.json_schema, ensure_ascii=False)
            )
            resp = _post()

        if resp.status_code == 429:
            raise RateLimitError(
                "OpenRouter rate limit exceeded (HTTP 429).", retry_after=_retry_after(resp)
            )
        if resp.status_code == 402:
            raise ModelError("OpenRouter payment/credit required (HTTP 402).")
        if resp.status_code == 400:
            err_msg = sanitize_log_text(resp.text[:240])
            if "structured" in err_msg.lower() or "response_format" in err_msg.lower():
                raise ModelError(
                    f"OpenRouter model '{self._spec.model_id}' rejected structured output "
                    f"(HTTP 400): {err_msg}"
                )
            raise ModelError(f"OpenRouter API returned HTTP 400: {err_msg}")
        if resp.status_code >= 400:
            detail = sanitize_log_text(resp.text[:240])
            raise ModelError(f"OpenRouter API returned HTTP {resp.status_code}: {detail}")

        try:
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Empty completion content.")
            content = _without_fence(content)
            # Verify raw content is valid JSON before returning
            json.loads(content)
            usage_raw = data.get("usage") or {}
            in_tok = int(usage_raw.get("prompt_tokens", 0))
            out_tok = int(usage_raw.get("completion_tokens", 0))
            tot_tok = int(usage_raw.get("total_tokens", in_tok + out_tok))
            self._tokens_used += tot_tok
            actual_provider = data.get("provider") or resp.headers.get("x-openrouter-provider")
            cost_raw = usage_raw.get("cost")
            if self._shared_budget is not None:
                self._shared_budget.record_response(
                    tokens=tot_tok,
                    cost_usd=float(cost_raw) if cost_raw is not None else None,
                )
            return LLMResponse(
                provider_id=self._spec.provider_id,
                model_id=str(data.get("model") or self._spec.model_id),
                model_version=self._spec.model_version,
                prompt_version=request.prompt_version,
                raw_json=content,
                usage=LLMUsage(
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=tot_tok,
                ),
                is_mock=False,
                actual_provider=str(actual_provider) if actual_provider else None,
                estimated_cost_usd=float(cost_raw) if cost_raw is not None else 0.0,
            )
        except json.JSONDecodeError:
            raise ModelError("OpenRouter returned malformed JSON content.") from None
        except (KeyError, IndexError, TypeError, ValueError):
            raise ModelError("Unexpected OpenRouter API response structure.") from None


def resolve_configured_llm_provider_key() -> str:
    """Resolve explicit PATENT_LLM_PROVIDER without silent external fallback."""
    configured = os.getenv("PATENT_LLM_PROVIDER", "mock").strip().lower()
    allowed = {"mock", "openai", "anthropic", "local_openai", "openrouter"}
    if configured not in allowed:
        raise ModelError(
            f"Unsupported PATENT_LLM_PROVIDER='{configured}'. "
            f"Allowed values: {sorted(allowed)}."
        )
    return configured


class ExternalAPIAdapterBoundary(OpenAILLMProvider):
    """Backwards-compatible alias delegating to real OpenAILLMProvider."""

    def __init__(
        self,
        *,
        provider_id: str = "openai",
        model_id: str = "gpt-4o-mini",
        env_var_name: str = "OPENAI_API_KEY",
    ) -> None:
        super().__init__(model_id=model_id, api_key=os.getenv(env_var_name, ""))
        self._env_var_name = env_var_name

    def is_configured(self) -> bool:
        return bool(os.getenv(self._env_var_name))


class LLMProviderRegistry:
    """Explicit registry for LLM providers (no silent external fallback)."""

    def __init__(self) -> None:
        self._providers: dict[str, LLMProvider] = {}

    def register(self, key: str, provider: LLMProvider) -> None:
        if key in self._providers:
            raise ModelError(f"LLM provider '{key}' is already registered.")
        self._providers[key] = provider

    def resolve(self, key: str) -> LLMProvider:
        provider = self._providers.get(key)
        if provider is None:
            raise ModelError(f"LLM provider '{key}' is unavailable.")
        return provider


class RequestPacer:
    """Keep parallel requests under a limit that the provider only shows by refusing.

    After a refusal every request waits; from then on requests start at the pace the provider
    was seen to accept in the last minute.
    """

    WINDOW_SECONDS = 60.0
    DEFAULT_PAUSE_SECONDS = 15.0

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._clock, self._sleep = clock, sleep
        self._lock = threading.Lock()
        self._accepted: list[float] = []
        self._interval = 0.0
        self._next_start = 0.0

    def delay(self) -> float:
        """Take the next place in the queue and return how long to wait for it."""
        with self._lock:
            now = self._clock()
            start = max(now, self._next_start)
            self._next_start = start + self._interval
            return start - now

    def sleep(self, seconds: float) -> None:
        self._sleep(seconds)

    def accepted(self) -> None:
        with self._lock:
            now = self._clock()
            self._accepted = [t for t in self._accepted if now - t < self.WINDOW_SECONDS]
            self._accepted.append(now)

    def refused(self, retry_after: float | None) -> None:
        with self._lock:
            now = self._clock()
            recent = sum(now - t < self.WINDOW_SECONDS for t in self._accepted)
            self._interval = max(self._interval, self.WINDOW_SECONDS / max(recent, 10))
            pause = self.DEFAULT_PAUSE_SECONDS if retry_after is None else retry_after
            self._next_start = max(self._next_start, now + pause)


class LLMGateway:
    """Enforce governance policy, bounded retries with backoff, and Pydantic structured outputs."""

    def __init__(
        self,
        registry: LLMProviderRegistry,
        governance: GovernanceService,
        *,
        max_retries: int = 2,
        backoff_seconds: float = 0.0,
        timeout_seconds: float = 30.0,
        trace_hook: Callable[[dict[str, Any]], None] | None = None,
        rate_limit_wait_seconds: float = 0.0,
        wait_hook: Callable[[float], None] | None = None,
        pacer: RequestPacer | None = None,
    ) -> None:
        self._registry = registry
        # How long one request may wait for a rate limit; 0 treats a refusal as any error.
        self._rate_limit_wait = rate_limit_wait_seconds
        self._wait_hook = wait_hook
        self._pacer = pacer or RequestPacer()
        self._governance = governance
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds
        self._timeout_seconds = timeout_seconds
        self._trace_hook = trace_hook

    def supports_vision(self, provider_key: str) -> bool:
        return self._registry.resolve(provider_key).spec.supports_vision

    def invoke_structured(
        self,
        *,
        provider_key: str,
        request: LLMRequest,
        response_model: type[TModel],
        actor_id: str,
        project_key: str | None,
        classification: DataClassification,
        explicit_external_authorization: bool = False,
    ) -> tuple[TModel, LLMResponse]:
        provider = self._registry.resolve(provider_key)

        if request.images and not provider.spec.supports_vision:
            raise ModelError(
                f"LLM provider '{provider.spec.provider_id}' does not support "
                "vision/image inputs."
            )

        self._governance.enforce_model_policy(
            actor_id=actor_id,
            project_key=project_key,
            classification=classification,
            provider_locality=provider.spec.locality,
            explicit_external_authorization=explicit_external_authorization,
        )

        enriched_request = LLMRequest(
            prompt_version=request.prompt_version,
            system_prompt=request.system_prompt,
            user_prompt=redact_personal_identifiers(request.user_prompt),
            output_schema_name=request.output_schema_name,
            json_schema=request.json_schema or response_model.model_json_schema(),
            images=request.images,
            max_output_tokens=request.max_output_tokens,
            temperature=request.temperature,
            seed=request.seed,
        )

        last_error: Exception | None = None
        attempt, waited = 0, 0.0
        while attempt <= self._max_retries:
            if self._rate_limit_wait and (delay := self._pacer.delay()) > 0:
                waited += delay
                if self._wait_hook is not None:
                    self._wait_hook(delay)
                self._pacer.sleep(delay)
            t0 = time.perf_counter()
            try:
                raw_response = provider.generate_json(
                    enriched_request,
                    timeout_seconds=self._timeout_seconds,
                )
                self._pacer.accepted()
                parsed = response_model.model_validate_json(raw_response.raw_json)
                if self._trace_hook is not None:
                    self._trace_hook(
                        {
                            "operation": f"llm:{request.output_schema_name}",
                            "provider_key": provider_key,
                            "provider_id": raw_response.provider_id,
                            "model_id": raw_response.model_id,
                            "actual_provider": raw_response.actual_provider,
                            "prompt_version": request.prompt_version,
                            "attempt_number": attempt + 1,
                            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                            "token_usage": {
                                "input_tokens": raw_response.usage.input_tokens,
                                "output_tokens": raw_response.usage.output_tokens,
                                "total_tokens": raw_response.usage.total_tokens,
                            },
                            "estimated_cost_usd": raw_response.estimated_cost_usd,
                            "status": "ok",
                            "error_type": None,
                            "sanitized_error_message": None,
                            "system_prompt": enriched_request.system_prompt,
                            "user_prompt": enriched_request.user_prompt,
                            "image_count": len(enriched_request.images),
                            "response": raw_response.raw_json,
                        }
                    )
                return parsed, raw_response
            except SecurityPolicyError:
                raise
            except (ValidationError, ModelError, ValueError) as exc:
                last_error = exc
                if isinstance(exc, RateLimitError) and self._rate_limit_wait:
                    if waited + (exc.retry_after or 0) < self._rate_limit_wait:
                        self._pacer.refused(exc.retry_after)
                        continue  # The request was fine, so it keeps its attempts.
                    # A limit of hours must not hold up later requests either.
                    attempt = self._max_retries
                if self._trace_hook is not None:
                    self._trace_hook(
                        {
                            "operation": f"llm:{request.output_schema_name}",
                            "provider_key": provider_key,
                            "provider_id": provider.spec.provider_id,
                            "model_id": provider.spec.model_id,
                            "actual_provider": None,
                            "prompt_version": request.prompt_version,
                            "attempt_number": attempt + 1,
                            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                            "token_usage": {
                                "input_tokens": 0,
                                "output_tokens": 0,
                                "total_tokens": 0,
                            },
                            "estimated_cost_usd": 0.0,
                            "status": "error",
                            "error_type": type(exc).__name__,
                            "sanitized_error_message": sanitize_log_text(str(exc)),
                            "system_prompt": enriched_request.system_prompt,
                            "user_prompt": enriched_request.user_prompt,
                            "image_count": len(enriched_request.images),
                            "response": None,
                        }
                    )
                if attempt < self._max_retries and self._backoff_seconds > 0:
                    time.sleep(self._backoff_seconds * (2**attempt))
                attempt += 1

        self._governance.record_audit(
            actor_id=actor_id,
            action="llm_invocation_failed",
            project_key=project_key,
            target_type="llm_provider",
            target_id=provider.spec.provider_id,
            outcome="failed",
            details={"schema": request.output_schema_name},
        )
        raise ModelError("Structured LLM invocation failed after bounded retries.") from last_error
