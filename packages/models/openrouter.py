"""OpenRouter chat adapter for controlled model experiments (explicit models, no fallbacks).

Why this module exists
----------------------
Model-comparison experiments call hosted open-weight models through OpenRouter's OpenAI-compatible
API. Because experiments must be reproducible and corporate data must stay local, the adapter is
deliberately strict:

* **Kill switch.** No request is sent unless ``ARIES_ALLOW_EXTERNAL_CALLS=1`` is set (or
  ``allow_network=True`` is passed explicitly). The default is blocked.
* **Data classification.** Every call must carry ``data_classification``; only ``synthetic`` and
  ``public_authorized`` are accepted. Corporate inputs raise ``ExternalCallBlocked`` before any I/O.
* **Explicit model IDs.** Router and floating aliases (``openrouter/auto``, ``~vendor/model-latest``)
  are rejected; the request pins one model and sets ``provider.allow_fallbacks = false``, so
  OpenRouter cannot route to another (possibly paid) model or provider. The response's model must
  match the requested ID or ``ModelMismatchError`` is raised.
* **Secrets.** The API key is read from the ignored local ``.env`` file (``OPENROUTER_API_KEY``) at
  call time and never stored on the object, logged or included in errors.

The HTTP transport is injectable so tests run without network access.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict

from models.base import EXTERNALLY_ALLOWED, ExternalCallBlocked, ModelMismatchError, coerce_classification
from models.env import DEFAULT_ENV_FILE, get_secret

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
CATALOG_URL = "https://openrouter.ai/api/v1/models"
KEY_STATUS_URL = "https://openrouter.ai/api/v1/key"
KILL_SWITCH_ENV = "ARIES_ALLOW_EXTERNAL_CALLS"
API_KEY_NAME = "OPENROUTER_API_KEY"
Transport = Callable[[str, dict, dict, float], dict]


def validate_model_id(model_id: str) -> str:
    if not model_id or "/" not in model_id:
        raise ValueError(f"explicit 'vendor/model' ID required, got {model_id!r}")
    if model_id.startswith("~") or model_id.split(":")[0].endswith("-latest"):
        raise ValueError(f"floating alias {model_id!r} is not allowed (it can silently change models)")
    if model_id.split("/")[0] == "openrouter":
        raise ValueError(f"router model {model_id!r} is not allowed (no automatic model selection)")
    return model_id


def _urllib_transport(url: str, headers: dict, payload: dict, timeout: float) -> dict:
    request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"openrouter_http_{error.code}: {body}") from None


def _content_parts(message: BaseMessage, allow_images: bool) -> Any:
    content = message.content
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if part.get("type") == "local_image":
            if not allow_images:
                raise ValueError("model does not accept image input")
            path = Path(part["path"])
            mime = mimetypes.guess_type(path.name)[0] or "image/png"
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
        else:
            parts.append(part)
    return parts


def _urllib_get(url: str, headers: dict, timeout: float) -> dict:
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"openrouter_http_{error.code}: {body}") from None


def fetch_catalog(*, timeout: float = 60.0, getter=None) -> dict:
    """Public model catalog (no credentials, no project data sent)."""
    return (getter or _urllib_get)(CATALOG_URL, {"Accept": "application/json"}, timeout)


# Fields of /api/v1/key that are safe to store. ``label`` is excluded: it can contain a masked key.
KEY_STATUS_FIELDS = ("limit", "limit_remaining", "limit_reset", "usage", "usage_daily", "usage_weekly", "usage_monthly",
                     "is_free_tier", "is_provisioning_key", "rate_limit", "include_byok_in_limit")


def fetch_key_status(*, env_file: Path = DEFAULT_ENV_FILE, timeout: float = 30.0, getter=None) -> dict:
    """Account limits and usage for the configured key; the key itself is never returned or logged."""
    api_key = get_secret(API_KEY_NAME, env_file)
    if not api_key:
        raise ExternalCallBlocked(f"{API_KEY_NAME} not found in {env_file.name} or the environment")
    data = (getter or _urllib_get)(KEY_STATUS_URL, {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}, timeout)
    body = data.get("data", data)
    return {k: body[k] for k in KEY_STATUS_FIELDS if k in body}


def _auth_get(url: str, env_file: Path, timeout: float, getter=None) -> dict:
    api_key = get_secret(API_KEY_NAME, env_file)
    if not api_key:
        raise ExternalCallBlocked(f"{API_KEY_NAME} not found in {env_file.name} or the environment")
    return (getter or _urllib_get)(url, {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}, timeout)


def fetch_endpoints(model_id: str, *, env_file: Path = DEFAULT_ENV_FILE, timeout: float = 30.0, getter=None) -> list[dict]:
    """Provider endpoints serving one exact model ID (status, uptime, limits, parameters, pricing)."""
    validate_model_id(model_id)
    data = _auth_get(f"https://openrouter.ai/api/v1/models/{model_id}/endpoints", env_file, timeout, getter)
    keep = ("name", "provider_name", "model_id", "status", "uptime_last_5m", "uptime_last_30m", "uptime_last_1d", "latency_last_30m",
            "throughput_last_30m", "context_length", "max_completion_tokens", "max_prompt_tokens", "quantization", "pricing",
            "supported_parameters", "tag")
    return [{k: e.get(k) for k in keep} for e in (data.get("data") or {}).get("endpoints", [])]


def fetch_credit_status(*, env_file: Path = DEFAULT_ENV_FILE, timeout: float = 30.0, getter=None) -> dict:
    """Only what decides free-model limits: whether at least 10 credits were ever purchased, and the balance."""
    d = _auth_get("https://openrouter.ai/api/v1/credits", env_file, timeout, getter).get("data", {})
    total, used = float(d.get("total_credits") or 0), float(d.get("total_usage") or 0)
    return {"purchased_at_least_10_credits": total >= 10, "remaining_credits_usd": round(total - used, 4),
            "documented_free_limits": "20 requests/min; 1000 free-model requests/day if >=10 credits purchased, else 50/day (OpenRouter docs)"}


_ROLES = {"system": "system", "human": "user", "ai": "assistant"}


class OpenRouterChatModel(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_id: str
    temperature: float = 0.0
    max_tokens: int = 1024
    seed: int | None = 42
    json_mode: bool = True
    accepts_images: bool = False
    timeout_seconds: float = 120.0
    allow_network: bool | None = None  # None -> read the kill-switch environment variable
    require_parameters: bool = True  # route only to endpoints that honour every sent parameter
    reasoning_effort: str | None = None  # "low" | "medium" | "high" | "off" (reasoning disabled); sent only when set
    exclude_reasoning: bool = True  # do not return reasoning text (it is still billed/counted by the provider)
    env_file: Path = DEFAULT_ENV_FILE
    transport: Transport | None = None

    def model_post_init(self, __context: Any) -> None:
        validate_model_id(self.model_id)

    @property
    def _llm_type(self) -> str:
        return "openrouter"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": self.model_id, "provider": "openrouter", "temperature": self.temperature,
                "max_tokens": self.max_tokens, "seed": self.seed, "json_mode": self.json_mode}

    def _network_allowed(self) -> bool:
        if self.allow_network is not None:
            return self.allow_network
        return os.environ.get(KILL_SWITCH_ENV) == "1"

    def build_payload(self, messages: list[BaseMessage]) -> dict:
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [{"role": _ROLES.get(m.type, "user"), "content": _content_parts(m, self.accepts_images)} for m in messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "provider": {"allow_fallbacks": False, "require_parameters": self.require_parameters},
            "usage": {"include": True},
        }
        if self.seed is not None:
            payload["seed"] = self.seed
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.reasoning_effort == "off":
            payload["reasoning"] = {"enabled": False}
        elif self.reasoning_effort:
            payload["reasoning"] = {"effort": self.reasoning_effort, "exclude": self.exclude_reasoning}
        return payload

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        classification = kwargs.get("data_classification") or (getattr(run_manager, "metadata", None) or {}).get("data_classification")
        if classification is None:
            raise ExternalCallBlocked("data_classification is required for external calls")
        if coerce_classification(classification) not in EXTERNALLY_ALLOWED:
            raise ExternalCallBlocked(f"data classified {classification!r} must stay local")
        if not self._network_allowed():
            raise ExternalCallBlocked(f"external calls are disabled (set {KILL_SWITCH_ENV}=1 to enable)")
        api_key = get_secret(API_KEY_NAME, self.env_file)
        if not api_key:
            raise ExternalCallBlocked(f"{API_KEY_NAME} not found in {self.env_file.name} or the environment")
        payload = self.build_payload(messages)
        if stop:
            payload["stop"] = stop
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "X-Title": "ARIES research evaluation"}
        start = time.perf_counter()
        data = (self.transport or _urllib_transport)(OPENROUTER_URL, headers, payload, self.timeout_seconds)
        latency = time.perf_counter() - start
        if "error" in data:
            raise RuntimeError(f"openrouter_error: {json.dumps(data['error'])[:400]}")
        returned = data.get("model", "")
        if returned.split(":")[0] != self.model_id.split(":")[0]:
            raise ModelMismatchError(f"requested {self.model_id!r} but provider answered with {returned!r}")
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        usage = data.get("usage") or {}
        prompt_tokens, completion_tokens = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        message = AIMessage(
            content=text,
            usage_metadata={"input_tokens": prompt_tokens, "output_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens},
            response_metadata={
                "model_name": returned, "provider": data.get("provider"), "generation_id": data.get("id"),
                "finish_reason": choice.get("finish_reason"), "cost_usd": usage.get("cost"), "latency_s": round(latency, 3),
                "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)],
                          llm_output={"model_name": returned, "token_usage": usage, "provider": data.get("provider")})
