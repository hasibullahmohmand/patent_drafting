"""Build a LangChain chat model from an explicit ``ModelSpec`` (no implicit defaults or fallbacks)."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from models.base import ModelSpec
from models.fake import DeterministicFakeChatModel, Responder


def build_chat_model(spec: ModelSpec, *, responder: Responder | None = None, **overrides) -> BaseChatModel:
    if spec.provider == "fake":
        if responder is None:
            raise ValueError("fake models need an explicit responder")
        return DeterministicFakeChatModel(model_id=spec.model_id, responder=responder)
    if spec.provider == "openrouter":
        from models.openrouter import OpenRouterChatModel

        return OpenRouterChatModel(
            model_id=spec.model_id, temperature=spec.temperature, max_tokens=spec.max_tokens, seed=spec.seed,
            json_mode=spec.json_mode, accepts_images=bool(spec.extra.get("accepts_images", False)), **overrides,
        )
    raise ValueError(f"unsupported provider {spec.provider!r}")
