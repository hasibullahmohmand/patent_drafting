"""Registry and factory for Cross-Encoder reranker providers."""

from __future__ import annotations

from packages.models.rerankers.base import (
    BGE_RERANKER_V2_M3_SPEC,
    RerankerModelSpec,
)
from packages.models.rerankers.config import RerankerConfig, load_reranker_config
from packages.models.rerankers.remote_provider import RemoteRerankerProvider

RERANKER_REGISTRY: dict[str, RerankerModelSpec] = {
    BGE_RERANKER_V2_M3_SPEC.key: BGE_RERANKER_V2_M3_SPEC,
    BGE_RERANKER_V2_M3_SPEC.model_id: BGE_RERANKER_V2_M3_SPEC,
}


def get_reranker_spec(model_name_or_key: str) -> RerankerModelSpec:
    """Resolve a registered ``RerankerModelSpec`` by key or Hugging Face model ID."""
    if model_name_or_key not in RERANKER_REGISTRY:
        available = ", ".join(sorted(RERANKER_REGISTRY))
        raise KeyError(
            f"Unknown reranker model {model_name_or_key!r}. Available: {available}"
        )
    return RERANKER_REGISTRY[model_name_or_key]


def create_reranker_provider(
    config: RerankerConfig | None = None,
) -> RemoteRerankerProvider:
    """Instantiate the configured provider-independent reranker facade."""
    resolved = config if config is not None else load_reranker_config(require_base_url=True)
    provider = resolved.provider.strip().lower()
    if provider == "remote_http":
        return RemoteRerankerProvider(resolved)
    raise NotImplementedError(
        f"Reranker provider {resolved.provider!r} is not implemented. "
        "Supported providers: 'remote_http'."
    )
