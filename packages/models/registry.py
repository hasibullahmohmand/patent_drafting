"""Explicit in-process provider registration; no automatic fallback."""

from packages.models.contracts import EmbeddingProvider
from packages.models.errors import ModelError


class ModelRegistry:
    def __init__(self) -> None:
        self._providers: dict[str, EmbeddingProvider] = {}

    def register(self, provider: EmbeddingProvider) -> str:
        key = provider.config.fingerprint
        if key in self._providers:
            raise ModelError("Embedding configuration already registered.")
        self._providers[key] = provider
        return key

    def resolve(self, key: str) -> EmbeddingProvider:
        provider = self._providers.get(key)
        if provider is None or provider.config.fingerprint != key:
            raise ModelError("Embedding configuration unavailable.")
        return provider
