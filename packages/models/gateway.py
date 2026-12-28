"""Validate embedding requests and responses at a single boundary."""

import hashlib
from typing import Literal

from packages.domain.embeddings import EmbeddingBatch
from packages.models.errors import ModelError
from packages.models.registry import ModelRegistry


class ModelGateway:
    def __init__(self, registry: ModelRegistry, *, max_batch_size: int = 8) -> None:
        if max_batch_size < 1:
            raise ValueError("Batch size must be positive.")
        self._registry = registry
        self._max_batch_size = max_batch_size

    def embed(
        self, key: str, texts: tuple[str, ...], *, purpose: Literal["document", "query"]
    ) -> EmbeddingBatch:
        if purpose not in ("document", "query"):
            raise ModelError("Invalid embedding purpose.")
        if not 1 <= len(texts) <= self._max_batch_size:
            raise ModelError("Invalid embedding batch size.")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ModelError("Embedding inputs must be nonempty text.")
        provider = self._registry.resolve(key)
        config = provider.config
        try:
            hashes = tuple(hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts)
            method = provider.embed_documents if purpose == "document" else provider.embed_queries
            vectors = method(texts)
            if provider.config != config:
                raise ModelError("Provider configuration changed.")
            return EmbeddingBatch(
                config=config, purpose=purpose, input_hashes=hashes, vectors=vectors
            )
        except Exception:
            raise ModelError("Embedding execution or validation failed.") from None
