"""Deterministic synthetic test vectors; not a semantic embedding model."""

import hashlib
import math

from packages.domain.embeddings import EmbeddingConfig


class MockEmbeddingProvider:
    def __init__(self, dimension: int = 8) -> None:
        self._config = EmbeddingConfig(
            model_id="mock", revision="1", provider_id="mock-local",
            implementation_version="1", dimension=dimension, pooling="synthetic",
            max_tokens=512, preprocessing_version="1",
        )

    @property
    def config(self) -> EmbeddingConfig:
        return self._config

    def _embed(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        vectors = []
        for text in texts:
            data = hashlib.shake_256(text.encode("utf-8")).digest(self.config.dimension)
            vector = tuple(float(value) - 127.5 for value in data)
            norm = math.hypot(*vector)
            vectors.append(tuple(value / norm for value in vector))
        return tuple(vectors)

    def embed_documents(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        return self._embed(texts)

    def embed_queries(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        return self._embed(texts)
