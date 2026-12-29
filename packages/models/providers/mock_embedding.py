"""Deterministic synthetic test vectors; not a semantic embedding model."""

import hashlib
import math
from typing import Literal

from packages.domain.embeddings import EmbeddingConfig
from packages.models.errors import ModelError


class MockEmbeddingProvider:
    def __init__(self, dimension: int = 8) -> None:
        self._config = EmbeddingConfig(
            model_id="mock",
            revision="1",
            provider_id="mock-local",
            implementation_version="1",
            dimension=dimension,
            pooling="synthetic",
            max_tokens=512,
            preprocessing_version="1",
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

    @property
    def artifact_fingerprint(self) -> str:
        return hashlib.sha256(b"mock-embedding-artifact-v1").hexdigest()

    @property
    def max_batch_size(self) -> int:
        return 1024

    def count_tokens(
        self,
        texts: tuple[str, ...],
        *,
        purpose: Literal["document", "query"],
    ) -> tuple[int, ...]:
        if purpose not in ("document", "query"):
            raise ModelError("Invalid embedding purpose.")

        if not 1 <= len(texts) <= 1024:
            raise ModelError("Invalid token counting batch size.")

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ModelError("Invalid token counting input.")

        return tuple(len(text.split()) + 2 for text in texts)
