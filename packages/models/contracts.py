"""Provider boundary; no model runtime dependencies."""

from typing import Literal, Protocol

from packages.domain.embeddings import EmbeddingConfig


class EmbeddingProvider(Protocol):
    @property
    def config(self) -> EmbeddingConfig: ...

    def embed_documents(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]: ...

    def embed_queries(self, texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]: ...

    @property
    def artifact_fingerprint(self) -> str: ...

    @property
    def max_batch_size(self) -> int: ...

    def count_tokens(
        self,
        texts: tuple[str, ...],
        *,
        purpose: Literal["document", "query"],
    ) -> tuple[int, ...]: ...
