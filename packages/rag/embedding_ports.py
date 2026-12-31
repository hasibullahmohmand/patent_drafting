"""Persistence contracts for embedding storage and retrieval."""

from types import TracebackType
from typing import Protocol, Self

from packages.domain.embedding_storage import (
    EmbeddingModelIdentity,
    EmbeddingPurpose,
    EmbeddingRecord,
    RepresentationEmbedding,
    StoredEmbeddingModel,
    StoredEmbeddingRecord,
)


class EmbeddingModelRepository(Protocol):
    """Persistence contract for immutable embedding model identities."""

    def get_by_id(
        self,
        model_id: int,
    ) -> StoredEmbeddingModel | None:
        ...

    def get_by_identity(
        self,
        *,
        config_fingerprint: str,
        artifact_fingerprint: str,
    ) -> StoredEmbeddingModel | None:
        ...

    def get_or_create(
        self,
        identity: EmbeddingModelIdentity,
    ) -> tuple[StoredEmbeddingModel, bool]:
        """Return the verified model and whether it was created."""
        ...


class EmbeddingRecordRepository(Protocol):
    """Persistence contract for immutable embedding vectors."""

    def get_by_id(
        self,
        embedding_id: int,
    ) -> StoredEmbeddingRecord | None:
        ...

    def get_by_key(
        self,
        *,
        embedding_model_id: int,
        purpose: EmbeddingPurpose,
        input_sha256: str,
    ) -> StoredEmbeddingRecord | None:
        ...

    def get_many_by_keys(
        self,
        *,
        embedding_model_id: int,
        purpose: EmbeddingPurpose,
        input_hashes: tuple[str, ...],
    ) -> dict[str, StoredEmbeddingRecord]:
        """Return existing records keyed by their input hashes."""
        ...

    def get_or_create(
        self,
        record: EmbeddingRecord,
    ) -> tuple[StoredEmbeddingRecord, bool]:
        """Return the verified record and whether it was created."""
        ...

    def get_or_create_many(
        self,
        records: tuple[EmbeddingRecord, ...],
    ) -> tuple[tuple[StoredEmbeddingRecord, bool], ...]:
        """Persist records and return results in input order."""
        ...


class RepresentationEmbeddingRepository(Protocol):
    """Persistence contract for representation-to-vector bindings."""

    def get(
        self,
        *,
        search_representation_id: int,
        embedding_model_id: int,
    ) -> RepresentationEmbedding | None:
        ...

    def get_many(
        self,
        *,
        search_representation_ids: tuple[int, ...],
        embedding_model_id: int,
    ) -> dict[int, RepresentationEmbedding]:
        """Return existing bindings keyed by representation ID."""
        ...

    def get_or_create(
        self,
        binding: RepresentationEmbedding,
    ) -> tuple[RepresentationEmbedding, bool]:
        """Return the verified binding and whether it was created."""
        ...

    def get_or_create_many(
        self,
        bindings: tuple[RepresentationEmbedding, ...],
    ) -> tuple[tuple[RepresentationEmbedding, bool], ...]:
        """Persist bindings and return results in input order."""
        ...


class EmbeddingUnitOfWork(Protocol):
    """Transaction boundary for embedding persistence."""

    @property
    def model_repository(self) -> EmbeddingModelRepository:
        ...

    @property
    def embedding_repository(self) -> EmbeddingRecordRepository:
        ...

    @property
    def binding_repository(
        self,
    ) -> RepresentationEmbeddingRepository:
        ...

    def __enter__(self) -> Self:
        ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        ...

    def commit(self) -> None:
        ...

    def rollback(self) -> None:
        ...


class EmbeddingUnitOfWorkFactory(Protocol):
    """Create an independent embedding persistence transaction."""

    def __call__(self) -> EmbeddingUnitOfWork:
        ...
