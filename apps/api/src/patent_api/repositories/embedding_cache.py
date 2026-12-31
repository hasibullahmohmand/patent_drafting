"""PostgreSQL-backed persistent embedding cache adapter."""

from collections.abc import Iterable
from threading import RLock
from typing import Any

from pydantic import ValidationError

from packages.domain.embedding_storage import (
    EmbeddingModelIdentity,
    EmbeddingRecord,
)
from packages.models.cache import (
    EmbeddingCache,
    EmbeddingCacheKey,
    Vector,
)
from packages.rag.embedding_errors import (
    EmbeddingStorageIntegrityError,
    EmbeddingStorageValidationError,
)
from packages.rag.embedding_ports import EmbeddingUnitOfWorkFactory


class PostgresEmbeddingCache:
    """Persistent embedding cache backed by PostgreSQL embedding storage.

    Document embeddings are persisted by default. Query embeddings are not
    persisted unless ``persist_queries=True`` is explicitly configured; when
    ``persist_queries=False``, an optional in-memory ``query_cache`` may be
    used for process-local query caching.

    Fail-closed identity policy: persistent reads and writes require the
    corresponding ``EmbeddingModelIdentity`` to be explicitly registered on
    this cache instance. Unregistered identities raise
    ``EmbeddingStorageValidationError`` on both read and write.
    """

    def __init__(
        self,
        uow_factory: EmbeddingUnitOfWorkFactory,
        identities: EmbeddingModelIdentity | Iterable[EmbeddingModelIdentity],
        *,
        persist_queries: bool = False,
        query_cache: EmbeddingCache | None = None,
    ) -> None:
        if type(persist_queries) is not bool:
            raise EmbeddingStorageValidationError(
                "persist_queries must be a boolean."
            )

        self._uow_factory = uow_factory
        self._persist_queries = persist_queries
        self._query_cache = query_cache
        self._lock = RLock()
        self._identities: dict[tuple[str, str], EmbeddingModelIdentity] = {}

        if isinstance(identities, EmbeddingModelIdentity):
            self.register_identity(identities)
        else:
            for identity in identities:
                self.register_identity(identity)

    @staticmethod
    def _validate_identity(
        identity: Any,
    ) -> EmbeddingModelIdentity:
        if not isinstance(identity, EmbeddingModelIdentity):
            raise EmbeddingStorageValidationError(
                "Expected an EmbeddingModelIdentity instance."
            )

        try:
            return EmbeddingModelIdentity.model_validate(
                {
                    "config": identity.config.model_dump(mode="python"),
                    "config_fingerprint": identity.config_fingerprint,
                    "artifact_fingerprint": identity.artifact_fingerprint,
                }
            )
        except (ValidationError, TypeError, ValueError):
            raise EmbeddingStorageValidationError(
                "Invalid embedding model identity."
            ) from None

    def register_identity(
        self,
        identity: EmbeddingModelIdentity,
    ) -> None:
        """Register an embedding model identity allowed for cache operations."""
        validated = self._validate_identity(identity)

        pair = (
            validated.config_fingerprint,
            validated.artifact_fingerprint,
        )
        with self._lock:
            existing = self._identities.get(pair)
            if existing is not None and existing != validated:
                raise EmbeddingStorageValidationError(
                    "Conflicting embedding model identity registered for cache."
                )
            self._identities[pair] = validated

    def _resolve_identity(
        self,
        key: EmbeddingCacheKey,
    ) -> EmbeddingModelIdentity | None:
        pair = (key.config_fingerprint, key.artifact_fingerprint)
        with self._lock:
            return self._identities.get(pair)

    def _should_persist(self, key: EmbeddingCacheKey) -> bool:
        return key.purpose == "document" or self._persist_queries

    def get(self, key: EmbeddingCacheKey) -> Vector | None:
        if not isinstance(key, EmbeddingCacheKey):
            raise EmbeddingStorageValidationError("Invalid cache key.")

        return self.get_many((key,)).get(key)

    def get_many(
        self,
        keys: tuple[EmbeddingCacheKey, ...],
    ) -> dict[EmbeddingCacheKey, Vector]:
        if not isinstance(keys, tuple):
            raise EmbeddingStorageValidationError("keys must be a tuple.")

        if not keys:
            return {}

        for key in keys:
            if not isinstance(key, EmbeddingCacheKey):
                raise EmbeddingStorageValidationError("Invalid cache key.")

        unique_keys = list(dict.fromkeys(keys))
        results: dict[EmbeddingCacheKey, Vector] = {}
        persistent_groups: dict[
            tuple[str, str, str],
            tuple[EmbeddingModelIdentity, list[EmbeddingCacheKey]],
        ] = {}

        for key in unique_keys:
            if not self._should_persist(key):
                if self._query_cache is not None:
                    vector = self._query_cache.get(key)
                    if vector is not None:
                        results[key] = vector
                continue

            registered = self._resolve_identity(key)
            if registered is None:
                raise EmbeddingStorageValidationError(
                    "Unregistered embedding model identity cannot be queried from cache."
                )

            group_key = (
                key.config_fingerprint,
                key.artifact_fingerprint,
                key.purpose,
            )
            group = persistent_groups.get(group_key)
            if group is None:
                persistent_groups[group_key] = (registered, [key])
            else:
                group[1].append(key)

        if not persistent_groups:
            return results

        with self._uow_factory() as uow:
            for group_key in sorted(persistent_groups):
                config_fingerprint, artifact_fingerprint, purpose = group_key
                registered, group_keys = persistent_groups[group_key]

                model = uow.model_repository.get_by_identity(
                    config_fingerprint=config_fingerprint,
                    artifact_fingerprint=artifact_fingerprint,
                )
                if model is None:
                    continue

                if (
                    model.config != registered.config
                    or model.config_fingerprint != registered.config_fingerprint
                    or model.artifact_fingerprint != registered.artifact_fingerprint
                ):
                    raise EmbeddingStorageIntegrityError(
                        "Stored cache model identity does not match registered identity."
                    )

                records_by_hash = uow.embedding_repository.get_many_by_keys(
                    embedding_model_id=model.id,
                    purpose=purpose,
                    input_hashes=tuple(item.input_sha256 for item in group_keys),
                )

                for item in group_keys:
                    stored = records_by_hash.get(item.input_sha256)
                    if stored is None:
                        continue
                    if (
                        stored.dimension != model.config.dimension
                        or stored.normalized != model.config.normalized
                    ):
                        raise EmbeddingStorageIntegrityError(
                            "Stored cache record does not match model configuration."
                        )
                    results[item] = stored.vector

        return results

    def put(self, key: EmbeddingCacheKey, vector: Vector) -> None:
        if not isinstance(key, EmbeddingCacheKey):
            raise EmbeddingStorageValidationError("Invalid cache key.")

        self.put_many(((key, vector),))

    def put_many(
        self,
        entries: tuple[tuple[EmbeddingCacheKey, Vector], ...],
    ) -> None:
        if not isinstance(entries, tuple):
            raise EmbeddingStorageValidationError("entries must be a tuple.")

        if not entries:
            return

        persistent_groups: dict[
            tuple[str, str],
            tuple[EmbeddingModelIdentity, list[tuple[EmbeddingCacheKey, tuple[float, ...]]]],
        ] = {}
        query_entries: list[tuple[EmbeddingCacheKey, tuple[float, ...]]] = []

        for entry in entries:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise EmbeddingStorageValidationError(
                    "Each cache entry must be a (key, vector) pair."
                )

            key, raw_vector = entry
            if not isinstance(key, EmbeddingCacheKey):
                raise EmbeddingStorageValidationError("Invalid cache key.")

            if not isinstance(raw_vector, (tuple, list)):
                raise EmbeddingStorageValidationError("Invalid embedding vector.")

            vector = tuple(raw_vector)

            if not self._should_persist(key):
                query_entries.append((key, vector))
                continue

            identity = self._resolve_identity(key)
            if identity is None:
                raise EmbeddingStorageValidationError(
                    "Unregistered embedding model identity cannot be persisted to cache."
                )

            validated_identity = self._validate_identity(identity)
            pair = (key.config_fingerprint, key.artifact_fingerprint)
            group = persistent_groups.get(pair)
            if group is None:
                persistent_groups[pair] = (validated_identity, [(key, vector)])
            else:
                group[1].append((key, vector))

        if persistent_groups:
            with self._uow_factory() as uow:
                for pair in sorted(persistent_groups):
                    identity, group_entries = persistent_groups[pair]
                    model, _ = uow.model_repository.get_or_create(identity)

                    try:
                        records = tuple(
                            EmbeddingRecord(
                                embedding_model_id=model.id,
                                dimension=model.config.dimension,
                                normalized=model.config.normalized,
                                purpose=cache_key.purpose,
                                input_sha256=cache_key.input_sha256,
                                vector=vector,
                            )
                            for cache_key, vector in group_entries
                        )
                    except (ValidationError, TypeError, ValueError):
                        raise EmbeddingStorageValidationError(
                            "Invalid embedding vector for cache storage."
                        ) from None

                    uow.embedding_repository.get_or_create_many(records)

                uow.commit()

        if query_entries and self._query_cache is not None:
            for key, vector in query_entries:
                self._query_cache.put(key, vector)
