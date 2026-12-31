"""PostgreSQL repository for immutable embedding model identities."""

from collections.abc import Callable
from typing import Any

from psycopg import Connection, errors
from psycopg.pq import TransactionStatus
from psycopg.rows import DictRow
from psycopg.types.json import Jsonb
from pydantic import ValidationError

from packages.domain.embedding_storage import (
    EmbeddingModelIdentity,
    StoredEmbeddingModel,
)
from packages.domain.embeddings import EmbeddingConfig
from packages.rag.embedding_errors import (
    EmbeddingStorageConflictError,
    EmbeddingStorageDatabaseError,
    EmbeddingStorageIntegrityError,
    EmbeddingStorageTransactionError,
    EmbeddingStorageValidationError,
)

MAX_POSTGRES_BIGINT = (1 << 63) - 1

_MODEL_COLUMNS = """
    id,
    model_id,
    model_revision,
    config_fingerprint,
    artifact_fingerprint,
    dimension,
    normalized,
    configuration
"""


def _validate_positive_id(value: Any, name: str) -> int:
    if type(value) is not int or not 1 <= value <= MAX_POSTGRES_BIGINT:
        raise EmbeddingStorageValidationError(
            f"Invalid {name}."
        )
    return value


def _validate_sha256(value: Any, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise EmbeddingStorageValidationError(
            f"Invalid {name}."
        )
    return value


class PostgresEmbeddingModelRepository:
    """Persist and verify immutable embedding model identities."""

    def __init__(
        self,
        connection: Connection[DictRow],
        *,
        connection_guard: Callable[[], Connection[DictRow]] | None = None,
        on_critical_error: Callable[[], None] | None = None,
    ) -> None:
        if connection.autocommit:
            raise EmbeddingStorageTransactionError(
                "Embedding model repository requires a transactional connection."
            )

        self._connection = connection
        self._connection_guard = connection_guard
        self._on_critical_error = on_critical_error

    def _active_connection(self) -> Connection[DictRow]:
        if self._connection_guard is not None:
            return self._connection_guard()

        if getattr(self._connection, "closed", False):
            raise EmbeddingStorageTransactionError(
                "Embedding database connection is closed."
            )

        info = getattr(self._connection, "info", None)
        if getattr(info, "transaction_status", None) == TransactionStatus.INERROR:
            raise EmbeddingStorageTransactionError(
                "Embedding transaction is in an aborted state."
            )

        return self._connection

    def _mark_critical_error(self) -> None:
        if self._on_critical_error is not None:
            self._on_critical_error()

    @staticmethod
    def _validate_identity(
        identity: EmbeddingModelIdentity,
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

    @staticmethod
    def _map_model(row: DictRow) -> StoredEmbeddingModel:
        configuration = row.get("configuration")
        if not isinstance(configuration, dict):
            raise EmbeddingStorageIntegrityError(
                "Stored embedding model configuration is not a JSON object."
            )

        try:
            config = EmbeddingConfig.model_validate(configuration)
        except (ValidationError, TypeError, ValueError):
            raise EmbeddingStorageIntegrityError(
                "Stored embedding model configuration failed validation."
            ) from None

        if (
            row.get("model_id") != config.model_id
            or row.get("model_revision") != config.revision
            or row.get("dimension") != config.dimension
            or row.get("normalized") != config.normalized
            or row.get("config_fingerprint") != config.fingerprint
        ):
            raise EmbeddingStorageIntegrityError(
                "Stored embedding model metadata is inconsistent with configuration."
            )

        try:
            return StoredEmbeddingModel(
                id=row["id"],
                config=config,
                config_fingerprint=row["config_fingerprint"],
                artifact_fingerprint=row["artifact_fingerprint"],
            )
        except (ValidationError, TypeError, ValueError):
            raise EmbeddingStorageIntegrityError(
                "Stored embedding model failed domain validation."
            ) from None

    @staticmethod
    def _assert_matches_identity(
        stored: StoredEmbeddingModel,
        identity: EmbeddingModelIdentity,
    ) -> None:
        if (
            stored.config != identity.config
            or stored.config_fingerprint != identity.config_fingerprint
            or stored.artifact_fingerprint != identity.artifact_fingerprint
        ):
            raise EmbeddingStorageConflictError(
                "Stored embedding model conflicts with requested identity."
            )

    def get_by_id(
        self,
        model_id: int,
    ) -> StoredEmbeddingModel | None:
        connection = self._active_connection()
        validated_id = _validate_positive_id(model_id, "embedding model ID")

        try:
            row = connection.execute(
                f"""
                SELECT {_MODEL_COLUMNS}
                FROM corporate.embedding_models
                WHERE id = %s
                """,
                (validated_id,),
            ).fetchone()
        except errors.Error:
            self._mark_critical_error()
            raise EmbeddingStorageDatabaseError(
                "Failed to query embedding model by ID."
            ) from None

        if row is None:
            return None

        return self._map_model(row)

    def get_by_identity(
        self,
        *,
        config_fingerprint: str,
        artifact_fingerprint: str,
    ) -> StoredEmbeddingModel | None:
        connection = self._active_connection()
        validated_config = _validate_sha256(
            config_fingerprint,
            "config fingerprint",
        )
        validated_artifact = _validate_sha256(
            artifact_fingerprint,
            "artifact fingerprint",
        )

        try:
            row = connection.execute(
                f"""
                SELECT {_MODEL_COLUMNS}
                FROM corporate.embedding_models
                WHERE config_fingerprint = %s
                  AND artifact_fingerprint = %s
                """,
                (validated_config, validated_artifact),
            ).fetchone()
        except errors.Error:
            self._mark_critical_error()
            raise EmbeddingStorageDatabaseError(
                "Failed to query embedding model by identity."
            ) from None

        if row is None:
            return None

        return self._map_model(row)

    def get_or_create(
        self,
        identity: EmbeddingModelIdentity,
    ) -> tuple[StoredEmbeddingModel, bool]:
        connection = self._active_connection()
        validated = self._validate_identity(identity)
        config = validated.config
        serialized_config = config.model_dump(mode="json")

        try:
            row = connection.execute(
                f"""
                INSERT INTO corporate.embedding_models (
                    model_id,
                    model_revision,
                    config_fingerprint,
                    artifact_fingerprint,
                    dimension,
                    normalized,
                    configuration
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (config_fingerprint, artifact_fingerprint)
                DO NOTHING
                RETURNING {_MODEL_COLUMNS}
                """,
                (
                    config.model_id,
                    config.revision,
                    validated.config_fingerprint,
                    validated.artifact_fingerprint,
                    config.dimension,
                    config.normalized,
                    Jsonb(serialized_config),
                ),
            ).fetchone()
        except errors.CheckViolation:
            self._mark_critical_error()
            raise EmbeddingStorageValidationError(
                "Embedding model violated database check constraints."
            ) from None
        except errors.Error:
            self._mark_critical_error()
            raise EmbeddingStorageDatabaseError(
                "Failed to persist embedding model identity."
            ) from None

        if row is not None:
            try:
                stored = self._map_model(row)
                self._assert_matches_identity(stored, validated)
            except (EmbeddingStorageConflictError, EmbeddingStorageIntegrityError):
                self._mark_critical_error()
                raise
            return stored, True

        try:
            existing = self.get_by_identity(
                config_fingerprint=validated.config_fingerprint,
                artifact_fingerprint=validated.artifact_fingerprint,
            )

            if existing is None:
                raise EmbeddingStorageIntegrityError(
                    "Existing embedding model could not be read after conflict."
                )

            self._assert_matches_identity(existing, validated)
        except (EmbeddingStorageConflictError, EmbeddingStorageIntegrityError):
            self._mark_critical_error()
            raise

        return existing, False
