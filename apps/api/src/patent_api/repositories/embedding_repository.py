"""PostgreSQL repositories for embedding records and representation bindings."""

from collections.abc import Callable
from typing import Any

from psycopg import Connection, errors
from psycopg.pq import TransactionStatus
from psycopg.rows import DictRow
from pydantic import ValidationError

from packages.domain.embedding_storage import (
    EmbeddingPurpose,
    EmbeddingRecord,
    RepresentationEmbedding,
    StoredEmbeddingRecord,
    to_float32_vector,
)
from packages.rag.embedding_errors import (
    EmbeddingStorageConflictError,
    EmbeddingStorageDatabaseError,
    EmbeddingStorageIntegrityError,
    EmbeddingStorageTransactionError,
    EmbeddingStorageValidationError,
)

MAX_POSTGRES_BIGINT = (1 << 63) - 1

_RECORD_COLUMNS = """
    id,
    embedding_model_id,
    dimension,
    normalized,
    purpose,
    input_sha256,
    embedding::text AS embedding
"""

_BINDING_COLUMNS = """
    search_representation_id,
    embedding_model_id,
    embedding_record_id,
    purpose,
    input_sha256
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


def _validate_purpose(value: Any) -> EmbeddingPurpose:
    if value not in ("document", "query"):
        raise EmbeddingStorageValidationError(
            "Invalid embedding purpose."
        )
    return value


def format_pgvector(vector: tuple[float, ...]) -> str:
    """Serialize a validated float32 vector to pgvector text syntax."""
    float32_values = to_float32_vector(vector)
    return "[" + ",".join(repr(value) for value in float32_values) + "]"


def parse_pgvector(raw: Any) -> tuple[float, ...]:
    """Parse pgvector text output into a verified float32 tuple."""
    if not isinstance(raw, str) or len(raw) < 3 or raw[0] != "[" or raw[-1] != "]":
        raise EmbeddingStorageIntegrityError(
            "Stored embedding vector has invalid format."
        )

    try:
        parsed = tuple(float(token) for token in raw[1:-1].split(","))
        return to_float32_vector(parsed)
    except (TypeError, ValueError):
        raise EmbeddingStorageIntegrityError(
            "Stored embedding vector could not be parsed."
        ) from None


class PostgresEmbeddingRecordRepository:
    """Persist and retrieve immutable float32 embedding records."""

    def __init__(
        self,
        connection: Connection[DictRow],
        *,
        connection_guard: Callable[[], Connection[DictRow]] | None = None,
        on_critical_error: Callable[[], None] | None = None,
    ) -> None:
        if connection.autocommit:
            raise EmbeddingStorageTransactionError(
                "Embedding record repository requires a transactional connection."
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
    def _validate_record(record: EmbeddingRecord) -> EmbeddingRecord:
        if not isinstance(record, EmbeddingRecord):
            raise EmbeddingStorageValidationError(
                "Expected an EmbeddingRecord instance."
            )

        _validate_positive_id(record.embedding_model_id, "embedding model ID")

        try:
            return EmbeddingRecord.model_validate(
                {
                    "embedding_model_id": record.embedding_model_id,
                    "dimension": record.dimension,
                    "normalized": record.normalized,
                    "purpose": record.purpose,
                    "input_sha256": record.input_sha256,
                    "vector": record.vector,
                }
            )
        except (ValidationError, TypeError, ValueError):
            raise EmbeddingStorageValidationError(
                "Invalid embedding record."
            ) from None

    @staticmethod
    def _map_record(row: DictRow) -> StoredEmbeddingRecord:
        vector = parse_pgvector(row.get("embedding"))

        try:
            return StoredEmbeddingRecord(
                id=row["id"],
                embedding_model_id=row["embedding_model_id"],
                dimension=row["dimension"],
                normalized=row["normalized"],
                purpose=row["purpose"],
                input_sha256=row["input_sha256"],
                vector=vector,
            )
        except (ValidationError, TypeError, ValueError):
            raise EmbeddingStorageIntegrityError(
                "Stored embedding record failed domain validation."
            ) from None

    @staticmethod
    def _record_key(
        record: EmbeddingRecord,
    ) -> tuple[int, EmbeddingPurpose, str]:
        return (
            record.embedding_model_id,
            record.purpose,
            record.input_sha256,
        )

    @staticmethod
    def _assert_same_record(
        stored: EmbeddingRecord,
        requested: EmbeddingRecord,
    ) -> None:
        if (
            stored.embedding_model_id != requested.embedding_model_id
            or stored.dimension != requested.dimension
            or stored.normalized != requested.normalized
            or stored.purpose != requested.purpose
            or stored.input_sha256 != requested.input_sha256
            or stored.vector != requested.vector
        ):
            raise EmbeddingStorageConflictError(
                "Existing embedding record conflicts with requested data."
            )

    def get_by_id(
        self,
        embedding_id: int,
    ) -> StoredEmbeddingRecord | None:
        connection = self._active_connection()
        validated_id = _validate_positive_id(embedding_id, "embedding record ID")

        try:
            row = connection.execute(
                f"""
                SELECT {_RECORD_COLUMNS}
                FROM corporate.embedding_records
                WHERE id = %s
                """,
                (validated_id,),
            ).fetchone()
        except errors.Error:
            self._mark_critical_error()
            raise EmbeddingStorageDatabaseError(
                "Failed to query embedding record by ID."
            ) from None

        if row is None:
            return None

        return self._map_record(row)

    def get_by_key(
        self,
        *,
        embedding_model_id: int,
        purpose: EmbeddingPurpose,
        input_sha256: str,
    ) -> StoredEmbeddingRecord | None:
        connection = self._active_connection()
        validated_model_id = _validate_positive_id(
            embedding_model_id,
            "embedding model ID",
        )
        validated_purpose = _validate_purpose(purpose)
        validated_hash = _validate_sha256(input_sha256, "input SHA-256")

        try:
            row = connection.execute(
                f"""
                SELECT {_RECORD_COLUMNS}
                FROM corporate.embedding_records
                WHERE embedding_model_id = %s
                  AND purpose = %s
                  AND input_sha256 = %s
                """,
                (validated_model_id, validated_purpose, validated_hash),
            ).fetchone()
        except errors.Error:
            self._mark_critical_error()
            raise EmbeddingStorageDatabaseError(
                "Failed to query embedding record by key."
            ) from None

        if row is None:
            return None

        return self._map_record(row)

    def get_many_by_keys(
        self,
        *,
        embedding_model_id: int,
        purpose: EmbeddingPurpose,
        input_hashes: tuple[str, ...],
    ) -> dict[str, StoredEmbeddingRecord]:
        connection = self._active_connection()
        validated_model_id = _validate_positive_id(
            embedding_model_id,
            "embedding model ID",
        )
        validated_purpose = _validate_purpose(purpose)

        if not isinstance(input_hashes, tuple):
            raise EmbeddingStorageValidationError(
                "input_hashes must be a tuple of SHA-256 digests."
            )

        if not input_hashes:
            return {}

        validated_list = [
            _validate_sha256(digest, "input SHA-256")
            for digest in input_hashes
        ]
        unique_hashes = list(dict.fromkeys(validated_list))

        try:
            rows = connection.execute(
                f"""
                SELECT {_RECORD_COLUMNS}
                FROM corporate.embedding_records
                WHERE embedding_model_id = %s
                  AND purpose = %s
                  AND input_sha256 = ANY(%s::text[])
                """,
                (validated_model_id, validated_purpose, unique_hashes),
            ).fetchall()
        except errors.Error:
            self._mark_critical_error()
            raise EmbeddingStorageDatabaseError(
                "Failed to query embedding records by keys."
            ) from None

        mapped_by_hash: dict[str, StoredEmbeddingRecord] = {}
        for row in rows:
            record = self._map_record(row)
            mapped_by_hash[record.input_sha256] = record

        return {
            digest: mapped_by_hash[digest]
            for digest in unique_hashes
            if digest in mapped_by_hash
        }

    def get_or_create(
        self,
        record: EmbeddingRecord,
    ) -> tuple[StoredEmbeddingRecord, bool]:
        return self.get_or_create_many((record,))[0]

    def get_or_create_many(
        self,
        records: tuple[EmbeddingRecord, ...],
    ) -> tuple[tuple[StoredEmbeddingRecord, bool], ...]:
        connection = self._active_connection()

        if not isinstance(records, tuple):
            raise EmbeddingStorageValidationError(
                "records must be a tuple of EmbeddingRecord instances."
            )

        if not records:
            return ()

        validated_records = tuple(
            self._validate_record(record)
            for record in records
        )

        unique_records: dict[tuple[int, EmbeddingPurpose, str], EmbeddingRecord] = {}
        for record in validated_records:
            key = self._record_key(record)
            previous = unique_records.get(key)
            if previous is None:
                unique_records[key] = record
            else:
                try:
                    self._assert_same_record(previous, record)
                except EmbeddingStorageConflictError:
                    self._mark_critical_error()
                    raise

        ordered_keys = sorted(unique_records.keys())
        ordered_records = [unique_records[key] for key in ordered_keys]

        model_ids = [rec.embedding_model_id for rec in ordered_records]
        dimensions = [rec.dimension for rec in ordered_records]
        normalized_flags = [rec.normalized for rec in ordered_records]
        purposes = [rec.purpose for rec in ordered_records]
        input_hashes = [rec.input_sha256 for rec in ordered_records]
        vectors = [format_pgvector(rec.vector) for rec in ordered_records]

        try:
            inserted_rows = connection.execute(
                f"""
                INSERT INTO corporate.embedding_records (
                    embedding_model_id,
                    dimension,
                    normalized,
                    purpose,
                    input_sha256,
                    embedding
                )
                SELECT
                    t.embedding_model_id,
                    t.dimension,
                    t.normalized,
                    t.purpose,
                    t.input_sha256,
                    t.embedding::public.vector
                FROM UNNEST(
                    %s::bigint[],
                    %s::integer[],
                    %s::boolean[],
                    %s::text[],
                    %s::text[],
                    %s::text[]
                ) AS t(
                    embedding_model_id,
                    dimension,
                    normalized,
                    purpose,
                    input_sha256,
                    embedding
                )
                ORDER BY
                    t.embedding_model_id,
                    t.purpose,
                    t.input_sha256
                ON CONFLICT (embedding_model_id, purpose, input_sha256)
                DO NOTHING
                RETURNING {_RECORD_COLUMNS}
                """,
                (
                    model_ids,
                    dimensions,
                    normalized_flags,
                    purposes,
                    input_hashes,
                    vectors,
                ),
            ).fetchall()
        except errors.ForeignKeyViolation:
            self._mark_critical_error()
            raise EmbeddingStorageIntegrityError(
                "Embedding record references a missing or incompatible model."
            ) from None
        except errors.CheckViolation:
            self._mark_critical_error()
            raise EmbeddingStorageValidationError(
                "Embedding record violated database check constraints."
            ) from None
        except errors.Error:
            self._mark_critical_error()
            raise EmbeddingStorageDatabaseError(
                "Failed to persist embedding records."
            ) from None

        resolved: dict[tuple[int, EmbeddingPurpose, str], StoredEmbeddingRecord] = {}
        created_keys: set[tuple[int, EmbeddingPurpose, str]] = set()

        try:
            for row in inserted_rows:
                stored = self._map_record(row)
                key = self._record_key(stored)
                self._assert_same_record(stored, unique_records[key])
                resolved[key] = stored
                created_keys.add(key)

            missing_keys = [key for key in ordered_keys if key not in resolved]
            if missing_keys:
                try:
                    existing_rows = connection.execute(
                        """
                        SELECT
                            r.id,
                            r.embedding_model_id,
                            r.dimension,
                            r.normalized,
                            r.purpose,
                            r.input_sha256,
                            r.embedding::text AS embedding
                        FROM corporate.embedding_records AS r
                        JOIN UNNEST(
                            %s::bigint[],
                            %s::text[],
                            %s::text[]
                        ) AS k(embedding_model_id, purpose, input_sha256)
                          ON r.embedding_model_id = k.embedding_model_id
                         AND r.purpose = k.purpose
                         AND r.input_sha256 = k.input_sha256
                        """,
                        (
                            [key[0] for key in missing_keys],
                            [key[1] for key in missing_keys],
                            [key[2] for key in missing_keys],
                        ),
                    ).fetchall()
                except errors.Error:
                    raise EmbeddingStorageDatabaseError(
                        "Failed to read existing embedding records after conflict."
                    ) from None

                for row in existing_rows:
                    stored = self._map_record(row)
                    key = self._record_key(stored)
                    self._assert_same_record(stored, unique_records[key])
                    resolved[key] = stored

                if len(resolved) != len(unique_records):
                    raise EmbeddingStorageIntegrityError(
                        "Existing embedding record could not be read after conflict."
                    )
        except (
            EmbeddingStorageConflictError,
            EmbeddingStorageIntegrityError,
            EmbeddingStorageDatabaseError,
        ):
            self._mark_critical_error()
            raise

        seen_created: set[tuple[int, EmbeddingPurpose, str]] = set()
        results: list[tuple[StoredEmbeddingRecord, bool]] = []
        for record in validated_records:
            key = self._record_key(record)
            was_created = key in created_keys and key not in seen_created
            if was_created:
                seen_created.add(key)
            results.append((resolved[key], was_created))

        return tuple(results)


class PostgresRepresentationEmbeddingRepository:
    """Persist and retrieve bindings between search representations and vectors."""

    def __init__(
        self,
        connection: Connection[DictRow],
        *,
        connection_guard: Callable[[], Connection[DictRow]] | None = None,
        on_critical_error: Callable[[], None] | None = None,
    ) -> None:
        if connection.autocommit:
            raise EmbeddingStorageTransactionError(
                "Representation embedding repository requires a transactional connection."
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
    def _validate_binding(
        binding: RepresentationEmbedding,
    ) -> RepresentationEmbedding:
        if not isinstance(binding, RepresentationEmbedding):
            raise EmbeddingStorageValidationError(
                "Expected a RepresentationEmbedding instance."
            )

        _validate_positive_id(
            binding.search_representation_id,
            "search representation ID",
        )
        _validate_positive_id(
            binding.embedding_model_id,
            "embedding model ID",
        )
        _validate_positive_id(
            binding.embedding_record_id,
            "embedding record ID",
        )

        try:
            return RepresentationEmbedding.model_validate(
                {
                    "search_representation_id": binding.search_representation_id,
                    "embedding_model_id": binding.embedding_model_id,
                    "embedding_record_id": binding.embedding_record_id,
                    "input_sha256": binding.input_sha256,
                    "purpose": binding.purpose,
                }
            )
        except (ValidationError, TypeError, ValueError):
            raise EmbeddingStorageValidationError(
                "Invalid representation embedding binding."
            ) from None

    @staticmethod
    def _map_binding(row: DictRow) -> RepresentationEmbedding:
        try:
            return RepresentationEmbedding(
                search_representation_id=row["search_representation_id"],
                embedding_model_id=row["embedding_model_id"],
                embedding_record_id=row["embedding_record_id"],
                input_sha256=row["input_sha256"],
                purpose=row["purpose"],
            )
        except (ValidationError, TypeError, ValueError):
            raise EmbeddingStorageIntegrityError(
                "Stored representation embedding binding failed domain validation."
            ) from None

    @staticmethod
    def _binding_key(binding: RepresentationEmbedding) -> tuple[int, int]:
        return (
            binding.search_representation_id,
            binding.embedding_model_id,
        )

    @staticmethod
    def _assert_same_binding(
        stored: RepresentationEmbedding,
        requested: RepresentationEmbedding,
    ) -> None:
        if stored != requested:
            raise EmbeddingStorageConflictError(
                "Existing representation embedding binding conflicts with requested binding."
            )

    def get(
        self,
        *,
        search_representation_id: int,
        embedding_model_id: int,
    ) -> RepresentationEmbedding | None:
        connection = self._active_connection()
        validated_rep_id = _validate_positive_id(
            search_representation_id,
            "search representation ID",
        )
        validated_model_id = _validate_positive_id(
            embedding_model_id,
            "embedding model ID",
        )

        try:
            row = connection.execute(
                f"""
                SELECT {_BINDING_COLUMNS}
                FROM corporate.representation_embeddings
                WHERE search_representation_id = %s
                  AND embedding_model_id = %s
                """,
                (validated_rep_id, validated_model_id),
            ).fetchone()
        except errors.Error:
            self._mark_critical_error()
            raise EmbeddingStorageDatabaseError(
                "Failed to query representation embedding binding."
            ) from None

        if row is None:
            return None

        return self._map_binding(row)

    def get_many(
        self,
        *,
        search_representation_ids: tuple[int, ...],
        embedding_model_id: int,
    ) -> dict[int, RepresentationEmbedding]:
        connection = self._active_connection()
        validated_model_id = _validate_positive_id(
            embedding_model_id,
            "embedding model ID",
        )

        if not isinstance(search_representation_ids, tuple):
            raise EmbeddingStorageValidationError(
                "search_representation_ids must be a tuple of positive integers."
            )

        if not search_representation_ids:
            return {}

        validated_list = [
            _validate_positive_id(rep_id, "search representation ID")
            for rep_id in search_representation_ids
        ]
        unique_rep_ids = list(dict.fromkeys(validated_list))

        try:
            rows = connection.execute(
                f"""
                SELECT {_BINDING_COLUMNS}
                FROM corporate.representation_embeddings
                WHERE embedding_model_id = %s
                  AND search_representation_id = ANY(%s::bigint[])
                """,
                (validated_model_id, unique_rep_ids),
            ).fetchall()
        except errors.Error:
            self._mark_critical_error()
            raise EmbeddingStorageDatabaseError(
                "Failed to query representation embedding bindings."
            ) from None

        mapped_by_rep_id: dict[int, RepresentationEmbedding] = {}
        for row in rows:
            binding = self._map_binding(row)
            mapped_by_rep_id[binding.search_representation_id] = binding

        return {
            rep_id: mapped_by_rep_id[rep_id]
            for rep_id in unique_rep_ids
            if rep_id in mapped_by_rep_id
        }

    def get_or_create(
        self,
        binding: RepresentationEmbedding,
    ) -> tuple[RepresentationEmbedding, bool]:
        return self.get_or_create_many((binding,))[0]

    def get_or_create_many(
        self,
        bindings: tuple[RepresentationEmbedding, ...],
    ) -> tuple[tuple[RepresentationEmbedding, bool], ...]:
        connection = self._active_connection()

        if not isinstance(bindings, tuple):
            raise EmbeddingStorageValidationError(
                "bindings must be a tuple of RepresentationEmbedding instances."
            )

        if not bindings:
            return ()

        validated_bindings = tuple(
            self._validate_binding(binding)
            for binding in bindings
        )

        unique_bindings: dict[tuple[int, int], RepresentationEmbedding] = {}
        for binding in validated_bindings:
            key = self._binding_key(binding)
            previous = unique_bindings.get(key)
            if previous is None:
                unique_bindings[key] = binding
            else:
                try:
                    self._assert_same_binding(previous, binding)
                except EmbeddingStorageConflictError:
                    self._mark_critical_error()
                    raise

        ordered_keys = sorted(unique_bindings.keys())
        ordered_bindings = [unique_bindings[key] for key in ordered_keys]

        rep_ids = [item.search_representation_id for item in ordered_bindings]
        model_ids = [item.embedding_model_id for item in ordered_bindings]
        record_ids = [item.embedding_record_id for item in ordered_bindings]
        purposes = [item.purpose for item in ordered_bindings]
        input_hashes = [item.input_sha256 for item in ordered_bindings]

        try:
            inserted_rows = connection.execute(
                f"""
                INSERT INTO corporate.representation_embeddings (
                    search_representation_id,
                    embedding_model_id,
                    embedding_record_id,
                    purpose,
                    input_sha256
                )
                SELECT
                    t.search_representation_id,
                    t.embedding_model_id,
                    t.embedding_record_id,
                    t.purpose,
                    t.input_sha256
                FROM UNNEST(
                    %s::bigint[],
                    %s::bigint[],
                    %s::bigint[],
                    %s::text[],
                    %s::text[]
                ) AS t(
                    search_representation_id,
                    embedding_model_id,
                    embedding_record_id,
                    purpose,
                    input_sha256
                )
                ORDER BY
                    t.search_representation_id,
                    t.embedding_model_id
                ON CONFLICT (search_representation_id, embedding_model_id)
                DO NOTHING
                RETURNING {_BINDING_COLUMNS}
                """,
                (
                    rep_ids,
                    model_ids,
                    record_ids,
                    purposes,
                    input_hashes,
                ),
            ).fetchall()
        except errors.ForeignKeyViolation:
            self._mark_critical_error()
            raise EmbeddingStorageIntegrityError(
                "Representation binding references invalid source, model, record, or hash."
            ) from None
        except errors.CheckViolation:
            self._mark_critical_error()
            raise EmbeddingStorageValidationError(
                "Representation binding violated database check constraints."
            ) from None
        except errors.Error:
            self._mark_critical_error()
            raise EmbeddingStorageDatabaseError(
                "Failed to persist representation embedding bindings."
            ) from None

        resolved: dict[tuple[int, int], RepresentationEmbedding] = {}
        created_keys: set[tuple[int, int]] = set()

        try:
            for row in inserted_rows:
                stored = self._map_binding(row)
                key = self._binding_key(stored)
                self._assert_same_binding(stored, unique_bindings[key])
                resolved[key] = stored
                created_keys.add(key)

            missing_keys = [key for key in ordered_keys if key not in resolved]
            if missing_keys:
                try:
                    existing_rows = connection.execute(
                        """
                        SELECT
                            b.search_representation_id,
                            b.embedding_model_id,
                            b.embedding_record_id,
                            b.purpose,
                            b.input_sha256
                        FROM corporate.representation_embeddings AS b
                        JOIN UNNEST(
                            %s::bigint[],
                            %s::bigint[]
                        ) AS k(search_representation_id, embedding_model_id)
                          ON b.search_representation_id = k.search_representation_id
                         AND b.embedding_model_id = k.embedding_model_id
                        """,
                        (
                            [key[0] for key in missing_keys],
                            [key[1] for key in missing_keys],
                        ),
                    ).fetchall()
                except errors.Error:
                    raise EmbeddingStorageDatabaseError(
                        "Failed to read existing representation bindings after conflict."
                    ) from None

                for row in existing_rows:
                    stored = self._map_binding(row)
                    key = self._binding_key(stored)
                    self._assert_same_binding(stored, unique_bindings[key])
                    resolved[key] = stored

                if len(resolved) != len(unique_bindings):
                    raise EmbeddingStorageIntegrityError(
                        "Existing representation binding could not be read after conflict."
                    )
        except (
            EmbeddingStorageConflictError,
            EmbeddingStorageIntegrityError,
            EmbeddingStorageDatabaseError,
        ):
            self._mark_critical_error()
            raise

        seen_created: set[tuple[int, int]] = set()
        results: list[tuple[RepresentationEmbedding, bool]] = []
        for binding in validated_bindings:
            key = self._binding_key(binding)
            was_created = key in created_keys and key not in seen_created
            if was_created:
                seen_created.add(key)
            results.append((resolved[key], was_created))

        return tuple(results)
