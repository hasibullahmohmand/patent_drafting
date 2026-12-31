"""PostgreSQL exact pgvector cosine search repository with full source provenance (DEV-014)."""

from dataclasses import dataclass

from psycopg import Connection, errors
from psycopg.rows import DictRow

from packages.domain.enums import SearchRepresentationType
from packages.rag.embedding_errors import (
    EmbeddingStorageDatabaseError,
    EmbeddingStorageTransactionError,
    EmbeddingStorageValidationError,
)
from patent_api.repositories.embedding_repository import (
    MAX_POSTGRES_BIGINT,
    format_pgvector,
)


@dataclass(frozen=True, slots=True)
class DenseCandidateRow:
    representation_id: int
    definition_id: int
    representation_type: SearchRepresentationType
    embedding_record_id: int
    input_sha256: str
    cosine_distance: float
    element_name: str = ""
    definition_text: str = ""
    source_file_name: str = ""
    patent_title: str | None = None
    excel_sheet_name: str | None = None
    excel_row_number: int | None = None


class PostgresDenseRetrievalRepository:
    """Execute exact pgvector cosine search with full corporate/Excel provenance."""

    def __init__(self, connection: Connection[DictRow]) -> None:
        if connection.autocommit:
            raise EmbeddingStorageTransactionError(
                "Dense retrieval repository requires a transactional connection."
            )
        self._connection = connection

    def search_exact_cosine(
        self,
        *,
        embedding_model_id: int,
        query_vector: tuple[float, ...],
        source_import_id: int,
        representation_type: SearchRepresentationType,
        representation_version: str = "1",
        normalization_version: str = "1",
        quality_rule_version: str = "1",
        context_version: str = "1",
        top_k: int = 20,
    ) -> tuple[DenseCandidateRow, ...]:
        if (
            type(embedding_model_id) is not int
            or not 1 <= embedding_model_id <= MAX_POSTGRES_BIGINT
        ):
            raise EmbeddingStorageValidationError("Invalid embedding_model_id.")
        if (
            type(source_import_id) is not int
            or not 1 <= source_import_id <= MAX_POSTGRES_BIGINT
        ):
            raise EmbeddingStorageValidationError("Invalid source_import_id.")
        if type(top_k) is not int or not 1 <= top_k <= 500:
            raise EmbeddingStorageValidationError("Invalid top_k.")

        vector_param = format_pgvector(query_vector)

        try:
            rows = self._connection.execute(
                """
                SELECT
                    sr.id AS representation_id,
                    sr.definition_id AS definition_id,
                    sr.representation_type AS representation_type,
                    b.embedding_record_id AS embedding_record_id,
                    b.input_sha256 AS input_sha256,
                    (r.embedding <=> %s::public.vector) AS cosine_distance,
                    d.element_name AS element_name,
                    d.definition AS definition_text,
                    pc.source_file_name AS source_file_name,
                    pc.patent_title AS patent_title,
                    raw_row.sheet_name AS excel_sheet_name,
                    raw_row.excel_row_number AS excel_row_number
                FROM corporate.representation_embeddings AS b
                JOIN corporate.embedding_records AS r
                  ON r.id = b.embedding_record_id
                 AND r.embedding_model_id = b.embedding_model_id
                 AND r.purpose = 'document'
                 AND r.input_sha256 = b.input_sha256
                JOIN corporate.search_representations AS sr
                  ON sr.id = b.search_representation_id
                 AND sr.input_sha256 = b.input_sha256
                JOIN corporate.definitions AS d
                  ON d.id = sr.definition_id
                JOIN corporate.patent_contexts AS pc
                  ON pc.id = d.context_id
                LEFT JOIN public.source_rows AS raw_row
                  ON raw_row.id = d.source_row_id
                WHERE b.embedding_model_id = %s
                  AND b.purpose = 'document'
                  AND pc.source_import_id = %s
                  AND sr.representation_type = %s
                  AND sr.representation_version = %s
                  AND d.normalization_version = %s
                  AND d.quality_rule_version = %s
                  AND d.context_version = %s
                ORDER BY
                    (r.embedding <=> %s::public.vector) ASC,
                    sr.id ASC
                LIMIT %s
                """,
                (
                    vector_param,
                    embedding_model_id,
                    source_import_id,
                    representation_type.value,
                    representation_version,
                    normalization_version,
                    quality_rule_version,
                    context_version,
                    vector_param,
                    top_k,
                ),
            ).fetchall()
        except errors.Error:
            raise EmbeddingStorageDatabaseError(
                "Dense cosine search query failed."
            ) from None

        return tuple(
            DenseCandidateRow(
                representation_id=row["representation_id"],
                definition_id=row["definition_id"],
                representation_type=SearchRepresentationType(
                    row["representation_type"]
                ),
                embedding_record_id=row["embedding_record_id"],
                input_sha256=row["input_sha256"],
                cosine_distance=float(row["cosine_distance"]),
                element_name=row["element_name"],
                definition_text=row["definition_text"],
                source_file_name=row["source_file_name"],
                patent_title=row["patent_title"],
                excel_sheet_name=row["excel_sheet_name"],
                excel_row_number=row["excel_row_number"],
            )
            for row in rows
        )

    def count_bound_representations(
        self,
        *,
        embedding_model_id: int,
        source_import_id: int,
        representation_type: SearchRepresentationType,
        representation_version: str = "1",
        normalization_version: str = "1",
        quality_rule_version: str = "1",
        context_version: str = "1",
    ) -> int:
        try:
            row = self._connection.execute(
                """
                SELECT COUNT(*) AS total
                FROM corporate.representation_embeddings AS b
                JOIN corporate.search_representations AS sr
                  ON sr.id = b.search_representation_id
                 AND sr.input_sha256 = b.input_sha256
                JOIN corporate.definitions AS d
                  ON d.id = sr.definition_id
                JOIN corporate.patent_contexts AS pc
                  ON pc.id = d.context_id
                WHERE b.embedding_model_id = %s
                  AND b.purpose = 'document'
                  AND pc.source_import_id = %s
                  AND sr.representation_type = %s
                  AND sr.representation_version = %s
                  AND d.normalization_version = %s
                  AND d.quality_rule_version = %s
                  AND d.context_version = %s
                """,
                (
                    embedding_model_id,
                    source_import_id,
                    representation_type.value,
                    representation_version,
                    normalization_version,
                    quality_rule_version,
                    context_version,
                ),
            ).fetchone()
        except errors.Error:
            raise EmbeddingStorageDatabaseError(
                "Bound representation count query failed."
            ) from None

        return int(row["total"]) if row is not None else 0
