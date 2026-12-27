
"""PostgreSQL persistence for original corporate source data."""

from uuid import UUID

from psycopg import Connection
from psycopg.errors import UniqueViolation
from psycopg.rows import DictRow
from psycopg.types.json import Jsonb

from packages.domain.enums import ImportStatus, SourceDatasetType
from packages.domain.raw_sources import (
    SourceImport,
    SourceImportAttempt,
    SourceRow,
)
from packages.ingestion.errors import (
    DuplicateSourceImportError,
    ImportAttemptStateError,
    SourceDataIntegrityError,
)
from packages.ingestion.hashing import (
    calculate_row_hash,
    deserialize_cells,
    serialize_cells,
)


class PostgresSourceRepository:
    """Persist source data using an existing PostgreSQL connection."""

    def __init__(
        self,
        connection: Connection[DictRow],
    ) -> None:
        if connection.autocommit:
            raise ValueError(
                "Source repository requires a transactional connection."
            )

        self._connection = connection

    @staticmethod
    def _map_import(record: DictRow) -> SourceImport:
        return SourceImport(
            id=record["id"],
            file_name=record["file_name"],
            sha256=record["sha256"],
            dataset_type=SourceDatasetType(
                record["dataset_type"]
            ),
            file_size_bytes=record["file_size_bytes"],
            schema_version=record["schema_version"],
            storage_ref=record["storage_ref"],
            imported_at=record["imported_at"],
        )

    @staticmethod
    def _map_row(record: DictRow) -> SourceRow:
        try:
            cells = deserialize_cells(record["raw_data"])

            if calculate_row_hash(cells) != record["row_hash"]:
                raise ValueError("Stored row hash does not match.")

            return SourceRow(
                id=record["id"],
                import_id=record["import_id"],
                sheet_name=record["sheet_name"],
                excel_row_number=record["excel_row_number"],
                cells=cells,
                row_hash=record["row_hash"],
            )

        except (ValueError, TypeError, OverflowError) as exc:
            raise SourceDataIntegrityError(
                f"Invalid stored source row: {record['id']}"
            ) from exc

    @staticmethod
    def _map_attempt(record: DictRow) -> SourceImportAttempt:
        return SourceImportAttempt(
            attempt_id=record["attempt_id"],
            import_id=record["import_id"],
            file_name=record["file_name"],
            sha256=record["sha256"],
            dataset_type=SourceDatasetType(
                record["dataset_type"]
            ),
            status=ImportStatus(record["status"]),
            started_at=record["started_at"],
            finished_at=record["finished_at"],
            rows_imported=record["rows_imported"],
            error_code=record["error_code"],
        )

    def find_import_by_hash(
        self,
        sha256: str,
    ) -> SourceImport | None:
        record = self._connection.execute(
            """
            SELECT *
            FROM public.source_imports
            WHERE sha256 = %s
            """,
            (sha256,),
        ).fetchone()

        return (
            self._map_import(record)
            if record is not None
            else None
        )

    def get_import(
        self,
        import_id: int,
    ) -> SourceImport | None:
        record = self._connection.execute(
            """
            SELECT *
            FROM public.source_imports
            WHERE id = %s
            """,
            (import_id,),
        ).fetchone()

        return (
            self._map_import(record)
            if record is not None
            else None
        )

    def create_import(
        self,
        source: SourceImport,
    ) -> SourceImport:
        if source.id is not None:
            raise ValueError("New imports cannot have an existing ID.")

        if source.imported_at is not None:
            raise ValueError("Import timestamp is assigned by PostgreSQL.")

        try:
            record = self._connection.execute(
                """
                INSERT INTO public.source_imports (
                    file_name,
                    sha256,
                    dataset_type,
                    file_size_bytes,
                    schema_version,
                    storage_ref
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING *
                """,
                (
                    source.file_name,
                    source.sha256,
                    source.dataset_type.value,
                    source.file_size_bytes,
                    source.schema_version,
                    source.storage_ref,
                ),
            ).fetchone()

        except UniqueViolation as exc:
            if (
                exc.diag.constraint_name
                == "source_imports_sha256_key"
            ):
                raise DuplicateSourceImportError(
                    "Source file hash already exists."
                ) from exc

            raise

        if record is None:
            raise SourceDataIntegrityError(
                "Insert did not return a source import."
            )

        return self._map_import(record)

    def insert_rows(
        self,
        rows: tuple[SourceRow, ...],
    ) -> int:
        if not rows:
            return 0

        parameters = []

        for row in rows:
            if row.id is not None:
                raise ValueError(
                    "New source rows cannot have existing IDs."
                )

            if calculate_row_hash(row.cells) != row.row_hash:
                raise SourceDataIntegrityError(
                    "Incoming source row hash does not match."
                )

            parameters.append(
                (
                    row.import_id,
                    row.sheet_name,
                    row.excel_row_number,
                    Jsonb(serialize_cells(row.cells)),
                    row.row_hash,
                )
            )

        with self._connection.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO public.source_rows (
                    import_id,
                    sheet_name,
                    excel_row_number,
                    raw_data,
                    row_hash
                )
                VALUES (%s, %s, %s, %s, %s)
                """,
                parameters,
            )

        return len(parameters)

    def get_row(
        self,
        row_id: int,
    ) -> SourceRow | None:
        record = self._connection.execute(
            """
            SELECT *
            FROM public.source_rows
            WHERE id = %s
            """,
            (row_id,),
        ).fetchone()

        return (
            self._map_row(record)
            if record is not None
            else None
        )

    def list_rows(
        self,
        import_id: int,
        *,
        after_id: int = 0,
        limit: int = 1000,
    ) -> tuple[SourceRow, ...]:
        if after_id < 0:
            raise ValueError("after_id cannot be negative.")

        if not 1 <= limit <= 10000:
            raise ValueError("limit must be between 1 and 10000.")

        records = self._connection.execute(
            """
            SELECT *
            FROM public.source_rows
            WHERE import_id = %s
              AND id > %s
            ORDER BY id
            LIMIT %s
            """,
            (import_id, after_id, limit),
        ).fetchall()

        return tuple(
            self._map_row(record)
            for record in records
        )

    def count_rows(
        self,
        import_id: int,
    ) -> int:
        record = self._connection.execute(
            """
            SELECT COUNT(*) AS row_count
            FROM public.source_rows
            WHERE import_id = %s
            """,
            (import_id,),
        ).fetchone()

        if record is None:
            raise SourceDataIntegrityError(
                "Count query returned no result."
            )

        return record["row_count"]

    def create_attempt(
        self,
        attempt: SourceImportAttempt,
    ) -> SourceImportAttempt:
        if attempt.status != ImportStatus.RUNNING:
            raise ImportAttemptStateError(
                "New attempts must have running status."
            )

        if attempt.import_id is not None:
            raise ImportAttemptStateError(
                "New attempts cannot reference an existing import."
            )

        record = self._connection.execute(
            """
            INSERT INTO public.source_import_attempts (
                attempt_id,
                file_name,
                sha256,
                dataset_type,
                status,
                started_at
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING *
            """,
            (
                attempt.attempt_id,
                attempt.file_name,
                attempt.sha256,
                attempt.dataset_type.value,
                attempt.status.value,
                attempt.started_at,
            ),
        ).fetchone()

        if record is None:
            raise SourceDataIntegrityError(
                "Insert did not return an import attempt."
            )

        return self._map_attempt(record)

    def finish_attempt(
        self,
        attempt: SourceImportAttempt,
    ) -> SourceImportAttempt:
        if attempt.status == ImportStatus.RUNNING:
            raise ImportAttemptStateError(
                "Finished attempts require a terminal status."
            )

        if attempt.status == ImportStatus.FAILED:
            if attempt.import_id is not None:
                raise ImportAttemptStateError(
                    "Failed attempts cannot reference an import."
                )

        if attempt.import_id is not None:
            source = self.get_import(attempt.import_id)

            if (
                source is None
                or source.sha256 != attempt.sha256
                or source.dataset_type != attempt.dataset_type
            ):
                raise SourceDataIntegrityError(
                    "Attempt does not match its source import."
                )

        if attempt.status == ImportStatus.SUCCEEDED:
            actual_count = self.count_rows(attempt.import_id)

            if actual_count != attempt.rows_imported:
                raise SourceDataIntegrityError(
                    "Imported row count does not match stored rows."
                )

        record = self._connection.execute(
            """
            UPDATE public.source_import_attempts
            SET
                import_id = %s,
                status = %s,
                finished_at = %s,
                rows_imported = %s,
                error_code = %s
            WHERE attempt_id = %s
              AND status = 'running'
              AND file_name = %s
              AND sha256 = %s
              AND dataset_type = %s
              AND started_at = %s
            RETURNING *
            """,
            (
                attempt.import_id,
                attempt.status.value,
                attempt.finished_at,
                attempt.rows_imported,
                attempt.error_code,
                attempt.attempt_id,
                attempt.file_name,
                attempt.sha256,
                attempt.dataset_type.value,
                attempt.started_at,
            ),
        ).fetchone()

        if record is None:
            raise ImportAttemptStateError(
                "Attempt is missing, modified or already finished."
            )

        return self._map_attempt(record)

    def get_attempt(
        self,
        attempt_id: UUID,
    ) -> SourceImportAttempt | None:
        record = self._connection.execute(
            """
            SELECT *
            FROM public.source_import_attempts
            WHERE attempt_id = %s
            """,
            (attempt_id,),
        ).fetchone()

        return (
            self._map_attempt(record)
            if record is not None
            else None
        )
