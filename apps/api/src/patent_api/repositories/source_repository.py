
"""PostgreSQL persistence for original corporate source data."""

from uuid import UUID

from psycopg import Connection
from psycopg.errors import UniqueViolation
from psycopg.rows import DictRow
from psycopg.types.json import Jsonb

from packages.domain.enums import (
    DataQualityIssueType,
    DataQualitySeverity,
    ImportStatus,
    SourceDatasetType,
)
from packages.domain.raw_sources import (
    DataQualityIssue,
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
from packages.ingestion.models import NormalizedSourceRow
from packages.ingestion.normalization import (
    NORMALIZATION_VERSION,
    calculate_normalized_content_hash,
    normalize_search_key,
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


    @staticmethod
    def _map_quality_issue(row) -> DataQualityIssue:
        return DataQualityIssue(
            id=row["id"],
            source_row_id=row["source_row_id"],
            issue_type=DataQualityIssueType(
                row["issue_type"]
            ),
            severity=DataQualitySeverity(
                row["severity"]
            ),
            description=row["description"],
            affected_columns=tuple(
                row["affected_columns"]
            ),
            related_source_row_ids=tuple(
                row["related_source_row_ids"]
            ),
            rule_version=row["rule_version"],
        )

    def insert_quality_issues(
        self,
        import_id: int,
        issues: tuple[DataQualityIssue, ...],
    ) -> int:
        if self.get_import(import_id) is None:
            raise SourceDataIntegrityError(
                "Source import does not exist."
            )

        if not issues:
            return 0

        required_row_ids: set[int] = set()
        identities: set[tuple[int, str, str]] = set()

        for issue in issues:
            if issue.id is not None:
                raise SourceDataIntegrityError(
                    "Quality issue is already persisted."
                )

            identity = (
                issue.source_row_id,
                issue.issue_type.value,
                issue.rule_version,
            )

            if identity in identities:
                raise SourceDataIntegrityError(
                    "Duplicate quality issue in input."
                )

            identities.add(identity)

            if (
                issue.source_row_id
                in issue.related_source_row_ids
            ):
                raise SourceDataIntegrityError(
                    "Quality issue references its own row."
                )

            required_row_ids.add(issue.source_row_id)

            required_row_ids.update(
                issue.related_source_row_ids
            )

        records = self._connection.execute(
            """
            SELECT id, import_id,
                   jsonb_array_length(raw_data) AS column_count
            FROM public.source_rows
            WHERE id = ANY(%s::bigint[])
            """,
            (sorted(required_row_ids),),
        ).fetchall()

        rows_by_id = {
            record["id"]: record
            for record in records
        }

        if set(rows_by_id) != required_row_ids:
            raise SourceDataIntegrityError(
                "Quality issue references an unknown row."
            )

        if any(
            record["import_id"] != import_id
            for record in records
        ):
            raise SourceDataIntegrityError(
                "Quality issue references another import."
            )

        for issue in issues:
            column_count = rows_by_id[
                issue.source_row_id
            ]["column_count"]

            if any(
                column < 1 or column > column_count
                for column in issue.affected_columns
            ):
                raise SourceDataIntegrityError(
                    "Invalid affected column number."
                )

        inserted = 0

        for issue in issues:
            record = self._connection.execute(
                """
                INSERT INTO public.data_quality_issues (
                    source_row_id,
                    issue_type,
                    severity,
                    description,
                    affected_columns,
                    related_source_row_ids,
                    rule_version
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (
                    source_row_id,
                    issue_type,
                    rule_version
                )
                DO NOTHING
                RETURNING id
                """,
                (
                    issue.source_row_id,
                    issue.issue_type.value,
                    issue.severity.value,
                    issue.description,
                    list(issue.affected_columns),
                    list(issue.related_source_row_ids),
                    issue.rule_version,
                ),
            ).fetchone()

            if record is not None:
                inserted += 1
                continue

            existing = self._connection.execute(
                """
                SELECT *
                FROM public.data_quality_issues
                WHERE source_row_id = %s
                  AND issue_type = %s
                  AND rule_version = %s
                """,
                (
                    issue.source_row_id,
                    issue.issue_type.value,
                    issue.rule_version,
                ),
            ).fetchone()

            if existing is None:
                raise SourceDataIntegrityError(
                    "Existing quality issue could not be read."
                )

            stored = self._map_quality_issue(existing)

            if (
                stored.model_dump(exclude={"id"})
                != issue.model_dump(exclude={"id"})
            ):
                raise SourceDataIntegrityError(
                    "Quality issue changed without a rule version update."
                )

        return inserted

    def list_quality_issues(
        self,
        import_id: int,
        *,
        rule_version: str = "1",
    ) -> tuple[DataQualityIssue, ...]:
        records = self._connection.execute(
            """
            SELECT q.*
            FROM public.data_quality_issues q
            JOIN public.source_rows r
                ON r.id = q.source_row_id
            WHERE r.import_id = %s
              AND q.rule_version = %s
            ORDER BY
                r.sheet_name,
                r.excel_row_number,
                q.issue_type
            """,
            (import_id, rule_version),
        ).fetchall()

        return tuple(
            self._map_quality_issue(record)
            for record in records
        )

    @staticmethod
    def _map_normalized_row(record) -> NormalizedSourceRow:
        data = dict(record)

        data.pop("created_at", None)

        data["exclusion_reasons"] = tuple(
            data["exclusion_reasons"]
        )

        return NormalizedSourceRow.model_validate(
            data,
            strict=False,
        )

    def _validate_normalized_rows(
        self,
        import_id: int,
        rows: tuple[NormalizedSourceRow, ...],
    ) -> None:
        source = self.get_import(import_id)

        if source is None:
            raise SourceDataIntegrityError(
                "Source import does not exist."
            )

        identities = set()
        required_ids: set[int] = set()

        for row in rows:
            if row.id is not None:
                raise SourceDataIntegrityError(
                    "Normalized row is already persisted."
                )

            if row.dataset_type != source.dataset_type:
                raise SourceDataIntegrityError(
                    "Normalized row dataset type mismatch."
                )

            if row.normalization_version != NORMALIZATION_VERSION:
                raise SourceDataIntegrityError(
                    "Unsupported normalization version."
                )

            identity = (
                row.source_row_id,
                row.normalization_version,
                row.quality_rule_version,
            )

            if identity in identities:
                raise SourceDataIntegrityError(
                    "Duplicate normalized row identity."
                )

            identities.add(identity)
            required_ids.add(row.source_row_id)

            if row.duplicate_of_source_row_id is not None:
                required_ids.add(
                    row.duplicate_of_source_row_id
                )

            if (
                normalize_search_key(row.element_name)
                != row.element_name_key
            ):
                raise SourceDataIntegrityError(
                    "Invalid element name search key."
                )

            if (
                normalize_search_key(row.patent_title)
                != row.patent_title_key
            ):
                raise SourceDataIntegrityError(
                    "Invalid patent title search key."
                )

            if not row.is_excluded:
                if (
                    row.element_name is None
                    or row.definition is None
                ):
                    raise SourceDataIntegrityError(
                        "Required normalized content is missing."
                    )

                expected_hash = calculate_normalized_content_hash(
                    element_name=row.element_name,
                    definition=row.definition,
                    reference=row.reference,
                    patent_title=row.patent_title,
                    source_file_name=row.source_file_name,
                )

                if row.content_hash != expected_hash:
                    raise SourceDataIntegrityError(
                        "Normalized content hash mismatch."
                    )

        if not required_ids:
            return

        records = self._connection.execute(
            """
            SELECT
                id,
                import_id,
                row_hash,
                sheet_name,
                excel_row_number
            FROM public.source_rows
            WHERE id = ANY(%s::bigint[])
            """,
            (sorted(required_ids),),
        ).fetchall()

        records_by_id = {
            record["id"]: record
            for record in records
        }

        if set(records_by_id) != required_ids:
            raise SourceDataIntegrityError(
                "Normalized row references an unknown source row."
            )

        if any(
            record["import_id"] != import_id
            for record in records
        ):
            raise SourceDataIntegrityError(
                "Normalized row references another import."
            )

        for row in rows:
            if row.duplicate_of_source_row_id is None:
                continue

            current = records_by_id[row.source_row_id]

            original = records_by_id[
                row.duplicate_of_source_row_id
            ]

            if current["row_hash"] != original["row_hash"]:
                raise SourceDataIntegrityError(
                    "Duplicate source row hash mismatch."
                )

            current_location = (
                current["sheet_name"],
                current["excel_row_number"],
            )

            original_location = (
                original["sheet_name"],
                original["excel_row_number"],
            )

            if original_location >= current_location:
                raise SourceDataIntegrityError(
                    "Duplicate must reference an earlier row."
                )

    def insert_normalized_rows(
        self,
        import_id: int,
        rows: tuple[NormalizedSourceRow, ...],
    ) -> int:
        self._validate_normalized_rows(
            import_id,
            rows,
        )

        inserted = 0

        for row in rows:
            record = self._connection.execute(
                """
                INSERT INTO public.normalized_source_rows (
                    source_row_id,
                    dataset_type,
                    normalization_version,
                    quality_rule_version,
                    reference,
                    element_name,
                    element_name_key,
                    definition,
                    patent_title,
                    patent_title_key,
                    source_file_name,
                    position_text,
                    context_elements_text,
                    common_general_knowledge,
                    case_specific_definition,
                    status,
                    exclusion_reasons,
                    duplicate_of_source_row_id,
                    content_hash
                )
                VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s
                )
                ON CONFLICT (
                    source_row_id,
                    normalization_version,
                    quality_rule_version
                )
                DO NOTHING
                RETURNING id
                """,
                (
                    row.source_row_id,
                    row.dataset_type.value,
                    row.normalization_version,
                    row.quality_rule_version,
                    row.reference,
                    row.element_name,
                    row.element_name_key,
                    row.definition,
                    row.patent_title,
                    row.patent_title_key,
                    row.source_file_name,
                    row.position_text,
                    row.context_elements_text,
                    row.common_general_knowledge,
                    row.case_specific_definition,
                    row.status.value,
                    [
                        reason.value
                        for reason in row.exclusion_reasons
                    ],
                    row.duplicate_of_source_row_id,
                    row.content_hash,
                ),
            ).fetchone()

            if record is not None:
                inserted += 1
                continue

            existing = self._connection.execute(
                """
                SELECT *
                FROM public.normalized_source_rows
                WHERE source_row_id = %s
                  AND normalization_version = %s
                  AND quality_rule_version = %s
                """,
                (
                    row.source_row_id,
                    row.normalization_version,
                    row.quality_rule_version,
                ),
            ).fetchone()

            if existing is None:
                raise SourceDataIntegrityError(
                    "Existing normalized row could not be read."
                )

            stored = self._map_normalized_row(existing)

            if (
                stored.model_dump(exclude={"id"})
                != row.model_dump(exclude={"id"})
            ):
                raise SourceDataIntegrityError(
                    "Normalized content changed without "
                    "a processing version update."
                )

        return inserted

    def list_normalized_rows(
        self,
        import_id: int,
        *,
        normalization_version: str = "1",
        quality_rule_version: str = "1",
        after_id: int = 0,
        limit: int = 1000,
    ) -> tuple[NormalizedSourceRow, ...]:
        if import_id < 1:
            raise ValueError("Import ID must be positive.")

        if after_id < 0:
            raise ValueError("Cursor cannot be negative.")

        if not 1 <= limit <= 10000:
            raise ValueError(
                "Limit must be between 1 and 10000."
            )

        records = self._connection.execute(
            """
            SELECT n.*
            FROM public.normalized_source_rows n
            JOIN public.source_rows r
                ON r.id = n.source_row_id
            WHERE r.import_id = %s
              AND n.normalization_version = %s
              AND n.quality_rule_version = %s
              AND n.id > %s
            ORDER BY n.id
            LIMIT %s
            """,
            (
                import_id,
                normalization_version,
                quality_rule_version,
                after_id,
                limit,
            ),
        ).fetchall()

        return tuple(
            self._map_normalized_row(record)
            for record in records
        )

    def count_normalized_rows(
        self,
        import_id: int,
        *,
        normalization_version: str = "1",
        quality_rule_version: str = "1",
    ) -> int:
        if import_id < 1:
            raise ValueError("Import ID must be positive.")

        record = self._connection.execute(
            """
            SELECT COUNT(*) AS row_count
            FROM public.normalized_source_rows n
            JOIN public.source_rows r
                ON r.id = n.source_row_id
            WHERE r.import_id = %s
              AND n.normalization_version = %s
              AND n.quality_rule_version = %s
            """,
            (
                import_id,
                normalization_version,
                quality_rule_version,
            ),
        ).fetchone()

        if record is None:
            raise SourceDataIntegrityError(
                "Normalized row count could not be read."
            )

        return record["row_count"]

