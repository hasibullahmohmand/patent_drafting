
"""Orchestrate deterministic corporate dataset imports."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from packages.domain.enums import ImportStatus
from packages.domain.raw_sources import (
    SourceImport,
    SourceImportAttempt,
)
from packages.ingestion.errors import (
    DatasetTypeMismatchError,
    DuplicateSourceImportError,
    ImportAuditError,
    ImportPreflightError,
    SourceDatabaseError,
    SourceDataIntegrityError,
    SourceFileChangedError,
)
from packages.ingestion.excel_parser import (
    DatasetSchemaError,
    ExcelParserError,
    parse_excel,
)
from packages.ingestion.hashing import calculate_file_sha256
from packages.ingestion.models import (
    ImportErrorCode,
    ImportRequest,
    ImportResult,
    ParsedWorkbook,
)
from packages.ingestion.ports import (
    SourceUnitOfWork,
    SourceUnitOfWorkFactory,
)


class ImportService:
    """Coordinate parsing, persistence and import auditing."""

    def __init__(
        self,
        unit_of_work_factory: SourceUnitOfWorkFactory,
    ):
        self._unit_of_work_factory = unit_of_work_factory

    def import_file(
        self,
        request: ImportRequest,
    ) -> ImportResult:
        path = request.file_path
        sha256 = self._preflight(path)

        attempt = SourceImportAttempt(
            attempt_id=uuid4(),
            file_name=path.name,
            sha256=sha256,
            dataset_type=request.dataset_type,
            status=ImportStatus.RUNNING,
            started_at=datetime.now(UTC),
        )

        attempt = self._create_attempt(attempt)

        workbook = None

        try:
            existing = self._find_existing(sha256)

            if existing is not None:
                return self._skip(attempt, existing)

            workbook = parse_excel(
                path,
                request.dataset_type,
            )

            if workbook.sha256 != sha256:
                raise SourceFileChangedError(
                    "Source file changed after preflight."
                )

            try:
                return self._persist(
                    request,
                    attempt,
                    workbook,
                )

            except DuplicateSourceImportError:
                # The failed transaction has already been
                # rolled back by the unit of work.
                existing = self._find_existing(sha256)

                if existing is None:
                    raise SourceDataIntegrityError(
                        "Duplicate source could not be resolved."
                    ) from None

                return self._skip(
                    attempt,
                    existing,
                    workbook,
                )

        except ImportAuditError:
            raise

        except Exception as exc:
            return self._fail(
                attempt,
                self._classify_error(exc),
                workbook,
            )

    @staticmethod
    def _preflight(path: Path) -> str:
        """Validate the file before creating an audit record."""

        if not path.is_file():
            raise ImportPreflightError(
                ImportErrorCode.FILE_NOT_FOUND.value,
                "Source file does not exist.",
            )

        if path.suffix.lower() != ".xlsx":
            raise ImportPreflightError(
                ImportErrorCode.UNSUPPORTED_FILE_TYPE.value,
                "Only XLSX files are supported.",
            )

        try:
            return calculate_file_sha256(path)

        except OSError as exc:
            raise ImportPreflightError(
                ImportErrorCode.FILE_ACCESS_ERROR.value,
                "Source file could not be read.",
            ) from exc

    def _create_attempt(
        self,
        attempt: SourceImportAttempt,
    ) -> SourceImportAttempt:
        try:
            with self._unit_of_work_factory() as uow:
                stored = uow.repository.create_attempt(
                    attempt
                )

                uow.commit()

                return stored

        except Exception as exc:
            raise ImportAuditError(
                "Import attempt could not be recorded."
            ) from exc

    def _find_existing(
        self,
        sha256: str,
    ) -> SourceImport | None:
        with self._unit_of_work_factory() as uow:
            return uow.repository.find_import_by_hash(
                sha256
            )

    @staticmethod
    def _finish_attempt(
        attempt: SourceImportAttempt,
        status: ImportStatus,
        *,
        import_id: int | None = None,
        rows_imported: int = 0,
        error_code: str | None = None,
    ) -> SourceImportAttempt:
        values = attempt.model_dump()

        values.update(
            status=status,
            import_id=import_id,
            rows_imported=rows_imported,
            error_code=error_code,
            finished_at=datetime.now(UTC),
        )

        return SourceImportAttempt.model_validate(values)

    @staticmethod
    def _commit(uow: SourceUnitOfWork) -> None:
        """Do not report a definite failure on uncertain commit."""

        try:
            uow.commit()

        except Exception as exc:
            raise ImportAuditError(
                "Transaction commit outcome is uncertain."
            ) from exc

    def _skip(
        self,
        attempt: SourceImportAttempt,
        source: SourceImport,
        workbook: ParsedWorkbook | None = None,
    ) -> ImportResult:
        if source.dataset_type != attempt.dataset_type:
            raise DatasetTypeMismatchError(
                "Existing source has a different dataset type."
            )

        if source.id is None:
            raise SourceDataIntegrityError(
                "Existing source has no persisted ID."
            )

        finished = self._finish_attempt(
            attempt,
            ImportStatus.SKIPPED,
            import_id=source.id,
        )

        with self._unit_of_work_factory() as uow:
            stored_attempt = uow.repository.finish_attempt(
                finished
            )

            result = ImportResult(
                attempt=stored_attempt,
                source=source,
                rows_detected=(
                    workbook.row_count
                    if workbook is not None
                    else None
                ),
                empty_rows_detected=(
                    workbook.empty_row_count
                    if workbook is not None
                    else None
                ),
            )

            self._commit(uow)

            return result

    def _persist(
        self,
        request: ImportRequest,
        attempt: SourceImportAttempt,
        workbook: ParsedWorkbook,
    ) -> ImportResult:
        source = SourceImport(
            file_name=workbook.file_name,
            sha256=workbook.sha256,
            dataset_type=workbook.dataset_type,
            file_size_bytes=workbook.file_size_bytes,
            schema_version=workbook.schema_version,
            storage_ref=None,
        )

        with self._unit_of_work_factory() as uow:
            repo = uow.repository

            stored_source = repo.create_import(source)

            if stored_source.id is None:
                raise SourceDataIntegrityError(
                    "Persisted source has no ID."
                )

            import_id = stored_source.id
            inserted = 0

            for offset in range(
                0,
                workbook.row_count,
                request.batch_size,
            ):
                batch = workbook.rows[
                    offset:offset + request.batch_size
                ]

                rows = tuple(
                    row.to_source_row(import_id)
                    for row in batch
                )

                inserted += repo.insert_rows(rows)

            if inserted != workbook.row_count:
                raise SourceDataIntegrityError(
                    "Inserted row count does not match parser output."
                )

            actual_count = repo.count_rows(import_id)

            if actual_count != workbook.row_count:
                raise SourceDataIntegrityError(
                    "Persisted row count does not match parser output."
                )

            finished = self._finish_attempt(
                attempt,
                ImportStatus.SUCCEEDED,
                import_id=import_id,
                rows_imported=inserted,
            )

            stored_attempt = repo.finish_attempt(finished)

            result = ImportResult(
                attempt=stored_attempt,
                source=stored_source,
                rows_detected=workbook.row_count,
                empty_rows_detected=workbook.empty_row_count,
            )

            self._commit(uow)

            return result

    def _fail(
        self,
        attempt: SourceImportAttempt,
        error_code: ImportErrorCode,
        workbook: ParsedWorkbook | None,
    ) -> ImportResult:
        finished = self._finish_attempt(
            attempt,
            ImportStatus.FAILED,
            error_code=error_code.value,
        )

        try:
            with self._unit_of_work_factory() as uow:
                stored = uow.repository.finish_attempt(
                    finished
                )

                result = ImportResult(
                    attempt=stored,
                    rows_detected=(
                        workbook.row_count
                        if workbook is not None
                        else None
                    ),
                    empty_rows_detected=(
                        workbook.empty_row_count
                        if workbook is not None
                        else None
                    ),
                )

                self._commit(uow)

                return result

        except ImportAuditError:
            raise

        except Exception as exc:
            raise ImportAuditError(
                "Failed import could not be finalized."
            ) from exc

    @staticmethod
    def _classify_error(
        exc: Exception,
    ) -> ImportErrorCode:
        if isinstance(exc, DatasetTypeMismatchError):
            return ImportErrorCode.DATASET_TYPE_MISMATCH

        if isinstance(exc, SourceFileChangedError):
            return ImportErrorCode.FILE_CHANGED

        if isinstance(exc, DatasetSchemaError):
            return ImportErrorCode.SCHEMA_ERROR

        if isinstance(exc, ExcelParserError):
            return ImportErrorCode.PARSER_ERROR

        if isinstance(exc, SourceDataIntegrityError):
            return ImportErrorCode.DATA_INTEGRITY_ERROR

        if isinstance(exc, OSError):
            return ImportErrorCode.FILE_ACCESS_ERROR

        if isinstance(exc, SourceDatabaseError):
            return ImportErrorCode.DATABASE_ERROR

        return ImportErrorCode.UNEXPECTED_ERROR
