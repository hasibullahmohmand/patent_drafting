
"""Unit tests for dataset import orchestration."""

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from packages.domain.enums import (
    ImportStatus,
    SourceDatasetType,
)
from packages.domain.raw_sources import (
    SourceImport,
    SourceImportAttempt,
)
from packages.ingestion.errors import (
    ImportAuditError,
    ImportPreflightError,
    SourceDatabaseError,
    SourceDataIntegrityError,
)
from packages.ingestion.excel_parser import (
    DatasetSchemaError,
    ExcelParserError,
)
from packages.ingestion.import_service import ImportService
from packages.ingestion.models import (
    ImportErrorCode,
    ImportRequest,
    ImportResult,
)


@pytest.fixture
def request_file(tmp_path):
    path = tmp_path / "synthetic.xlsx"
    path.write_bytes(b"synthetic source content")
    return path


@pytest.fixture
def import_request(request_file):
    return ImportRequest(
        file_path=request_file,
        dataset_type=SourceDatasetType.PRIMARY,
    )


@pytest.fixture
def service_context():
    factory = MagicMock()
    uow = factory.return_value
    uow.__enter__.return_value = uow
    uow.__exit__.return_value = False

    repo = uow.repository

    repo.create_attempt.side_effect = lambda attempt: attempt
    repo.finish_attempt.side_effect = lambda attempt: attempt
    repo.find_import_by_hash.return_value = None

    return ImportService(factory), factory, uow, repo


def make_attempt(status=ImportStatus.RUNNING, **overrides):
    values = {
        "attempt_id": uuid4(),
        "file_name": "synthetic.xlsx",
        "sha256": "a" * 64,
        "dataset_type": SourceDatasetType.PRIMARY,
        "status": status,
        "started_at": datetime.now(UTC),
    }

    if status != ImportStatus.RUNNING:
        values["finished_at"] = datetime.now(UTC)

    values.update(overrides)

    return SourceImportAttempt(**values)


def make_source(attempt):
    return SourceImport(
        id=1,
        file_name=attempt.file_name,
        sha256=attempt.sha256,
        dataset_type=attempt.dataset_type,
        file_size_bytes=100,
        imported_at=datetime.now(UTC),
    )


@pytest.mark.parametrize("batch_size", [0, -1, 10001])
def test_invalid_batch_size_is_rejected(batch_size):
    with pytest.raises(ValidationError):
        ImportRequest(
            file_path=Path("synthetic.xlsx"),
            dataset_type=SourceDatasetType.PRIMARY,
            batch_size=batch_size,
        )


@pytest.mark.parametrize("batch_size", [1, 500, 10000])
def test_valid_batch_size_is_accepted(batch_size):
    request = ImportRequest(
        file_path=Path("synthetic.xlsx"),
        dataset_type=SourceDatasetType.PRIMARY,
        batch_size=batch_size,
    )

    assert request.batch_size == batch_size


def test_default_batch_size():
    request = ImportRequest(
        file_path=Path("synthetic.xlsx"),
        dataset_type=SourceDatasetType.PRIMARY,
    )

    assert request.batch_size == 500


def test_running_attempt_cannot_be_result():
    with pytest.raises(ValidationError):
        ImportResult(attempt=make_attempt())


def test_successful_result_requires_source():
    attempt = make_attempt(
        ImportStatus.SUCCEEDED,
        import_id=1,
        rows_imported=2,
    )

    with pytest.raises(ValidationError):
        ImportResult(
            attempt=attempt,
            rows_detected=2,
            empty_rows_detected=0,
        )


def test_successful_result_requires_matching_counts():
    attempt = make_attempt(
        ImportStatus.SUCCEEDED,
        import_id=1,
        rows_imported=2,
    )

    with pytest.raises(ValidationError):
        ImportResult(
            attempt=attempt,
            source=make_source(attempt),
            rows_detected=3,
            empty_rows_detected=0,
        )


def test_successful_result():
    attempt = make_attempt(
        ImportStatus.SUCCEEDED,
        import_id=1,
        rows_imported=2,
    )

    result = ImportResult(
        attempt=attempt,
        source=make_source(attempt),
        rows_detected=2,
        empty_rows_detected=1,
    )

    assert result.succeeded
    assert not result.skipped
    assert not result.failed


def test_skipped_result_can_have_unknown_counts():
    attempt = make_attempt(
        ImportStatus.SKIPPED,
        import_id=1,
    )

    result = ImportResult(
        attempt=attempt,
        source=make_source(attempt),
    )

    assert result.skipped
    assert result.rows_detected is None
    assert result.empty_rows_detected is None
    assert result.attempt.rows_imported == 0


def test_failed_result():
    attempt = make_attempt(
        ImportStatus.FAILED,
        error_code="PARSER_ERROR",
    )

    result = ImportResult(attempt=attempt)

    assert result.failed
    assert result.source is None


def test_empty_row_count_cannot_exceed_total():
    attempt = make_attempt(
        ImportStatus.FAILED,
        error_code="PARSER_ERROR",
    )

    with pytest.raises(ValidationError):
        ImportResult(
            attempt=attempt,
            rows_detected=1,
            empty_rows_detected=2,
        )


def test_missing_file_does_not_create_attempt(
    tmp_path,
    service_context,
):
    service, factory, _, _ = service_context

    request = ImportRequest(
        file_path=tmp_path / "missing.xlsx",
        dataset_type=SourceDatasetType.PRIMARY,
    )

    with pytest.raises(ImportPreflightError) as exc:
        service.import_file(request)

    assert exc.value.error_code == "FILE_NOT_FOUND"
    factory.assert_not_called()


def test_unsupported_file_does_not_create_attempt(
    tmp_path,
    service_context,
):
    service, factory, _, _ = service_context

    path = tmp_path / "source.txt"
    path.write_text("synthetic", encoding="utf-8")

    request = ImportRequest(
        file_path=path,
        dataset_type=SourceDatasetType.PRIMARY,
    )

    with pytest.raises(ImportPreflightError) as exc:
        service.import_file(request)

    assert exc.value.error_code == "UNSUPPORTED_FILE_TYPE"
    factory.assert_not_called()


def test_attempt_creation_failure_stops_import(
    import_request,
    service_context,
):
    service, _, _, repo = service_context

    repo.create_attempt.side_effect = SourceDatabaseError(
        "Synthetic database failure."
    )

    with pytest.raises(ImportAuditError):
        service.import_file(import_request)

    repo.find_import_by_hash.assert_not_called()
    repo.create_import.assert_not_called()


def test_existing_source_skips_parser(
    import_request,
    service_context,
    monkeypatch,
):
    service, _, _, repo = service_context

    def find_existing(sha256):
        attempt = make_attempt(sha256=sha256)
        return make_source(attempt)

    repo.find_import_by_hash.side_effect = find_existing

    parser = MagicMock()

    monkeypatch.setattr(
        "packages.ingestion.import_service.parse_excel",
        parser,
    )

    result = service.import_file(import_request)

    assert result.skipped
    assert result.attempt.rows_imported == 0

    parser.assert_not_called()
    repo.create_import.assert_not_called()
    repo.insert_rows.assert_not_called()


def test_existing_source_dataset_mismatch(
    import_request,
    service_context,
):
    service, _, _, repo = service_context

    def find_existing(sha256):
        attempt = make_attempt(
            sha256=sha256,
            dataset_type=SourceDatasetType.AUXILIARY,
        )
        return make_source(attempt)

    repo.find_import_by_hash.side_effect = find_existing

    result = service.import_file(import_request)

    assert result.failed
    assert (
        result.attempt.error_code
        == ImportErrorCode.DATASET_TYPE_MISMATCH.value
    )

    repo.create_import.assert_not_called()


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            DatasetSchemaError("Invalid headers."),
            ImportErrorCode.SCHEMA_ERROR,
        ),
        (
            ExcelParserError("Invalid workbook."),
            ImportErrorCode.PARSER_ERROR,
        ),
        (
            OSError("Read failed."),
            ImportErrorCode.FILE_ACCESS_ERROR,
        ),
        (
            SourceDataIntegrityError("Invalid data."),
            ImportErrorCode.DATA_INTEGRITY_ERROR,
        ),
        (
            RuntimeError("Unexpected failure."),
            ImportErrorCode.UNEXPECTED_ERROR,
        ),
    ],
)
def test_parser_errors_are_recorded(
    import_request,
    service_context,
    monkeypatch,
    error,
    expected,
):
    service, _, _, repo = service_context

    parser = MagicMock(side_effect=error)

    monkeypatch.setattr(
        "packages.ingestion.import_service.parse_excel",
        parser,
    )

    result = service.import_file(import_request)

    assert result.failed
    assert result.attempt.error_code == expected.value
    assert result.attempt.rows_imported == 0

    repo.create_import.assert_not_called()


def test_database_error_is_classified(
    import_request,
    service_context,
):
    service, _, _, repo = service_context

    repo.find_import_by_hash.side_effect = SourceDatabaseError(
        "Synthetic database failure."
    )

    result = service.import_file(import_request)

    assert result.failed
    assert result.attempt.error_code == "DATABASE_ERROR"


def test_uncertain_commit_does_not_report_failure(
    import_request,
    service_context,
):
    service, _, uow, repo = service_context

    def find_existing(sha256):
        return make_source(
            make_attempt(sha256=sha256)
        )

    repo.find_import_by_hash.side_effect = find_existing

    uow.commit.side_effect = [
        None,
        SourceDatabaseError("Connection lost."),
    ]

    with pytest.raises(ImportAuditError):
        service.import_file(import_request)

    # No additional FAILED update may be attempted.
    assert repo.finish_attempt.call_count == 1

    attempted_update = (
        repo.finish_attempt.call_args.args[0]
    )

    assert attempted_update.status == ImportStatus.SKIPPED


def test_failed_attempt_finalization_error(
    import_request,
    service_context,
):
    service, _, _, repo = service_context

    repo.find_import_by_hash.side_effect = SourceDatabaseError(
        "Read failed."
    )

    repo.finish_attempt.side_effect = SourceDatabaseError(
        "Audit write failed."
    )

    with pytest.raises(ImportAuditError):
        service.import_file(import_request)
