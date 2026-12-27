
"""Tests for raw source data preservation and validation."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from pydantic import ValidationError

from packages.domain.enums import (
    DataQualityIssueType,
    DataQualitySeverity,
    ImportStatus,
    SourceDatasetType,
)
from packages.domain.raw_sources import (
    DataQualityIssue,
    RawCell,
    SourceImport,
    SourceImportAttempt,
    SourceRow,
)


@pytest.fixture
def cell():
    return RawCell(
        column_number=1,
        header="Unsur İsmi",
        value=" gövde ",
        data_type="s",
    )


@pytest.fixture
def row_data(cell):
    return {
        "import_id": 1,
        "sheet_name": "Sheet1",
        "excel_row_number": 2,
        "cells": (cell,),
        "row_hash": "a" * 64,
    }


@pytest.fixture
def attempt_data():
    return {
        "attempt_id": uuid4(),
        "file_name": "source.xlsx",
        "sha256": "a" * 64,
        "dataset_type": SourceDatasetType.PRIMARY,
        "status": ImportStatus.RUNNING,
        "started_at": datetime.now(UTC),
    }


def test_raw_cell_preserves_whitespace(cell):
    assert cell.value == " gövde "


def test_raw_cell_is_immutable(cell):
    with pytest.raises(ValidationError):
        cell.value = "modified"


@pytest.mark.parametrize(
    "value",
    [None, "", "  ", "0010", 10, 1.25, True, False],
)
def test_raw_cell_preserves_value_and_type(value):
    cell = RawCell(
        column_number=1,
        header="Test",
        value=value,
        data_type="test",
    )

    assert cell.value == value
    assert type(cell.value) is type(value)


def test_invalid_column_number_is_rejected():
    with pytest.raises(ValidationError):
        RawCell(
            column_number=0,
            header="Test",
            value=None,
            data_type="n",
        )


def test_source_import():
    source = SourceImport(
        file_name="source.xlsx",
        sha256="a" * 64,
        dataset_type=SourceDatasetType.PRIMARY,
        file_size_bytes=100,
    )

    assert source.schema_version == 1
    assert source.id is None


def test_invalid_source_hash_is_rejected():
    with pytest.raises(ValidationError):
        SourceImport(
            file_name="source.xlsx",
            sha256="invalid",
            dataset_type=SourceDatasetType.PRIMARY,
            file_size_bytes=100,
        )


def test_source_row_preserves_coordinates(row_data):
    row = SourceRow(**row_data)

    assert row.import_id == 1
    assert row.sheet_name == "Sheet1"
    assert row.excel_row_number == 2


def test_source_row_preserves_sheet_name(row_data):
    row_data["sheet_name"] = " Sheet1 "

    row = SourceRow(**row_data)

    assert row.sheet_name == " Sheet1 "


def test_duplicate_column_positions_are_rejected(row_data, cell):
    row_data["cells"] = (cell, cell)

    with pytest.raises(ValidationError, match="positions"):
        SourceRow(**row_data)


def test_unordered_columns_are_rejected(row_data, cell):
    second = RawCell(
        column_number=2,
        header="Tanım",
        value=None,
        data_type="n",
    )

    row_data["cells"] = (second, cell)

    with pytest.raises(ValidationError, match="positions"):
        SourceRow(**row_data)


def test_duplicate_headers_are_preserved(row_data, cell):
    second = RawCell(
        column_number=2,
        header=cell.header,
        value="second value",
        data_type="s",
    )

    row_data["cells"] = (cell, second)

    row = SourceRow(**row_data)

    matches = row.get_cells_by_header("Unsur İsmi")

    assert len(matches) == 2
    assert matches[0].value == " gövde "
    assert matches[1].value == "second value"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, True),
        ("", True),
        (" ", False),
        (0, False),
        (False, False),
        ("gövde", False),
    ],
)
def test_empty_row_detection(row_data, value, expected):
    row_data["cells"] = (
        RawCell(
            column_number=1,
            header="Test",
            value=value,
            data_type="test",
        ),
    )

    row = SourceRow(**row_data)

    assert row.is_empty is expected


def test_get_cell(row_data):
    row = SourceRow(**row_data)

    assert row.get_cell(1).value == " gövde "


def test_missing_cell_raises_key_error(row_data):
    row = SourceRow(**row_data)

    with pytest.raises(KeyError):
        row.get_cell(99)


def test_running_import_attempt(attempt_data):
    attempt = SourceImportAttempt(**attempt_data)

    assert attempt.status == ImportStatus.RUNNING
    assert attempt.finished_at is None


def test_successful_import_attempt(attempt_data):
    attempt_data.update(
        status=ImportStatus.SUCCEEDED,
        finished_at=attempt_data["started_at"],
        import_id=1,
        rows_imported=100,
    )

    attempt = SourceImportAttempt(**attempt_data)

    assert attempt.rows_imported == 100


def test_failed_import_attempt(attempt_data):
    attempt_data.update(
        status=ImportStatus.FAILED,
        finished_at=attempt_data["started_at"],
        error_code="INVALID_WORKBOOK",
    )

    attempt = SourceImportAttempt(**attempt_data)

    assert attempt.import_id is None


def test_skipped_import_attempt(attempt_data):
    attempt_data.update(
        status=ImportStatus.SKIPPED,
        finished_at=attempt_data["started_at"],
        import_id=1,
    )

    attempt = SourceImportAttempt(**attempt_data)

    assert attempt.rows_imported == 0


def test_failed_attempt_requires_error_code(attempt_data):
    attempt_data.update(
        status=ImportStatus.FAILED,
        finished_at=attempt_data["started_at"],
    )

    with pytest.raises(ValidationError, match="error_code"):
        SourceImportAttempt(**attempt_data)


def test_successful_attempt_requires_import_id(attempt_data):
    attempt_data.update(
        status=ImportStatus.SUCCEEDED,
        finished_at=attempt_data["started_at"],
    )

    with pytest.raises(ValidationError, match="import_id"):
        SourceImportAttempt(**attempt_data)


def test_completed_attempt_requires_finished_at(attempt_data):
    attempt_data["status"] = ImportStatus.FAILED

    with pytest.raises(ValidationError, match="finished_at"):
        SourceImportAttempt(**attempt_data)


def test_running_attempt_cannot_have_finished_at(attempt_data):
    attempt_data["finished_at"] = attempt_data["started_at"]

    with pytest.raises(ValidationError, match="finished_at"):
        SourceImportAttempt(**attempt_data)


def test_invalid_attempt_time_order(attempt_data):
    attempt_data.update(
        status=ImportStatus.FAILED,
        finished_at=attempt_data["started_at"] - timedelta(seconds=1),
        error_code="TEST_ERROR",
    )

    with pytest.raises(ValidationError, match="precede"):
        SourceImportAttempt(**attempt_data)


def test_failed_attempt_cannot_report_imported_rows(attempt_data):
    attempt_data.update(
        status=ImportStatus.FAILED,
        finished_at=attempt_data["started_at"],
        error_code="TEST_ERROR",
        rows_imported=10,
    )

    with pytest.raises(ValidationError, match="imported rows"):
        SourceImportAttempt(**attempt_data)


def test_data_quality_issue():
    issue = DataQualityIssue(
        source_row_id=1,
        issue_type=DataQualityIssueType.MISSING_DEFINITION,
        severity=DataQualitySeverity.WARNING,
        description="Original definition is missing.",
        affected_columns=(3,),
    )

    assert issue.source_row_id == 1
    assert issue.affected_columns == (3,)
    assert issue.rule_version == "1"
