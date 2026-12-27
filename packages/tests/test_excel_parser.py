
"""Tests for corporate spreadsheet parsing and schema validation."""

from datetime import datetime, timedelta

import pytest
from openpyxl import Workbook

from packages.domain.enums import SourceDatasetType
from packages.ingestion.excel_parser import (
    ExcelParserError,
    parse_excel,
)
from packages.ingestion.schemas import (
    AUXILIARY_HEADERS,
    PRIMARY_HEADERS,
    DatasetSchemaError,
    get_expected_headers,
    validate_headers,
)

PRIMARY_ROW = (
    10,
    " gövde ",
    "Örnek unsur tanımı.",
    None,
    "Bir Hava Aracı",
    "example.xlsx",
    "gövde, bağlantı elemanı",
)


def create_workbook(
    path,
    headers=PRIMARY_HEADERS,
    rows=(PRIMARY_ROW,),
):
    workbook = Workbook()

    try:
        worksheet = workbook.active
        worksheet.title = "Sheet1"

        worksheet.append(headers)

        for row in rows:
            worksheet.append(row)

        workbook.save(path)

    finally:
        workbook.close()

    return path


@pytest.fixture
def primary_workbook(tmp_path):
    return create_workbook(tmp_path / "primary.xlsx")


def test_primary_schema():
    assert get_expected_headers(
        SourceDatasetType.PRIMARY
    ) == PRIMARY_HEADERS


def test_auxiliary_schema():
    assert get_expected_headers(
        SourceDatasetType.AUXILIARY
    ) == AUXILIARY_HEADERS


def test_valid_headers_are_accepted():
    validate_headers(
        PRIMARY_HEADERS,
        SourceDatasetType.PRIMARY,
    )


@pytest.mark.parametrize(
    "headers",
    [
        PRIMARY_HEADERS[:-1],
        tuple(reversed(PRIMARY_HEADERS)),
        (*PRIMARY_HEADERS, "Unexpected"),
        ("Wrong Header", *PRIMARY_HEADERS[1:]),
    ],
)
def test_invalid_headers_are_rejected(headers):
    with pytest.raises(DatasetSchemaError):
        validate_headers(
            headers,
            SourceDatasetType.PRIMARY,
        )


def test_parse_primary_workbook(primary_workbook):
    result = parse_excel(
        primary_workbook,
        SourceDatasetType.PRIMARY,
    )

    assert result.file_name == "primary.xlsx"
    assert result.dataset_type == SourceDatasetType.PRIMARY
    assert result.sheet_names == ("Sheet1",)
    assert result.row_count == 1
    assert result.empty_row_count == 0
    assert len(result.sha256) == 64
    assert result.file_size_bytes == primary_workbook.stat().st_size


def test_parse_auxiliary_workbook(tmp_path):
    path = create_workbook(
        tmp_path / "auxiliary.xlsx",
        headers=AUXILIARY_HEADERS,
        rows=(
            (*PRIMARY_ROW, "General knowledge", "Case definition"),
        ),
    )

    result = parse_excel(
        path,
        SourceDatasetType.AUXILIARY,
    )

    assert result.row_count == 1
    assert len(result.rows[0].cells) == 9
    assert result.rows[0].cells[7].value == "General knowledge"
    assert result.rows[0].cells[8].value == "Case definition"


def test_original_cell_values_are_preserved(primary_workbook):
    result = parse_excel(
        primary_workbook,
        SourceDatasetType.PRIMARY,
    )

    cells = result.rows[0].cells

    assert cells[0].value == 10
    assert type(cells[0].value) is int
    assert cells[1].value == " gövde "
    assert cells[2].value == "Örnek unsur tanımı."
    assert cells[3].value is None


def test_original_coordinates_are_preserved(primary_workbook):
    result = parse_excel(
        primary_workbook,
        SourceDatasetType.PRIMARY,
    )

    row = result.rows[0]

    assert row.sheet_name == "Sheet1"
    assert row.excel_row_number == 2

    assert tuple(
        cell.column_number for cell in row.cells
    ) == tuple(range(1, 8))

    assert tuple(
        cell.header for cell in row.cells
    ) == PRIMARY_HEADERS


def test_duplicate_rows_are_preserved(tmp_path):
    path = create_workbook(
        tmp_path / "duplicates.xlsx",
        rows=(PRIMARY_ROW, PRIMARY_ROW),
    )

    result = parse_excel(path, SourceDatasetType.PRIMARY)

    assert result.row_count == 2

    first, second = result.rows

    assert first.row_hash == second.row_hash
    assert first.excel_row_number == 2
    assert second.excel_row_number == 3


def test_empty_rows_are_preserved(tmp_path):
    path = create_workbook(
        tmp_path / "empty_rows.xlsx",
        rows=(
            PRIMARY_ROW,
            (None,) * 7,
            PRIMARY_ROW,
        ),
    )

    result = parse_excel(path, SourceDatasetType.PRIMARY)

    assert result.row_count == 3
    assert result.empty_row_count == 1
    assert result.rows[1].is_empty
    assert result.rows[1].excel_row_number == 3
    assert result.rows[2].excel_row_number == 4


def test_missing_definition_is_preserved(tmp_path):
    row = list(PRIMARY_ROW)
    row[2] = None

    path = create_workbook(
        tmp_path / "missing_definition.xlsx",
        rows=(tuple(row),),
    )

    result = parse_excel(path, SourceDatasetType.PRIMARY)

    assert result.row_count == 1
    assert result.rows[0].cells[2].value is None
    assert not result.rows[0].is_empty


def test_formula_is_preserved(tmp_path):
    row = list(PRIMARY_ROW)
    row[2] = "=1+2"

    path = create_workbook(
        tmp_path / "formula.xlsx",
        rows=(tuple(row),),
    )

    result = parse_excel(path, SourceDatasetType.PRIMARY)

    cell = result.rows[0].cells[2]

    assert cell.value == "=1+2"
    assert cell.data_type == "f"


def test_datetime_value_is_preserved(tmp_path):
    row = list(PRIMARY_ROW)
    value = datetime(2026, 1, 1, 12, 30)
    row[3] = value

    path = create_workbook(
        tmp_path / "datetime.xlsx",
        rows=(tuple(row),),
    )

    result = parse_excel(path, SourceDatasetType.PRIMARY)

    assert result.rows[0].cells[3].value == value
    assert type(result.rows[0].cells[3].value) is datetime


def test_duration_value_is_preserved(tmp_path):
    row = list(PRIMARY_ROW)
    value = timedelta(hours=2)
    row[3] = value

    path = create_workbook(
        tmp_path / "duration.xlsx",
        rows=(tuple(row),),
    )

    result = parse_excel(path, SourceDatasetType.PRIMARY)

    assert result.rows[0].cells[3].value == value


def test_missing_file_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_excel(
            tmp_path / "missing.xlsx",
            SourceDatasetType.PRIMARY,
        )


def test_unsupported_extension_is_rejected(tmp_path):
    path = tmp_path / "source.csv"
    path.write_text("test", encoding="utf-8")

    with pytest.raises(ExcelParserError, match="xlsx"):
        parse_excel(path, SourceDatasetType.PRIMARY)


def test_corrupted_workbook_is_rejected(tmp_path):
    path = tmp_path / "corrupted.xlsx"
    path.write_bytes(b"not a valid workbook")

    with pytest.raises(ExcelParserError, match="Unable to open"):
        parse_excel(path, SourceDatasetType.PRIMARY)


def test_wrong_dataset_type_is_rejected(primary_workbook):
    with pytest.raises(DatasetSchemaError):
        parse_excel(
            primary_workbook,
            SourceDatasetType.AUXILIARY,
        )


def test_header_only_workbook(tmp_path):
    path = create_workbook(
        tmp_path / "header_only.xlsx",
        rows=(),
    )

    result = parse_excel(path, SourceDatasetType.PRIMARY)

    assert result.row_count == 0
    assert result.empty_row_count == 0


def test_parsed_row_to_source_row(primary_workbook):
    result = parse_excel(
        primary_workbook,
        SourceDatasetType.PRIMARY,
    )

    parsed_row = result.rows[0]
    source_row = parsed_row.to_source_row(import_id=42)

    assert source_row.id is None
    assert source_row.import_id == 42
    assert source_row.cells == parsed_row.cells
    assert source_row.row_hash == parsed_row.row_hash
    assert source_row.sheet_name == parsed_row.sheet_name
    assert source_row.excel_row_number == parsed_row.excel_row_number


def test_multiple_worksheets_are_preserved(tmp_path):
    path = tmp_path / "multiple_sheets.xlsx"
    workbook = Workbook()

    try:
        first = workbook.active
        first.title = "First"

        second = workbook.create_sheet("Second")

        for worksheet in (first, second):
            worksheet.append(PRIMARY_HEADERS)
            worksheet.append(PRIMARY_ROW)

        workbook.save(path)

    finally:
        workbook.close()

    result = parse_excel(path, SourceDatasetType.PRIMARY)

    assert result.sheet_names == ("First", "Second")
    assert result.row_count == 2
    assert result.rows[0].sheet_name == "First"
    assert result.rows[1].sheet_name == "Second"
    assert result.rows[0].excel_row_number == 2
    assert result.rows[1].excel_row_number == 2


def test_source_change_during_parsing_is_rejected(
    primary_workbook,
    monkeypatch,
):
    hashes = iter(("a" * 64, "b" * 64))

    monkeypatch.setattr(
        "packages.ingestion.excel_parser.calculate_file_sha256",
        lambda path: next(hashes),
    )

    with pytest.raises(ExcelParserError, match="changed"):
        parse_excel(
            primary_workbook,
            SourceDatasetType.PRIMARY,
        )
