import pytest

from rag.ingestion.excel_reader import read_workbook
from rag.ingestion.schema import SchemaValidationError, validate_header
from tests.conftest import HEADER, SYNTHETIC_ROWS, write_workbook


def test_valid_header_maps_all_columns():
    mapping = validate_header(HEADER)
    assert mapping.index_by_key["definition"] == 2
    assert mapping.unexpected_columns == {}


def test_reordered_and_case_variant_header_is_accepted():
    header = tuple(reversed(HEADER[:-1])) + ("TARİFNAMEDE GEÇEN TÜM UNSURLAR",)
    mapping = validate_header(header)
    assert mapping.index_by_key["reference"] == 5
    assert mapping.index_by_key["cooccurring_elements"] == 6


def test_missing_column_raises():
    with pytest.raises(SchemaValidationError, match="Tanım"):
        validate_header([h for h in HEADER if h != "Tanım"])


def test_duplicate_column_raises():
    with pytest.raises(SchemaValidationError, match="duplicated"):
        validate_header(HEADER + ("Tanım",))


def test_unexpected_column_is_reported_not_dropped(tmp_path):
    rows = [row + ("not",) for row in SYNTHETIC_ROWS[:1]]
    path = write_workbook(tmp_path / "extra.xlsx", rows, header=HEADER + ("Ek Not",))
    content = read_workbook(path)
    assert list(content.mapping.unexpected_columns.values()) == ["Ek Not"]
    assert content.rows[0].extra_values == {"Ek Not": "not"}


def test_reader_preserves_raw_cell_types(synthetic_xlsx):
    content = read_workbook(synthetic_xlsx)
    assert content.rows[0].row_number == 2
    assert content.rows[1].values["reference"] == 10  # int kept as int
    assert len(content.rows) == len(SYNTHETIC_ROWS)
    assert len(content.sha256) == 64
