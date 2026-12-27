
"""Tests for deterministic source file and row hashing."""

import hashlib
from datetime import date, datetime, time, timedelta

import pytest

from packages.domain.raw_sources import RawCell
from packages.ingestion.hashing import (
    calculate_file_sha256,
    calculate_row_hash,
    serialize_cell_value,
    serialize_cells,
)


def make_cell(value, column_number=1, header="Test", data_type="s"):
    return RawCell(
        column_number=column_number,
        header=header,
        value=value,
        data_type=data_type,
    )


def test_file_hash(tmp_path):
    path = tmp_path / "source.xlsx"
    content = b"original source content"
    path.write_bytes(content)

    assert calculate_file_sha256(path) == hashlib.sha256(
        content
    ).hexdigest()


def test_file_hash_changes_when_content_changes(tmp_path):
    path = tmp_path / "source.xlsx"

    path.write_bytes(b"first")
    first = calculate_file_sha256(path)

    path.write_bytes(b"second")
    second = calculate_file_sha256(path)

    assert first != second


def test_identical_files_have_identical_hashes(tmp_path):
    first = tmp_path / "first.xlsx"
    second = tmp_path / "second.xlsx"

    first.write_bytes(b"same content")
    second.write_bytes(b"same content")

    assert calculate_file_sha256(first) == calculate_file_sha256(second)


def test_missing_file_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        calculate_file_sha256(tmp_path / "missing.xlsx")


def test_row_hash_is_deterministic():
    first = (make_cell("gövde"),)
    second = (make_cell("gövde"),)

    assert calculate_row_hash(first) == calculate_row_hash(second)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("10", 10),
        (10, 10.0),
        (True, 1),
        (False, 0),
        (None, ""),
        ("gövde", " gövde "),
        ("Gövde", "gövde"),
        ("0010", "10"),
    ],
)
def test_different_values_have_different_hashes(first, second):
    first_hash = calculate_row_hash((make_cell(first),))
    second_hash = calculate_row_hash((make_cell(second),))

    assert first_hash != second_hash


def test_column_position_affects_hash():
    first = (make_cell("gövde", column_number=1),)
    second = (make_cell("gövde", column_number=2),)

    assert calculate_row_hash(first) != calculate_row_hash(second)


def test_header_affects_hash():
    first = (make_cell("gövde", header="Unsur İsmi"),)
    second = (make_cell("gövde", header="Tanım"),)

    assert calculate_row_hash(first) != calculate_row_hash(second)


def test_cell_data_type_affects_hash():
    first = (make_cell("10", data_type="s"),)
    second = (make_cell("10", data_type="n"),)

    assert calculate_row_hash(first) != calculate_row_hash(second)


def test_serialization_preserves_original_values():
    cells = (
        make_cell(" gövde "),
        make_cell(None, column_number=2),
    )

    serialized = serialize_cells(cells)

    assert serialized[0]["value"] == {
        "type": "str",
        "value": " gövde ",
    }

    assert serialized[1]["value"] == {
        "type": "null",
        "value": None,
    }


@pytest.mark.parametrize(
    ("value", "expected_type"),
    [
        (None, "null"),
        (True, "bool"),
        (10, "int"),
        (10.5, "float"),
        ("text", "str"),
        (date(2026, 1, 1), "date"),
        (datetime(2026, 1, 1, 12), "datetime"),
        (time(12, 30), "time"),
        (timedelta(hours=2), "timedelta"),
    ],
)
def test_serialization_preserves_type(value, expected_type):
    result = serialize_cell_value(value)

    assert result["type"] == expected_type


def test_unsupported_value_is_rejected():
    with pytest.raises(TypeError, match="Unsupported"):
        serialize_cell_value(object())
