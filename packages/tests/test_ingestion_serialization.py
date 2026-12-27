
"""Tests for type-preserving raw cell serialization."""

import json
from datetime import date, datetime, time, timedelta

import pytest

from packages.domain.raw_sources import RawCell
from packages.ingestion.hashing import (
    calculate_row_hash,
    deserialize_cell_value,
    deserialize_cells,
    serialize_cells,
)


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        " gövde ",
        "0010",
        0,
        10,
        10.0,
        1.25,
        True,
        False,
        date(2026, 1, 1),
        datetime(2026, 1, 1, 12, 30),
        time(12, 30),
        timedelta(hours=2),
        timedelta(days=-1, seconds=10),
        "=1+2",
    ],
)
def test_cell_round_trip(value):
    original = (
        RawCell(
            column_number=1,
            header="Test",
            data_type="test",
            value=value,
        ),
    )

    serialized = serialize_cells(original)

    # Simulate JSON storage and retrieval.
    payload = json.loads(
        json.dumps(serialized, ensure_ascii=False)
    )

    restored = deserialize_cells(payload)

    assert restored == original
    assert type(restored[0].value) is type(value)

    assert calculate_row_hash(restored) == calculate_row_hash(
        original
    )


def test_multiple_cells_round_trip():
    original = (
        RawCell(
            column_number=1,
            header="Unsur Referansı",
            data_type="n",
            value=10,
        ),
        RawCell(
            column_number=2,
            header="Unsur İsmi",
            data_type="s",
            value=" gövde ",
        ),
        RawCell(
            column_number=3,
            header="Tanım",
            data_type="n",
            value=None,
        ),
    )

    restored = deserialize_cells(serialize_cells(original))

    assert restored == original


@pytest.mark.parametrize(
    "value",
    [-0.0, 0.0, 10.0, 1.25, 1e-200, 1e200],
)
def test_float_representation_is_preserved(value):
    restored = deserialize_cell_value(
        {"type": "float", "value": value.hex()}
    )

    assert type(restored) is float
    assert restored.hex() == value.hex()


@pytest.mark.parametrize(
    "payload",
    [
        {"type": "int", "value": "10"},
        {"type": "int", "value": True},
        {"type": "bool", "value": 1},
        {"type": "null", "value": 0},
        {"type": "str", "value": 10},
        {"type": "float", "value": "1.5"},
        {"type": "unknown", "value": "test"},
        {"type": "int"},
        {"value": 10},
        {"type": "int", "value": 10, "extra": True},
        {"type": "timedelta", "value": {}},
    ],
)
def test_invalid_serialized_values_are_rejected(payload):
    with pytest.raises(ValueError):
        deserialize_cell_value(payload)


def test_empty_serialized_cells_are_rejected():
    with pytest.raises(ValueError):
        deserialize_cells([])


def test_invalid_serialized_cell_structure_is_rejected():
    with pytest.raises(ValueError):
        deserialize_cells(
            [{"column_number": 1, "value": None}]
        )

@pytest.mark.parametrize(
    "value",
    [
        "1.5",
        "nan",
        "inf",
        "-inf",
        "invalid",
        "0x1p+99999",
        "0x1p+0",
    ],
)
def test_invalid_hexadecimal_floats_are_rejected(value):
    with pytest.raises(ValueError):
        deserialize_cell_value(
            {"type": "float", "value": value}
        )