
"""Deterministic hashing for source files and spreadsheet rows."""

import hashlib
import json
import math
from datetime import date, datetime, time, timedelta
from pathlib import Path

from packages.domain.raw_sources import RawCell


def calculate_file_sha256(path: Path) -> str:
    """Calculate the SHA-256 hash of the original file bytes."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def serialize_cell_value(value) -> dict:
    """Serialize a cell value while preserving its Python type."""

    if value is None:
        return {"type": "null", "value": None}

    if isinstance(value, bool):
        return {"type": "bool", "value": value}

    if isinstance(value, int):
        return {"type": "int", "value": value}

    if isinstance(value, float):
        return {"type": "float", "value": value.hex()}

    if isinstance(value, str):
        return {"type": "str", "value": value}

    if isinstance(value, datetime):
        return {"type": "datetime", "value": value.isoformat()}

    if isinstance(value, date):
        return {"type": "date", "value": value.isoformat()}

    if isinstance(value, time):
        return {"type": "time", "value": value.isoformat()}

    if isinstance(value, timedelta):
        return {
            "type": "timedelta",
            "value": {
                "days": value.days,
                "seconds": value.seconds,
                "microseconds": value.microseconds,
            },
        }

    raise TypeError(
        f"Unsupported cell value type: {type(value).__name__}"
    )


def serialize_cells(cells: tuple[RawCell, ...]) -> list[dict]:
    """Create a type-preserving representation of raw cells."""

    return [
        {
            "column_number": cell.column_number,
            "header": cell.header,
            "data_type": cell.data_type,
            "value": serialize_cell_value(cell.value),
        }
        for cell in cells
    ]


def calculate_row_hash(cells: tuple[RawCell, ...]) -> str:
    """Calculate a deterministic hash of original row content."""

    payload = {
        "hash_version": 1,
        "cells": serialize_cells(cells),
    }

    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()



def deserialize_cell_value(payload: dict):
    """Restore a serialized cell value without implicit coercion."""

    if not isinstance(payload, dict):
        raise ValueError("Serialized value must be an object.")

    if set(payload) != {"type", "value"}:
        raise ValueError("Invalid serialized value structure.")

    value_type = payload["type"]
    value = payload["value"]

    if value_type == "null" and value is None:
        return None

    if value_type == "bool" and type(value) is bool:
        return value

    if value_type == "int" and type(value) is int:
        return value

    if value_type == "float" and type(value) is str:
        try:
            restored = float.fromhex(value)
        except (ValueError, OverflowError) as exc:
            raise ValueError("Invalid hexadecimal float.") from exc

        if not math.isfinite(restored):
            raise ValueError("Non-finite floats are not supported.")

        if restored.hex() != value:
            raise ValueError("Non-canonical hexadecimal float.")

        return restored

    if value_type == "str" and type(value) is str:
        return value

    if value_type == "datetime" and type(value) is str:
        return datetime.fromisoformat(value)

    if value_type == "date" and type(value) is str:
        return date.fromisoformat(value)

    if value_type == "time" and type(value) is str:
        return time.fromisoformat(value)

    if value_type == "timedelta" and isinstance(value, dict):
        expected_keys = {
            "days",
            "seconds",
            "microseconds",
        }

        if set(value) != expected_keys:
            raise ValueError("Invalid timedelta structure.")

        if any(type(item) is not int for item in value.values()):
            raise ValueError("Invalid timedelta components.")

        if not 0 <= value["seconds"] < 86400:
            raise ValueError("Invalid timedelta seconds.")

        if not 0 <= value["microseconds"] < 1000000:
            raise ValueError("Invalid timedelta microseconds.")

        return timedelta(
            days=value["days"],
            seconds=value["seconds"],
            microseconds=value["microseconds"],
        )

    raise ValueError(
        f"Invalid serialized cell value for type: {value_type!r}"
    )



def deserialize_cells(payload: list[dict]) -> tuple[RawCell, ...]:
    """Restore original raw cells from their JSON representation."""

    if not isinstance(payload, list) or not payload:
        raise ValueError("Serialized cells must be a non-empty list.")

    cells = []

    for item in payload:
        if not isinstance(item, dict):
            raise ValueError("Serialized cell must be an object.")

        expected_keys = {
            "column_number",
            "header",
            "data_type",
            "value",
        }

        if set(item) != expected_keys:
            raise ValueError("Invalid serialized cell structure.")

        cells.append(
            RawCell(
                column_number=item["column_number"],
                header=item["header"],
                data_type=item["data_type"],
                value=deserialize_cell_value(item["value"]),
            )
        )

    return tuple(cells)
