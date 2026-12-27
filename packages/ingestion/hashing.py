
"""Deterministic hashing for source files and spreadsheet rows."""

import hashlib
import json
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
        return {"type": "float", "value": value}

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
