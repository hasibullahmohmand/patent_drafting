"""Read-only loading of the element-definition workbook.

Why this module exists
----------------------
It isolates the file-format concern (XLSX via openpyxl) from the cleaning rules. The
workbook is opened read-only and is never written; a SHA-256 checksum of the original
file is recorded so outputs can be traced back to the exact input version.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from rag.ingestion.schema import COLUMN_KEYS, HeaderMapping, validate_header

HEADER_ROW_NUMBER = 1


@dataclass(frozen=True)
class RawRow:
    """One spreadsheet row, cell values untouched, keyed by expected column key."""

    row_number: int
    values: dict[str, Any]
    extra_values: dict[str, Any]


@dataclass(frozen=True)
class WorkbookContent:
    workbook_file_name: str
    sha256: str
    sheet_name: str
    header_row_number: int
    mapping: HeaderMapping
    rows: tuple[RawRow, ...]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_workbook(path: Path, sheet_name: str | None = None) -> WorkbookContent:
    """Load all data rows of a sheet (default: the first sheet) after validating its header."""
    path = Path(path)
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet_name is None:
            worksheet = workbook.worksheets[0]
        elif sheet_name in workbook.sheetnames:
            worksheet = workbook[sheet_name]
        else:
            raise ValueError(f"Sheet {sheet_name!r} not found; available: {workbook.sheetnames}")

        row_iter = worksheet.iter_rows(values_only=True)
        header_cells = next(row_iter, None)
        if header_cells is None:
            raise ValueError(f"Sheet {worksheet.title!r} is empty")
        mapping = validate_header(header_cells)

        rows = []
        for offset, cells in enumerate(row_iter, start=HEADER_ROW_NUMBER + 1):
            cells = tuple(cells)

            def cell(index: int, _cells: tuple = cells) -> Any:
                return _cells[index] if index < len(_cells) else None

            rows.append(
                RawRow(
                    row_number=offset,
                    values={key: cell(mapping.index_by_key[key]) for key in COLUMN_KEYS},
                    extra_values={name: cell(i) for i, name in mapping.unexpected_columns.items()},
                )
            )
        return WorkbookContent(
            workbook_file_name=path.name,
            sha256=file_sha256(path),
            sheet_name=worksheet.title,
            header_row_number=HEADER_ROW_NUMBER,
            mapping=mapping,
            rows=tuple(rows),
        )
    finally:
        workbook.close()
