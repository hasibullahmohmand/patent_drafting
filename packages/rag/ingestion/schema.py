"""Expected column schema of the element-definition spreadsheet and header validation.

Why this module exists
----------------------
The pipeline must validate the *actual* spreadsheet instead of trusting column positions.
Columns are matched by name (Unicode-, whitespace- and Turkish-case-insensitive), so a
reordered sheet still works, while a missing or duplicated column fails loudly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from domain.normalization import normalize_element_name


@dataclass(frozen=True)
class ColumnSpec:
    key: str
    header: str
    value_required: bool
    """If True, a row with a blank value is invalid; otherwise a blank value is only flagged."""


REFERENCE = ColumnSpec("reference", "Unsur Referansı", value_required=True)
ELEMENT_NAME = ColumnSpec("element_name", "Unsur İsmi", value_required=True)
DEFINITION = ColumnSpec("definition", "Tanım", value_required=True)
SOURCE_POSITION = ColumnSpec("source_position", "Konum", value_required=False)
PATENT_TITLE = ColumnSpec("patent_title", "Tarifname Başlığı", value_required=False)
SOURCE_FILE_NAME = ColumnSpec("source_file_name", "File Name", value_required=True)
COOCCURRING_ELEMENTS = ColumnSpec(
    "cooccurring_elements", "Tarifnamede Geçen Tüm Unsurlar", value_required=False
)

EXPECTED_COLUMNS: tuple[ColumnSpec, ...] = (
    REFERENCE,
    ELEMENT_NAME,
    DEFINITION,
    SOURCE_POSITION,
    PATENT_TITLE,
    SOURCE_FILE_NAME,
    COOCCURRING_ELEMENTS,
)
COLUMN_KEYS: tuple[str, ...] = tuple(spec.key for spec in EXPECTED_COLUMNS)


class SchemaValidationError(ValueError):
    """Raised when the header row does not match the expected schema."""


@dataclass(frozen=True)
class HeaderMapping:
    """Maps each expected column key to its zero-based index in the sheet."""

    header: tuple[str, ...]
    index_by_key: dict[str, int]
    unexpected_columns: dict[int, str] = field(default_factory=dict)


def _header_key(value: Any) -> str:
    return normalize_element_name(str(value)) if value is not None else ""


def validate_header(header_cells: Sequence[Any]) -> HeaderMapping:
    """Validate a header row and return the column mapping.

    Raises ``SchemaValidationError`` if an expected column is missing or appears twice.
    Additional columns are allowed and reported as ``unexpected_columns``.
    """
    header = tuple("" if cell is None else str(cell) for cell in header_cells)
    expected_by_header = {_header_key(spec.header): spec for spec in EXPECTED_COLUMNS}

    index_by_key: dict[str, int] = {}
    duplicates: list[str] = []
    unexpected: dict[int, str] = {}
    for index, cell in enumerate(header_cells):
        spec = expected_by_header.get(_header_key(cell))
        if spec is None:
            if cell is not None and str(cell).strip():
                unexpected[index] = str(cell)
            continue
        if spec.key in index_by_key:
            duplicates.append(spec.header)
        index_by_key[spec.key] = index

    missing = [spec.header for spec in EXPECTED_COLUMNS if spec.key not in index_by_key]
    if missing or duplicates:
        problems = []
        if missing:
            problems.append(f"missing columns: {missing}")
        if duplicates:
            problems.append(f"duplicated columns: {duplicates}")
        raise SchemaValidationError(f"Invalid spreadsheet header {list(header)}: " + "; ".join(problems))
    return HeaderMapping(header=header, index_by_key=index_by_key, unexpected_columns=unexpected)
