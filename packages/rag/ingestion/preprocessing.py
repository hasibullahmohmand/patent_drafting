"""Row-level cleaning rules: empty rows, missing values, exact duplicates and quality flags.

Why this module exists
----------------------
Cleaning decisions must be explicit, auditable and reversible. Each row receives exactly
one status, applied in this order:

1. ``empty``     – every cell is blank.
2. ``invalid``   – a value-required field (reference, element name, definition, file name)
                    is blank.
3. ``duplicate`` – identical cell text to an earlier *accepted* row (see
                    ``domain.normalization.cell_to_text``). Its row number is recorded on the
                    surviving definition.
4. ``accepted``  – becomes an ``ElementDefinition``.

Nothing is fuzzy-matched, paraphrased or semantically de-duplicated. Rows that differ by a
single character remain distinct definitions. Non-fatal irregularities are attached as
``quality_flags`` instead of altering the data.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

from domain.normalization import (
    cell_to_text,
    is_blank,
    normalize_reference,
    normalize_text,
    parse_position_components,
)
from rag.ingestion.excel_reader import RawRow
from rag.ingestion.schema import COLUMN_KEYS, EXPECTED_COLUMNS


class RowStatus(str, Enum):
    ACCEPTED = "accepted"
    EMPTY = "empty"
    INVALID = "invalid"
    DUPLICATE = "duplicate"


@dataclass(frozen=True)
class ClassifiedRow:
    row: RawRow
    status: RowStatus
    content_key: tuple[str | None, ...]
    errors: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    duplicate_of_row: int | None = None


def row_content_key(row: RawRow) -> tuple[str | None, ...]:
    """Exact textual content of a row (expected columns, then any extra columns by name)."""
    base = tuple(cell_to_text(row.values[key]) for key in COLUMN_KEYS)
    extras = tuple(
        part
        for name in sorted(row.extra_values)
        for part in (name, cell_to_text(row.extra_values[name]))
    )
    return base + extras


def _missing_required(row: RawRow) -> tuple[str, ...]:
    return tuple(
        f"missing_required_field:{spec.key}"
        for spec in EXPECTED_COLUMNS
        if spec.value_required and is_blank(row.values[spec.key])
    )


def _quality_flags(row: RawRow) -> tuple[str, ...]:
    flags: list[str] = []
    values = row.values
    for spec in EXPECTED_COLUMNS:
        if not spec.value_required and is_blank(values[spec.key]):
            flags.append(f"missing_optional_field:{spec.key}")
    position = values["source_position"]
    if not is_blank(position) and parse_position_components(str(position)) is None:
        flags.append("unparsed_source_position")
    reference = values["reference"]
    if not is_blank(reference) and normalize_reference(reference).coerced_from_float:
        flags.append("reference_coerced_from_float")
    for key in ("element_name", "definition"):
        value = values[key]
        if isinstance(value, str) and not is_blank(value) and value != normalize_text(value):
            flags.append(f"irregular_whitespace:{key}")
    return tuple(flags)


def classify_rows(rows: Iterable[RawRow]) -> list[ClassifiedRow]:
    classified: list[ClassifiedRow] = []
    first_row_by_key: dict[tuple[str | None, ...], int] = {}
    first_accepted_by_key: dict[tuple[str | None, ...], int] = {}

    for row in rows:
        key = row_content_key(row)
        if all(is_blank(v) for v in row.values.values()) and all(
            is_blank(v) for v in row.extra_values.values()
        ):
            classified.append(ClassifiedRow(row, RowStatus.EMPTY, key))
            continue

        earlier_row = first_row_by_key.setdefault(key, row.row_number)
        duplicate_of = earlier_row if earlier_row != row.row_number else None

        errors = _missing_required(row)
        if errors:
            classified.append(
                ClassifiedRow(row, RowStatus.INVALID, key, errors=errors, duplicate_of_row=duplicate_of)
            )
            continue

        if key in first_accepted_by_key:
            classified.append(
                ClassifiedRow(
                    row,
                    RowStatus.DUPLICATE,
                    key,
                    errors=("exact_duplicate_row",),
                    duplicate_of_row=first_accepted_by_key[key],
                )
            )
            continue

        first_accepted_by_key[key] = row.row_number
        classified.append(ClassifiedRow(row, RowStatus.ACCEPTED, key, flags=_quality_flags(row)))
    return classified
