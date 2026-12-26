"""Provenance models for input datasets and for records that were not ingested.

Why this module exists
----------------------
No input row may be silently discarded. Every row that does not become an
``ElementDefinition`` is described by an ``ExcludedRecord`` with the reason and its raw
values, and ``DatasetSource`` describes the exact input file, so that the data quality report
can prove that every input record is accounted for.
"""

from __future__ import annotations

from enum import Enum

from domain.patent import CellValue, DomainModel


class ExclusionStatus(str, Enum):
    EMPTY = "empty"
    INVALID = "invalid"
    DUPLICATE = "duplicate"


class ExcludedRecord(DomainModel):
    row_number: int
    status: ExclusionStatus
    reasons: tuple[str, ...]
    duplicate_of_row: int | None = None
    duplicate_of_definition_id: str | None = None
    raw_values: dict[str, CellValue]


class DatasetSource(DomainModel):
    """Identity of the ingested workbook. Only the file name is stored, never a local path."""

    workbook_file_name: str
    workbook_sha256: str
    sheet_name: str
    header_row_number: int
    header: tuple[str, ...]
    unexpected_columns: tuple[str, ...] = ()
    total_data_rows: int
