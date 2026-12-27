
"""Raw source models for lossless corporate dataset ingestion."""

from datetime import date, datetime, time, timedelta
from typing import Annotated, Self
from uuid import UUID

from pydantic import Field, model_validator

from packages.domain.base import RawSourceModel
from packages.domain.enums import (
    DataQualityIssueType,
    DataQualitySeverity,
    ImportStatus,
    SourceDatasetType,
)

PositiveInteger = Annotated[int, Field(ge=1)]
NonNegativeInteger = Annotated[int, Field(ge=0)]
NonEmptyString = Annotated[str, Field(min_length=1)]
SHA256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]

RawCellValue = str | int | float | bool | date | datetime | time | timedelta | None


class RawCell(RawSourceModel):
    """Original value and position of a spreadsheet cell."""

    column_number: PositiveInteger
    header: str | None
    value: RawCellValue
    data_type: NonEmptyString


class SourceImport(RawSourceModel):
    """Metadata of a successfully imported source file."""

    id: PositiveInteger | None = None
    file_name: NonEmptyString
    sha256: SHA256
    dataset_type: SourceDatasetType
    file_size_bytes: NonNegativeInteger
    schema_version: PositiveInteger = 1
    storage_ref: NonEmptyString | None = None
    imported_at: datetime | None = None


class SourceRow(RawSourceModel):
    """Original spreadsheet row with physical source coordinates."""

    id: PositiveInteger | None = None
    import_id: PositiveInteger
    sheet_name: NonEmptyString
    excel_row_number: PositiveInteger
    cells: tuple[RawCell, ...] = Field(min_length=1)
    row_hash: SHA256

    @model_validator(mode="after")
    def validate_column_positions(self) -> Self:
        positions = [
            cell.column_number
            for cell in self.cells
        ]

        if positions != sorted(set(positions)):
            raise ValueError(
                "Cell positions must be unique and ordered."
            )

        return self

    @property
    def is_empty(self) -> bool:
        """Return whether all original cell values are empty."""

        return all(
            cell.value is None or cell.value == ""
            for cell in self.cells
        )

    def get_cell(self, column_number: int) -> RawCell:
        """Retrieve a cell using its physical column number."""

        for cell in self.cells:
            if cell.column_number == column_number:
                return cell

        raise KeyError(column_number)

    def get_cells_by_header(
        self,
        header: str,
    ) -> tuple[RawCell, ...]:
        """Retrieve all cells matching an exact original header."""

        return tuple(
            cell
            for cell in self.cells
            if cell.header == header
        )


class SourceImportAttempt(RawSourceModel):
    """Execution record of a source import attempt."""

    attempt_id: UUID
    file_name: NonEmptyString
    sha256: SHA256
    dataset_type: SourceDatasetType
    status: ImportStatus
    started_at: datetime
    finished_at: datetime | None = None
    import_id: PositiveInteger | None = None
    rows_imported: NonNegativeInteger = 0
    error_code: NonEmptyString | None = None

    @model_validator(mode="after")
    def validate_attempt(self) -> Self:
        if self.started_at.utcoffset() is None:
            raise ValueError("started_at must be timezone-aware.")

        if self.finished_at is not None:
            if self.finished_at.utcoffset() is None:
                raise ValueError("finished_at must be timezone-aware.")

            if self.finished_at < self.started_at:
                raise ValueError(
                    "finished_at cannot precede started_at."
                )

        if self.status == ImportStatus.RUNNING:
            if self.finished_at is not None:
                raise ValueError(
                    "Running attempts cannot have finished_at."
                )
        elif self.finished_at is None:
            raise ValueError(
                "Completed attempts require finished_at."
            )

        if self.status in {
            ImportStatus.SUCCEEDED,
            ImportStatus.SKIPPED,
        }:
            if self.import_id is None:
                raise ValueError(
                    "Successful or skipped attempts require import_id."
                )

        if self.status == ImportStatus.FAILED:
            if self.error_code is None:
                raise ValueError(
                    "Failed attempts require error_code."
                )
        elif self.error_code is not None:
            raise ValueError(
                "Only failed attempts may contain error_code."
            )

        if self.status != ImportStatus.SUCCEEDED:
            if self.rows_imported != 0:
                raise ValueError(
                    "Only successful attempts may report imported rows."
                )

        return self


class DataQualityIssue(RawSourceModel):
    """A quality issue associated with an original source row."""

    id: PositiveInteger | None = None
    source_row_id: PositiveInteger
    issue_type: DataQualityIssueType
    severity: DataQualitySeverity
    description: NonEmptyString
    affected_columns: tuple[PositiveInteger, ...] = ()
    related_source_row_ids: tuple[PositiveInteger, ...] = ()
    rule_version: NonEmptyString = "1"
