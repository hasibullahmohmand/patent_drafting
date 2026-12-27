"""Models and contracts for corporate dataset ingestion."""

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, model_validator

from packages.domain.base import RawSourceModel
from packages.domain.enums import ImportStatus, SourceDatasetType
from packages.domain.raw_sources import RawCell, SourceImport, SourceImportAttempt, SourceRow

PositiveInteger = Annotated[int, Field(ge=1)]
NonNegativeInteger = Annotated[int, Field(ge=0)]
NonEmptyString = Annotated[str, Field(min_length=1)]
SHA256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class ParsedRow(RawSourceModel):
    """A parsed row before database identity is assigned."""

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

        if positions != list(range(1, len(self.cells) + 1)):
            raise ValueError(
                "Parsed columns must be consecutive from 1."
            )

        return self

    @property
    def is_empty(self) -> bool:
        return all(
            cell.value is None or cell.value == ""
            for cell in self.cells
        )

    def to_source_row(self, import_id: int) -> SourceRow:
        """Associate a parsed row with a registered source import."""

        return SourceRow(
            import_id=import_id,
            sheet_name=self.sheet_name,
            excel_row_number=self.excel_row_number,
            cells=self.cells,
            row_hash=self.row_hash,
        )


class ParsedWorkbook(RawSourceModel):
    """Validated workbook metadata and original parsed rows."""

    file_name: NonEmptyString
    sha256: SHA256
    dataset_type: SourceDatasetType
    file_size_bytes: NonNegativeInteger
    schema_version: PositiveInteger = 1
    sheet_names: tuple[NonEmptyString, ...] = Field(min_length=1)
    rows: tuple[ParsedRow, ...]

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @property
    def empty_row_count(self) -> int:
        return sum(row.is_empty for row in self.rows)


class ImportErrorCode(StrEnum):
    FILE_NOT_FOUND = "FILE_NOT_FOUND"
    UNSUPPORTED_FILE_TYPE = "UNSUPPORTED_FILE_TYPE"
    FILE_ACCESS_ERROR = "FILE_ACCESS_ERROR"
    FILE_CHANGED = "FILE_CHANGED"
    DATASET_TYPE_MISMATCH = "DATASET_TYPE_MISMATCH"
    SCHEMA_ERROR = "SCHEMA_ERROR"
    PARSER_ERROR = "PARSER_ERROR"
    DATA_INTEGRITY_ERROR = "DATA_INTEGRITY_ERROR"
    DATABASE_ERROR = "DATABASE_ERROR"
    UNEXPECTED_ERROR = "UNEXPECTED_ERROR"


class ImportRequest(RawSourceModel):
    """Input parameters for a dataset import."""

    file_path: Path
    dataset_type: SourceDatasetType

    batch_size: int = Field(
        default=500,
        ge=1,
        le=10000,
    )


class ImportResult(RawSourceModel):
    """Terminal result of a recorded import attempt."""

    attempt: SourceImportAttempt
    source: SourceImport | None = None

    rows_detected: int | None = Field(
        default=None,
        ge=0,
    )

    empty_rows_detected: int | None = Field(
        default=None,
        ge=0,
    )

    @model_validator(mode="after")
    def validate_result(self):
        status = self.attempt.status

        if status == ImportStatus.RUNNING:
            raise ValueError(
                "Import results require a terminal status."
            )

        if status in (
            ImportStatus.SUCCEEDED,
            ImportStatus.SKIPPED,
        ):
            if self.source is None:
                raise ValueError(
                    "Successful or skipped imports require a source."
                )

            if self.source.id is None:
                raise ValueError(
                    "Import results require a persisted source."
                )

            if self.source.id != self.attempt.import_id:
                raise ValueError(
                    "Source ID does not match the import attempt."
                )

            if self.source.sha256 != self.attempt.sha256:
                raise ValueError(
                    "Source hash does not match the import attempt."
                )

            if (
                self.source.dataset_type
                != self.attempt.dataset_type
            ):
                raise ValueError(
                    "Source dataset type does not match the attempt."
                )

        if status == ImportStatus.FAILED:
            if self.source is not None:
                raise ValueError(
                    "Failed imports cannot return a persisted source."
                )

            if self.attempt.import_id is not None:
                raise ValueError(
                    "Failed attempts cannot reference an import."
                )

        if self.empty_rows_detected is not None:
            if self.rows_detected is None:
                raise ValueError(
                    "Empty row count requires a detected row count."
                )

            if self.empty_rows_detected > self.rows_detected:
                raise ValueError(
                    "Empty rows cannot exceed detected rows."
                )

        if status == ImportStatus.SUCCEEDED:
            if self.rows_detected is None:
                raise ValueError(
                    "Successful imports require a detected row count."
                )

            if self.empty_rows_detected is None:
                raise ValueError(
                    "Successful imports require an empty row count."
                )

            if self.rows_detected != self.attempt.rows_imported:
                raise ValueError(
                    "Detected and imported row counts must match."
                )

        return self

    @property
    def succeeded(self) -> bool:
        return self.attempt.status == ImportStatus.SUCCEEDED

    @property
    def skipped(self) -> bool:
        return self.attempt.status == ImportStatus.SKIPPED

    @property
    def failed(self) -> bool:
        return self.attempt.status == ImportStatus.FAILED
