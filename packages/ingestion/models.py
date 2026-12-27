"""Models and contracts for corporate dataset ingestion."""

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, model_validator

from packages.domain.base import RawSourceModel
from packages.domain.enums import (
    ImportStatus,
    NormalizationExclusionReason,
    NormalizationStatus,
    SourceDatasetType,
)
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


class NormalizedSourceRow(RawSourceModel):
    """Versioned normalized representation of a raw source row."""

    id: PositiveInteger | None = None

    # Source identity and processing versions
    source_row_id: PositiveInteger
    dataset_type: SourceDatasetType

    normalization_version: NonEmptyString = "1"
    quality_rule_version: NonEmptyString = "1"

    # Normalized element content
    reference: NonEmptyString | None = None

    element_name: NonEmptyString | None = None
    element_name_key: NonEmptyString | None = None

    definition: NonEmptyString | None = None

    # Patent context
    patent_title: NonEmptyString | None = None
    patent_title_key: NonEmptyString | None = None

    source_file_name: NonEmptyString | None = None

    position_text: NonEmptyString | None = None
    context_elements_text: NonEmptyString | None = None

    # Auxiliary semantic annotations
    common_general_knowledge: NonEmptyString | None = None
    case_specific_definition: NonEmptyString | None = None

    # Eligibility and duplicate information
    status: NormalizationStatus

    exclusion_reasons: tuple[
        NormalizationExclusionReason, ...
    ] = ()

    duplicate_of_source_row_id: PositiveInteger | None = None

    content_hash: SHA256 | None = None

    @model_validator(mode="after")
    def validate_normalized_row(self) -> Self:
        if (
            self.duplicate_of_source_row_id
            == self.source_row_id
        ):
            raise ValueError(
                "A normalized row cannot reference itself "
                "as a duplicate."
            )

        if len(set(self.exclusion_reasons)) != len(
            self.exclusion_reasons
        ):
            raise ValueError(
                "Duplicate exclusion reasons are not allowed."
            )

        if (
            self.element_name is None
        ) != (
            self.element_name_key is None
        ):
            raise ValueError(
                "Element name and search key must coexist."
            )

        if (
            self.patent_title is None
        ) != (
            self.patent_title_key is None
        ):
            raise ValueError(
                "Patent title and search key must coexist."
            )

        if self.status == NormalizationStatus.EXCLUDED:
            if not self.exclusion_reasons:
                raise ValueError(
                    "Excluded rows require exclusion reasons."
                )

            if self.content_hash is not None:
                raise ValueError(
                    "Excluded rows cannot have a content hash."
                )

        else:
            if self.exclusion_reasons:
                raise ValueError(
                    "Non-excluded rows cannot have "
                    "exclusion reasons."
                )

            if (
                self.element_name is None
                or self.definition is None
            ):
                raise ValueError(
                    "Non-excluded rows require an element "
                    "name and definition."
                )

            if self.content_hash is None:
                raise ValueError(
                    "Non-excluded rows require a content hash."
                )

        if self.dataset_type == SourceDatasetType.PRIMARY:
            if (
                self.status
                == NormalizationStatus.AUXILIARY_ONLY
            ):
                raise ValueError(
                    "Primary rows cannot be auxiliary-only."
                )

            if (
                self.common_general_knowledge is not None
                or self.case_specific_definition is not None
            ):
                raise ValueError(
                    "Primary rows cannot contain auxiliary "
                    "semantic annotations."
                )

        if self.dataset_type == SourceDatasetType.AUXILIARY:
            if self.status == NormalizationStatus.ELIGIBLE:
                raise ValueError(
                    "Auxiliary rows cannot be directly "
                    "eligible as corporate definitions."
                )

        return self

    @property
    def is_eligible(self) -> bool:
        return self.status == NormalizationStatus.ELIGIBLE

    @property
    def is_excluded(self) -> bool:
        return self.status == NormalizationStatus.EXCLUDED

    @property
    def is_auxiliary_only(self) -> bool:
        return (
            self.status
            == NormalizationStatus.AUXILIARY_ONLY
        )

    @property
    def is_duplicate(self) -> bool:
        return self.duplicate_of_source_row_id is not None
