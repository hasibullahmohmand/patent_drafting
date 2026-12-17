"""Source and evidence models for technical information traceability."""

from typing import Annotated, Self

from pydantic import Field, model_validator

from packages.domain.base import DomainModel
from packages.domain.enums import EvidenceType, SourceType

NonEmptyString = Annotated[str, Field(min_length=1)]
PositiveInteger = Annotated[int, Field(ge=1)]


class SourceDocument(DomainModel):
    """A registered source containing technical information."""

    source_id: NonEmptyString = Field(
        description="Unique identifier assigned to the source by the system.",
    )

    source_type: SourceType = Field(
        description="Type of the registered source.",
    )

    file_name: NonEmptyString | None = Field(
        default=None,
        description="Original file name, when the source is a file.",
    )

    title: NonEmptyString | None = Field(
        default=None,
        description="Title of the source, if available.",
    )

    sha256: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
        description="SHA-256 hash of the original source file.",
    )


class SourceReference(DomainModel):
    """Reference to a specific location within a registered source."""

    source_id: NonEmptyString = Field(
        description="Identifier of an existing registered source.",
    )

    page_number: PositiveInteger | None = Field(
        default=None,
        description="One-based page number within the source.",
    )

    figure_number: NonEmptyString | None = Field(
        default=None,
        description="Figure identifier, such as 1, 2a or 3b.",
    )

    section: NonEmptyString | None = Field(
        default=None,
        description="Section heading or section identifier.",
    )

    paragraph_number: PositiveInteger | None = Field(
        default=None,
        description="One-based paragraph number, when available.",
    )

    sheet_name: NonEmptyString | None = Field(
        default=None,
        description="Worksheet name for spreadsheet sources.",
    )

    excel_row_number: PositiveInteger | None = Field(
        default=None,
        description="Physical one-based row number in the worksheet.",
    )

    original_location: NonEmptyString | None = Field(
        default=None,
        description="Location value preserved from the original dataset.",
    )

    @model_validator(mode="after")
    def validate_spreadsheet_reference(self) -> Self:
        """Ensure spreadsheet row references include a worksheet name."""

        if self.excel_row_number is not None and self.sheet_name is None:
            raise ValueError("sheet_name is required when excel_row_number is provided.")

        return self


class Evidence(DomainModel):
    """Source-backed evidence associated with technical information."""

    source_reference: SourceReference = Field(
        description="Location of the evidence within a registered source.",
    )

    evidence_type: EvidenceType = Field(
        description="Method by which the evidence was obtained.",
    )

    excerpt: NonEmptyString | None = Field(
        default=None,
        description="Supporting text excerpt from the source, if available.",
    )

    @model_validator(mode="after")
    def validate_text_evidence(self) -> Self:
        """Require a supporting excerpt for explicit textual evidence."""

        if self.evidence_type == EvidenceType.EXPLICIT_TEXT and self.excerpt is None:
            raise ValueError("excerpt is required for explicit textual evidence.")

        return self
