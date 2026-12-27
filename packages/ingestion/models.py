
"""Intermediate models for parsed source workbooks."""

from typing import Annotated, Self

from pydantic import Field, model_validator

from packages.domain.base import RawSourceModel
from packages.domain.enums import SourceDatasetType
from packages.domain.raw_sources import RawCell, SourceRow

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
