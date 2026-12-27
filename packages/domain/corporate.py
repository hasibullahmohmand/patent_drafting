"""Domain models for corporate patent knowledge."""

from typing import Self

from pydantic import model_validator

from packages.domain.enums import (
    ContextTermSourceKind,
    SearchRepresentationType,
)
from packages.domain.raw_sources import (
    SHA256,
    NonEmptyString,
    PositiveInteger,
    RawSourceModel,
)


class CorporatePatentContext(RawSourceModel):
    """Source-scoped corporate patent context."""

    id: PositiveInteger | None = None

    source_import_id: PositiveInteger

    source_file_name: NonEmptyString

    patent_title: NonEmptyString | None = None
    patent_title_key: NonEmptyString | None = None

    normalization_version: NonEmptyString = "1"
    quality_rule_version: NonEmptyString = "1"
    context_version: NonEmptyString = "1"

    context_hash: SHA256

    @model_validator(mode="after")
    def validate_context(self) -> Self:
        if (
            (self.patent_title is None)
            != (self.patent_title_key is None)
        ):
            raise ValueError(
                "Patent title and title key must coexist."
            )

        if not self.source_file_name.strip():
            raise ValueError(
                "Source file name cannot be blank."
            )

        return self


class CorporateDefinition(RawSourceModel):
    """Traceable corporate element definition."""

    id: PositiveInteger | None = None

    context_id: PositiveInteger

    source_row_id: PositiveInteger
    normalized_source_row_id: PositiveInteger

    reference: NonEmptyString | None = None

    element_name: NonEmptyString
    element_name_key: NonEmptyString

    definition: NonEmptyString

    position_text: NonEmptyString | None = None

    content_hash: SHA256

    normalization_version: NonEmptyString = "1"
    quality_rule_version: NonEmptyString = "1"
    context_version: NonEmptyString = "1"

    duplicate_of_source_row_id: (
        PositiveInteger | None
    ) = None

    @model_validator(mode="after")
    def validate_definition(self) -> Self:
        required_texts = (
            self.element_name,
            self.element_name_key,
            self.definition,
        )

        if any(
            not value.strip()
            for value in required_texts
        ):
            raise ValueError(
                "Required definition fields cannot be blank."
            )

        if (
            self.duplicate_of_source_row_id
            == self.source_row_id
        ):
            raise ValueError(
                "Definition cannot duplicate its own source."
            )

        return self

    @property
    def is_duplicate(self) -> bool:
        return (
            self.duplicate_of_source_row_id
            is not None
        )


class CorporateContextTerm(RawSourceModel):
    """Source-backed patent context term."""

    id: PositiveInteger | None = None

    context_id: PositiveInteger

    term: NonEmptyString
    term_key: NonEmptyString

    source_kind: ContextTermSourceKind

    source_row_ids: tuple[PositiveInteger, ...]

    @model_validator(mode="after")
    def validate_term(self) -> Self:
        if not self.term.strip():
            raise ValueError(
                "Context term cannot be blank."
            )

        if not self.term_key.strip():
            raise ValueError(
                "Context term key cannot be blank."
            )

        if not self.source_row_ids:
            raise ValueError(
                "Context term requires source evidence."
            )

        if len(set(self.source_row_ids)) != len(
            self.source_row_ids
        ):
            raise ValueError(
                "Duplicate context term source IDs."
            )

        if self.source_row_ids != tuple(
            sorted(self.source_row_ids)
        ):
            raise ValueError(
                "Context term source IDs must be sorted."
            )

        return self

    @property
    def source_count(self) -> int:
        return len(self.source_row_ids)


class SearchRepresentation(RawSourceModel):
    """Versioned textual representation for retrieval."""

    id: PositiveInteger | None = None

    definition_id: PositiveInteger

    representation_type: SearchRepresentationType

    representation_version: NonEmptyString = "1"

    search_text: NonEmptyString

    representation_hash: SHA256

    @model_validator(mode="after")
    def validate_representation(self) -> Self:
        if not self.search_text.strip():
            raise ValueError(
                "Search representation text cannot be blank."
            )

        if self.search_text != self.search_text.strip():
            raise ValueError(
                "Search text cannot contain surrounding whitespace."
            )

        if "\r" in self.search_text:
            raise ValueError(
                "Search text must use LF line endings."
            )

        if "\x00" in self.search_text:
            raise ValueError(
                "Search text cannot contain null characters."
            )

        if not self.representation_version.strip():
            raise ValueError(
                "Representation version cannot be blank."
            )

        if (
            self.representation_version
            != self.representation_version.strip()
        ):
            raise ValueError(
                "Invalid representation version whitespace."
            )

        return self

    @property
    def character_count(self) -> int:
        return len(self.search_text)

    @property
    def is_contextual(self) -> bool:
        return (
            self.representation_type
            == SearchRepresentationType.CONTEXTUAL
        )

    @property
    def identity(
        self,
    ) -> tuple[int, SearchRepresentationType, str]:
        return (
            self.definition_id,
            self.representation_type,
            self.representation_version,
        )
