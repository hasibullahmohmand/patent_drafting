"""Typed domain models for the corporate patent knowledge base.

Why this module exists
----------------------
These models are the contract between ingestion (Phase 1) and every later consumer:
contextual_rag, element_definitions, evaluation and the API. They encode the domain rules:

* A ``PatentDocument`` contains many ``PatentElement`` objects.
* A ``PatentElement`` (document-local) has one or more ``ElementDefinition`` objects; distinct
  definitions of the same element are never collapsed.
* An ``ElementDefinition`` is the retrieval unit. It carries its own element- and
  patent-level context so that it can be indexed and shown without joins.

All models are immutable and reject unknown fields, so schema drift is caught early.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from domain.normalization import ReferenceKind

KNOWLEDGE_BASE_SCHEMA_VERSION = "1.0"

CellValue = str | int | float | bool | None


class DomainModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SourcePosition(DomainModel):
    """Position of a definition inside its source document (``Konum`` column).

    ``raw`` is kept verbatim. ``components`` are opaque integer indices parsed from it
    (for ``"(6, 0)"`` -> ``[6, 0]``). They are source-location metadata, not spatial coordinates.
    """

    raw: str
    components: tuple[int, ...] | None = None


class SourceRowProvenance(DomainModel):
    """Where a definition came from in the input spreadsheet (1-based Excel row numbers)."""

    workbook: str
    sheet: str
    row_number: int
    duplicate_row_numbers: tuple[int, ...] = ()


class ElementDefinition(DomainModel):
    """One historical technical definition of one element in one source document."""

    schema_version: str = KNOWLEDGE_BASE_SCHEMA_VERSION
    definition_id: str
    document_id: str
    element_id: str
    source_file_name: str
    parent_project_code: str | None
    patent_title: str | None
    element_reference_raw: CellValue
    element_reference: str
    element_name_raw: str
    element_name_normalized: str
    definition_text: str = Field(description="Original definition text, never modified.")
    definition_text_normalized: str = Field(description="NFC + whitespace only; same wording.")
    source_position: SourcePosition | None
    cooccurring_elements_raw: str | None = Field(
        description="Elements appearing in the same source document; not necessarily related."
    )
    cooccurring_elements: tuple[str, ...] = ()
    quality_flags: tuple[str, ...] = ()
    provenance: SourceRowProvenance


class PatentElement(DomainModel):
    """A document-local technical element, e.g. reference ``10`` "gövde" in one patent."""

    schema_version: str = KNOWLEDGE_BASE_SCHEMA_VERSION
    element_id: str
    document_id: str
    parent_project_code: str | None
    reference: str
    reference_kind: ReferenceKind
    reference_raw_values: tuple[CellValue, ...]
    name: str = Field(description="First raw spelling encountered in the source.")
    name_variants_raw: tuple[str, ...]
    name_normalized: str
    definition_ids: tuple[str, ...]
    distinct_definition_count: int
    source_row_numbers: tuple[int, ...]


class PatentDocument(DomainModel):
    """A historical source patent document (one ``File Name`` value)."""

    schema_version: str = KNOWLEDGE_BASE_SCHEMA_VERSION
    document_id: str
    source_file_name: str
    source_file_stem: str
    parent_project_code: str | None
    project_code_suffix: str | None = Field(description="e.g. 'A2' in 'P9004A2_1_...'.")
    document_part: str | None
    title: str | None
    title_variants: tuple[str, ...]
    title_normalized: str | None
    element_ids: tuple[str, ...]
    definition_count: int
    cooccurring_elements: tuple[str, ...] = Field(
        description="Union of co-occurring element lists in first-seen order."
    )
    cooccurring_list_variant_count: int
    source_workbook: str
    source_row_numbers: tuple[int, ...]
