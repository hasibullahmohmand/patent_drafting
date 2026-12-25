"""Pydantic v2 domain schemas for multi-document Unsur extraction and review."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from packages.rag.ingestion.validators import collapse_whitespace, normalize_turkish

ElementType = Literal[
    "system",
    "component",
    "component_group",
    "structural_feature",
    "other",
]

ReviewAction = Literal["approve", "revise", "cancel"]


class SourceDocument(BaseModel):
    """Prepared source document input for the Unsur extraction workflow."""

    document_id: str = Field(min_length=1)
    document_type: str = Field(min_length=1)
    text: str = Field(min_length=1)
    title: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("document_id", "document_type", "text")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned

    @field_validator("title")
    @classmethod
    def _normalize_optional_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = collapse_whitespace(value)
        return cleaned or None


class SourceEvidence(BaseModel):
    """Traceable source reference linking an extracted item to an input document."""

    document_id: str = Field(min_length=1)
    document_type: str = Field(min_length=1)
    source_location: str = Field(min_length=1)
    quote: str = Field(min_length=1)

    @field_validator("document_id", "document_type", "source_location", "quote")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Evidence field must not be blank.")
        return cleaned


class ExtractedElement(BaseModel):
    """Single referenceable technical element extracted from the source documents."""

    element_id: str = Field(min_length=1)
    canonical_name: str = Field(min_length=1)
    canonical_name_norm: str = ""
    element_type: ElementType
    parent_element_id: str | None = None
    merged_terms: list[str] = Field(default_factory=list)
    alternatives: list[str] = Field(default_factory=list)
    technical_role: str | None = None
    evidence: list[SourceEvidence] = Field(min_length=1)

    @field_validator("element_id", "canonical_name")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        cleaned = collapse_whitespace(value)
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned

    @field_validator("parent_element_id")
    @classmethod
    def _normalize_parent_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def _populate_canonical_name_norm(self) -> ExtractedElement:
        self.canonical_name = collapse_whitespace(self.canonical_name)
        self.canonical_name_norm = normalize_turkish(self.canonical_name)
        return self


class ExcludedConcept(BaseModel):
    """Optional note explaining why a relevant candidate term was excluded."""

    term: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    evidence: SourceEvidence | None = None

    @field_validator("term", "reason")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        cleaned = collapse_whitespace(value)
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class UnsurExtractionResult(BaseModel):
    """Structured output returned by the element suggestion step."""

    elements: list[ExtractedElement] = Field(default_factory=list)
    excluded_concepts: list[ExcludedConcept] = Field(default_factory=list)
    extraction_notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_element_hierarchy(self) -> UnsurExtractionResult:
        elements_by_id: dict[str, ExtractedElement] = {}
        for element in self.elements:
            if element.element_id in elements_by_id:
                raise ValueError(f"Duplicate element_id: {element.element_id!r}")
            elements_by_id[element.element_id] = element

        for element in self.elements:
            parent_id = element.parent_element_id
            if parent_id is None:
                continue
            if parent_id == element.element_id:
                raise ValueError(
                    f"Element {element.element_id!r} cannot reference itself as parent."
                )
            if parent_id not in elements_by_id:
                raise ValueError(
                    f"Element {element.element_id!r} references missing "
                    f"parent_element_id {parent_id!r}."
                )

        # Detect cycles in parent_element_id links.
        for element_id in elements_by_id:
            visited: set[str] = set()
            current_id: str | None = element_id
            while current_id is not None:
                if current_id in visited:
                    raise ValueError(
                        f"Cycle detected in parent_element_id hierarchy involving {current_id!r}."
                    )
                visited.add(current_id)
                current_id = elements_by_id[current_id].parent_element_id

        return self


class InventionAnalysisResult(BaseModel):
    """Structured summary of the invention before/alongside element extraction."""

    invention_summary: str = Field(min_length=1)
    technical_problem: str = Field(min_length=1)
    technical_solution: str = Field(min_length=1)
    prior_art_summary: str | None = None
    bbf_group_headings_detected: list[str] = Field(default_factory=list)

    @field_validator("invention_summary", "technical_problem", "technical_solution")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class ElementReviewDecision(BaseModel):
    """Human-in-the-loop review decision resuming the workflow interrupt."""

    action: ReviewAction
    feedback: str | None = None
    approved_elements: list[ExtractedElement] | None = None

    @field_validator("feedback")
    @classmethod
    def _normalize_feedback(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None
