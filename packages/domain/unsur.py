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

ImageMimeType = Literal["image/png", "image/jpeg", "image/webp", "image/gif"]

EvidenceModality = Literal["text", "visual", "combined"]


class SourceImage(BaseModel):
    """JSON-serializable visual asset reference (no base64 bytes stored in state)."""

    image_id: str
    document_id: str
    source_location: str
    figure_label: str | None = None
    mime_type: ImageMimeType
    local_path: str
    width: int | None = None
    height: int | None = None

    @field_validator("image_id", "document_id", "source_location", "local_path")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Image field must not be blank.")
        return cleaned

    @field_validator("figure_label")
    @classmethod
    def _normalize_optional_label(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = collapse_whitespace(value)
        return cleaned or None


class SourceDocument(BaseModel):
    """Prepared source document input for the Unsur extraction workflow."""

    document_id: str
    document_type: str
    text: str
    title: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    images: list[SourceImage] = Field(default_factory=list)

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

    @model_validator(mode="after")
    def _validate_attached_images(self) -> SourceDocument:
        seen_ids: set[str] = set()
        for img in self.images:
            if img.document_id != self.document_id:
                raise ValueError(
                    f"Image {img.image_id!r} belongs to document_id {img.document_id!r}, "
                    f"expected {self.document_id!r}."
                )
            if img.image_id in seen_ids:
                raise ValueError(
                    f"Duplicate image_id {img.image_id!r} in document {self.document_id!r}."
                )
            seen_ids.add(img.image_id)
        return self


class SourceEvidence(BaseModel):
    """Traceable text, visual, or combined evidence linked to an input document."""

    document_id: str
    document_type: str
    source_location: str
    evidence_modality: EvidenceModality = "text"
    quote: str | None = None
    image_id: str | None = None
    visual_observation: str | None = None

    @field_validator("document_id", "document_type", "source_location")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Evidence field must not be blank.")
        return cleaned

    @field_validator("quote", "image_id", "visual_observation")
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def _validate_modality_fields(self) -> SourceEvidence:
        if self.evidence_modality == "text":
            if not self.quote:
                raise ValueError("Text evidence requires a non-blank 'quote'.")
        elif self.evidence_modality == "visual":
            if not self.image_id or not self.visual_observation:
                raise ValueError(
                    "Visual evidence requires both 'image_id' and 'visual_observation'."
                )
        elif self.evidence_modality == "combined":
            if not self.quote or not self.image_id or not self.visual_observation:
                raise ValueError(
                    "Combined evidence requires 'quote', 'image_id', and 'visual_observation'."
                )
        return self


class ExtractedElement(BaseModel):
    """Single referenceable technical element extracted from the source documents."""

    element_id: str
    canonical_name: str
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

    term: str
    reason: str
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

    invention_summary: str
    technical_problem: str
    technical_solution: str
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
