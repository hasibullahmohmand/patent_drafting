"""Domain models for invention case documents (Phase 2 document preparation).

Why this module exists
----------------------
A case (one invention project) bundles heterogeneous documents: the invention disclosure form
(BBF), the patentability research report, the final patent, prior-art patents, inventor Q&A
and supporting files. Experiments must know *what role* each document plays (to prevent
leakage) and *whose technology* each block or image describes (current invention vs prior art).

Every label records its ``source``: ``heuristic`` labels are produced by rules and remain
distinguishable from ``expert_verified`` labels supplied later by a human reviewer.
"""

from __future__ import annotations

from enum import Enum

from pydantic import Field

from domain.patent import DomainModel

CASE_SCHEMA_VERSION = "1.0"


class DocumentRole(str, Enum):
    INVENTION_DISCLOSURE_FORM = "invention_disclosure_form"
    RESEARCH_REPORT = "research_report"
    FINAL_PATENT = "final_patent"
    PRIOR_ART = "prior_art"
    INVENTOR_QA = "inventor_qa"
    OTHER_SUPPORTING = "other_supporting"


class ContentLabel(str, Enum):
    CURRENT_INVENTION = "current_invention"
    PRIOR_ART = "prior_art"
    MIXED = "mixed"
    UNKNOWN = "unknown"


class LabelSource(str, Enum):
    HEURISTIC = "heuristic"
    EXPERT_VERIFIED = "expert_verified"


class LabelAssignment(DomainModel):
    label: ContentLabel
    source: LabelSource = LabelSource.HEURISTIC
    rule: str = Field(description="Name of the rule (heuristic) or reviewer note (expert).")
    confidence: str = Field(default="low", description="low | medium | high (heuristic only).")


class CaseDocument(DomainModel):
    schema_version: str = CASE_SCHEMA_VERSION
    document_id: str
    case_id: str
    collection: str
    project_code: str | None
    role: DocumentRole
    role_rule: str
    tags: tuple[str, ...] = ()
    source_archive: str
    archive_relative_path: str = Field(description="Path inside the extracted archive, verbatim.")
    display_name: str = Field(description="File name with legacy-encoding repair, for humans only.")
    file_type: str
    file_sha256: str
    processed: bool
    excluded_from_model_input: bool
    exclusion_reasons: tuple[str, ...] = ()
    page_count: int | None = None
    block_count: int = 0
    image_count: int = 0
    scanned_pages: tuple[int, ...] = ()
    warnings: tuple[str, ...] = ()


class ContentBlock(DomainModel):
    """One paragraph, heading, caption, list item, table or PDF text block, in reading order."""

    schema_version: str = CASE_SCHEMA_VERSION
    block_id: str
    document_id: str
    case_id: str
    order: int
    kind: str = Field(description="heading | paragraph | list_item | caption | table | page_text")
    text: str = Field(description="Text after personal-data redaction.")
    style: str | None = None
    heading_path: tuple[str, ...] = ()
    page_number: int | None = None
    label: LabelAssignment
    administrative: bool = Field(description="Personal/administrative content; never exported.")
    redaction_count: int = 0


class ExtractedImage(DomainModel):
    schema_version: str = CASE_SCHEMA_VERSION
    image_id: str
    document_id: str
    case_id: str
    order: int
    anchor_block_id: str | None = Field(description="Block in which the image is anchored.")
    page_number: int | None = None
    relative_path: str = Field(description="Path relative to the cases output directory.")
    sha256: str
    width: int | None = None
    height: int | None = None
    caption: str | None = None
    caption_block_id: str | None = None
    origin: str = Field(description="embedded | page_render")
    label: LabelAssignment


class PdfPageInfo(DomainModel):
    document_id: str
    page_number: int
    char_count: int
    image_count: int
    scanned_suspect: bool
    administrative: bool
    ocr_status: str = Field(description="not_required | deferred")
    render_path: str | None = None


class ResearchFeature(DomainModel):
    """A technical feature statement found in a BBF or research report (not a physical element)."""

    schema_version: str = CASE_SCHEMA_VERSION
    feature_id: str
    case_id: str
    document_id: str
    source_role: DocumentRole
    block_id: str
    text: str
    local_references: tuple[str, ...] = ()
    label: LabelAssignment
