"""Pydantic v2 domain schemas, reference rendering, and deterministic validators for Phase 4.3 Two-Branch Tanım Generation."""

from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any, Literal, Mapping, Sequence

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ConfigDict, Field, field_validator

from packages.domain.knowledge import (
    FORBIDDEN_EVAL_DOC_MARKERS,
    DefinitionWritingPattern,
    HistoricalEpistemicStatus,
    NonTransferableDetail,
)
from packages.domain.retrieval import (
    FORBIDDEN_KA_DOCUMENT_TYPES,
    PerUnsurRetrievalRecord,
    SelectedHistoricalDefinitionRecord,
)
from packages.domain.unsur import (
    ExtractedElement,
    InventionAnalysisResult,
    SourceDocument,
)
from packages.rag.ingestion.validators import collapse_whitespace, normalize_turkish

HISTORICAL_ONLY_STRATEGY = "historical_only_general_definition"
HISTORICAL_GENERAL_DEF_SCHEMA_VERSION = "historical_general_definition_v1"
CASE_SPECIFIC_ADAPTATION_SCHEMA_VERSION = "case_specific_adaptation_v1"
TANIM_GENERATION_SCHEMA_VERSION = "tanim_generation_v1"
TANIM_REVIEW_SCHEMA_VERSION = "tanim_review_v1"
APPROVED_TANIM_SCHEMA_VERSION = "approved_tanim_v1"

STANDARD_RELATIONSHIP_TYPES: tuple[str, ...] = (
    "connected_to",
    "attached_to",
    "positioned_between",
    "located_inside",
    "located_on",
    "supports",
    "contains",
    "drives",
    "transfers_motion_to",
    "transfers_force_to",
    "engages_with",
    "rotates_relative_to",
    "interacts_with",
    "electrically_connected_to",
    "optically_coupled_to",
    "fluidly_connected_to",
    "controls",
    "senses",
    "other",
)

ReferenceMappingStatus = Literal[
    "approved",
    "detected_unconfirmed",
    "unresolved",
    "human_corrected",
]
EvidenceSufficiency = Literal["sufficient", "partial", "insufficient"]
BranchExecutionStatus = Literal["completed", "insufficient_evidence", "failed"]
EvidenceSupportStatus = Literal[
    "textually_supported",
    "visually_supported",
    "supported_by_both",
    "ambiguous",
    "human_confirmed",
]
ExtractionModalityMode = Literal[
    "combined_text_and_image",
    "text_only",
    "image_only",
]
ActualModalityExecuted = Literal[
    "multimodal_text_and_image",
    "text_only",
    "image_only",
    "text_only_no_images_available",
]
CaseCharacteristicCategory = Literal[
    "geometry",
    "shape_and_form",
    "relative_positioning",
    "orientation",
    "connection",
    "structural_relationship",
    "functional_interaction",
    "movement_or_transfer",
    "implementation_characteristic",
]
ObservationKind = Literal["direct_observation", "inferred_interpretation"]
CaseIssueType = Literal[
    "missing_evidence",
    "text_visual_conflict",
    "ambiguous_visual",
    "unapproved_component_mention",
    "prior_art_boundary",
    "other",
]
TanimReviewAction = Literal["approve", "edit_and_approve", "revise", "reject"]
TanimHumanReviewStatus = Literal[
    "pending",
    "approved",
    "approved_edited",
    "revise_requested",
    "rejected",
]
TanimValidationStatus = Literal["pending", "valid", "valid_with_warnings", "invalid", "insufficient_evidence", "failed"]

_BRACKET_TOKEN_RE = re.compile(r"\[([^\[\]\s]+)\]")
_ELEMENT_ID_LIKE_RE = re.compile(r"^(?:E-?\d+|E-MAN-\d+|EXP-[A-Za-z0-9]+|UNASSIGNED-\d+)$")
_RAW_NUMERIC_REF_RE = re.compile(r"[\[\(](\d+[a-zA-Z]?)[\]\)]")
_INTERNAL_NOISE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ref_id_leak", re.compile(r"\b(?:REF|HREF|CREF)-\d+\b")),
    ("doc_id_key_leak", re.compile(r"\b(?:document_id|image_id|historical_definition_id)\b")),
    ("json_brace_leak", re.compile(r"\{[^{}]*:[^{}]*\}")),
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _norm_for_quote_match(text: str) -> str:
    return collapse_whitespace(normalize_turkish(text or "")).lower()


# ---------------------------------------------------------------------------
# Reference Number Mapping & Deterministic Rendering
# ---------------------------------------------------------------------------

class UnsurReferenceMapping(BaseModel):
    """Explicit separation between internal element_id and patent reference number."""

    model_config = ConfigDict(extra="forbid")

    element_id: str
    canonical_name: str
    reference_number: str | None = None
    status: ReferenceMappingStatus = "unresolved"
    source: str | None = None
    notes: str | None = None

    @field_validator("element_id", "canonical_name")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned

    @field_validator("reference_number")
    @classmethod
    def _normalize_ref_num(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class RenderedTanimResult(BaseModel):
    """Result of deterministic [E02] -> [2] reference resolution."""

    model_config = ConfigDict(extra="forbid")

    template_text: str
    rendered_text: str
    referenced_element_ids: list[str] = Field(default_factory=list)
    resolved_element_ids: list[str] = Field(default_factory=list)
    unresolved_element_ids: list[str] = Field(default_factory=list)
    unapproved_element_ids: list[str] = Field(default_factory=list)
    raw_numeric_brackets_found: list[str] = Field(default_factory=list)
    has_unresolved_references: bool = False


def build_initial_reference_mappings(
    approved_elements: Sequence[ExtractedElement | Mapping[str, Any]],
    existing_mappings: Sequence[UnsurReferenceMapping | Mapping[str, Any]] | None = None,
) -> list[UnsurReferenceMapping]:
    """Initialize/sync reference mappings preserving confirmed mappings without guessing numbers."""
    existing_by_id: dict[str, UnsurReferenceMapping] = {}
    for raw in existing_mappings or ():
        parsed = (
            raw
            if isinstance(raw, UnsurReferenceMapping)
            else UnsurReferenceMapping.model_validate(raw)
        )
        existing_by_id[parsed.element_id] = parsed

    out: list[UnsurReferenceMapping] = []
    seen: set[str] = set()
    for raw_elem in approved_elements:
        elem = (
            raw_elem
            if isinstance(raw_elem, ExtractedElement)
            else ExtractedElement.model_validate(raw_elem)
        )
        if elem.element_id in seen:
            continue
        seen.add(elem.element_id)
        prev = existing_by_id.get(elem.element_id)
        if prev is not None:
            out.append(
                prev.model_copy(update={"canonical_name": elem.canonical_name})
            )
        else:
            # NEVER infer E04 -> "4". Start unresolved until explicitly confirmed.
            out.append(
                UnsurReferenceMapping(
                    element_id=elem.element_id,
                    canonical_name=elem.canonical_name,
                    reference_number=None,
                    status="unresolved",
                    source=None,
                    notes=None,
                )
            )
    return out


def render_tanim_with_references(
    template_text: str,
    approved_elements: Sequence[ExtractedElement | Mapping[str, Any]],
    reference_mappings: Sequence[UnsurReferenceMapping | Mapping[str, Any]],
) -> RenderedTanimResult:
    """Deterministically resolve [E02]-style placeholders via approved mappings without touching prose."""
    approved_ids: set[str] = set()
    for raw_elem in approved_elements:
        eid = raw_elem.element_id if isinstance(raw_elem, ExtractedElement) else str(raw_elem.get("element_id") or "").strip()
        if eid:
            approved_ids.add(eid)

    mapping_by_id: dict[str, UnsurReferenceMapping] = {}
    for raw_map in reference_mappings:
        m = (
            raw_map
            if isinstance(raw_map, UnsurReferenceMapping)
            else UnsurReferenceMapping.model_validate(raw_map)
        )
        mapping_by_id[m.element_id] = m

    raw_numeric = _RAW_NUMERIC_REF_RE.findall(template_text)
    referenced: list[str] = []
    resolved: list[str] = []
    unresolved: list[str] = []
    unapproved: list[str] = []

    def _replace_token(match: re.Match[str]) -> str:
        token = match.group(1)
        if token in approved_ids:
            if token not in referenced:
                referenced.append(token)
            entry = mapping_by_id.get(token)
            if (
                entry is not None
                and entry.status in {"approved", "human_corrected"}
                and entry.reference_number
            ):
                if token not in resolved:
                    resolved.append(token)
                return f"[{entry.reference_number}]"
            if token not in unresolved:
                unresolved.append(token)
            return f"[{token}]"
        if _ELEMENT_ID_LIKE_RE.match(token):
            if token not in referenced:
                referenced.append(token)
            if token not in unapproved:
                unapproved.append(token)
            return match.group(0)
        return match.group(0)

    rendered = _BRACKET_TOKEN_RE.sub(_replace_token, template_text)
    return RenderedTanimResult(
        template_text=template_text,
        rendered_text=rendered,
        referenced_element_ids=referenced,
        resolved_element_ids=resolved,
        unresolved_element_ids=unresolved,
        unapproved_element_ids=unapproved,
        raw_numeric_brackets_found=raw_numeric,
        has_unresolved_references=bool(unresolved or unapproved),
    )


# ---------------------------------------------------------------------------
# Validation Report Models
# ---------------------------------------------------------------------------

class TanimValidationCheck(BaseModel):
    """Single deterministic check result for Branch A, Branch B, or final Tanım."""

    model_config = ConfigDict(extra="forbid")

    check_name: str
    passed: bool
    severity: Literal["error", "warning", "info"] = "error"
    message: str


class TanimValidationReport(BaseModel):
    """Deterministic validation report (NOT proof of semantic/legal correctness)."""

    model_config = ConfigDict(extra="forbid")

    validation_scope: Literal[
        "historical_general_definition",
        "case_specific_adaptation",
        "final_tanim",
        "human_edited_tanim",
    ]
    semantic_correctness_disclaimer: str = (
        "Deterministic validation verifies schema, source isolation, reference IDs, and "
        "mapping integrity only; it does NOT prove semantic or legal technical correctness."
    )
    is_valid: bool
    checks: list[TanimValidationCheck] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    valid_reference_rate: float | None = None
    valid_evidence_ref_rate: float | None = None
    verbatim_quote_verification_rate: float | None = None
    unresolved_reference_element_ids: list[str] = Field(default_factory=list)
    unapproved_reference_element_ids: list[str] = Field(default_factory=list)
    suspected_historical_ref_numbers: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Branch A — Historical-Only General Definition Models
# ---------------------------------------------------------------------------

class HistoricalGeneralDefinitionInput(BaseModel):
    """Strict Branch A input: historical Tanımlar + disambiguation terminology ONLY.

    Forbidden fields (intentionally absent): source_documents, BBF text, BBF images,
    invention_analysis, current-invention quotations, current-invention evidence.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: str = HISTORICAL_GENERAL_DEF_SCHEMA_VERSION
    invention_scope_id: str
    target_element_id: str
    target_element_name: str
    target_element_type: str | None = None
    approved_terminology_context: list[str] = Field(default_factory=list)
    invention_title: str | None = None
    selected_historical_definitions: list[SelectedHistoricalDefinitionRecord] = Field(default_factory=list)
    excluded_patent_ids: list[int] = Field(default_factory=list)
    source_patent_code: str | None = None

    @field_validator("invention_scope_id", "target_element_id", "target_element_name")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


def assemble_historical_general_definition_input(
    *,
    invention_scope_id: str,
    target_element_id: str,
    all_approved_elements: Sequence[ExtractedElement | Mapping[str, Any]],
    selected_historical_definitions: Sequence[SelectedHistoricalDefinitionRecord | Mapping[str, Any]] = (),
    target_retrieval_record: PerUnsurRetrievalRecord | Mapping[str, Any] | None = None,
    excluded_patent_ids: Sequence[int] = (),
    invention_title: str | None = None,
    source_patent_code: str | None = None,
) -> HistoricalGeneralDefinitionInput:
    """Assemble strict Branch A input without ANY BBF text, images, or invention evidence."""
    scope_id = invention_scope_id.strip()
    tid = target_element_id.strip()
    if not scope_id or not tid:
        raise ValueError("invention_scope_id and target_element_id must be non-blank.")

    parsed_elements = [
        e if isinstance(e, ExtractedElement) else ExtractedElement.model_validate(e)
        for e in all_approved_elements
    ]
    matches = [e for e in parsed_elements if e.element_id == tid]
    if not matches:
        raise ValueError(f"target_element_id {tid!r} was not found in all_approved_elements.")
    if len(matches) > 1:
        raise ValueError(f"Duplicate target_element_id {tid!r} in all_approved_elements.")
    target_elem = matches[0]

    # Disambiguation terminology ONLY: canonical names, never technical_role or evidence!
    terminology_context = list(dict.fromkeys(e.canonical_name for e in parsed_elements if e.canonical_name))
    excl_set = {int(pid) for pid in excluded_patent_ids}

    parsed_ret: PerUnsurRetrievalRecord | None = None
    if target_retrieval_record is not None:
        parsed_ret = (
            target_retrieval_record
            if isinstance(target_retrieval_record, PerUnsurRetrievalRecord)
            else PerUnsurRetrievalRecord.model_validate(target_retrieval_record)
        )
        if parsed_ret.invention_scope_id != scope_id:
            raise ValueError(
                f"Retrieval record invention_scope_id mismatch: {parsed_ret.invention_scope_id!r} != {scope_id!r}."
            )
        if parsed_ret.target_element_id != tid:
            raise ValueError(
                f"Retrieval record target_element_id mismatch: {parsed_ret.target_element_id!r} != {tid!r}."
            )
        if parsed_ret.target_element_name != target_elem.canonical_name:
            raise ValueError(
                f"Stale retrieval record for {tid!r}: retrieved name {parsed_ret.target_element_name!r} "
                f"!= current canonical_name {target_elem.canonical_name!r}."
            )
        if parsed_ret.status == "failed":
            raise ValueError(f"Retrieval record for {tid!r} failed: {parsed_ret.error_message or 'unknown'}.")
        if parsed_ret.is_stale or parsed_ret.status == "stale":
            raise ValueError(
                f"Retrieval record for {tid!r} is stale: {'; '.join(parsed_ret.stale_reasons) or 'upstream changed'}."
            )

    parsed_defs: list[SelectedHistoricalDefinitionRecord] = []
    for raw_sel in selected_historical_definitions:
        sel = (
            raw_sel
            if isinstance(raw_sel, SelectedHistoricalDefinitionRecord)
            else SelectedHistoricalDefinitionRecord.model_validate(raw_sel)
        )
        if sel.invention_scope_id != scope_id:
            raise ValueError(
                f"Historical selection scope mismatch for {tid!r}: {sel.invention_scope_id!r} != {scope_id!r}."
            )
        if sel.target_element_id != tid:
            raise ValueError(
                f"Historical selection target_element_id mismatch: expected {tid!r}, got {sel.target_element_id!r}."
            )
        if sel.target_element_name != target_elem.canonical_name:
            raise ValueError(
                f"Stale historical selection for {tid!r}: {sel.target_element_name!r} != {target_elem.canonical_name!r}."
            )
        if sel.historical_patent_id in excl_set:
            raise ValueError(
                f"Data leakage detected in Branch A selections for {tid!r}: "
                f"excluded historical_patent_id={sel.historical_patent_id}."
            )
        if parsed_ret is not None and sel.retrieval_run_id and sel.retrieval_run_id != parsed_ret.retrieval_run_id:
            raise ValueError(
                f"Stale historical selection for {tid!r}: retrieval_run_id={sel.retrieval_run_id!r} "
                f"!= current {parsed_ret.retrieval_run_id!r}."
            )
        parsed_defs.append(sel)

    return HistoricalGeneralDefinitionInput(
        invention_scope_id=scope_id,
        target_element_id=tid,
        target_element_name=target_elem.canonical_name,
        target_element_type=target_elem.element_type,
        approved_terminology_context=terminology_context,
        invention_title=invention_title.strip() if invention_title and invention_title.strip() else None,
        selected_historical_definitions=parsed_defs,
        excluded_patent_ids=sorted(excl_set),
        source_patent_code=source_patent_code,
    )


class HistoricalGeneralPattern(BaseModel):
    """General function or structural pattern supported by historical Tanımlar."""

    model_config = ConfigDict(extra="forbid")

    pattern_id: str
    description: str
    epistemic_status: HistoricalEpistemicStatus
    support_level: Literal["defining_characteristic", "possible_implementation"]
    supporting_definition_ids: list[int] = Field(default_factory=list)


class HistoricalTermEntry(BaseModel):
    """Technical terminology derived solely from historical Tanımlar."""

    model_config = ConfigDict(extra="forbid")

    preferred_term: str
    alternative_terms: list[str] = Field(default_factory=list)
    note: str = ""
    supporting_definition_ids: list[int] = Field(default_factory=list)


class HistoricalDefinitionRef(BaseModel):
    """Provenance pointer to a selected historical Tanım record."""

    model_config = ConfigDict(extra="forbid")

    ref_id: str
    historical_definition_id: int
    historical_patent_id: int | None = None
    historical_patent_code: str
    historical_element_name: str
    note: str = ""


class HistoricalGeneralDefinitionLLMOutput(BaseModel):
    """Strict LLM structured output for Branch A (historical_only_general_definition)."""

    model_config = ConfigDict(extra="forbid")

    target_element_id: str
    target_element_name: str
    evidence_sufficiency: EvidenceSufficiency
    general_technical_identity: str
    general_functions: list[HistoricalGeneralPattern] = Field(default_factory=list)
    general_structural_patterns: list[HistoricalGeneralPattern] = Field(default_factory=list)
    technical_terminology: list[HistoricalTermEntry] = Field(default_factory=list)
    patent_writing_patterns: list[DefinitionWritingPattern] = Field(default_factory=list)
    candidate_general_definition_phrase: str
    historically_supported_alternatives: list[str] = Field(default_factory=list)
    applicability_conditions_and_limitations: list[str] = Field(default_factory=list)
    non_generalizable_historical_details: list[NonTransferableDetail] = Field(default_factory=list)
    historical_source_refs: list[HistoricalDefinitionRef] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)


class HistoricalGeneralDefinitionOutput(BaseModel):
    """Runtime persisted output of Branch A (Genel Geçer Tanım)."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = HISTORICAL_GENERAL_DEF_SCHEMA_VERSION
    branch_run_id: str
    strategy: str = HISTORICAL_ONLY_STRATEGY
    invention_scope_id: str
    target_element_id: str
    target_element_name: str
    execution_status: BranchExecutionStatus = "completed"
    evidence_sufficiency: EvidenceSufficiency = "sufficient"
    error_message: str | None = None

    general_technical_identity: str = ""
    general_functions: list[HistoricalGeneralPattern] = Field(default_factory=list)
    general_structural_patterns: list[HistoricalGeneralPattern] = Field(default_factory=list)
    technical_terminology: list[HistoricalTermEntry] = Field(default_factory=list)
    patent_writing_patterns: list[DefinitionWritingPattern] = Field(default_factory=list)
    candidate_general_definition_phrase: str = ""
    historically_supported_alternatives: list[str] = Field(default_factory=list)
    applicability_conditions_and_limitations: list[str] = Field(default_factory=list)
    non_generalizable_historical_details: list[NonTransferableDetail] = Field(default_factory=list)
    historical_source_refs: list[HistoricalDefinitionRef] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)

    validation_report: TanimValidationReport | None = None
    input_preparation_summary: dict[str, Any] = Field(default_factory=dict)
    execution_metadata: dict[str, Any] = Field(default_factory=dict)
    dependency_snapshot: dict[str, Any] = Field(default_factory=dict)
    cache_hit: bool = False
    cache_key: str | None = None
    cache_saved_at: str | None = None
    is_stale: bool = False
    stale_reasons: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now_iso)


# ---------------------------------------------------------------------------
# Branch B — Multimodal Case-Specific Adaptation Models
# ---------------------------------------------------------------------------

class CaseEvidenceRef(BaseModel):
    """Textual, visual, or combined evidence reference from permitted invention sources."""

    model_config = ConfigDict(extra="forbid")

    ref_id: str
    evidence_modality: Literal["text", "visual", "combined"]
    document_id: str
    document_filename: str | None = None
    source_location: str
    quote: str | None = None
    image_id: str | None = None
    visual_observation: str | None = None
    visible_label_or_region: str | None = None


class UnsurRelationship(BaseModel):
    """Structured relationship between target Unsur and one or more approved Unsurlar."""

    model_config = ConfigDict(extra="forbid")

    relationship_id: str
    target_element_id: str
    related_element_ids: list[str] = Field(default_factory=list)
    related_element_names: list[str] = Field(default_factory=list)
    relationship_type: str
    turkish_description: str
    source_evidence_ref_ids: list[str] = Field(default_factory=list)
    evidence_modality: Literal["text", "visual", "combined"]
    support_status: EvidenceSupportStatus
    unapproved_related_component_mentions: list[str] = Field(default_factory=list)
    verification_notes: str | None = None


class CaseCharacteristicItem(BaseModel):
    """Invention-specific geometric, spatial, structural, or functional characteristic."""

    model_config = ConfigDict(extra="forbid")

    characteristic_id: str
    category: CaseCharacteristicCategory
    statement: str
    evidence_ref_ids: list[str] = Field(default_factory=list)
    support_status: EvidenceSupportStatus
    observation_kind: ObservationKind = "direct_observation"


class DetectedDrawingLabel(BaseModel):
    """Drawing label observed on an image (informational only; NOT auto-approved numbering)."""

    model_config = ConfigDict(extra="forbid")

    element_id: str | None = None
    label_text: str
    image_id: str
    note: str = ""


class CaseConflictOrUncertainty(BaseModel):
    """Reported conflict (e.g. text vs image), ambiguity, or missing case evidence."""

    model_config = ConfigDict(extra="forbid")

    issue_id: str
    issue_type: CaseIssueType
    description: str
    related_ref_ids: list[str] = Field(default_factory=list)
    needs_human_confirmation: bool = True


class CaseSpecificAdaptationInput(BaseModel):
    """Strict Branch B input: current invention permitted docs, images & approved Unsurlar ONLY.

    Forbidden fields (intentionally absent): raw historical Tanım records or generalizations.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: str = CASE_SPECIFIC_ADAPTATION_SCHEMA_VERSION
    invention_scope_id: str
    target_element: ExtractedElement
    all_approved_elements: list[ExtractedElement]
    reference_mappings: list[UnsurReferenceMapping] = Field(default_factory=list)
    source_documents: list[SourceDocument]
    invention_analysis: InventionAnalysisResult
    human_confirmed_notes: list[str] = Field(default_factory=list)
    extraction_modality_mode: ExtractionModalityMode = "combined_text_and_image"
    include_search_report: bool = False
    source_patent_code: str | None = None
    invention_title: str | None = None


def assemble_case_specific_adaptation_input(
    *,
    invention_scope_id: str,
    target_element_id: str,
    invention_analysis: InventionAnalysisResult | Mapping[str, Any],
    source_documents: Sequence[SourceDocument | Mapping[str, Any]],
    all_approved_elements: Sequence[ExtractedElement | Mapping[str, Any]],
    reference_mappings: Sequence[UnsurReferenceMapping | Mapping[str, Any]] | None = None,
    human_confirmed_notes: Sequence[str] = (),
    extraction_modality_mode: ExtractionModalityMode = "combined_text_and_image",
    include_search_report: bool = False,
    source_patent_code: str | None = None,
    invention_title: str | None = None,
) -> CaseSpecificAdaptationInput:
    """Assemble strict Branch B input blocking evaluation-only docs and excluding search reports unless opted in."""
    scope_id = invention_scope_id.strip()
    tid = target_element_id.strip()
    if not scope_id or not tid:
        raise ValueError("invention_scope_id and target_element_id must be non-blank.")

    parsed_analysis = (
        invention_analysis
        if isinstance(invention_analysis, InventionAnalysisResult)
        else InventionAnalysisResult.model_validate(invention_analysis)
    )
    parsed_docs: list[SourceDocument] = []
    for raw_doc in source_documents:
        doc = raw_doc if isinstance(raw_doc, SourceDocument) else SourceDocument.model_validate(raw_doc)
        dtype = doc.document_type.strip().lower()
        if dtype in FORBIDDEN_KA_DOCUMENT_TYPES:
            raise ValueError(
                f"Forbidden evaluation-only document_type {doc.document_type!r} "
                f"(document_id={doc.document_id!r}) cannot enter Case-Specific Adaptation."
            )
        if dtype == "search_report" and not include_search_report:
            continue
        parsed_docs.append(doc)

    parsed_elements = [
        e if isinstance(e, ExtractedElement) else ExtractedElement.model_validate(e)
        for e in all_approved_elements
    ]
    matches = [e for e in parsed_elements if e.element_id == tid]
    if not matches:
        raise ValueError(f"target_element_id {tid!r} was not found in all_approved_elements.")
    if len(matches) > 1:
        raise ValueError(f"Duplicate target_element_id {tid!r} in all_approved_elements.")

    synced_mappings = build_initial_reference_mappings(parsed_elements, reference_mappings)
    return CaseSpecificAdaptationInput(
        invention_scope_id=scope_id,
        target_element=matches[0],
        all_approved_elements=parsed_elements,
        reference_mappings=synced_mappings,
        source_documents=parsed_docs,
        invention_analysis=parsed_analysis,
        human_confirmed_notes=[str(n).strip() for n in human_confirmed_notes if str(n).strip()],
        extraction_modality_mode=extraction_modality_mode,
        include_search_report=bool(include_search_report),
        source_patent_code=source_patent_code,
        invention_title=invention_title.strip() if invention_title and invention_title.strip() else None,
    )


class CaseSpecificAdaptationLLMOutput(BaseModel):
    """Strict LLM structured output for Branch B (Case-Specific Adaptation)."""

    model_config = ConfigDict(extra="forbid")

    target_element_id: str
    target_element_name: str
    evidence_sufficiency: EvidenceSufficiency
    case_specific_adaptation_phrase: str
    characteristics: list[CaseCharacteristicItem] = Field(default_factory=list)
    relationships: list[UnsurRelationship] = Field(default_factory=list)
    source_evidence_refs: list[CaseEvidenceRef] = Field(default_factory=list)
    detected_drawing_labels: list[DetectedDrawingLabel] = Field(default_factory=list)
    limitations_and_uncertainties: list[CaseConflictOrUncertainty] = Field(default_factory=list)


class CaseSpecificAdaptationOutput(BaseModel):
    """Runtime persisted output of Branch B (Buluşa Özgü Uyarlama)."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = CASE_SPECIFIC_ADAPTATION_SCHEMA_VERSION
    branch_run_id: str
    invention_scope_id: str
    target_element_id: str
    target_element_name: str
    execution_status: BranchExecutionStatus = "completed"
    evidence_sufficiency: EvidenceSufficiency = "sufficient"
    error_message: str | None = None

    requested_modality_mode: ExtractionModalityMode = "combined_text_and_image"
    actual_modality_executed: ActualModalityExecuted = "text_only_no_images_available"
    images_sent_to_llm: list[str] = Field(default_factory=list)
    multimodal_limitation_note: str | None = None

    case_specific_adaptation_phrase: str = ""
    characteristics: list[CaseCharacteristicItem] = Field(default_factory=list)
    relationships: list[UnsurRelationship] = Field(default_factory=list)
    source_evidence_refs: list[CaseEvidenceRef] = Field(default_factory=list)
    detected_drawing_labels: list[DetectedDrawingLabel] = Field(default_factory=list)
    limitations_and_uncertainties: list[CaseConflictOrUncertainty] = Field(default_factory=list)

    validation_report: TanimValidationReport | None = None
    execution_metadata: dict[str, Any] = Field(default_factory=dict)
    dependency_snapshot: dict[str, Any] = Field(default_factory=dict)
    cache_hit: bool = False
    cache_key: str | None = None
    cache_saved_at: str | None = None
    is_stale: bool = False
    stale_reasons: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now_iso)


# ---------------------------------------------------------------------------
# Final Tanım Synthesis, Human Review & Approved Record Models
# ---------------------------------------------------------------------------

class TanimGenerationInput(BaseModel):
    """Input to final Tanım synthesis combining Branch A + Branch B structured outputs."""

    model_config = ConfigDict(extra="forbid")

    invention_scope_id: str
    target_element_id: str
    target_element_name: str
    general_definition: HistoricalGeneralDefinitionOutput
    case_specific_adaptation: CaseSpecificAdaptationOutput
    all_approved_elements: list[ExtractedElement]
    reference_mappings: list[UnsurReferenceMapping]
    terminology_notes: list[str] = Field(default_factory=list)
    revision_feedback: str | None = None


class TanimGenerationLLMOutput(BaseModel):
    """Strict LLM structured output for final Tanım synthesis."""

    model_config = ConfigDict(extra="forbid")

    target_element_id: str
    target_element_name: str
    generation_status: Literal["generated", "insufficient_evidence"]
    synthesized_tanim_with_element_ids: str
    used_general_definition_points: list[str] = Field(default_factory=list)
    omitted_or_qualified_general_points: list[str] = Field(default_factory=list)
    used_case_specific_points: list[str] = Field(default_factory=list)
    used_relationship_ids: list[str] = Field(default_factory=list)
    referenced_element_ids: list[str] = Field(default_factory=list)
    synthesis_notes: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)


class GeneratedTanimRecord(BaseModel):
    """Complete persisted per-Unsur two-branch Tanım generation record."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = TANIM_GENERATION_SCHEMA_VERSION
    tanim_run_id: str
    invention_scope_id: str
    target_element_id: str
    target_element_name: str

    execution_status: BranchExecutionStatus = "completed"
    generation_status: Literal["generated", "insufficient_evidence"] = "generated"
    error_message: str | None = None

    general_definition: HistoricalGeneralDefinitionOutput
    case_specific_adaptation: CaseSpecificAdaptationOutput
    reference_mapping: list[UnsurReferenceMapping] = Field(default_factory=list)

    synthesized_tanim_with_element_ids: str = ""
    generated_tanim: str = ""
    has_unresolved_references: bool = False
    unresolved_element_ids: list[str] = Field(default_factory=list)
    unapproved_element_ids: list[str] = Field(default_factory=list)

    used_general_definition_points: list[str] = Field(default_factory=list)
    omitted_or_qualified_general_points: list[str] = Field(default_factory=list)
    used_case_specific_points: list[str] = Field(default_factory=list)
    used_relationship_ids: list[str] = Field(default_factory=list)
    referenced_element_ids: list[str] = Field(default_factory=list)
    synthesis_notes: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)

    validation_status: TanimValidationStatus = "pending"
    validation_report: TanimValidationReport | None = None
    human_review_status: TanimHumanReviewStatus = "pending"

    execution_metadata: dict[str, Any] = Field(default_factory=dict)
    dependency_snapshot: dict[str, Any] = Field(default_factory=dict)
    cache_hit: bool = False
    cache_key: str | None = None
    cache_saved_at: str | None = None
    is_stale: bool = False
    stale_reasons: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now_iso)


class TanimReviewDecision(BaseModel):
    """Explicit human review decision for one generated Tanım."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = TANIM_REVIEW_SCHEMA_VERSION
    review_id: str
    invention_scope_id: str
    target_element_id: str
    tanim_run_id: str
    action: TanimReviewAction
    edited_tanim_text: str | None = None
    feedback: str | None = None
    reviewer_role: Literal["developer", "domain_expert"] = "developer"
    updated_reference_mappings: list[UnsurReferenceMapping] | None = None
    post_edit_validation_report: TanimValidationReport | None = None
    reviewed_at: str = Field(default_factory=_utc_now_iso)


class ApprovedTanimRecord(BaseModel):
    """Explicitly approved Tanım preserving original LLM outputs separately from human edits."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = APPROVED_TANIM_SCHEMA_VERSION
    invention_scope_id: str
    target_element_id: str
    target_element_name: str
    tanim_run_id: str
    review_decision_id: str

    original_general_definition_text: str
    original_case_specific_adaptation_text: str
    original_synthesized_tanim_with_ids: str
    original_generated_tanim: str
    final_approved_tanim: str
    was_human_edited: bool = False

    reference_mapping_snapshot: list[UnsurReferenceMapping] = Field(default_factory=list)
    has_unresolved_references: bool = False
    needs_renewed_review: bool = False
    renewed_review_reason: str | None = None
    validation_report: TanimValidationReport | None = None
    approved_at: str = Field(default_factory=_utc_now_iso)


# ---------------------------------------------------------------------------
# Deterministic Isolation & Provenance Validators (Checks 1–15)
# ---------------------------------------------------------------------------

def _extract_message_text_and_image_count(messages: Sequence[BaseMessage]) -> tuple[str, int]:
    texts: list[str] = []
    image_count = 0
    for msg in messages:
        content = msg.content
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, Mapping):
                    texts.append(str(block))
                    continue
                btype = block.get("type")
                if btype == "text":
                    texts.append(str(block.get("text") or ""))
                elif btype == "image_url":
                    image_count += 1
    return "\n".join(texts), image_count


def audit_branch_message_isolation(
    messages: Sequence[BaseMessage],
    *,
    branch: Literal["historical_general_definition", "case_specific_adaptation"],
    forbidden_text_snippets: Sequence[str] = (),
) -> tuple[bool, list[str]]:
    """Verify actual resolved LLM messages satisfy strict Branch A / Branch B isolation."""
    joined_text, img_count = _extract_message_text_and_image_count(messages)
    norm_joined = _norm_for_quote_match(joined_text)
    violations: list[str] = []

    if branch == "historical_general_definition":
        if img_count > 0:
            violations.append(
                f"Branch A isolation violation: {img_count} image block(s) detected in historical-only messages."
            )
    for marker in FORBIDDEN_EVAL_DOC_MARKERS:
        m_norm = _norm_for_quote_match(marker)
        if m_norm and m_norm in norm_joined:
            violations.append(
                f"Anti-leakage violation in {branch}: forbidden marker {marker!r} found in LLM messages."
            )
    for snippet in forbidden_text_snippets:
        s_norm = _norm_for_quote_match(snippet)
        if len(s_norm) >= 24 and s_norm in norm_joined:
            preview = snippet.strip()[:60]
            violations.append(
                f"Branch isolation violation in {branch}: forbidden snippet detected ({preview!r}...)."
            )
    return (len(violations) == 0), violations


def extract_historical_reference_numbers(
    selected_definitions: Sequence[SelectedHistoricalDefinitionRecord | Mapping[str, Any]],
) -> set[str]:
    """Extract reference tokens in parentheses/brackets appearing inside historical Tanım texts."""
    found: set[str] = set()
    for raw in selected_definitions:
        text = raw.definition_text if isinstance(raw, SelectedHistoricalDefinitionRecord) else str(raw.get("definition_text") or raw.get("definition") or "")
        for tok in _RAW_NUMERIC_REF_RE.findall(text):
            found.add(tok.strip())
    return found


def validate_historical_general_definition_output(
    output: HistoricalGeneralDefinitionLLMOutput,
    hg_input: HistoricalGeneralDefinitionInput,
    *,
    included_definition_ids: Sequence[int] | None = None,
    formatted_messages: Sequence[BaseMessage] | None = None,
    forbidden_bbf_snippets: Sequence[str] = (),
) -> tuple[HistoricalGeneralDefinitionLLMOutput, TanimValidationReport]:
    """Deterministically validate Branch A target ID, historical refs, and strict source isolation."""
    checks: list[TanimValidationCheck] = []
    errors: list[str] = []
    warnings: list[str] = []

    tid = hg_input.target_element_id
    tname = hg_input.target_element_name
    id_ok = output.target_element_id.strip() == tid
    name_ok = output.target_element_name.strip() == tname
    if not id_ok:
        errors.append(f"Branch A target_element_id mismatch: {output.target_element_id!r} != {tid!r}.")
    if not name_ok:
        errors.append(f"Branch A target_element_name mismatch: {output.target_element_name!r} != {tname!r}.")
    checks.append(
        TanimValidationCheck(
            check_name="target_identity",
            passed=(id_ok and name_ok),
            message="Matches target_element_id and target_element_name." if (id_ok and name_ok) else "Target mismatch.",
        )
    )

    if formatted_messages is not None:
        iso_ok, iso_errs = audit_branch_message_isolation(
            formatted_messages,
            branch="historical_general_definition",
            forbidden_text_snippets=forbidden_bbf_snippets,
        )
        errors.extend(iso_errs)
        checks.append(
            TanimValidationCheck(
                check_name="historical_source_isolation",
                passed=iso_ok,
                message="Zero BBF snippets, images, or eval markers in Branch A messages." if iso_ok else "; ".join(iso_errs),
            )
        )

    allowed_def_ids = (
        {int(x) for x in included_definition_ids}
        if included_definition_ids is not None
        else {int(s.historical_definition_id) for s in hg_input.selected_historical_definitions}
    )
    total_refs = len(output.historical_source_refs)
    valid_refs = 0
    bad_def_ids: list[int] = []

    for ref in output.historical_source_refs:
        if int(ref.historical_definition_id) in allowed_def_ids:
            valid_refs += 1
        else:
            bad_def_ids.append(int(ref.historical_definition_id))
            errors.append(
                f"Branch A ref {ref.ref_id!r} cites invalid historical_definition_id={ref.historical_definition_id}."
            )

    for grp in (output.general_functions, output.general_structural_patterns):
        for pat in grp:
            for did in pat.supporting_definition_ids:
                if int(did) not in allowed_def_ids:
                    bad_def_ids.append(int(did))
                    errors.append(f"Pattern {pat.pattern_id!r} cites invalid definition_id={did}.")
            if pat.epistemic_status == "multi_example_historical_pattern" and len(set(pat.supporting_definition_ids)) < 2:
                warnings.append(
                    f"Pattern {pat.pattern_id!r} labeled multi_example_historical_pattern cites < 2 distinct definition IDs."
                )

    for term in output.technical_terminology:
        for did in term.supporting_definition_ids:
            if int(did) not in allowed_def_ids:
                bad_def_ids.append(int(did))
                errors.append(f"Term {term.preferred_term!r} cites invalid definition_id={did}.")

    for wp in output.patent_writing_patterns:
        for did in wp.supporting_definition_ids:
            if int(did) not in allowed_def_ids:
                bad_def_ids.append(int(did))
                errors.append(f"Writing pattern {wp.pattern_id!r} cites invalid definition_id={did}.")

    for nt in output.non_generalizable_historical_details:
        for did in nt.historical_definition_ids:
            if int(did) not in allowed_def_ids:
                bad_def_ids.append(int(did))
                errors.append(f"Non-generalizable detail {nt.detail_id!r} cites invalid definition_id={did}.")

    refs_ok = len(bad_def_ids) == 0
    checks.append(
        TanimValidationCheck(
            check_name="valid_historical_definition_refs",
            passed=refs_ok,
            message="All cited historical_definition_ids belong to included selections." if refs_ok else f"Invalid IDs: {sorted(set(bad_def_ids))}",
        )
    )

    if not allowed_def_ids and output.evidence_sufficiency != "insufficient":
        errors.append("Branch A must return evidence_sufficiency='insufficient' when zero historical definitions were provided.")
    if output.evidence_sufficiency != "insufficient" and not output.candidate_general_definition_phrase.strip():
        warnings.append("candidate_general_definition_phrase is empty despite non-insufficient historical evidence.")

    valid_ref_rate = round(valid_refs / total_refs, 4) if total_refs > 0 else None
    report = TanimValidationReport(
        validation_scope="historical_general_definition",
        is_valid=(len(errors) == 0),
        checks=checks,
        errors=errors,
        warnings=warnings,
        valid_evidence_ref_rate=valid_ref_rate,
    )
    return output, report


def validate_case_specific_adaptation_output(
    output: CaseSpecificAdaptationLLMOutput,
    csa_input: CaseSpecificAdaptationInput,
    *,
    formatted_messages: Sequence[BaseMessage] | None = None,
    forbidden_historical_snippets: Sequence[str] = (),
) -> tuple[CaseSpecificAdaptationLLMOutput, TanimValidationReport]:
    """Deterministically validate Branch B target ID, source refs, quotes, visuals, and relationships."""
    checks: list[TanimValidationCheck] = []
    errors: list[str] = []
    warnings: list[str] = []

    tid = csa_input.target_element.element_id
    tname = csa_input.target_element.canonical_name
    id_ok = output.target_element_id.strip() == tid
    name_ok = output.target_element_name.strip() == tname
    if not id_ok:
        errors.append(f"Branch B target_element_id mismatch: {output.target_element_id!r} != {tid!r}.")
    if not name_ok:
        errors.append(f"Branch B target_element_name mismatch: {output.target_element_name!r} != {tname!r}.")
    checks.append(
        TanimValidationCheck(
            check_name="target_identity",
            passed=(id_ok and name_ok),
            message="Matches target_element_id and target_element_name." if (id_ok and name_ok) else "Target mismatch.",
        )
    )

    if formatted_messages is not None:
        iso_ok, iso_errs = audit_branch_message_isolation(
            formatted_messages,
            branch="case_specific_adaptation",
            forbidden_text_snippets=forbidden_historical_snippets,
        )
        errors.extend(iso_errs)
        checks.append(
            TanimValidationCheck(
                check_name="current_invention_source_isolation",
                passed=iso_ok,
                message="Zero historical Tanım snippets or eval markers in Branch B messages." if iso_ok else "; ".join(iso_errs),
            )
        )

    allowed_docs = {d.document_id: d for d in csa_input.source_documents}
    doc_norm_text = {doc_id: _norm_for_quote_match(doc.text) for doc_id, doc in allowed_docs.items()}
    allowed_images: set[str] = set()
    for doc in csa_input.source_documents:
        for img in doc.images:
            allowed_images.add(img.image_id)
    for ev in csa_input.target_element.evidence:
        if ev.image_id:
            allowed_images.add(ev.image_id)
    approved_ids = {e.element_id for e in csa_input.all_approved_elements}

    refs_by_id: dict[str, CaseEvidenceRef] = {}
    valid_refs = 0
    total_refs = len(output.source_evidence_refs)
    total_quotes = 0
    verified_quotes = 0
    eval_marker_hit = False

    for ref in output.source_evidence_refs:
        refs_by_id[ref.ref_id] = ref
        ref_ok = True
        if ref.document_id.strip().lower() in FORBIDDEN_EVAL_DOC_MARKERS:
            eval_marker_hit = True
            ref_ok = False
            errors.append(f"Forbidden evaluation document_id {ref.document_id!r} in ref {ref.ref_id!r}.")
        elif ref.document_id not in allowed_docs:
            ref_ok = False
            errors.append(f"Unknown document_id {ref.document_id!r} in Branch B ref {ref.ref_id!r}.")

        if ref.evidence_modality in {"text", "combined"}:
            if not ref.quote:
                ref_ok = False
                errors.append(f"Ref {ref.ref_id!r} ({ref.evidence_modality}) is missing required quote.")
            elif ref.document_id in doc_norm_text:
                total_quotes += 1
                if _norm_for_quote_match(ref.quote) in doc_norm_text[ref.document_id]:
                    verified_quotes += 1
                else:
                    ref_ok = False
                    errors.append(
                        f"Quote in ref {ref.ref_id!r} not found verbatim in document {ref.document_id!r}."
                    )
        if ref.evidence_modality in {"visual", "combined"}:
            if not ref.image_id or ref.image_id not in allowed_images:
                ref_ok = False
                errors.append(f"Ref {ref.ref_id!r} cites unknown/unpermitted image_id {ref.image_id!r}.")
            if not ref.visual_observation:
                ref_ok = False
                errors.append(f"Ref {ref.ref_id!r} ({ref.evidence_modality}) is missing visual_observation.")
        if ref_ok:
            valid_refs += 1

    checks.append(
        TanimValidationCheck(
            check_name="valid_case_evidence_refs",
            passed=(not eval_marker_hit and (total_refs == 0 or valid_refs == total_refs)),
            message=f"{valid_refs}/{total_refs} case evidence ref(s) validated.",
        )
    )

    # Validate relationships against approved element IDs & evidence ref IDs
    unapproved_rel_ids: list[str] = []
    rel_ok = True
    for rel in output.relationships:
        if rel.target_element_id != tid:
            rel_ok = False
            errors.append(
                f"Relationship {rel.relationship_id!r} target_element_id {rel.target_element_id!r} != {tid!r}."
            )
        for rid in rel.related_element_ids:
            if rid not in approved_ids:
                rel_ok = False
                unapproved_rel_ids.append(rid)
                errors.append(
                    f"Relationship {rel.relationship_id!r} references unapproved related_element_id {rid!r}."
                )
        for eref_id in rel.source_evidence_ref_ids:
            if eref_id not in refs_by_id:
                rel_ok = False
                errors.append(
                    f"Relationship {rel.relationship_id!r} cites unknown evidence ref_id {eref_id!r}."
                )
        if not rel.source_evidence_ref_ids:
            warnings.append(f"Relationship {rel.relationship_id!r} has no source_evidence_ref_ids.")
        if rel.unapproved_related_component_mentions:
            warnings.append(
                f"Relationship {rel.relationship_id!r} mentions unapproved component(s) for human review: "
                f"{rel.unapproved_related_component_mentions}."
            )
    checks.append(
        TanimValidationCheck(
            check_name="approved_related_element_ids",
            passed=rel_ok,
            message="All relationship element IDs belong to approved Unsurlar." if rel_ok else f"Unapproved/invalid IDs: {unapproved_rel_ids}",
        )
    )

    for ch in output.characteristics:
        for eref_id in ch.evidence_ref_ids:
            if eref_id not in refs_by_id:
                errors.append(f"Characteristic {ch.characteristic_id!r} cites unknown ref_id {eref_id!r}.")
        if not ch.evidence_ref_ids:
            warnings.append(f"Characteristic {ch.characteristic_id!r} has no evidence_ref_ids.")

    for issue in output.limitations_and_uncertainties:
        if issue.issue_type == "text_visual_conflict":
            warnings.append(f"Text/visual conflict reported ({issue.issue_id}): {issue.description}")

    valid_ref_rate = round(valid_refs / total_refs, 4) if total_refs > 0 else None
    quote_rate = round(verified_quotes / total_quotes, 4) if total_quotes > 0 else None
    report = TanimValidationReport(
        validation_scope="case_specific_adaptation",
        is_valid=(len(errors) == 0),
        checks=checks,
        errors=errors,
        warnings=warnings,
        valid_evidence_ref_rate=valid_ref_rate,
        verbatim_quote_verification_rate=quote_rate,
        unapproved_reference_element_ids=sorted(set(unapproved_rel_ids)),
    )
    return output, report


def _check_reference_mapping_consistency(
    reference_mappings: Sequence[UnsurReferenceMapping],
    approved_ids: set[str],
) -> tuple[bool, list[str]]:
    errs: list[str] = []
    seen_approved_nums: dict[str, str] = {}
    for m in reference_mappings:
        if m.element_id not in approved_ids:
            errs.append(f"Reference mapping contains unapproved element_id {m.element_id!r}.")
        if m.status in {"approved", "human_corrected"}:
            if not m.reference_number:
                errs.append(f"Reference mapping for {m.element_id!r} is marked {m.status!r} without a reference_number.")
            else:
                prev_eid = seen_approved_nums.get(m.reference_number)
                if prev_eid and prev_eid != m.element_id:
                    errs.append(
                        f"Duplicate approved reference_number {m.reference_number!r} assigned to both {prev_eid!r} and {m.element_id!r}."
                    )
                seen_approved_nums[m.reference_number] = m.element_id
    return (len(errs) == 0), errs


def _check_no_internal_noise(text: str) -> list[str]:
    found: list[str] = []
    for label, pattern in _INTERNAL_NOISE_PATTERNS:
        if pattern.search(text):
            found.append(label)
    return found


def validate_generated_tanim_record(
    record: GeneratedTanimRecord,
    tanim_input: TanimGenerationInput,
    *,
    historical_reference_numbers: Sequence[str] | set[str] | None = None,
) -> TanimValidationReport:
    """Run all deterministic final-Tanım checks (schema, scope, IDs, mappings, isolation, noise)."""
    checks: list[TanimValidationCheck] = []
    errors: list[str] = []
    warnings: list[str] = []

    scope_ok = (
        record.invention_scope_id == tanim_input.invention_scope_id
        and record.general_definition.invention_scope_id == tanim_input.invention_scope_id
        and record.case_specific_adaptation.invention_scope_id == tanim_input.invention_scope_id
    )
    if not scope_ok:
        errors.append("invention_scope_id mismatch across record and branch outputs.")
    checks.append(
        TanimValidationCheck(
            check_name="invention_scope_consistency",
            passed=scope_ok,
            message="Consistent invention_scope_id across both branches and final record." if scope_ok else "Scope mismatch.",
        )
    )

    tid = tanim_input.target_element_id
    tname = tanim_input.target_element_name
    id_ok = (
        record.target_element_id == tid
        and record.general_definition.target_element_id == tid
        and record.case_specific_adaptation.target_element_id == tid
    )
    name_ok = record.target_element_name == tname
    if not id_ok:
        errors.append(f"target_element_id inconsistency for expected {tid!r}.")
    if not name_ok:
        errors.append(f"target_element_name mismatch: {record.target_element_name!r} != {tname!r}.")
    checks.append(
        TanimValidationCheck(
            check_name="target_identity_consistency",
            passed=(id_ok and name_ok),
            message="Consistent target element ID and canonical name." if (id_ok and name_ok) else "Target identity mismatch.",
        )
    )

    # Check Branch A / Branch B validation status propagation
    ba_valid = record.general_definition.validation_report is None or record.general_definition.validation_report.is_valid
    bb_valid = record.case_specific_adaptation.validation_report is None or record.case_specific_adaptation.validation_report.is_valid
    checks.append(
        TanimValidationCheck(
            check_name="branch_isolation_and_validity",
            passed=(ba_valid and bb_valid),
            severity="error" if not (ba_valid and bb_valid) else "info",
            message="Both branch validation reports passed." if (ba_valid and bb_valid) else "One or both branch validation reports contain errors.",
        )
    )
    if not ba_valid:
        errors.append("Branch A (Historical General Definition) validation failed.")
    if not bb_valid:
        errors.append("Branch B (Case-Specific Adaptation) validation failed.")

    approved_ids = {e.element_id for e in tanim_input.all_approved_elements}
    map_ok, map_errs = _check_reference_mapping_consistency(record.reference_mapping, approved_ids)
    errors.extend(map_errs)
    checks.append(
        TanimValidationCheck(
            check_name="reference_mapping_integrity",
            passed=map_ok,
            message="Approved reference mappings are unique and scoped to approved Unsurlar." if map_ok else "; ".join(map_errs),
        )
    )

    # Re-render check against template text
    render_res = render_tanim_with_references(
        record.synthesized_tanim_with_element_ids,
        tanim_input.all_approved_elements,
        record.reference_mapping,
    )
    if render_res.unapproved_element_ids:
        errors.append(
            f"Generated Tanım references unapproved element ID(s): {render_res.unapproved_element_ids}."
        )
    if render_res.unresolved_element_ids:
        warnings.append(
            f"Unresolved reference placeholder(s) remain in draft (human numbering required): {render_res.unresolved_element_ids}."
        )
    checks.append(
        TanimValidationCheck(
            check_name="approved_element_ids_only",
            passed=(len(render_res.unapproved_element_ids) == 0),
            message="All bracketed element IDs exist in approved Unsurlar." if not render_res.unapproved_element_ids else f"Unapproved IDs: {render_res.unapproved_element_ids}",
        )
    )

    # Reject invented raw numeric brackets in LLM template output & detect historical number copying
    hist_nums = {str(x).strip() for x in (historical_reference_numbers or ())}
    approved_nums = {
        m.reference_number
        for m in record.reference_mapping
        if m.status in {"approved", "human_corrected"} and m.reference_number
    }
    suspected_hist: list[str] = []
    if render_res.raw_numeric_brackets_found:
        for num in render_res.raw_numeric_brackets_found:
            if num in hist_nums and num not in approved_nums:
                suspected_hist.append(num)
                errors.append(
                    f"Suspected historical reference number copying: [{num}] / ({num}) appeared in raw LLM template."
                )
            else:
                warnings.append(
                    f"Raw numeric reference token [{num}] / ({num}) appeared in LLM template instead of stable element ID placeholder."
                )
    checks.append(
        TanimValidationCheck(
            check_name="no_historical_reference_copying",
            passed=(len(suspected_hist) == 0),
            message="No unapproved historical reference numbers copied." if not suspected_hist else f"Suspected copied numbers: {suspected_hist}",
        )
    )

    # Non-empty check vs insufficient evidence
    if record.execution_status == "completed" and record.generation_status == "generated":
        non_empty = bool(record.generated_tanim.strip())
        if not non_empty:
            errors.append("generated_tanim is empty despite generation_status='generated'.")
        checks.append(
            TanimValidationCheck(
                check_name="non_empty_generated_tanim",
                passed=non_empty,
                message="Non-empty generated Tanım produced." if non_empty else "Empty generated Tanım.",
            )
        )
        noise = _check_no_internal_noise(record.generated_tanim)
        if noise:
            warnings.append(f"Internal metadata/citation pattern(s) detected in final Tanım text: {noise}.")
    elif record.generation_status == "insufficient_evidence" or record.execution_status == "insufficient_evidence":
        checks.append(
            TanimValidationCheck(
                check_name="insufficient_evidence_handled",
                passed=True,
                severity="info",
                message="Insufficient evidence state recorded cleanly without fabricating a Tanım.",
            )
        )

    total_refs = len(render_res.referenced_element_ids)
    valid_refs = len(render_res.resolved_element_ids) + len(render_res.unresolved_element_ids)
    valid_ref_rate = round(valid_refs / total_refs, 4) if total_refs > 0 else None

    return TanimValidationReport(
        validation_scope="final_tanim",
        is_valid=(len(errors) == 0),
        checks=checks,
        errors=errors,
        warnings=warnings,
        valid_reference_rate=valid_ref_rate,
        unresolved_reference_element_ids=render_res.unresolved_element_ids,
        unapproved_reference_element_ids=render_res.unapproved_element_ids,
        suspected_historical_ref_numbers=sorted(set(suspected_hist)),
    )


def validate_human_edited_tanim(
    edited_text: str,
    approved_elements: Sequence[ExtractedElement | Mapping[str, Any]],
    reference_mappings: Sequence[UnsurReferenceMapping | Mapping[str, Any]],
    *,
    historical_reference_numbers: Sequence[str] | set[str] | None = None,
) -> TanimValidationReport:
    """Revalidate reference integrity and clean prose after a human expert edits a Tanım."""
    checks: list[TanimValidationCheck] = []
    errors: list[str] = []
    warnings: list[str] = []

    text = edited_text.strip()
    if not text:
        errors.append("Approved Tanım text must not be empty.")
    checks.append(
        TanimValidationCheck(
            check_name="non_empty_edited_tanim",
            passed=bool(text),
            message="Non-empty edited Tanım." if text else "Empty edited Tanım.",
        )
    )

    parsed_elems = [
        e if isinstance(e, ExtractedElement) else ExtractedElement.model_validate(e)
        for e in approved_elements
    ]
    approved_ids = {e.element_id for e in parsed_elems}
    parsed_maps = build_initial_reference_mappings(parsed_elems, reference_mappings)
    map_ok, map_errs = _check_reference_mapping_consistency(parsed_maps, approved_ids)
    errors.extend(map_errs)

    approved_nums = {
        m.reference_number
        for m in parsed_maps
        if m.status in {"approved", "human_corrected"} and m.reference_number
    }
    hist_nums = {str(x).strip() for x in (historical_reference_numbers or ())}

    unresolved: list[str] = []
    unapproved: list[str] = []
    suspected_hist: list[str] = []
    for tok in _BRACKET_TOKEN_RE.findall(text):
        if tok in approved_ids:
            unresolved.append(tok)
        elif _ELEMENT_ID_LIKE_RE.match(tok):
            unapproved.append(tok)
        elif tok not in approved_nums and re.fullmatch(r"\d+[a-zA-Z]?", tok):
            if tok in hist_nums:
                suspected_hist.append(tok)
                warnings.append(f"Bracket [{tok}] matches a historical reference number and is not in approved mappings.")
            else:
                warnings.append(f"Bracket [{tok}] is not in approved reference mappings.")

    if unapproved:
        errors.append(f"Unapproved element ID placeholder(s) in edited Tanım: {sorted(set(unapproved))}.")
    if unresolved:
        warnings.append(f"Temporary unresolved placeholder(s) still present: {sorted(set(unresolved))}.")

    noise = _check_no_internal_noise(text)
    if noise:
        warnings.append(f"Internal metadata/citation pattern(s) detected in edited Tanım: {noise}.")

    checks.append(
        TanimValidationCheck(
            check_name="edited_reference_integrity",
            passed=(map_ok and not unapproved),
            message="Reference mappings and element placeholders validated." if (map_ok and not unapproved) else "Reference issues detected.",
        )
    )
    return TanimValidationReport(
        validation_scope="human_edited_tanim",
        is_valid=(len(errors) == 0),
        checks=checks,
        errors=errors,
        warnings=warnings,
        unresolved_reference_element_ids=sorted(set(unresolved)),
        unapproved_reference_element_ids=sorted(set(unapproved)),
        suspected_historical_ref_numbers=sorted(set(suspected_hist)),
    )
