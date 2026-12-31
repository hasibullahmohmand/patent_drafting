"""Pydantic v2 domain schemas, DAG builder, dependency parser, and deterministic validators for Phase 5 Claim Generation."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import re
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from packages.domain.knowledge import FORBIDDEN_EVAL_DOC_MARKERS
from packages.domain.retrieval import FORBIDDEN_KA_DOCUMENT_TYPES
from packages.domain.tanim import (
    ApprovedTanimRecord,
    CaseSpecificAdaptationOutput,
    GeneratedTanimRecord,
    UnsurReferenceMapping,
    build_initial_reference_mappings,
)
from packages.domain.unsur import (
    ExtractedElement,
    InventionAnalysisResult,
    SourceDocument,
)
from packages.rag.ingestion.validators import collapse_whitespace, normalize_turkish

CLAIM_INPUT_SCHEMA_VERSION = "claim_input_v1"
CLAIM_FEATURE_ANALYSIS_SCHEMA_VERSION = "claim_feature_analysis_v1"
CLAIM_PLAN_SCHEMA_VERSION = "claim_plan_v1"
CLAIM_GRAPH_SCHEMA_VERSION = "claim_dependency_graph_v1"
CLAIM_GENERATION_SCHEMA_VERSION = "claim_generation_v1"
CLAIM_VALIDATION_SCHEMA_VERSION = "claim_validation_v1"
CLAIM_REVIEW_SCHEMA_VERSION = "claim_review_v1"

ClaimStyle = Literal["ile_karakterize_edilen", "olup_ozelligi"]
ClaimType = Literal["independent", "dependent"]
DependencyMode = Literal["single", "alternative_or", "range", "any_preceding"]
FeatureClassification = Literal[
    "basic_component",
    "essential_feature",
    "supported_distinguishing_feature",
    "additional_limitation",
    "optional_feature",
    "alternative_embodiment",
    "structural_relationship",
    "functional_relationship",
    "contextual_descriptive",
]
AssessmentLevel = Literal["high", "medium", "low", "uncertain"]
ValidationSeverity = Literal["error", "warning", "info"]
ClaimLifecycleStatus = Literal[
    "generated_draft",
    "validated_draft",
    "expert_approved",
    "needs_review",
    "rejected",
]
ClaimItemReviewStatus = Literal["pending", "accepted", "edited", "rejected"]
ClaimReviewAction = Literal[
    "accept",
    "edit",
    "reject",
    "regenerate",
    "modify_dependencies",
    "approve_all",
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _norm_tr(text: str) -> str:
    return collapse_whitespace(normalize_turkish(text or "")).lower()


# ---------------------------------------------------------------------------
# Phase 5 Input Contract Models
# ---------------------------------------------------------------------------

class ClaimInputTanim(BaseModel):
    """Approved or finalized Phase 4.5 Tanım passed into Phase 5."""

    model_config = ConfigDict(extra="forbid")

    tanim_id: str
    element_id: str
    element_name: str
    reference_number: str | None = None
    definition_text: str
    is_human_approved: bool = False
    was_human_edited: bool = False
    validation_status: str = "pending"
    characteristics: list[str] = Field(default_factory=list)
    relationships: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)

    @field_validator("tanim_id", "element_id", "element_name", "definition_text")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class ClaimInputPriorArtContext(BaseModel):
    """Prior-art context strictly separated from current-invention facts."""

    model_config = ConfigDict(extra="forbid")

    prior_art_summary: str | None = None
    retrieved_reference_patents: list[dict[str, Any]] = Field(default_factory=list)
    confirmed_distinguishing_points: list[str] = Field(default_factory=list)
    uncertain_distinctions: list[str] = Field(default_factory=list)
    excluded_patent_ids: list[int] = Field(default_factory=list)


class ClaimEvidenceItem(BaseModel):
    """Normalized traceable evidence reference from admissible invention documents."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    document_id: str
    document_type: str
    source_location: str
    modality: Literal["text", "visual", "combined"] = "text"
    excerpt: str | None = None
    image_id: str | None = None

    @field_validator("evidence_id", "document_id", "document_type", "source_location")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Evidence field must not be blank.")
        return cleaned


class ClaimGenerationInput(BaseModel):
    """Complete invention-level input contract for Phase 5 Claim Generation."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = CLAIM_INPUT_SCHEMA_VERSION
    invention_id: str
    invention_scope_id: str
    invention_title: str
    main_subject: str
    technical_field: str
    invention_analysis: InventionAnalysisResult
    approved_elements: list[ExtractedElement]
    reference_mappings: list[UnsurReferenceMapping] = Field(default_factory=list)
    tanims: list[ClaimInputTanim]
    prior_art_context: ClaimInputPriorArtContext = Field(
        default_factory=ClaimInputPriorArtContext
    )
    source_evidence: list[ClaimEvidenceItem] = Field(default_factory=list)
    claim_style: ClaimStyle = "ile_karakterize_edilen"
    source_patent_code: str | None = None
    source_documents_summary: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("invention_id", "invention_scope_id", "invention_title", "main_subject", "technical_field")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned

    @model_validator(mode="after")
    def _validate_leakage_and_ids(self) -> ClaimGenerationInput:
        seen_eids: set[str] = set()
        for elem in self.approved_elements:
            if elem.element_id in seen_eids:
                raise ValueError(f"Duplicate approved element_id: {elem.element_id!r}")
            seen_eids.add(elem.element_id)

        for doc_summary in self.source_documents_summary:
            dtype = str(doc_summary.get("document_type") or "").strip().lower()
            if dtype in FORBIDDEN_KA_DOCUMENT_TYPES:
                raise ValueError(
                    f"Data leakage blocked: forbidden document_type {dtype!r} in ClaimGenerationInput."
                )
            did = str(doc_summary.get("document_id") or "").lower()
            for marker in FORBIDDEN_EVAL_DOC_MARKERS:
                if marker.lower() in did:
                    raise ValueError(
                        f"Data leakage blocked: forbidden marker {marker!r} in document_id {did!r}."
                    )

        for ev in self.source_evidence:
            if ev.document_type.strip().lower() in FORBIDDEN_KA_DOCUMENT_TYPES:
                raise ValueError(
                    f"Data leakage blocked: forbidden evidence document_type {ev.document_type!r}."
                )
            did = ev.document_id.lower()
            for marker in FORBIDDEN_EVAL_DOC_MARKERS:
                if marker.lower() in did:
                    raise ValueError(
                        f"Data leakage blocked: forbidden marker {marker!r} in evidence document_id {did!r}."
                    )
        return self


def _assert_doc_allowed(doc: SourceDocument) -> None:
    dtype = doc.document_type.strip().lower()
    if dtype in FORBIDDEN_KA_DOCUMENT_TYPES:
        raise ValueError(
            f"Data leakage blocked: forbidden document_type {doc.document_type!r} (document_id={doc.document_id!r})."
        )
    combined = f"{doc.document_id} {doc.title or ''} {doc.metadata.get('file_name', '')}".lower()
    for marker in FORBIDDEN_EVAL_DOC_MARKERS:
        if marker.lower() in combined:
            raise ValueError(
                f"Data leakage blocked: forbidden marker {marker!r} detected in source document {doc.document_id!r}."
            )


def assemble_claim_generation_input(
    *,
    invention_id: str,
    invention_scope_id: str,
    invention_title: str,
    invention_analysis: InventionAnalysisResult | Mapping[str, Any],
    approved_elements: Sequence[ExtractedElement | Mapping[str, Any]],
    approved_tanims: Mapping[str, ApprovedTanimRecord | Mapping[str, Any]] | None = None,
    generated_tanims: Mapping[str, GeneratedTanimRecord | Mapping[str, Any]] | None = None,
    case_specific_adaptations: Mapping[str, CaseSpecificAdaptationOutput | Mapping[str, Any]] | None = None,
    reference_mappings: Sequence[UnsurReferenceMapping | Mapping[str, Any]] | None = None,
    source_documents: Sequence[SourceDocument | Mapping[str, Any]] = (),
    prior_art_context: ClaimInputPriorArtContext | Mapping[str, Any] | None = None,
    claim_style: ClaimStyle = "ile_karakterize_edilen",
    main_subject: str | None = None,
    technical_field: str | None = None,
    source_patent_code: str | None = None,
    include_unapproved_drafts: bool = False,
) -> ClaimGenerationInput:
    """Assemble Phase 5 input directly from Phase 4.5 outputs without regenerating Tanımlar."""
    parsed_analysis = (
        invention_analysis
        if isinstance(invention_analysis, InventionAnalysisResult)
        else InventionAnalysisResult.model_validate(invention_analysis)
    )
    parsed_elements = [
        e if isinstance(e, ExtractedElement) else ExtractedElement.model_validate(e)
        for e in approved_elements
    ]
    if not parsed_elements:
        raise ValueError("At least one approved element is required for Phase 5 Claim Generation.")

    synced_maps = build_initial_reference_mappings(parsed_elements, reference_mappings)
    ref_by_eid: dict[str, str | None] = {
        m.element_id: (
            m.reference_number
            if m.status in {"approved", "human_corrected"} and m.reference_number
            else None
        )
        for m in synced_maps
    }

    parsed_docs: list[SourceDocument] = []
    doc_type_by_id: dict[str, str] = {}
    doc_summaries: list[dict[str, Any]] = []
    evidence_items: list[ClaimEvidenceItem] = []
    seen_ev_ids: set[str] = set()

    for raw_doc in source_documents:
        doc = raw_doc if isinstance(raw_doc, SourceDocument) else SourceDocument.model_validate(raw_doc)
        _assert_doc_allowed(doc)
        parsed_docs.append(doc)
        doc_type_by_id[doc.document_id] = doc.document_type
        doc_summaries.append(
            {
                "document_id": doc.document_id,
                "document_type": doc.document_type,
                "title": doc.title,
                "char_count": len(doc.text),
                "image_count": len(doc.images),
            }
        )
        ev_id = f"DOC-{doc.document_id}"
        if ev_id not in seen_ev_ids:
            seen_ev_ids.add(ev_id)
            evidence_items.append(
                ClaimEvidenceItem(
                    evidence_id=ev_id,
                    document_id=doc.document_id,
                    document_type=doc.document_type,
                    source_location=doc.title or doc.document_id,
                    modality="text",
                    excerpt=doc.text[:320].strip() or None,
                )
            )
        for img in doc.images:
            img_ev_id = f"IMG-{img.image_id}"
            if img_ev_id not in seen_ev_ids:
                seen_ev_ids.add(img_ev_id)
                evidence_items.append(
                    ClaimEvidenceItem(
                        evidence_id=img_ev_id,
                        document_id=doc.document_id,
                        document_type=doc.document_type,
                        source_location=img.source_location,
                        modality="visual",
                        excerpt=img.figure_label,
                        image_id=img.image_id,
                    )
                )

    for elem in parsed_elements:
        for idx, ev in enumerate(elem.evidence, start=1):
            ev_id = f"EV-{elem.element_id}-{idx:02d}"
            if ev_id in seen_ev_ids:
                continue
            seen_ev_ids.add(ev_id)
            evidence_items.append(
                ClaimEvidenceItem(
                    evidence_id=ev_id,
                    document_id=ev.document_id,
                    document_type=ev.document_type,
                    source_location=ev.source_location,
                    modality=ev.evidence_modality,
                    excerpt=ev.quote or ev.visual_observation,
                    image_id=ev.image_id,
                )
            )

    app_map = dict(approved_tanims or {})
    gen_map = dict(generated_tanims or {})
    csa_map = dict(case_specific_adaptations or {})
    elem_by_id = {e.element_id: e for e in parsed_elements}

    claim_tanims: list[ClaimInputTanim] = []
    for elem in parsed_elements:
        eid = elem.element_id
        ev_ids_for_elem = [
            item.evidence_id
            for item in evidence_items
            if item.evidence_id.startswith(f"EV-{eid}-")
        ]
        csa_chars: list[str] = []
        csa_rels: list[str] = []
        csa_uncerts: list[str] = []
        raw_csa = csa_map.get(eid)
        if raw_csa is not None:
            csa_obj = (
                raw_csa
                if isinstance(raw_csa, CaseSpecificAdaptationOutput)
                else CaseSpecificAdaptationOutput.model_validate(raw_csa)
            )
            csa_chars = [c.statement for c in csa_obj.characteristics]
            csa_rels = [f"{r.relationship_type}: {r.turkish_description}" for r in csa_obj.relationships]
            csa_uncerts = [u.description for u in csa_obj.limitations_and_uncertainties]
            for idx_ref, cref in enumerate(csa_obj.source_evidence_refs, start=1):
                cid = f"CSA-{eid}-{idx_ref:02d}"
                cref_dtype = doc_type_by_id.get(cref.document_id, "bbf")
                if cid not in seen_ev_ids and cref_dtype.strip().lower() not in FORBIDDEN_KA_DOCUMENT_TYPES:
                    seen_ev_ids.add(cid)
                    evidence_items.append(
                        ClaimEvidenceItem(
                            evidence_id=cid,
                            document_id=cref.document_id,
                            document_type=cref_dtype,
                            source_location=cref.source_location,
                            modality=cref.evidence_modality,
                            excerpt=cref.quote or cref.visual_observation,
                            image_id=cref.image_id,
                        )
                    )
                    ev_ids_for_elem.append(cid)

        raw_app = app_map.get(eid)
        if raw_app is not None:
            app_obj = (
                raw_app
                if isinstance(raw_app, ApprovedTanimRecord)
                else ApprovedTanimRecord.model_validate(raw_app)
            )
            if not app_obj.needs_renewed_review:
                val_status = (
                    "valid"
                    if (app_obj.validation_report and app_obj.validation_report.is_valid)
                    else "valid_with_warnings"
                )
                claim_tanims.append(
                    ClaimInputTanim(
                        tanim_id=f"TANIM-{eid}-{app_obj.tanim_run_id}",
                        element_id=eid,
                        element_name=app_obj.target_element_name or elem.canonical_name,
                        reference_number=ref_by_eid.get(eid),
                        definition_text=app_obj.final_approved_tanim,
                        is_human_approved=True,
                        was_human_edited=app_obj.was_human_edited,
                        validation_status=val_status,
                        characteristics=csa_chars,
                        relationships=csa_rels,
                        evidence_ids=ev_ids_for_elem,
                        uncertainties=csa_uncerts,
                    )
                )
                continue

        if include_unapproved_drafts and eid in gen_map:
            gen_raw = gen_map[eid]
            gen_obj = (
                gen_raw
                if isinstance(gen_raw, GeneratedTanimRecord)
                else GeneratedTanimRecord.model_validate(gen_raw)
            )
            if gen_obj.generated_tanim.strip():
                g_chars = list(csa_chars) or [c.statement for c in gen_obj.case_specific_adaptation.characteristics]
                g_rels = list(csa_rels) or [f"{r.relationship_type}: {r.turkish_description}" for r in gen_obj.case_specific_adaptation.relationships]
                g_uncerts = list(csa_uncerts) or list(gen_obj.uncertainties)
                claim_tanims.append(
                    ClaimInputTanim(
                        tanim_id=f"TANIM-{eid}-{gen_obj.tanim_run_id}",
                        element_id=eid,
                        element_name=gen_obj.target_element_name or elem.canonical_name,
                        reference_number=ref_by_eid.get(eid),
                        definition_text=gen_obj.generated_tanim,
                        is_human_approved=False,
                        was_human_edited=False,
                        validation_status=gen_obj.validation_status,
                        characteristics=g_chars,
                        relationships=g_rels,
                        evidence_ids=ev_ids_for_elem,
                        uncertainties=g_uncerts,
                    )
                )
                continue

        # Fallback: include element-level structural role from approved element only if no Tanım exists?
        # Keep strict: only add Tanım entries when actual Tanım text exists; elements remain in approved_elements.

    # Also allow approved Tanımlar passed with extra IDs matching elements
    for eid, raw_app in app_map.items():
        if any(t.element_id == eid for t in claim_tanims):
            continue
        if eid not in elem_by_id:
            continue

    pa_ctx = (
        prior_art_context
        if isinstance(prior_art_context, ClaimInputPriorArtContext)
        else (
            ClaimInputPriorArtContext.model_validate(prior_art_context)
            if prior_art_context is not None
            else ClaimInputPriorArtContext(prior_art_summary=parsed_analysis.prior_art_summary)
        )
    )
    if pa_ctx.prior_art_summary is None and parsed_analysis.prior_art_summary:
        pa_ctx = pa_ctx.model_copy(update={"prior_art_summary": parsed_analysis.prior_art_summary})

    resolved_subject = (main_subject or invention_title).strip()
    resolved_field = (
        technical_field.strip()
        if technical_field and technical_field.strip()
        else parsed_analysis.invention_summary[:240].strip()
    )

    return ClaimGenerationInput(
        invention_id=invention_id.strip(),
        invention_scope_id=invention_scope_id.strip(),
        invention_title=invention_title.strip(),
        main_subject=resolved_subject,
        technical_field=resolved_field,
        invention_analysis=parsed_analysis,
        approved_elements=parsed_elements,
        reference_mappings=synced_maps,
        tanims=claim_tanims,
        prior_art_context=pa_ctx,
        source_evidence=evidence_items,
        claim_style=claim_style,
        source_patent_code=source_patent_code,
        source_documents_summary=doc_summaries,
    )


# ---------------------------------------------------------------------------
# Phase 5.1 — Claim Feature Analysis Models
# ---------------------------------------------------------------------------

class ClaimFeature(BaseModel):
    """Single atomic technical feature extracted for claim planning."""

    model_config = ConfigDict(extra="forbid")

    feature_id: str
    element_ids: list[str] = Field(default_factory=list)
    tanim_ids: list[str] = Field(default_factory=list)
    feature_text_tr: str
    classification: FeatureClassification
    evidence_ids: list[str] = Field(default_factory=list)
    essentiality_assessment: AssessmentLevel = "uncertain"
    distinguishing_assessment: AssessmentLevel = "uncertain"
    related_feature_ids: list[str] = Field(default_factory=list)
    alternative_group_id: str | None = None
    incompatible_feature_ids: list[str] = Field(default_factory=list)
    uncertainty_note: str | None = None
    review_required: bool = False

    @field_validator("feature_id", "feature_text_tr")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class ClaimFeatureAnalysisLLMOutput(BaseModel):
    """Strict LLM structured output for Phase 5.1 Claim Feature Analysis."""

    model_config = ConfigDict(extra="forbid")

    main_invention_subject_tr: str
    features: list[ClaimFeature]
    analysis_notes: list[str] = Field(default_factory=list)


class ClaimFeatureAnalysisResult(BaseModel):
    """Validated persisted Phase 5.1 feature analysis result."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = CLAIM_FEATURE_ANALYSIS_SCHEMA_VERSION
    run_id: str
    invention_id: str
    main_invention_subject_tr: str
    features: list[ClaimFeature] = Field(default_factory=list)
    analysis_notes: list[str] = Field(default_factory=list)
    validation_warnings: list[str] = Field(default_factory=list)
    execution_metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_utc_now_iso)


# ---------------------------------------------------------------------------
# Phase 5.2 — Claim Planning Models
# ---------------------------------------------------------------------------

class PlannedClaim(BaseModel):
    """Structured plan for a single claim prior to DAG construction and drafting."""

    model_config = ConfigDict(extra="forbid")

    temp_claim_id: str
    claim_type: ClaimType
    claim_subject: str
    element_ids: list[str] = Field(default_factory=list)
    selected_feature_ids: list[str] = Field(default_factory=list)
    newly_introduced_limitations: list[str] = Field(default_factory=list)
    required_inherited_feature_ids: list[str] = Field(default_factory=list)
    parent_claim_ids: list[str] = Field(default_factory=list)
    dependency_mode: DependencyMode | None = None
    alternative_embodiment_group: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    technical_justification: str
    review_required: bool = False
    review_notes: list[str] = Field(default_factory=list)

    @field_validator("temp_claim_id", "claim_subject", "technical_justification")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class ClaimPlanLLMOutput(BaseModel):
    """Strict LLM structured output for Phase 5.2 Claim Planning."""

    model_config = ConfigDict(extra="forbid")

    multi_independent_flag: bool = False
    multi_independent_reason: str | None = None
    planned_claims: list[PlannedClaim]
    planning_notes: list[str] = Field(default_factory=list)


class ClaimPlan(BaseModel):
    """Validated persisted Phase 5.2 Claim Plan."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = CLAIM_PLAN_SCHEMA_VERSION
    run_id: str
    invention_id: str
    revision_number: int = 0
    multi_independent_flag: bool = False
    multi_independent_reason: str | None = None
    planned_claims: list[PlannedClaim] = Field(default_factory=list)
    planning_notes: list[str] = Field(default_factory=list)
    execution_metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_utc_now_iso)


# ---------------------------------------------------------------------------
# Phase 5.3 — Claim Dependency Graph (DAG) Models & Deterministic Builder
# ---------------------------------------------------------------------------

class ClaimDependencyNode(BaseModel):
    """Node in the validated Claim Dependency DAG."""

    model_config = ConfigDict(extra="forbid")

    temp_claim_id: str
    claim_number: int = 0
    claim_type: ClaimType
    parent_claim_ids: list[str] = Field(default_factory=list)
    parent_claim_numbers: list[int] = Field(default_factory=list)
    dependency_mode: DependencyMode | None = None
    element_ids: list[str] = Field(default_factory=list)
    introduced_feature_ids: list[str] = Field(default_factory=list)
    required_inherited_feature_ids: list[str] = Field(default_factory=list)
    alternative_embodiment_group: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class ClaimDependencyEdge(BaseModel):
    """Directed edge representing parent -> child technical inheritance."""

    model_config = ConfigDict(extra="forbid")

    parent_claim_id: str
    child_claim_id: str
    parent_claim_number: int = 0
    child_claim_number: int = 0
    dependency_mode: DependencyMode = "single"


class DependencyValidationIssue(BaseModel):
    """Structured issue raised during deterministic DAG validation."""

    model_config = ConfigDict(extra="forbid")

    code: str
    severity: ValidationSeverity = "error"
    claim_id: str | None = None
    message: str


class ClaimDependencyGraph(BaseModel):
    """Validated DAG with stable topological ordering, numbering, and visualizations."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = CLAIM_GRAPH_SCHEMA_VERSION
    invention_id: str
    nodes: list[ClaimDependencyNode] = Field(default_factory=list)
    edges: list[ClaimDependencyEdge] = Field(default_factory=list)
    adjacency_list: dict[str, list[str]] = Field(default_factory=dict)
    id_to_number: dict[str, int] = Field(default_factory=dict)
    number_to_id: dict[int, str] = Field(default_factory=dict)
    topological_order: list[str] = Field(default_factory=list)
    alternative_groups: dict[str, list[int]] = Field(default_factory=dict)
    is_valid: bool = False
    errors: list[DependencyValidationIssue] = Field(default_factory=list)
    warnings: list[DependencyValidationIssue] = Field(default_factory=list)
    mermaid_diagram: str = ""
    graphviz_dot: str = ""


def _render_mermaid_graph(
    nodes: Sequence[ClaimDependencyNode],
    edges: Sequence[ClaimDependencyEdge],
    alt_groups: Mapping[str, list[int]],
) -> str:
    lines = ["flowchart TD"]
    node_by_id = {n.temp_claim_id: n for n in nodes}
    grouped_ids: set[str] = set()
    for g_name, nums in sorted(alt_groups.items()):
        safe_g = re.sub(r"[^A-Za-z0-9_]", "_", g_name)
        lines.append(f'    subgraph ALT_{safe_g}["Alternatif Grup: {g_name}"]')
        for n in nodes:
            if n.claim_number in nums:
                grouped_ids.add(n.temp_claim_id)
                lbl = f"İstem {n.claim_number} ({n.temp_claim_id})"
                lines.append(f'        {n.temp_claim_id}["{lbl}"]')
        lines.append("    end")
    for n in nodes:
        if n.temp_claim_id in grouped_ids:
            continue
        if n.claim_type == "independent":
            lbl = f"İstem {n.claim_number} [Bağımsız]"
            lines.append(f'    {n.temp_claim_id}[("{lbl}")]')
        else:
            lbl = f"İstem {n.claim_number} ({n.temp_claim_id})"
            lines.append(f'    {n.temp_claim_id}["{lbl}"]')
    for e in edges:
        if e.parent_claim_id not in node_by_id or e.child_claim_id not in node_by_id:
            continue
        if e.dependency_mode in {"alternative_or", "any_preceding"}:
            lines.append(f"    {e.parent_claim_id} -.->|veya| {e.child_claim_id}")
        elif e.dependency_mode == "range":
            lines.append(f"    {e.parent_claim_id} -.->|aralık| {e.child_claim_id}")
        else:
            lines.append(f"    {e.parent_claim_id} --> {e.child_claim_id}")
    return "\n".join(lines)


def _render_graphviz_dot(
    nodes: Sequence[ClaimDependencyNode],
    edges: Sequence[ClaimDependencyEdge],
    alt_groups: Mapping[str, list[int]],
) -> str:
    lines = [
        "digraph ClaimDependencies {",
        '  rankdir=TB;',
        '  graph [fontname="Arial", fontsize=10, splines=true, nodesep=0.4, ranksep=0.5];',
        '  node [shape=box, style="rounded,filled", fontname="Arial", fontsize=9];',
        '  edge [fontname="Arial", fontsize=8, color="#475569"];',
    ]
    grouped_nums: set[int] = set()
    for g_name, nums in sorted(alt_groups.items()):
        safe_g = re.sub(r"[^A-Za-z0-9_]", "_", g_name)
        lines.append(f'  subgraph cluster_{safe_g} {{')
        lines.append(f'    label="Alternatif: {g_name}"; style=dashed; color="#d97706";')
        for n in nodes:
            if n.claim_number in nums:
                grouped_nums.add(n.claim_number)
                lines.append(
                    f'    "{n.temp_claim_id}" [label="İstem {n.claim_number}\\n({n.temp_claim_id})", fillcolor="#fef3c7", color="#d97706"];'
                )
        lines.append("  }")
    for n in nodes:
        if n.claim_number in grouped_nums:
            continue
        if n.claim_type == "independent":
            lines.append(
                f'  "{n.temp_claim_id}" [label="İstem {n.claim_number}\\n[BAĞIMSIZ]", fillcolor="#dcfce7", color="#15803d", penwidth=2.0];'
            )
        else:
            lines.append(
                f'  "{n.temp_claim_id}" [label="İstem {n.claim_number}\\n({n.temp_claim_id})", fillcolor="#e0f2fe", color="#0369a1"];'
            )
    for e in edges:
        style = "dashed" if e.dependency_mode in {"alternative_or", "range", "any_preceding"} else "solid"
        lbl = ""
        if e.dependency_mode == "alternative_or":
            lbl = ' label="veya"'
        elif e.dependency_mode == "range":
            lbl = ' label="ila"'
        elif e.dependency_mode == "any_preceding":
            lbl = ' label="herhangi biri"'
        lines.append(f'  "{e.parent_claim_id}" -> "{e.child_claim_id}" [style={style}{lbl}];')
    lines.append("}")
    return "\n".join(lines)


def build_claim_dependency_graph(
    claim_plan: ClaimPlan,
    feature_analysis: ClaimFeatureAnalysisResult,
) -> ClaimDependencyGraph:
    """Deterministically build, topologically number, and validate the Claim Dependency DAG."""
    errors: list[DependencyValidationIssue] = []
    warnings: list[DependencyValidationIssue] = []

    planned_by_id: dict[str, PlannedClaim] = {}
    planner_index: dict[str, int] = {}
    for idx, pc in enumerate(claim_plan.planned_claims):
        if pc.temp_claim_id in planned_by_id:
            errors.append(
                DependencyValidationIssue(
                    code="duplicate_claim_id",
                    severity="error",
                    claim_id=pc.temp_claim_id,
                    message=f"Duplicate temp_claim_id {pc.temp_claim_id!r} in ClaimPlan.",
                )
            )
            continue
        planned_by_id[pc.temp_claim_id] = pc
        planner_index[pc.temp_claim_id] = idx

    if not planned_by_id:
        errors.append(
            DependencyValidationIssue(
                code="empty_plan",
                severity="error",
                message="ClaimPlan contains no claims.",
            )
        )
        return ClaimDependencyGraph(
            invention_id=claim_plan.invention_id,
            is_valid=False,
            errors=errors,
            warnings=warnings,
        )

    independent_ids = [cid for cid, pc in planned_by_id.items() if pc.claim_type == "independent"]
    if not independent_ids:
        errors.append(
            DependencyValidationIssue(
                code="missing_independent_claim",
                severity="error",
                message="ClaimPlan must contain at least one independent claim.",
            )
        )

    # Structural edge checks (self-refs, missing parents, parent count rules)
    adjacency: dict[str, list[str]] = {cid: [] for cid in planned_by_id}
    in_degree: dict[str, int] = {cid: 0 for cid in planned_by_id}
    valid_parents_by_id: dict[str, list[str]] = {cid: [] for cid in planned_by_id}

    for cid, pc in planned_by_id.items():
        if pc.claim_type == "independent":
            if pc.parent_claim_ids:
                errors.append(
                    DependencyValidationIssue(
                        code="independent_has_parent",
                        severity="error",
                        claim_id=cid,
                        message=f"Independent claim {cid!r} must not declare parent claims: {pc.parent_claim_ids}.",
                    )
                )
            continue

        if not pc.parent_claim_ids:
            errors.append(
                DependencyValidationIssue(
                    code="dependent_missing_parent",
                    severity="error",
                    claim_id=cid,
                    message=f"Dependent claim {cid!r} must declare at least one parent claim.",
                )
            )
            continue

        seen_p: set[str] = set()
        for pid in pc.parent_claim_ids:
            if pid == cid:
                errors.append(
                    DependencyValidationIssue(
                        code="self_reference",
                        severity="error",
                        claim_id=cid,
                        message=f"Claim {cid!r} cannot depend on itself.",
                    )
                )
                continue
            if pid not in planned_by_id:
                errors.append(
                    DependencyValidationIssue(
                        code="missing_parent",
                        severity="error",
                        claim_id=cid,
                        message=f"Claim {cid!r} references nonexistent parent {pid!r}.",
                    )
                )
                continue
            if pid in seen_p:
                continue
            seen_p.add(pid)
            valid_parents_by_id[cid].append(pid)
            adjacency[pid].append(cid)
            in_degree[cid] += 1

    # Stable topological ordering via Kahn's algorithm with deterministic priority
    # Independent claims come first in planner order; dependent claims sorted by (min_parent_num, planner_index)
    remaining_deg = dict(in_degree)
    assigned_number: dict[str, int] = {}
    topo_order: list[str] = []

    ready = [cid for cid, deg in remaining_deg.items() if deg == 0]
    while ready:
        def _sort_key(cid: str) -> tuple[int, int, int]:
            pc = planned_by_id[cid]
            is_dep = 0 if pc.claim_type == "independent" else 1
            p_nums = [assigned_number[p] for p in valid_parents_by_id[cid] if p in assigned_number]
            min_p = min(p_nums) if p_nums else 0
            return (is_dep, min_p, planner_index[cid])

        ready.sort(key=_sort_key)
        curr = ready.pop(0)
        topo_order.append(curr)
        assigned_number[curr] = len(topo_order)
        for nxt in adjacency[curr]:
            remaining_deg[nxt] -= 1
            if remaining_deg[nxt] == 0:
                ready.append(nxt)

    if len(topo_order) < len(planned_by_id):
        cycle_nodes = sorted(set(planned_by_id.keys()) - set(topo_order))
        errors.append(
            DependencyValidationIssue(
                code="circular_dependency",
                severity="error",
                claim_id=cycle_nodes[0],
                message=f"Circular dependency detected involving claims: {cycle_nodes}.",
            )
        )

    # Check future references against assigned numbers
    id_to_num = dict(assigned_number)
    num_to_id = {num: cid for cid, num in id_to_num.items()}
    for cid, parents in valid_parents_by_id.items():
        if cid not in id_to_num:
            continue
        cnum = id_to_num[cid]
        for pid in parents:
            if pid not in id_to_num:
                continue
            pnum = id_to_num[pid]
            if pnum >= cnum:
                errors.append(
                    DependencyValidationIssue(
                        code="future_claim_reference",
                        severity="error",
                        claim_id=cid,
                        message=f"Claim {cid!r} (#{cnum}) references parent {pid!r} (#{pnum}) which is not earlier.",
                    )
                )

    # Feature inheritance & alternative-embodiment compatibility (polynomial per-node sets)
    features_by_id = {f.feature_id: f for f in feature_analysis.features}
    guaranteed_features: dict[str, set[str]] = {}
    possible_features: dict[str, set[str]] = {}

    for cid in topo_order:
        pc = planned_by_id[cid]
        own_feats = set(pc.selected_feature_ids)
        parents = valid_parents_by_id[cid]
        dep_mode: DependencyMode | None = pc.dependency_mode or (
            None if pc.claim_type == "independent" else ("single" if len(parents) == 1 else "alternative_or")
        )

        if not parents:
            guaranteed_features[cid] = set(own_feats)
            possible_features[cid] = set(own_feats)
        else:
            parent_guar_sets = [guaranteed_features[p] for p in parents if p in guaranteed_features]
            parent_poss_sets = [possible_features[p] for p in parents if p in possible_features]
            if parent_guar_sets:
                if dep_mode in {"alternative_or", "range", "any_preceding"} and len(parent_guar_sets) > 1:
                    # Only features present on EVERY permitted parent path are guaranteed!
                    inherited_guar = set.intersection(*parent_guar_sets)
                else:
                    inherited_guar = set.union(*parent_guar_sets)
            else:
                inherited_guar = set()
            inherited_poss = set.union(*parent_poss_sets) if parent_poss_sets else set()

            # Check required inherited features are guaranteed on ALL permitted parent paths
            for req_fid in pc.required_inherited_feature_ids:
                if req_fid not in inherited_guar:
                    errors.append(
                        DependencyValidationIssue(
                            code="missing_inherited_feature",
                            severity="error",
                            claim_id=cid,
                            message=(
                                f"Claim {cid!r} requires inherited feature {req_fid!r}, "
                                f"which is not guaranteed on every permitted parent path ({parents})."
                            ),
                        )
                    )

            # Check feature incompatibilities across any permitted parent path
            for fid in own_feats:
                feat = features_by_id.get(fid)
                if feat is None:
                    warnings.append(
                        DependencyValidationIssue(
                            code="unknown_feature_id",
                            severity="warning",
                            claim_id=cid,
                            message=f"Claim {cid!r} references unknown feature_id {fid!r}.",
                        )
                    )
                    continue
                for inc_id in feat.incompatible_feature_ids:
                    if inc_id in inherited_poss:
                        errors.append(
                            DependencyValidationIssue(
                                code="incompatible_inherited_feature",
                                severity="error",
                                claim_id=cid,
                                message=(
                                    f"Claim {cid!r} introduces feature {fid!r} incompatible with "
                                    f"inherited feature {inc_id!r} on a parent path."
                                ),
                            )
                        )
                # Reverse incompatibility check (parent feature marks own feature incompatible)
                for p_fid in inherited_poss:
                    p_feat = features_by_id.get(p_fid)
                    if p_feat and fid in p_feat.incompatible_feature_ids:
                        errors.append(
                            DependencyValidationIssue(
                                code="incompatible_inherited_feature",
                                severity="error",
                                claim_id=cid,
                                message=(
                                    f"Claim {cid!r} introduces feature {fid!r} incompatible with "
                                    f"parent feature {p_fid!r}."
                                ),
                            )
                        )

            # Check mutually exclusive alternative embodiment chaining
            if pc.alternative_embodiment_group:
                for pid in parents:
                    p_pc = planned_by_id.get(pid)
                    if (
                        p_pc is not None
                        and p_pc.alternative_embodiment_group
                        and p_pc.alternative_embodiment_group == pc.alternative_embodiment_group
                    ):
                        errors.append(
                            DependencyValidationIssue(
                                code="contradictory_alternative_chain",
                                severity="error",
                                claim_id=cid,
                                message=(
                                    f"Claim {cid!r} (alternative group {pc.alternative_embodiment_group!r}) "
                                    f"cannot depend on sibling alternative {pid!r} in the same group."
                                ),
                            )
                        )

            guaranteed_features[cid] = inherited_guar | own_feats
            possible_features[cid] = inherited_poss | own_feats

    # Build ordered nodes, edges, and alternative groups
    nodes: list[ClaimDependencyNode] = []
    edges: list[ClaimDependencyEdge] = []
    alt_groups: dict[str, list[int]] = {}

    ordered_ids = topo_order + [cid for cid in planned_by_id if cid not in topo_order]
    for cid in ordered_ids:
        pc = planned_by_id[cid]
        cnum = id_to_num.get(cid, 0)
        p_ids = valid_parents_by_id[cid]
        p_nums = sorted(id_to_num[p] for p in p_ids if p in id_to_num)
        eff_mode: DependencyMode | None = (
            None
            if pc.claim_type == "independent"
            else (pc.dependency_mode or ("single" if len(p_nums) == 1 else "alternative_or"))
        )
        node = ClaimDependencyNode(
            temp_claim_id=cid,
            claim_number=cnum,
            claim_type=pc.claim_type,
            parent_claim_ids=p_ids,
            parent_claim_numbers=p_nums,
            dependency_mode=eff_mode,
            element_ids=list(pc.element_ids),
            introduced_feature_ids=list(pc.selected_feature_ids),
            required_inherited_feature_ids=list(pc.required_inherited_feature_ids),
            alternative_embodiment_group=pc.alternative_embodiment_group,
            evidence_ids=list(pc.evidence_ids),
        )
        nodes.append(node)
        if pc.alternative_embodiment_group and cnum > 0:
            alt_groups.setdefault(pc.alternative_embodiment_group, []).append(cnum)
        for pid in p_ids:
            edges.append(
                ClaimDependencyEdge(
                    parent_claim_id=pid,
                    child_claim_id=cid,
                    parent_claim_number=id_to_num.get(pid, 0),
                    child_claim_number=cnum,
                    dependency_mode=eff_mode or "single",
                )
            )

    for g_name in alt_groups:
        alt_groups[g_name].sort()

    mermaid = _render_mermaid_graph(nodes, edges, alt_groups)
    dot = _render_graphviz_dot(nodes, edges, alt_groups)

    return ClaimDependencyGraph(
        invention_id=claim_plan.invention_id,
        nodes=nodes,
        edges=edges,
        adjacency_list=adjacency,
        id_to_number=id_to_num,
        number_to_id=num_to_id,
        topological_order=topo_order,
        alternative_groups=alt_groups,
        is_valid=(len(errors) == 0),
        errors=errors,
        warnings=warnings,
        mermaid_diagram=mermaid,
        graphviz_dot=dot,
    )


def get_claim_descendants(graph: ClaimDependencyGraph, claim_number: int) -> list[int]:
    """Return sorted claim numbers of all transitive descendants of ``claim_number``."""
    start_id = graph.number_to_id.get(claim_number)
    if not start_id:
        return []
    visited: set[str] = set()
    queue: deque[str] = deque(graph.adjacency_list.get(start_id, []))
    while queue:
        cid = queue.popleft()
        if cid in visited:
            continue
        visited.add(cid)
        for nxt in graph.adjacency_list.get(cid, []):
            if nxt not in visited:
                queue.append(nxt)
    return sorted(graph.id_to_number[cid] for cid in visited if cid in graph.id_to_number)


# ---------------------------------------------------------------------------
# Phase 5.4 — Claim Drafting Models & Turkish Dependency Parsing
# ---------------------------------------------------------------------------

class DraftedClaimLLMItem(BaseModel):
    """Strict LLM structured output item for one drafted Turkish patent claim."""

    model_config = ConfigDict(extra="forbid")

    temp_claim_id: str
    claim_number: int
    claim_type: ClaimType
    depends_on_numbers: list[int] = Field(default_factory=list)
    dependency_mode: DependencyMode | None = None
    element_ids: list[str] = Field(default_factory=list)
    feature_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    claim_text: str
    review_required: bool = False
    review_notes: list[str] = Field(default_factory=list)

    @field_validator("temp_claim_id", "claim_text")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class ClaimDraftingLLMOutput(BaseModel):
    """Strict LLM structured output for Phase 5.4 Turkish Claim Drafting."""

    model_config = ConfigDict(extra="forbid")

    claims: list[DraftedClaimLLMItem]
    plan_revision_requested: bool = False
    plan_revision_reason: str | None = None
    drafting_notes: list[str] = Field(default_factory=list)


class DraftedClaim(BaseModel):
    """Structured final Turkish patent claim matching ARIES Phase 5 output contract."""

    model_config = ConfigDict(extra="forbid")

    temp_claim_id: str
    claim_number: int
    claim_type: ClaimType
    depends_on: list[int] = Field(default_factory=list)
    dependency_mode: DependencyMode | None = None
    element_ids: list[str] = Field(default_factory=list)
    feature_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    claim_text: str
    review_required: bool = False
    review_notes: list[str] = Field(default_factory=list)
    review_status: ClaimItemReviewStatus = "pending"
    original_claim_text: str | None = None


def render_istemler_text(claims: Sequence[DraftedClaim]) -> str:
    """Deterministically build the numbered İSTEMLER document from structured claims."""
    ordered = sorted(claims, key=lambda c: c.claim_number)
    blocks = ["İSTEMLER"]
    for c in ordered:
        text = collapse_whitespace(c.claim_text.strip())
        # Strip accidental leading claim number prefix if present
        text = re.sub(rf"^{c.claim_number}\.\s+", "", text)
        blocks.append(f"{c.claim_number}. {text}")
    return "\n\n".join(blocks) + "\n"


_APOS = r"['’]"
_ANY_PRECEDING_RE = re.compile(
    r"(?:yukar[ıi]daki|yukardaki|önceki)\s+istem(?:lerden)?\s+herhangi\s+birin(?:deki|de|e)",
    re.IGNORECASE,
)
_RANGE_DEP_RE = re.compile(
    rf"istem\s+(\d+)\s*(?:ila|[-–]|ile)\s*(?:istem\s*)?(\d+)\s*{_APOS}?\s*(?:deki|daki|teki|taki|e\s+göre|ye\s+göre|e\s+uygun|ye\s+uygun)",
    re.IGNORECASE,
)
_ALT_OR_DEP_RE = re.compile(
    rf"istem\s+(\d+(?:\s*(?:,|veya)\s*(?:istem\s*)?\d+)+)\s*{_APOS}?\s*(?:deki|daki|teki|taki|e\s+göre|ye\s+göre|e\s+uygun|ye\s+uygun)",
    re.IGNORECASE,
)
_SINGLE_DEP_RE = re.compile(
    rf"istem\s+(\d+)\s*{_APOS}?\s*(?:deki|daki|teki|taki|e\s+göre|ye\s+göre|e\s+uygun|ye\s+uygun|a\s+uygun|ya\s+uygun|deki\s+gibi)",
    re.IGNORECASE,
)
_SINGLE_E_GORE_RE = re.compile(
    rf"(\d+)\s*{_APOS}?\s*(?:e|ye|a|ya)\s+göre",
    re.IGNORECASE,
)


def parse_turkish_claim_dependencies(
    claim_text: str,
    claim_number: int,
) -> tuple[list[int], DependencyMode | None, list[str]]:
    """Deterministically parse Turkish claim dependency references from claim text."""
    text = collapse_whitespace(claim_text or "")
    matched_phrases: list[str] = []

    m_any = _ANY_PRECEDING_RE.search(text)
    if m_any:
        matched_phrases.append(m_any.group(0))
        deps = list(range(1, max(1, claim_number)))
        return deps, "any_preceding", matched_phrases

    m_range = _RANGE_DEP_RE.search(text)
    if m_range:
        start_n = int(m_range.group(1))
        end_n = int(m_range.group(2))
        lo, hi = (start_n, end_n) if start_n <= end_n else (end_n, start_n)
        matched_phrases.append(m_range.group(0))
        return list(range(lo, hi + 1)), "range", matched_phrases

    m_alt = _ALT_OR_DEP_RE.search(text)
    if m_alt:
        matched_phrases.append(m_alt.group(0))
        nums = sorted({int(x) for x in re.findall(r"\d+", m_alt.group(1))})
        return nums, "alternative_or", matched_phrases

    m_single = _SINGLE_DEP_RE.search(text)
    if m_single:
        matched_phrases.append(m_single.group(0))
        return [int(m_single.group(1))], "single", matched_phrases

    m_gore = _SINGLE_E_GORE_RE.search(text)
    if m_gore and re.search(r"istem\s+" + re.escape(m_gore.group(1)), text, re.IGNORECASE):
        matched_phrases.append(m_gore.group(0))
        return [int(m_gore.group(1))], "single", matched_phrases

    return [], None, matched_phrases


# ---------------------------------------------------------------------------
# Phase 5.5 — Claim Validation Models & Deterministic Validator
# ---------------------------------------------------------------------------

class ClaimValidationIssue(BaseModel):
    """Single deterministic or semantic validation finding."""

    model_config = ConfigDict(extra="forbid")

    check_name: str
    severity: ValidationSeverity
    claim_number: int | None = None
    source: Literal["deterministic", "semantic"] = "deterministic"
    message: str
    suggested_fix: str | None = None


class ClaimSemanticValidationLLMOutput(BaseModel):
    """Strict LLM structured output for Phase 5.5 semantic validation."""

    model_config = ConfigDict(extra="forbid")

    semantic_passed: bool
    plan_revision_needed: bool = False
    issues: list[ClaimValidationIssue] = Field(default_factory=list)
    revision_instructions: list[str] = Field(default_factory=list)
    terminology_notes: list[str] = Field(default_factory=list)


class ClaimValidationResult(BaseModel):
    """Combined deterministic + semantic validation report for a claim set."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = CLAIM_VALIDATION_SCHEMA_VERSION
    is_valid: bool
    blocks_export: bool
    validation_status: Literal["valid", "valid_with_warnings", "invalid"]
    errors: list[ClaimValidationIssue] = Field(default_factory=list)
    warnings: list[ClaimValidationIssue] = Field(default_factory=list)
    info: list[ClaimValidationIssue] = Field(default_factory=list)
    deterministic_passed: bool = True
    semantic_passed: bool | None = None
    plan_revision_needed: bool = False
    revision_instructions: list[str] = Field(default_factory=list)


_REF_IN_PARENS_RE = re.compile(r"\(([0-9]+[a-zA-Z]?|[A-Z]{1,2}'?|θ|β|α)\)")


def validate_claim_set_deterministic(
    claims: Sequence[DraftedClaim],
    graph: ClaimDependencyGraph,
    claim_input: ClaimGenerationInput,
    istemler_text: str,
    *,
    feature_analysis: ClaimFeatureAnalysisResult | None = None,
) -> ClaimValidationResult:
    """Run all 13 deterministic checks on a drafted claim set."""
    errors: list[ClaimValidationIssue] = []
    warnings: list[ClaimValidationIssue] = []
    info: list[ClaimValidationIssue] = []

    def _add(
        check_name: str,
        severity: ValidationSeverity,
        message: str,
        claim_number: int | None = None,
        suggested_fix: str | None = None,
    ) -> None:
        item = ClaimValidationIssue(
            check_name=check_name,
            severity=severity,
            claim_number=claim_number,
            source="deterministic",
            message=message,
            suggested_fix=suggested_fix,
        )
        if severity == "error":
            errors.append(item)
        elif severity == "warning":
            warnings.append(item)
        else:
            info.append(item)

    if not claims:
        _add("non_empty_claims", "error", "Claim set is empty.")
        return ClaimValidationResult(
            is_valid=False,
            blocks_export=True,
            validation_status="invalid",
            errors=errors,
            warnings=warnings,
            info=info,
            deterministic_passed=False,
        )

    # 1. Sequential numbering & 2. Unique claim IDs / numbers
    seen_ids: set[str] = set()
    seen_nums: set[int] = set()
    for c in claims:
        if c.temp_claim_id in seen_ids:
            _add("unique_claim_id", "error", f"Duplicate temp_claim_id: {c.temp_claim_id!r}.", c.claim_number)
        seen_ids.add(c.temp_claim_id)
        if c.claim_number in seen_nums:
            _add("unique_claim_number", "error", f"Duplicate claim_number: {c.claim_number}.", c.claim_number)
        seen_nums.add(c.claim_number)

    nums_sorted = sorted(c.claim_number for c in claims)
    expected_seq = list(range(1, len(claims) + 1))
    if nums_sorted != expected_seq:
        _add(
            "sequential_numbering",
            "error",
            f"Claim numbers must be sequential {expected_seq}, got {nums_sorted}.",
        )

    # 3. Valid claim types & >=1 independent claim
    ind_claims = [c for c in claims if c.claim_type == "independent"]
    if not ind_claims:
        _add("independent_claim_exists", "error", "Claim set must include at least one independent claim.")

    # 6. DAG validity
    if not graph.is_valid:
        for err in graph.errors:
            _add("dag_valid", "error", f"DAG error [{err.code}]: {err.message}")

    approved_eids = {e.element_id for e in claim_input.approved_elements}
    valid_ev_ids = {ev.evidence_id for ev in claim_input.source_evidence}
    valid_feat_ids = (
        {f.feature_id for f in feature_analysis.features}
        if feature_analysis is not None
        else None
    )
    approved_ref_nums = {
        m.reference_number
        for m in claim_input.reference_mappings
        if m.status in {"approved", "human_corrected"} and m.reference_number
    }
    has_any_approved_refs = bool(approved_ref_nums)

    node_by_id = {n.temp_claim_id: n for n in graph.nodes}
    seen_norm_texts: dict[str, int] = {}

    for c in sorted(claims, key=lambda x: x.claim_number):
        # 4 & 5. Dependency rules & 7. No future claim references
        if c.claim_type == "independent":
            if c.depends_on:
                _add(
                    "independent_no_deps",
                    "error",
                    f"Independent claim {c.claim_number} must have empty depends_on, got {c.depends_on}.",
                    c.claim_number,
                )
            if c.dependency_mode is not None:
                _add(
                    "independent_no_mode",
                    "warning",
                    f"Independent claim {c.claim_number} should have dependency_mode=None.",
                    c.claim_number,
                )
        else:
            if not c.depends_on:
                _add(
                    "dependent_requires_parent",
                    "error",
                    f"Dependent claim {c.claim_number} must reference at least one parent claim.",
                    c.claim_number,
                )
            if c.dependency_mode is None:
                _add(
                    "dependent_requires_mode",
                    "warning",
                    f"Dependent claim {c.claim_number} is missing dependency_mode.",
                    c.claim_number,
                )
            for dep in c.depends_on:
                if dep >= c.claim_number:
                    _add(
                        "no_future_reference",
                        "error",
                        f"Claim {c.claim_number} references non-preceding claim {dep}.",
                        c.claim_number,
                    )
                if dep not in seen_nums:
                    _add(
                        "valid_parent_reference",
                        "error",
                        f"Claim {c.claim_number} references nonexistent parent claim {dep}.",
                        c.claim_number,
                    )

        # Match graph node dependencies
        gnode = node_by_id.get(c.temp_claim_id)
        if gnode is not None and gnode.claim_number == c.claim_number:
            if sorted(c.depends_on) != sorted(gnode.parent_claim_numbers):
                _add(
                    "graph_dependency_match",
                    "error",
                    f"Claim {c.claim_number} depends_on {c.depends_on} does not match DAG parents {gnode.parent_claim_numbers}.",
                    c.claim_number,
                )

        # 8. Textual dependency wording vs structured metadata
        parsed_deps, parsed_mode, matched_phrases = parse_turkish_claim_dependencies(
            c.claim_text, c.claim_number
        )
        if c.claim_type == "independent":
            if parsed_deps:
                _add(
                    "text_dependency_consistency",
                    "warning",
                    f"Independent claim {c.claim_number} text contains dependency phrase(s): {matched_phrases}.",
                    c.claim_number,
                )
        else:
            if not parsed_deps:
                _add(
                    "text_dependency_consistency",
                    "error",
                    f"Dependent claim {c.claim_number} text does not contain a recognizable Turkish dependency phrase referencing {c.depends_on}.",
                    c.claim_number,
                )
            else:
                expected_deps = sorted(set(c.depends_on))
                actual_deps = sorted(set(parsed_deps))
                if parsed_mode == "any_preceding":
                    if set(expected_deps) != set(range(1, c.claim_number)):
                        _add(
                            "text_dependency_consistency",
                            "warning",
                            f"Claim {c.claim_number} uses 'yukarıdaki istemlerden herhangi birindeki gibi' while structured parents are {expected_deps}.",
                            c.claim_number,
                        )
                elif actual_deps != expected_deps:
                    _add(
                        "text_dependency_consistency",
                        "error",
                        f"Claim {c.claim_number} text references {actual_deps} ({matched_phrases}) but structured depends_on is {expected_deps}.",
                        c.claim_number,
                    )

        # 9. Reference identifier consistency (never allow invented refs)
        found_refs = set(_REF_IN_PARENS_RE.findall(c.claim_text))
        if found_refs:
            if not has_any_approved_refs:
                _add(
                    "no_invented_reference_numbers",
                    "error",
                    f"Claim {c.claim_number} contains reference identifier(s) {sorted(found_refs)} although no approved reference numbers were provided.",
                    c.claim_number,
                    suggested_fix="Remove unapproved numeric/letter reference identifiers in parentheses.",
                )
            else:
                unknown_refs = sorted(r for r in found_refs if r not in approved_ref_nums)
                if unknown_refs:
                    _add(
                        "approved_reference_numbers_only",
                        "error",
                        f"Claim {c.claim_number} contains unapproved reference identifier(s): {unknown_refs}.",
                        c.claim_number,
                    )

        # 10. Valid element_ids, feature_ids, evidence_ids
        bad_eids = [eid for eid in c.element_ids if eid not in approved_eids]
        if bad_eids:
            _add(
                "valid_element_ids",
                "error",
                f"Claim {c.claim_number} references unapproved element_id(s): {bad_eids}.",
                c.claim_number,
            )
        if valid_feat_ids is not None:
            bad_fids = [fid for fid in c.feature_ids if fid not in valid_feat_ids]
            if bad_fids:
                _add(
                    "valid_feature_ids",
                    "warning",
                    f"Claim {c.claim_number} references unknown feature_id(s): {bad_fids}.",
                    c.claim_number,
                )
        bad_evs = [ev for ev in c.evidence_ids if ev not in valid_ev_ids]
        if bad_evs:
            _add(
                "valid_evidence_ids",
                "error",
                f"Claim {c.claim_number} references invalid evidence_id(s): {bad_evs}.",
                c.claim_number,
            )

        # 11. Mandatory drafting style phrasing
        norm_text = _norm_tr(c.claim_text)
        if not norm_text:
            _add("non_empty_claim_text", "error", f"Claim {c.claim_number} text is empty.", c.claim_number)
        else:
            if claim_input.claim_style == "ile_karakterize_edilen":
                if "ile karakterize edilen" not in norm_text and "karakterize edilir" not in norm_text:
                    _add(
                        "drafting_style_template",
                        "warning",
                        f"Claim {c.claim_number} does not use default 'ile karakterize edilen' construction.",
                        c.claim_number,
                    )
            elif "olup ozelligi" not in norm_text and "olup özelliği" not in c.claim_text.lower():
                _add(
                    "drafting_style_template",
                    "warning",
                    f"Claim {c.claim_number} does not use 'olup özelliği' construction.",
                    c.claim_number,
                )

            # 13. Duplicate claims
            dup_key = re.sub(r"[^a-zçğıöşü0-9]", "", norm_text)
            if dup_key in seen_norm_texts:
                _add(
                    "duplicate_claim",
                    "error",
                    f"Claim {c.claim_number} is a duplicate of Claim {seen_norm_texts[dup_key]}.",
                    c.claim_number,
                )
            else:
                seen_norm_texts[dup_key] = c.claim_number

    # 12. Consistency between structured claims and istemler_text
    expected_istemler = render_istemler_text(claims)
    if collapse_whitespace(istemler_text) != collapse_whitespace(expected_istemler):
        _add(
            "istemler_text_consistency",
            "error",
            "istemler_text does not match the deterministically rendered structured claims.",
        )

    det_ok = len(errors) == 0
    status: Literal["valid", "valid_with_warnings", "invalid"] = (
        "invalid" if not det_ok else ("valid_with_warnings" if warnings else "valid")
    )
    if det_ok and not warnings:
        info.append(
            ClaimValidationIssue(
                check_name="deterministic_suite",
                severity="info",
                source="deterministic",
                message="All deterministic structural, dependency, reference, and template checks passed.",
            )
        )
    return ClaimValidationResult(
        is_valid=det_ok,
        blocks_export=(not det_ok),
        validation_status=status,
        errors=errors,
        warnings=warnings,
        info=info,
        deterministic_passed=det_ok,
        semantic_passed=None,
    )


# ---------------------------------------------------------------------------
# Phase 5.6 — Human Review & Final Result Models
# ---------------------------------------------------------------------------

class ClaimReviewDecision(BaseModel):
    """Expert or developer review decision on a claim or complete claim set."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = CLAIM_REVIEW_SCHEMA_VERSION
    review_id: str
    action: ClaimReviewAction
    claim_number: int | None = None
    edited_claim_text: str | None = None
    updated_depends_on: list[int] | None = None
    updated_dependency_mode: DependencyMode | None = None
    feedback: str | None = None
    reviewer_role: Literal["developer", "domain_expert"] = "developer"
    reviewed_at: str = Field(default_factory=_utc_now_iso)


class ClaimGenerationResult(BaseModel):
    """Complete structured output of Phase 5 Turkish Patent Claim Generation."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = CLAIM_GENERATION_SCHEMA_VERSION
    invention_id: str
    invention_scope_id: str
    claim_style: ClaimStyle = "ile_karakterize_edilen"
    claims: list[DraftedClaim] = Field(default_factory=list)
    dependency_graph: ClaimDependencyGraph
    validation_status: Literal["valid", "valid_with_warnings", "invalid"] = "invalid"
    validation_result: ClaimValidationResult | None = None
    review_status: ClaimLifecycleStatus = "generated_draft"
    review_decisions: list[ClaimReviewDecision] = Field(default_factory=list)
    istemler_text: str = ""
    execution_metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_utc_now_iso)
