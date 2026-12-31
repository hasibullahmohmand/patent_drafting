"""Pydantic v2 domain schemas and deterministic provenance validator for Phase 4.1 Knowledge Aggregation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator

from packages.domain.retrieval import TargetKnowledgeAggregationInput
from packages.rag.ingestion.validators import collapse_whitespace, normalize_turkish

KNOWLEDGE_PACKET_SCHEMA_VERSION = "knowledge_packet_v1"
KNOWLEDGE_BUNDLE_SCHEMA_VERSION = "aggregated_knowledge_bundle_v1"
KNOWLEDGE_REVIEW_SCHEMA_VERSION = "knowledge_review_v1"

SourceRefKind = Literal[
    "invention_document",
    "invention_visual",
    "historical_definition",
]
HistoricalEpistemicStatus = Literal[
    "isolated_historical_observation",
    "multi_example_historical_pattern",
]
ApplicabilityStatus = Literal[
    "confirmed_by_invention_evidence",
    "potentially_applicable_unconfirmed",
    "historical_reference_only",
    "inapplicable_or_conflicting",
    "insufficient_evidence",
]
FunctionConfirmationStatus = Literal[
    "confirmed_in_new_invention",
    "historically_observed_possible",
    "not_established_for_new_invention",
]
ModelAssessmentLevel = Literal["low", "medium", "high"]
PacketReadinessState = Literal[
    "missing_input",
    "stale_input",
    "execution_failed",
    "validation_failed",
    "generated_and_validated",
    "human_review_pending",
    "human_reviewed",
]
AggregationStrategy = Literal[
    "historical_knowledge_aggregation",
    "invention_only_control",
]
ReviewDecision = Literal[
    "approved",
    "needs_revision",
    "rejected",
]

FORBIDDEN_EVAL_DOC_MARKERS = frozenset(
    {
        "expert-ref",
        "expert_reference",
        "application_as_filed",
        "final_tarifname",
        "evaluation_only",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _norm_for_quote_match(text: str) -> str:
    return collapse_whitespace(normalize_turkish(text or "")).lower()


# ---------------------------------------------------------------------------
# Strict LLM Output Schemas (no dict[str, Any], no min_length/max_length)
# ---------------------------------------------------------------------------

class KnowledgeSourceRef(BaseModel):
    """Structured provenance reference supporting one knowledge assertion."""

    model_config = ConfigDict(extra="forbid")

    ref_id: str = Field(..., description="Unique local reference ID inside this packet (e.g. REF-1).")
    kind: SourceRefKind
    document_id: str | None = Field(default=None, description="Permitted invention document_id if kind is invention_document/invention_visual.")
    image_id: str | None = Field(default=None, description="Permitted image_id if kind is invention_visual.")
    historical_definition_id: int | None = Field(default=None, description="Selected historical definition_id if kind is historical_definition.")
    historical_patent_code: str | None = Field(default=None, description="Historical patent code (e.g. P0262) if kind is historical_definition.")
    source_location: str | None = Field(default=None, description="Section, heading, or figure location.")
    quote: str | None = Field(default=None, description="Exact supporting Turkish quote when referencing text.")
    visual_observation: str | None = Field(default=None, description="Brief factual observation for invention_visual references.")

    @field_validator("ref_id")
    @classmethod
    def _non_blank_ref_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("ref_id must not be blank.")
        return cleaned


class InventionFact(BaseModel):
    """Category 5.1: Fact explicitly supported by permitted documents of the new invention."""

    model_config = ConfigDict(extra="forbid")

    fact_id: str
    statement: str
    evidence_ref_ids: list[str]
    model_assessment: ModelAssessmentLevel = Field(
        default="medium",
        description="Qualitative model assessment (NOT a calibrated probability).",
    )


class HistoricalKnowledgeItem(BaseModel):
    """Category 5.2: Candidate historical technical knowledge from selected Tanım records."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    statement: str
    epistemic_status: HistoricalEpistemicStatus = Field(
        ...,
        description="Distinguishes isolated single-example observation from multi-example historical pattern; NOT established CGK.",
    )
    supporting_definition_ids: list[int]
    evidence_ref_ids: list[str]


class TechnicalTerminologyItem(BaseModel):
    """Category 5.3: Turkish technical and patent terminology extracted from evidence."""

    model_config = ConfigDict(extra="forbid")

    preferred_term: str
    alternative_terms: list[str] = Field(default_factory=list)
    term_category: Literal[
        "component_noun",
        "functional_expression",
        "structural_relationship",
        "abstraction_pattern",
    ]
    note: str = ""
    evidence_ref_ids: list[str] = Field(default_factory=list)


class FunctionalPattern(BaseModel):
    """Category 5.4: Functional description explicitly separating invention vs historical status."""

    model_config = ConfigDict(extra="forbid")

    pattern_id: str
    function_description: str
    confirmation_status: FunctionConfirmationStatus
    evidence_ref_ids: list[str] = Field(default_factory=list)


class StructuralPattern(BaseModel):
    """Category 5.5: Structural characteristic observed in invention or historical examples."""

    model_config = ConfigDict(extra="forbid")

    pattern_id: str
    structural_description: str
    pattern_type: Literal[
        "connection",
        "relative_positioning",
        "mechanical_interface",
        "component_relationship",
        "alternative_realization",
    ]
    confirmation_status: FunctionConfirmationStatus
    evidence_ref_ids: list[str] = Field(default_factory=list)


class DefinitionWritingPattern(BaseModel):
    """Category 5.6: How historical experts structure Tanım descriptions (never final Tanım text)."""

    model_config = ConfigDict(extra="forbid")

    pattern_id: str
    pattern_aspect: Literal[
        "component_identification",
        "functional_framing",
        "structural_framing",
        "neighboring_relationships",
        "technical_abstraction",
        "specificity_level",
    ]
    observation: str
    supporting_definition_ids: list[int] = Field(default_factory=list)


class KnowledgeApplicabilityAssessment(BaseModel):
    """Category 5.7: Applicability classification of a historical knowledge item to the new invention."""

    model_config = ConfigDict(extra="forbid")

    historical_item_id: str
    applicability_status: ApplicabilityStatus
    rationale: str
    evidence_ref_ids: list[str] = Field(default_factory=list)
    model_assessment: ModelAssessmentLevel = Field(
        default="medium",
        description="Qualitative model assessment (NOT a calibrated probability).",
    )


class NonTransferableDetail(BaseModel):
    """Category 5.8: Historical detail that MUST NOT automatically transfer to the new invention."""

    model_config = ConfigDict(extra="forbid")

    detail_id: str
    detail_description: str
    detail_type: Literal[
        "dimension",
        "material",
        "shape",
        "additional_component",
        "operating_parameter",
        "specific_mechanism",
        "other",
    ]
    reason_not_transferable: str
    historical_definition_ids: list[int] = Field(default_factory=list)


class KnowledgeUncertainty(BaseModel):
    """Category 5.9: Ambiguity, conflict, or missing information requiring evidence or human input."""

    model_config = ConfigDict(extra="forbid")

    uncertainty_id: str
    description: str
    uncertainty_type: Literal[
        "missing_evidence",
        "ambiguous_term",
        "conflicting_sources",
        "unconfirmed_historical_transfer",
        "other",
    ]
    needs_human_confirmation: bool = True
    related_ref_ids: list[str] = Field(default_factory=list)


class ElementKnowledgeLLMOutput(BaseModel):
    """Strict structured output produced by the Knowledge Aggregation LLM for one target Unsur."""

    model_config = ConfigDict(extra="forbid")

    target_element_id: str
    target_element_name: str
    source_references: list[KnowledgeSourceRef] = Field(default_factory=list)
    invention_facts: list[InventionFact] = Field(default_factory=list)
    historical_technical_knowledge: list[HistoricalKnowledgeItem] = Field(default_factory=list)
    technical_terminology: list[TechnicalTerminologyItem] = Field(default_factory=list)
    functional_patterns: list[FunctionalPattern] = Field(default_factory=list)
    structural_patterns: list[StructuralPattern] = Field(default_factory=list)
    definition_writing_patterns: list[DefinitionWritingPattern] = Field(default_factory=list)
    applicability_assessments: list[KnowledgeApplicabilityAssessment] = Field(default_factory=list)
    non_transferable_details: list[NonTransferableDetail] = Field(default_factory=list)
    uncertainties: list[KnowledgeUncertainty] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Validation, Packet, Review Annotation, and Bundle Models
# ---------------------------------------------------------------------------

class DeterministicValidationCheck(BaseModel):
    """Single deterministic provenance/schema check result."""

    model_config = ConfigDict(extra="forbid")

    check_name: str
    passed: bool
    message: str


class DeterministicValidationReport(BaseModel):
    """Deterministic provenance audit — explicitly NOT proof of semantic correctness."""

    model_config = ConfigDict(extra="forbid")

    validation_type: str = "deterministic_provenance_and_schema_check"
    semantic_correctness_disclaimer: str = (
        "Deterministic citation validation verifies structural integrity and source grounding "
        "only; it does NOT prove semantic correctness of LLM claims."
    )
    is_valid: bool
    checks: list[DeterministicValidationCheck] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    valid_evidence_ref_rate: float | None = None
    verbatim_quote_verification_rate: float | None = None
    total_refs_checked: int = 0
    valid_refs_count: int = 0
    total_quotes_checked: int = 0
    verified_quotes_count: int = 0
    duplicate_items_removed: int = 0
    cited_historical_definition_ids: list[int] = Field(default_factory=list)
    cited_document_ids: list[str] = Field(default_factory=list)
    cited_image_ids: list[str] = Field(default_factory=list)


class ElementKnowledgePacket(BaseModel):
    """Complete persisted per-Unsur Knowledge Aggregation packet (Phase 4.1)."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = KNOWLEDGE_PACKET_SCHEMA_VERSION
    packet_run_id: str
    invention_scope_id: str
    target_element_id: str
    target_element_name: str
    aggregation_strategy: AggregationStrategy = "historical_knowledge_aggregation"

    execution_status: Literal["completed", "failed"] = "completed"
    readiness_state: PacketReadinessState = "human_review_pending"
    error_message: str | None = None

    # The 9 structured knowledge categories + references
    source_references: list[KnowledgeSourceRef] = Field(default_factory=list)
    invention_facts: list[InventionFact] = Field(default_factory=list)
    historical_technical_knowledge: list[HistoricalKnowledgeItem] = Field(default_factory=list)
    technical_terminology: list[TechnicalTerminologyItem] = Field(default_factory=list)
    functional_patterns: list[FunctionalPattern] = Field(default_factory=list)
    structural_patterns: list[StructuralPattern] = Field(default_factory=list)
    definition_writing_patterns: list[DefinitionWritingPattern] = Field(default_factory=list)
    applicability_assessments: list[KnowledgeApplicabilityAssessment] = Field(default_factory=list)
    non_transferable_details: list[NonTransferableDetail] = Field(default_factory=list)
    uncertainties: list[KnowledgeUncertainty] = Field(default_factory=list)

    validation_report: DeterministicValidationReport | None = None
    input_preparation_summary: dict[str, Any] = Field(default_factory=dict)
    execution_metadata: dict[str, Any] = Field(default_factory=dict)
    dependency_snapshot: dict[str, Any] = Field(default_factory=dict)
    cache_hit: bool = False
    cache_key: str | None = None
    cache_saved_at: str | None = None
    is_stale: bool = False
    stale_reasons: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now_iso)


class KnowledgeReviewAnnotation(BaseModel):
    """Separate human review record (never mutates original LLM knowledge packet)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = KNOWLEDGE_REVIEW_SCHEMA_VERSION
    review_id: str
    invention_scope_id: str
    target_element_id: str
    packet_run_id: str
    decision: ReviewDecision
    issue_flags: list[str] = Field(default_factory=list)
    notes: str = ""
    reviewer_role: Literal["developer", "domain_expert"] = "developer"
    reviewed_at: str = Field(default_factory=_utc_now_iso)


class AggregatedKnowledgeBundle(BaseModel):
    """Deterministic bundle of per-Unsur packets keyed by stable target_element_id (zero LLM calls)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = KNOWLEDGE_BUNDLE_SCHEMA_VERSION
    invention_scope_id: str
    packets_by_target_id: dict[str, ElementKnowledgePacket] = Field(default_factory=dict)
    packet_count: int = 0
    ready_target_ids: list[str] = Field(default_factory=list)
    incomplete_or_failed_target_ids: list[str] = Field(default_factory=list)
    assembled_at: str = Field(default_factory=_utc_now_iso)


# ---------------------------------------------------------------------------
# Deterministic Provenance Validator & Bundle Builder
# ---------------------------------------------------------------------------

def _dedupe_models_by_key(items: list[Any], key_fn: Any) -> tuple[list[Any], int]:
    seen: set[str] = set()
    kept: list[Any] = []
    removed = 0
    for item in items:
        k = key_fn(item)
        if k in seen:
            removed += 1
            continue
        seen.add(k)
        kept.append(item)
    return kept, removed


def validate_knowledge_packet_output(
    output: ElementKnowledgeLLMOutput,
    ka_input: TargetKnowledgeAggregationInput,
    *,
    included_definition_ids: Sequence[int] | None = None,
) -> tuple[ElementKnowledgeLLMOutput, DeterministicValidationReport]:
    """Deterministically validate target IDs, source refs, quotes, visuals, and fact/history separation."""
    checks: list[DeterministicValidationCheck] = []
    errors: list[str] = []
    warnings: list[str] = []

    target_id = ka_input.target_element.element_id
    target_name = ka_input.target_element.canonical_name

    # 1. Target identity check
    id_ok = output.target_element_id.strip() == target_id
    name_ok = output.target_element_name.strip() == target_name
    if not id_ok:
        errors.append(
            f"Target ID mismatch: output returned {output.target_element_id!r}, expected {target_id!r}."
        )
    if not name_ok:
        errors.append(
            f"Target name mismatch: output returned {output.target_element_name!r}, expected {target_name!r}."
        )
    checks.append(
        DeterministicValidationCheck(
            check_name="target_identity",
            passed=(id_ok and name_ok),
            message="Matches target_element_id and target_element_name." if (id_ok and name_ok) else "Mismatch detected.",
        )
    )

    # Allowed sources derived strictly from ka_input
    allowed_docs = {d.document_id: d for d in ka_input.source_documents}
    allowed_doc_norm_text = {
        doc_id: _norm_for_quote_match(doc.text)
        for doc_id, doc in allowed_docs.items()
    }
    allowed_images: set[str] = set()
    for doc in ka_input.source_documents:
        for img in doc.images:
            allowed_images.add(img.image_id)
    for ev in ka_input.target_element.evidence:
        if ev.image_id:
            allowed_images.add(ev.image_id)
    for elem in ka_input.all_approved_elements:
        for ev in elem.evidence:
            if ev.image_id:
                allowed_images.add(ev.image_id)

    all_selected_def_ids = {
        int(s.historical_definition_id)
        for s in ka_input.selected_historical_definitions
    }
    allowed_def_ids = (
        set(int(x) for x in included_definition_ids)
        if included_definition_ids is not None
        else all_selected_def_ids
    )

    # 2–5 & 8. Validate every KnowledgeSourceRef
    refs_by_id: dict[str, KnowledgeSourceRef] = {}
    valid_refs = 0
    total_refs = len(output.source_references)
    total_quotes = 0
    verified_quotes = 0
    cited_def_ids: set[int] = set()
    cited_doc_ids: set[str] = set()
    cited_img_ids: set[str] = set()
    forbidden_hit = False

    for ref in output.source_references:
        refs_by_id[ref.ref_id] = ref
        ref_valid = True

        # Check forbidden evaluation-only identifiers
        raw_doc = (ref.document_id or "").strip()
        if raw_doc.lower() in FORBIDDEN_EVAL_DOC_MARKERS:
            forbidden_hit = True
            ref_valid = False
            errors.append(
                f"Forbidden evaluation-only document reference {raw_doc!r} in ref {ref.ref_id!r}."
            )

        if ref.kind == "invention_document":
            if not raw_doc or raw_doc not in allowed_docs:
                ref_valid = False
                errors.append(
                    f"Unknown or unpermitted document_id {raw_doc!r} in ref {ref.ref_id!r}."
                )
            else:
                cited_doc_ids.add(raw_doc)
                if ref.quote:
                    total_quotes += 1
                    q_norm = _norm_for_quote_match(ref.quote)
                    if q_norm and q_norm in allowed_doc_norm_text[raw_doc]:
                        verified_quotes += 1
                    else:
                        ref_valid = False
                        errors.append(
                            f"Quotation in ref {ref.ref_id!r} was not found in document {raw_doc!r} under Turkish normalization."
                        )
        elif ref.kind == "invention_visual":
            img_id = (ref.image_id or "").strip()
            if not img_id or img_id not in allowed_images:
                ref_valid = False
                errors.append(
                    f"Unknown or unpermitted image_id {img_id!r} in ref {ref.ref_id!r}."
                )
            else:
                cited_img_ids.add(img_id)
            if raw_doc and raw_doc not in allowed_docs:
                ref_valid = False
                errors.append(
                    f"Visual ref {ref.ref_id!r} cites unknown document_id {raw_doc!r}."
                )
        elif ref.kind == "historical_definition":
            did = ref.historical_definition_id
            if did is None or int(did) not in allowed_def_ids:
                ref_valid = False
                errors.append(
                    f"Invalid historical_definition_id {did!r} in ref {ref.ref_id!r}; "
                    "not present in included historical definitions for this target."
                )
            else:
                cited_def_ids.add(int(did))

        if ref_valid:
            valid_refs += 1

    checks.append(
        DeterministicValidationCheck(
            check_name="no_forbidden_eval_refs",
            passed=(not forbidden_hit),
            message="No evaluation-only identifiers cited." if not forbidden_hit else "Forbidden evaluation-only identifier found.",
        )
    )

    # Also validate historical_definition_ids cited directly inside categories
    direct_def_errors = 0
    for hk in output.historical_technical_knowledge:
        for did in hk.supporting_definition_ids:
            if int(did) not in allowed_def_ids:
                direct_def_errors += 1
                errors.append(
                    f"HistoricalKnowledgeItem {hk.item_id!r} cites invalid definition_id={did}."
                )
            else:
                cited_def_ids.add(int(did))
    for wp in output.definition_writing_patterns:
        for did in wp.supporting_definition_ids:
            if int(did) not in allowed_def_ids:
                direct_def_errors += 1
                errors.append(
                    f"DefinitionWritingPattern {wp.pattern_id!r} cites invalid definition_id={did}."
                )
            else:
                cited_def_ids.add(int(did))
    for nt in output.non_transferable_details:
        for did in nt.historical_definition_ids:
            if int(did) not in allowed_def_ids:
                direct_def_errors += 1
                errors.append(
                    f"NonTransferableDetail {nt.detail_id!r} cites invalid definition_id={did}."
                )
            else:
                cited_def_ids.add(int(did))

    checks.append(
        DeterministicValidationCheck(
            check_name="historical_definition_ids_grounded",
            passed=(direct_def_errors == 0 and all(d in allowed_def_ids for d in cited_def_ids)),
            message="All historical_definition_ids belong to this target's included selections.",
        )
    )

    # 6 & 9. Fact vs historical separation (every InventionFact must cite >=1 invention ref)
    fact_sep_ok = True
    for fact in output.invention_facts:
        if not fact.evidence_ref_ids:
            fact_sep_ok = False
            errors.append(f"InventionFact {fact.fact_id!r} is missing required evidence_ref_ids.")
            continue
        unknown = [rid for rid in fact.evidence_ref_ids if rid not in refs_by_id]
        if unknown:
            fact_sep_ok = False
            errors.append(f"InventionFact {fact.fact_id!r} references unknown ref_id(s): {unknown}.")
            continue
        has_inv_ref = any(
            refs_by_id[rid].kind in {"invention_document", "invention_visual"}
            for rid in fact.evidence_ref_ids
        )
        if not has_inv_ref:
            fact_sep_ok = False
            errors.append(
                f"InventionFact {fact.fact_id!r} cites ONLY historical definitions; "
                "historical evidence cannot establish a new-invention fact."
            )

    for fp in output.functional_patterns:
        if fp.confirmation_status == "confirmed_in_new_invention":
            has_inv = any(
                rid in refs_by_id and refs_by_id[rid].kind in {"invention_document", "invention_visual"}
                for rid in fp.evidence_ref_ids
            )
            if not has_inv:
                fact_sep_ok = False
                errors.append(
                    f"FunctionalPattern {fp.pattern_id!r} is marked confirmed_in_new_invention without invention evidence."
                )

    for sp in output.structural_patterns:
        if sp.confirmation_status == "confirmed_in_new_invention":
            has_inv = any(
                rid in refs_by_id and refs_by_id[rid].kind in {"invention_document", "invention_visual"}
                for rid in sp.evidence_ref_ids
            )
            if not has_inv:
                fact_sep_ok = False
                errors.append(
                    f"StructuralPattern {sp.pattern_id!r} is marked confirmed_in_new_invention without invention evidence."
                )

    for aa in output.applicability_assessments:
        if aa.applicability_status == "confirmed_by_invention_evidence":
            has_inv = any(
                rid in refs_by_id and refs_by_id[rid].kind in {"invention_document", "invention_visual"}
                for rid in aa.evidence_ref_ids
            )
            if not has_inv:
                fact_sep_ok = False
                errors.append(
                    f"ApplicabilityAssessment for {aa.historical_item_id!r} is marked "
                    "confirmed_by_invention_evidence without invention evidence."
                )

    checks.append(
        DeterministicValidationCheck(
            check_name="invention_vs_historical_separation",
            passed=fact_sep_ok,
            message="All confirmed invention facts/patterns cite permitted invention evidence.",
        )
    )

    # 7. Deduplicate duplicate knowledge items consistently
    dup_total = 0
    dedup_facts, r1 = _dedupe_models_by_key(output.invention_facts, lambda x: _norm_for_quote_match(x.statement))
    dedup_hist, r2 = _dedupe_models_by_key(output.historical_technical_knowledge, lambda x: _norm_for_quote_match(x.statement))
    dedup_terms, r3 = _dedupe_models_by_key(output.technical_terminology, lambda x: _norm_for_quote_match(x.preferred_term))
    dedup_funcs, r4 = _dedupe_models_by_key(output.functional_patterns, lambda x: _norm_for_quote_match(x.function_description))
    dedup_structs, r5 = _dedupe_models_by_key(output.structural_patterns, lambda x: _norm_for_quote_match(x.structural_description))
    dedup_nt, r6 = _dedupe_models_by_key(output.non_transferable_details, lambda x: _norm_for_quote_match(x.detail_description))
    dup_total = r1 + r2 + r3 + r4 + r5 + r6
    if dup_total:
        warnings.append(f"Deduplicated {dup_total} duplicate knowledge item(s) across categories.")

    cleaned_output = output.model_copy(
        update={
            "invention_facts": dedup_facts,
            "historical_technical_knowledge": dedup_hist,
            "technical_terminology": dedup_terms,
            "functional_patterns": dedup_funcs,
            "structural_patterns": dedup_structs,
            "non_transferable_details": dedup_nt,
        }
    )

    # 10. Warn if multi_example_historical_pattern cites < 2 distinct historical defs
    for hk in cleaned_output.historical_technical_knowledge:
        if hk.epistemic_status == "multi_example_historical_pattern" and len(set(hk.supporting_definition_ids)) < 2:
            warnings.append(
                f"HistoricalKnowledgeItem {hk.item_id!r} is labeled multi_example_historical_pattern "
                "but cites fewer than 2 distinct historical definition IDs."
            )

    if not allowed_def_ids and cleaned_output.historical_technical_knowledge:
        errors.append(
            "historical_technical_knowledge must be empty when no historical definitions were provided."
        )

    valid_ref_rate = round(valid_refs / total_refs, 4) if total_refs > 0 else None
    quote_rate = round(verified_quotes / total_quotes, 4) if total_quotes > 0 else None

    report = DeterministicValidationReport(
        is_valid=(len(errors) == 0),
        checks=checks,
        errors=errors,
        warnings=warnings,
        valid_evidence_ref_rate=valid_ref_rate,
        verbatim_quote_verification_rate=quote_rate,
        total_refs_checked=total_refs,
        valid_refs_count=valid_refs,
        total_quotes_checked=total_quotes,
        verified_quotes_count=verified_quotes,
        duplicate_items_removed=dup_total,
        cited_historical_definition_ids=sorted(cited_def_ids),
        cited_document_ids=sorted(cited_doc_ids),
        cited_image_ids=sorted(cited_img_ids),
    )
    return cleaned_output, report


def build_aggregated_knowledge_bundle(
    invention_scope_id: str,
    packets_by_target_id: Mapping[str, ElementKnowledgePacket | Mapping[str, Any]],
) -> AggregatedKnowledgeBundle:
    """Deterministically combine validated per-Unsur packets into a bundle (zero LLM calls)."""
    validated_map: dict[str, ElementKnowledgePacket] = {}
    ready_ids: list[str] = []
    incomplete_ids: list[str] = []

    for tid, raw in packets_by_target_id.items():
        pkt = raw if isinstance(raw, ElementKnowledgePacket) else ElementKnowledgePacket.model_validate(raw)
        if pkt.target_element_id != tid:
            raise ValueError(
                f"Bundle key {tid!r} does not match packet target_element_id {pkt.target_element_id!r}."
            )
        validated_map[tid] = pkt
        if (
            pkt.execution_status == "completed"
            and not pkt.is_stale
            and pkt.validation_report is not None
            and pkt.validation_report.is_valid
            and pkt.readiness_state in {"generated_and_validated", "human_review_pending", "human_reviewed"}
        ):
            ready_ids.append(tid)
        else:
            incomplete_ids.append(tid)

    return AggregatedKnowledgeBundle(
        invention_scope_id=invention_scope_id,
        packets_by_target_id=validated_map,
        packet_count=len(validated_map),
        ready_target_ids=sorted(ready_ids),
        incomplete_or_failed_target_ids=sorted(incomplete_ids),
    )
