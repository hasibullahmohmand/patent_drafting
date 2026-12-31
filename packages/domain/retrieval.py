"""Validated domain contracts for per-Unsur retrieval, selections, and Phase 4.1 inputs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator

from packages.domain.unsur import (
    ExtractedElement,
    InventionAnalysisResult,
    SourceDocument,
)

RETRIEVAL_SCHEMA_VERSION = "per_unsur_retrieval_v2"
SELECTION_SCHEMA_VERSION = "historical_tanim_selection_v2"
KNOWLEDGE_AGGREGATION_INPUT_SCHEMA_VERSION = "knowledge_aggregation_input_v1"

FORBIDDEN_KA_DOCUMENT_TYPES = frozenset(
    {
        "expert_reference",
        "final_tarifname",
        "application_as_filed",
        "evaluation_only",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TargetUnsurRef(BaseModel):
    """Stable invention-scoped reference to one approved target Unsur."""

    model_config = ConfigDict(extra="forbid")

    invention_scope_id: str = Field(..., description="Session/invention scope isolating E01 across inventions.")
    target_element_id: str = Field(..., description="Stable approved element_id from Stage 3 (e.g. E01).")
    target_element_name: str = Field(..., description="Current canonical Turkish name of the target Unsur.")

    @field_validator("invention_scope_id", "target_element_id", "target_element_name")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class HistoricalCandidateRecord(BaseModel):
    """Normalized historical element candidate with explicit target-vs-historical IDs."""

    model_config = ConfigDict(extra="allow")

    candidate_id: str
    historical_element_id: int
    historical_element_name: str
    reference_number: str = ""
    historical_patent_id: int
    historical_patent_code: str
    historical_patent_title: str | None = None
    file_name: str | None = None
    matched_definition_id: int | None = None
    definitions: list[dict[str, Any]] = Field(default_factory=list)
    definition_count: int = 0
    historical_patent_all_elements: list[str] = Field(default_factory=list)
    metadata_unavailable_fields: list[str] = Field(default_factory=list)
    retrieval_provenance: str = "unknown"
    final_rank: int | None = None
    semantic_rank: int | None = None
    bm25_rank: int | None = None
    reranked_rank: int | None = None
    semantic_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    reranker_score: float | None = None


class PerUnsurRetrievalRecord(BaseModel):
    """Independent retrieval record for a single approved target Unsur."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = RETRIEVAL_SCHEMA_VERSION
    retrieval_run_id: str
    invention_scope_id: str
    target_element_id: str
    target_element_name: str
    status: Literal["completed", "failed", "stale"] = "completed"
    error_message: str | None = None

    semantic_query_formulation: str
    lexical_query_strategy: str
    formatted_semantic_query: str = ""
    formatted_lexical_query: str = ""
    embedding_model_key: str | None = None
    embedding_model_identity: str | None = None
    query_vector_cache_key: str | None = None
    query_vector_cache_hit: bool = False
    candidate_representation: str
    lexical_representation: str
    retrieval_config: dict[str, Any] = Field(default_factory=dict)
    config_fingerprint: str

    scope_mode: str
    scope_label: str
    scope_patent_ids: list[int] | None = None
    excluded_patent_ids: list[int] = Field(default_factory=list)
    corpus_snapshot_hash: str = "unverified"
    corpus_snapshot_verified: bool = False

    semantic_ranking: list[dict[str, Any]] = Field(default_factory=list)
    bm25_ranking: list[dict[str, Any]] = Field(default_factory=list)
    rrf_ranking: list[dict[str, Any]] = Field(default_factory=list)
    reranked_ranking: list[dict[str, Any]] = Field(default_factory=list)
    final_ranking: list[dict[str, Any]] = Field(default_factory=list)

    latencies: dict[str, float | None] = Field(default_factory=dict)
    reranker_telemetry: dict[str, Any] | None = None
    cache_hit: bool = False
    cache_key: str | None = None
    cache_saved_at: str | None = None
    created_at: str = Field(default_factory=_utc_now_iso)

    is_stale: bool = False
    stale_reasons: list[str] = Field(default_factory=list)
    dependency_snapshot: dict[str, Any] = Field(default_factory=dict)


class SelectedHistoricalDefinitionRecord(BaseModel):
    """One historical Tanım explicitly selected as style/structure evidence for one target Unsur."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SELECTION_SCHEMA_VERSION
    invention_scope_id: str
    target_element_id: str
    target_element_name: str

    historical_definition_id: int
    historical_element_id: int
    historical_element_name: str
    historical_patent_id: int
    historical_patent_code: str
    historical_patent_title: str | None = None
    definition_text: str
    historical_patent_all_elements: list[str] = Field(default_factory=list)
    source_position: str | None = None
    source_rows: list[int] = Field(default_factory=list)
    source_provenance: list[dict[str, Any]] = Field(default_factory=list)

    retrieval_run_id: str | None = None
    config_fingerprint: str | None = None
    retrieval_rank: int | None = None
    retrieval_provenance: str | None = None
    scores: dict[str, float | None] = Field(default_factory=dict)

    selected_at: str = Field(default_factory=_utc_now_iso)
    selection_method: Literal["manual", "explicit_top_n"] = "manual"
    selection_dependency_snapshot: dict[str, Any] = Field(default_factory=dict)

    @field_validator("invention_scope_id", "target_element_id", "target_element_name", "definition_text")
    @classmethod
    def _non_blank_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class TargetKnowledgeAggregationInput(BaseModel):
    """Validated per-Unsur input contract for the future Phase 4.1 Knowledge Aggregation Agent."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = KNOWLEDGE_AGGREGATION_INPUT_SCHEMA_VERSION
    invention_scope_id: str
    source_patent_code: str | None = None
    invention_title: str | None = None
    retrieval_input_provenance: str | None = None
    invention_analysis: InventionAnalysisResult
    source_documents: list[SourceDocument]
    all_approved_elements: list[ExtractedElement]
    target_element: ExtractedElement
    shared_patent_retrieval_context: list[dict[str, Any]] = Field(default_factory=list)
    selected_historical_definitions: list[SelectedHistoricalDefinitionRecord] = Field(default_factory=list)
    has_selected_historical_definitions: bool = False
    excluded_patent_ids: list[int] = Field(default_factory=list)
    readiness_warnings: list[str] = Field(default_factory=list)


def assemble_knowledge_aggregation_input(
    *,
    invention_scope_id: str,
    target_element_id: str,
    invention_analysis: InventionAnalysisResult | Mapping[str, Any],
    source_documents: Sequence[SourceDocument | Mapping[str, Any]],
    all_approved_elements: Sequence[ExtractedElement | Mapping[str, Any]],
    selected_historical_definitions: Sequence[SelectedHistoricalDefinitionRecord | Mapping[str, Any]] = (),
    target_retrieval_record: PerUnsurRetrievalRecord | Mapping[str, Any] | None = None,
    shared_patent_retrieval_context: Sequence[Mapping[str, Any]] = (),
    excluded_patent_ids: Sequence[int] = (),
    source_patent_code: str | None = None,
    invention_title: str | None = None,
    retrieval_input_provenance: str | None = None,
    expected_target_dependency_snapshot: Mapping[str, Any] | None = None,
) -> TargetKnowledgeAggregationInput:
    """Assemble and validate one independent per-Unsur Knowledge Aggregation input packet.

    Raises ``ValueError`` on missing target ID, stale/failed retrieval, mismatched
    or stale historical selections, forbidden evaluation-only source documents, or
    any anti-leakage violation.
    """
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
        if doc.document_type.strip().lower() in FORBIDDEN_KA_DOCUMENT_TYPES:
            raise ValueError(
                f"Forbidden evaluation-only document_type {doc.document_type!r} "
                f"(document_id={doc.document_id!r}) cannot enter Knowledge Aggregation."
            )
        parsed_docs.append(doc)

    parsed_elements = [
        e if isinstance(e, ExtractedElement) else ExtractedElement.model_validate(e)
        for e in all_approved_elements
    ]
    matching = [e for e in parsed_elements if e.element_id == tid]
    if not matching:
        raise ValueError(
            f"target_element_id {tid!r} was not found in all_approved_elements."
        )
    if len(matching) > 1:
        raise ValueError(
            f"Duplicate target_element_id {tid!r} detected in all_approved_elements."
        )
    target_elem = matching[0]

    excl_set = {int(pid) for pid in excluded_patent_ids}
    # Validate shared patent-level context for anti-leakage.
    safe_patent_ctx: list[dict[str, Any]] = []
    for row in shared_patent_retrieval_context:
        pid = row.get("historical_patent_id", row.get("patent_id"))
        if pid is not None and int(pid) in excl_set:
            raise ValueError(
                f"Data leakage detected in shared_patent_retrieval_context: "
                f"excluded patent_id={int(pid)}."
            )
        safe_patent_ctx.append(dict(row))

    parsed_retrieval: PerUnsurRetrievalRecord | None = None
    if target_retrieval_record is not None:
        parsed_retrieval = (
            target_retrieval_record
            if isinstance(target_retrieval_record, PerUnsurRetrievalRecord)
            else PerUnsurRetrievalRecord.model_validate(target_retrieval_record)
        )
        if parsed_retrieval.invention_scope_id != scope_id:
            raise ValueError(
                f"Retrieval record invention_scope_id mismatch: "
                f"{parsed_retrieval.invention_scope_id!r} != {scope_id!r}."
            )
        if parsed_retrieval.target_element_id != tid:
            raise ValueError(
                f"Retrieval record target_element_id mismatch: "
                f"{parsed_retrieval.target_element_id!r} != {tid!r}."
            )
        if parsed_retrieval.target_element_name != target_elem.canonical_name:
            raise ValueError(
                f"Stale retrieval record for {tid!r}: retrieved name "
                f"{parsed_retrieval.target_element_name!r} != current canonical_name "
                f"{target_elem.canonical_name!r}."
            )
        if parsed_retrieval.status == "failed":
            raise ValueError(
                f"Retrieval record for {tid!r} has status='failed' "
                f"({parsed_retrieval.error_message or 'no error message'})."
            )
        if parsed_retrieval.is_stale or parsed_retrieval.status == "stale":
            raise ValueError(
                f"Retrieval record for {tid!r} is stale: "
                f"{'; '.join(parsed_retrieval.stale_reasons) or 'upstream dependency changed'}."
            )
        for cand in parsed_retrieval.final_ranking:
            cpid = cand.get("historical_patent_id", cand.get("patent_id"))
            if cpid is not None and int(cpid) in excl_set:
                raise ValueError(
                    f"Data leakage detected in target retrieval record for {tid!r}: "
                    f"excluded patent_id={int(cpid)}."
                )

    parsed_selections: list[SelectedHistoricalDefinitionRecord] = []
    for raw_sel in selected_historical_definitions:
        sel = (
            raw_sel
            if isinstance(raw_sel, SelectedHistoricalDefinitionRecord)
            else SelectedHistoricalDefinitionRecord.model_validate(raw_sel)
        )
        if sel.invention_scope_id != scope_id:
            raise ValueError(
                f"Historical selection scope mismatch for {tid!r}: "
                f"{sel.invention_scope_id!r} != {scope_id!r}."
            )
        if sel.target_element_id != tid:
            raise ValueError(
                f"Historical selection target_element_id mismatch: "
                f"expected {tid!r}, got {sel.target_element_id!r}."
            )
        if sel.target_element_name != target_elem.canonical_name:
            raise ValueError(
                f"Stale historical selection for {tid!r}: selected for name "
                f"{sel.target_element_name!r}, current canonical_name is "
                f"{target_elem.canonical_name!r}."
            )
        if sel.historical_patent_id in excl_set:
            raise ValueError(
                f"Data leakage detected in selected historical definitions for {tid!r}: "
                f"excluded historical_patent_id={sel.historical_patent_id} "
                f"(def_id={sel.historical_definition_id})."
            )
        if parsed_retrieval is not None and sel.retrieval_run_id:
            if sel.retrieval_run_id != parsed_retrieval.retrieval_run_id:
                raise ValueError(
                    f"Stale historical selection for {tid!r}: selection came from "
                    f"retrieval_run_id={sel.retrieval_run_id!r}, current is "
                    f"{parsed_retrieval.retrieval_run_id!r}."
                )
        if expected_target_dependency_snapshot is not None and sel.selection_dependency_snapshot:
            for key, expected_val in expected_target_dependency_snapshot.items():
                if key in sel.selection_dependency_snapshot and sel.selection_dependency_snapshot[key] != expected_val:
                    raise ValueError(
                        f"Stale historical selection for {tid!r}: dependency {key!r} changed "
                        f"(selected={sel.selection_dependency_snapshot[key]!r}, current={expected_val!r})."
                    )
        parsed_selections.append(sel)

    warnings: list[str] = []
    if not parsed_selections:
        warnings.append(
            f"No historical Tanım definitions selected for {tid} ({target_elem.canonical_name}). "
            "Do not fabricate or substitute another target's definitions."
        )
    if not target_elem.evidence:
        warnings.append(
            f"Target element {tid} ({target_elem.canonical_name}) has no source evidence records."
        )

    return TargetKnowledgeAggregationInput(
        invention_scope_id=scope_id,
        source_patent_code=source_patent_code,
        invention_title=invention_title,
        retrieval_input_provenance=retrieval_input_provenance,
        invention_analysis=parsed_analysis,
        source_documents=parsed_docs,
        all_approved_elements=parsed_elements,
        target_element=target_elem,
        shared_patent_retrieval_context=safe_patent_ctx,
        selected_historical_definitions=parsed_selections,
        has_selected_historical_definitions=bool(parsed_selections),
        excluded_patent_ids=sorted(excl_set),
        readiness_warnings=warnings,
    )
