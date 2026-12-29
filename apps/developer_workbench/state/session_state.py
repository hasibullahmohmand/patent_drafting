"""Typed workbench session state and stage staleness management."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from typing import Any
import uuid

from apps.developer_workbench.services.trace_recorder import ExecutionTraceRecorder

WORKFLOW_STAGES: tuple[dict[str, Any], ...] = (
    {"id": 1, "key": "document_intake", "label": "Document Intake", "implemented": True},
    {"id": 2, "key": "invention_analysis", "label": "Invention Analysis", "implemented": True},
    {"id": 3, "key": "unsur_extraction", "label": "Unsur Extraction & Review", "implemented": True},
    {"id": 6, "key": "patent_retrieval", "label": "Patent-Level Retrieval", "implemented": True},
    {"id": 7, "key": "patent_selection", "label": "Patent Selection", "implemented": True},
    {"id": 8, "key": "element_retrieval", "label": "Element-Level Retrieval", "implemented": True},
    {"id": 9, "key": "tanim_selection", "label": "Historical Tanım Selection", "implemented": True},
    {"id": 10, "key": "knowledge_aggregation", "label": "Knowledge Aggregation", "implemented": False, "stub_path": "Future Phase 4"},
    {"id": 11, "key": "tanim_generation", "label": "Tanım Generation", "implemented": False, "stub_path": "packages/agents/element_definitions.py"},
    {"id": 12, "key": "tanim_evaluation", "label": "Tanım Evaluation", "implemented": False, "stub_path": "packages/agents/critic.py"},
    {"id": 13, "key": "istem_generation", "label": "İstem Generation", "implemented": False, "stub_path": "packages/agents/claims.py"},
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_signature(payload: Any) -> str:
    """Compute a compact deterministic signature for stale-stage detection."""
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass
class WorkbenchSession:
    """In-memory serializable state spanning all 13 ARIES workflow stages."""

    session_id: str = field(default_factory=lambda: f"sess-{uuid.uuid4().hex[:8]}")
    created_at: str = field(default_factory=_utc_now_iso)
    updated_at: str = field(default_factory=_utc_now_iso)
    active_view: str = "home"  # home | workflow | reports | architecture | benchmark_lab | history | db_explorer | system_status
    active_stage: int = 1
    show_inspector: bool = True

    # Mode & input provenance
    entry_mode: str | None = None  # "new_invention" | "completed_case"
    source_patent_code: str | None = None
    invention_title: str | None = None
    retrieval_input_provenance: str | None = None  # "ai_approved_hitl" | "expert_controlled" | "manual_user"

    # Stage 1: Intake & Anti-Leakage
    intake_bundle: dict[str, Any] | None = None
    leakage_resolution: dict[str, Any] | None = None
    intake_signature: str | None = None

    # Stages 2–3: Analysis & Extraction
    extraction_config: dict[str, Any] = field(default_factory=dict)
    invention_analysis: dict[str, Any] | None = None
    invention_analysis_signature: str | None = None
    original_ai_extraction: dict[str, Any] | None = None
    extraction_metadata: dict[str, Any] | None = None
    extraction_signature: str | None = None
    langgraph_thread_id: str | None = None

    # Stages 4–5: Comparison & HITL
    expert_comparison: dict[str, Any] | None = None
    semantic_adjudication_overlay: dict[str, Any] | None = None
    review_status: str = "pending"  # pending | approved | revise_requested | cancelled
    review_feedback: str | None = None
    approved_elements: list[dict[str, Any]] = field(default_factory=list)
    approved_elements_signature: str | None = None

    # Stages 6–7: Patent-Level Retrieval & Selection
    patent_retrieval_config: dict[str, Any] = field(default_factory=dict)
    patent_retrieval_result: dict[str, Any] | None = None
    patent_retrieval_signature: str | None = None
    selected_patent_ids: list[int] = field(default_factory=list)
    selected_patents_meta: list[dict[str, Any]] = field(default_factory=list)
    selected_patents_signature: str | None = None

    # Stages 8–9: Element-Level Retrieval & Historical Tanım Selection
    element_retrieval_config: dict[str, Any] = field(default_factory=dict)
    element_retrieval_result: dict[str, Any] | None = None
    element_retrieval_signature: str | None = None
    selected_historical_definitions: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    # Metrics & trace
    available_metrics: dict[str, Any] | None = None
    cache_metadata: dict[str, Any] = field(default_factory=dict)
    trace_events: list[dict[str, Any]] = field(default_factory=list)

    def get_recorder(self) -> ExecutionTraceRecorder:
        return ExecutionTraceRecorder(self.trace_events)

    def sync_recorder(self, recorder: ExecutionTraceRecorder) -> None:
        self.trace_events = recorder.to_list()
        self.updated_at = _utc_now_iso()

    def mark_stale_flags(self) -> dict[int, bool]:
        """Compute explicit staleness flags without silently discarding prior outputs."""
        stale: dict[int, bool] = {}
        # If intake changed after analysis/extraction
        if self.invention_analysis is not None and self.invention_analysis_signature != self.intake_signature:
            stale[2] = True
        if self.original_ai_extraction is not None and self.extraction_signature and self.intake_signature:
            if not str(self.extraction_signature).startswith(str(self.intake_signature)):
                stale[3] = True
        # If approved Unsurlar changed after patent retrieval
        approved_sig = hash_signature(
            [e.get("canonical_name") or e.get("name") for e in self.approved_elements]
        ) if self.approved_elements else None
        if self.patent_retrieval_result is not None and self.patent_retrieval_signature:
            if approved_sig != self.patent_retrieval_signature:
                stale[6] = True
        # If patent retrieval changed after patent selection
        pat_res_sig = hash_signature(
            [r.get("patent_id") for r in (self.patent_retrieval_result or {}).get("final_ranking", [])]
        ) if self.patent_retrieval_result else None
        if self.selected_patent_ids and self.selected_patents_signature and pat_res_sig != self.selected_patents_signature:
            stale[7] = True
        # If approved Unsurlar changed after element retrieval
        if self.element_retrieval_result is not None and self.element_retrieval_signature:
            if approved_sig != self.element_retrieval_signature:
                stale[8] = True
        return stale

    def stage_statuses(self) -> dict[int, str]:
        """Return status code per stage: done | stale | planned | empty."""
        stale = self.mark_stale_flags()
        statuses: dict[int, str] = {}
        has_data = {
            1: bool(self.intake_bundle),
            2: bool(self.invention_analysis),
            3: bool(self.original_ai_extraction),
            6: bool(self.patent_retrieval_result),
            7: bool(self.selected_patent_ids),
            8: bool(self.element_retrieval_result),
            9: bool(any(self.selected_historical_definitions.values())),
        }
        for spec in WORKFLOW_STAGES:
            sid = int(spec["id"])
            if not spec["implemented"]:
                statuses[sid] = "planned"
            elif stale.get(sid):
                statuses[sid] = "stale"
            elif has_data.get(sid):
                statuses[sid] = "done"
            else:
                statuses[sid] = "empty"
        return statuses

    def approved_element_names(self) -> list[str]:
        return [
            str(e.get("canonical_name") or e.get("name") or "").strip()
            for e in self.approved_elements
            if str(e.get("canonical_name") or e.get("name") or "").strip()
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "entry_mode": self.entry_mode,
            "source_patent_code": self.source_patent_code,
            "invention_title": self.invention_title,
            "retrieval_input_provenance": self.retrieval_input_provenance,
            "intake_bundle": self.intake_bundle,
            "leakage_resolution": self.leakage_resolution,
            "intake_signature": self.intake_signature,
            "extraction_config": self.extraction_config,
            "invention_analysis": self.invention_analysis,
            "invention_analysis_signature": self.invention_analysis_signature,
            "original_ai_extraction": self.original_ai_extraction,
            "extraction_metadata": self.extraction_metadata,
            "extraction_signature": self.extraction_signature,
            "expert_comparison": self.expert_comparison,
            "semantic_adjudication_overlay": self.semantic_adjudication_overlay,
            "review_status": self.review_status,
            "review_feedback": self.review_feedback,
            "approved_elements": self.approved_elements,
            "approved_elements_signature": self.approved_elements_signature,
            "patent_retrieval_config": self.patent_retrieval_config,
            "patent_retrieval_result": self.patent_retrieval_result,
            "patent_retrieval_signature": self.patent_retrieval_signature,
            "selected_patent_ids": self.selected_patent_ids,
            "selected_patents_meta": self.selected_patents_meta,
            "selected_patents_signature": self.selected_patents_signature,
            "element_retrieval_config": self.element_retrieval_config,
            "element_retrieval_result": self.element_retrieval_result,
            "element_retrieval_signature": self.element_retrieval_signature,
            "selected_historical_definitions": self.selected_historical_definitions,
            "available_metrics": self.available_metrics,
            "cache_metadata": self.cache_metadata,
            "trace_events": self.trace_events,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkbenchSession":
        return cls(
            session_id=str(data.get("session_id") or f"sess-{uuid.uuid4().hex[:8]}"),
            created_at=str(data.get("created_at") or _utc_now_iso()),
            updated_at=str(data.get("updated_at") or _utc_now_iso()),
            entry_mode=data.get("entry_mode"),
            source_patent_code=data.get("source_patent_code"),
            invention_title=data.get("invention_title"),
            retrieval_input_provenance=data.get("retrieval_input_provenance"),
            intake_bundle=data.get("intake_bundle"),
            leakage_resolution=data.get("leakage_resolution"),
            intake_signature=data.get("intake_signature"),
            extraction_config=dict(data.get("extraction_config") or {}),
            invention_analysis=data.get("invention_analysis"),
            invention_analysis_signature=data.get("invention_analysis_signature"),
            original_ai_extraction=data.get("original_ai_extraction"),
            extraction_metadata=data.get("extraction_metadata"),
            extraction_signature=data.get("extraction_signature"),
            expert_comparison=data.get("expert_comparison"),
            semantic_adjudication_overlay=data.get("semantic_adjudication_overlay"),
            review_status=str(data.get("review_status") or "pending"),
            review_feedback=data.get("review_feedback"),
            approved_elements=list(data.get("approved_elements") or []),
            approved_elements_signature=data.get("approved_elements_signature"),
            patent_retrieval_config=dict(data.get("patent_retrieval_config") or {}),
            patent_retrieval_result=data.get("patent_retrieval_result"),
            patent_retrieval_signature=data.get("patent_retrieval_signature"),
            selected_patent_ids=[int(x) for x in (data.get("selected_patent_ids") or [])],
            selected_patents_meta=list(data.get("selected_patents_meta") or []),
            selected_patents_signature=data.get("selected_patents_signature"),
            element_retrieval_config=dict(data.get("element_retrieval_config") or {}),
            element_retrieval_result=data.get("element_retrieval_result"),
            element_retrieval_signature=data.get("element_retrieval_signature"),
            selected_historical_definitions=dict(data.get("selected_historical_definitions") or {}),
            available_metrics=data.get("available_metrics"),
            cache_metadata=dict(data.get("cache_metadata") or {}),
            trace_events=list(data.get("trace_events") or []),
        )
