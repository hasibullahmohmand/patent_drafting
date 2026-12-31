"""Typed workbench session state and per-Unsur dependency / staleness management."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Mapping
import uuid

from apps.developer_workbench.services.trace_recorder import ExecutionTraceRecorder
from packages.domain.retrieval import RETRIEVAL_SCHEMA_VERSION, TargetUnsurRef

WORKFLOW_SESSION_SCHEMA_VERSION = "workbench_session_v2"

WORKFLOW_STAGES: tuple[dict[str, Any], ...] = (
    {"id": 1, "key": "document_intake", "label": "Document Intake", "implemented": True},
    {"id": 2, "key": "invention_analysis", "label": "Invention Analysis", "implemented": True},
    {"id": 3, "key": "unsur_extraction", "label": "Unsur Extraction & Review", "implemented": True},
    {"id": 6, "key": "patent_retrieval", "label": "Patent-Level Retrieval", "implemented": True},
    {"id": 7, "key": "patent_selection", "label": "Patent Selection", "implemented": True},
    {"id": 8, "key": "element_retrieval", "label": "Element-Level Retrieval", "implemented": True},
    {"id": 9, "key": "tanim_selection", "label": "Historical Tanım Selection", "implemented": True},
    {"id": 10, "key": "knowledge_aggregation", "label": "Knowledge Aggregation (Optional / Research)", "implemented": True},
    {"id": 11, "key": "tanim_generation", "label": "Tanım Generation", "implemented": True},
    {"id": 12, "key": "tanim_evaluation", "label": "Tanım Evaluation", "implemented": False, "stub_path": "packages/agents/critic.py"},
    {"id": 13, "key": "istem_generation", "label": "İstem Generation", "implemented": True},
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_signature(payload: Any) -> str:
    """Compute a compact deterministic signature for stale-stage detection."""
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass
class WorkbenchSession:
    """In-memory serializable state spanning all ARIES workflow stages."""

    session_id: str = field(default_factory=lambda: f"sess-{uuid.uuid4().hex[:8]}")
    schema_version: str = WORKFLOW_SESSION_SCHEMA_VERSION
    created_at: str = field(default_factory=_utc_now_iso)
    updated_at: str = field(default_factory=_utc_now_iso)
    active_view: str = "home"  # home | workflow | reports | architecture | benchmark_lab | history | db_explorer | system_status
    active_stage: int = 1
    show_inspector: bool = False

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

    # Stages 8–9: Element-Level Retrieval & Historical Tanım Selection (v2 stable-ID keyed)
    element_retrieval_config: dict[str, Any] = field(default_factory=dict)
    element_retrieval_result: dict[str, Any] | None = None
    element_retrieval_signature: str | None = None
    element_retrieval_results_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    selected_historical_definitions: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    selected_historical_definitions_by_id: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    # Quarantined legacy v1 name-keyed records that could not be unambiguously migrated
    legacy_unmigrated_element_results: dict[str, Any] = field(default_factory=dict)
    legacy_unmigrated_selections: dict[str, Any] = field(default_factory=dict)

    # Stage 10: Phase 4.1 Knowledge Aggregation (per-Unsur packets + preserved history + separate reviews)
    knowledge_aggregation_config: dict[str, Any] = field(default_factory=dict)
    knowledge_packets_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    knowledge_packet_history_by_id: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    knowledge_review_annotations_by_id: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    # Stage 11: Phase 4.3 Two-Branch Tanım Generation (per-Unsur independent branches + approvals)
    tanim_generation_config: dict[str, Any] = field(default_factory=dict)
    unsur_reference_mappings_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    historical_general_definitions_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    historical_general_definition_history_by_id: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    case_specific_adaptations_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    case_specific_adaptation_history_by_id: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    generated_tanims_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    generated_tanim_history_by_id: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    tanim_review_decisions_by_id: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    approved_tanims_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    approved_tanim_history_by_id: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    # Stage 13: Phase 5 Evidence-Grounded Turkish Patent Claim Generation (İstemler)
    claim_generation_config: dict[str, Any] = field(default_factory=dict)
    claim_input_snapshot: dict[str, Any] | None = None
    claim_feature_analysis: dict[str, Any] | None = None
    claim_plan: dict[str, Any] | None = None
    claim_dependency_graph: dict[str, Any] | None = None
    claim_generation_result: dict[str, Any] | None = None
    claim_validation_result: dict[str, Any] | None = None
    claim_review_decisions: list[dict[str, Any]] = field(default_factory=list)
    claim_generation_signature: str | None = None
    approved_claim_set: dict[str, Any] | None = None

    # Immutable extraction attempts, semantic evaluation & Phase 4.5 automated workflow
    active_extraction_attempt_id: str | None = None
    extraction_attempt_ids: list[str] = field(default_factory=list)
    active_semantic_evaluation: dict[str, Any] | None = None
    automated_workflow_state: dict[str, Any] | None = None

    # Metrics & trace
    available_metrics: dict[str, Any] | None = None
    cache_metadata: dict[str, Any] = field(default_factory=dict)
    trace_events: list[dict[str, Any]] = field(default_factory=list)

    def get_recorder(self) -> ExecutionTraceRecorder:
        return ExecutionTraceRecorder(self.trace_events)

    def sync_recorder(self, recorder: ExecutionTraceRecorder) -> None:
        self.trace_events = recorder.to_list()
        self.updated_at = _utc_now_iso()

    def approved_element_refs(self) -> list[TargetUnsurRef]:
        """Return stable invention-scoped ``TargetUnsurRef`` entries preserving duplicate names."""
        refs: list[TargetUnsurRef] = []
        seen_ids: set[str] = set()
        for idx, e in enumerate(self.approved_elements, start=1):
            name = str(e.get("canonical_name") or e.get("name") or "").strip()
            if not name:
                continue
            eid = str(e.get("element_id") or f"UNASSIGNED-{idx:02d}").strip()
            if eid in seen_ids:
                continue
            seen_ids.add(eid)
            refs.append(
                TargetUnsurRef(
                    invention_scope_id=self.session_id,
                    target_element_id=eid,
                    target_element_name=name,
                )
            )
        return refs

    def approved_element_names(self) -> list[str]:
        return [
            str(e.get("canonical_name") or e.get("name") or "").strip()
            for e in self.approved_elements
            if str(e.get("canonical_name") or e.get("name") or "").strip()
        ]

    def merge_element_retrieval_results(
        self,
        new_records_by_id: Mapping[str, Mapping[str, Any]],
        *,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        """Incrementally merge per-Unsur retrieval records without overwriting other targets."""
        for tid, rec in new_records_by_id.items():
            self.element_retrieval_results_by_id[str(tid)] = dict(rec)
        if config is not None:
            self.element_retrieval_config = dict(config)
        self.element_retrieval_result = {
            "schema_version": RETRIEVAL_SCHEMA_VERSION,
            "scope": "element",
            "invention_scope_id": self.session_id,
            "per_element_by_id": dict(self.element_retrieval_results_by_id),
            "per_element": dict(self.element_retrieval_results_by_id),
            "target_order": list(self.element_retrieval_results_by_id.keys()),
        }
        self.element_retrieval_signature = hash_signature(
            [(r.target_element_id, r.target_element_name) for r in self.approved_element_refs()]
        )
        self.updated_at = _utc_now_iso()

    def set_target_selections(
        self,
        target_element_id: str,
        records: list[dict[str, Any]],
    ) -> None:
        """Persist selected historical definitions under stable ``target_element_id``."""
        tid = str(target_element_id).strip()
        self.selected_historical_definitions_by_id[tid] = [dict(r) for r in records]
        # Keep mirror keyed by target_element_id for safe downstream access.
        self.selected_historical_definitions[tid] = [dict(r) for r in records]
        self.updated_at = _utc_now_iso()

    def merge_knowledge_packets(
        self,
        new_packets_by_id: Mapping[str, Mapping[str, Any]],
        *,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        """Merge newly produced per-Unsur packets while preserving prior packets in history."""
        for tid, pkt in new_packets_by_id.items():
            key = str(tid)
            existing = self.knowledge_packets_by_id.get(key)
            if existing is not None and existing.get("packet_run_id") != pkt.get("packet_run_id"):
                self.knowledge_packet_history_by_id.setdefault(key, []).append(dict(existing))
            self.knowledge_packets_by_id[key] = dict(pkt)
        if config is not None:
            self.knowledge_aggregation_config = dict(config)
        self.updated_at = _utc_now_iso()

    def get_reference_mappings(self) -> list[dict[str, Any]]:
        """Return reference mappings synced with approved elements (never inferring E04 -> '4')."""
        from packages.domain.tanim import build_initial_reference_mappings

        existing = list(self.unsur_reference_mappings_by_id.values())
        synced = build_initial_reference_mappings(self.approved_elements, existing)
        self.unsur_reference_mappings_by_id = {m.element_id: m.model_dump() for m in synced}
        return [m.model_dump() for m in synced]

    def set_reference_mappings(self, mappings: list[dict[str, Any]]) -> list[str]:
        """Update approved reference mappings and flag any impacted approved Tanımlar for renewed review."""
        old_by_id = dict(self.unsur_reference_mappings_by_id)
        changed_ids: set[str] = set()
        new_by_id: dict[str, dict[str, Any]] = {}
        for m in mappings:
            eid = str(m.get("element_id") or "").strip()
            if not eid:
                continue
            new_by_id[eid] = dict(m)
            old_m = old_by_id.get(eid) or {}
            if (
                old_m.get("reference_number") != m.get("reference_number")
                or old_m.get("status") != m.get("status")
            ):
                changed_ids.add(eid)
        self.unsur_reference_mappings_by_id = new_by_id

        flagged_approved: list[str] = []
        if changed_ids:
            for tid, approved in list(self.approved_tanims_by_id.items()):
                snap_ids = {
                    str(x.get("element_id"))
                    for x in (approved.get("reference_mapping_snapshot") or [])
                }
                orig_tmpl = str(approved.get("original_synthesized_tanim_with_ids") or "")
                touched = [eid for eid in changed_ids if eid == tid or f"[{eid}]" in orig_tmpl or eid in snap_ids]
                if touched:
                    approved["needs_renewed_review"] = True
                    approved["renewed_review_reason"] = (
                        f"Reference mapping changed for: {', '.join(sorted(touched))}"
                    )
                    self.approved_tanims_by_id[tid] = approved
                    flagged_approved.append(tid)
        self.updated_at = _utc_now_iso()
        return sorted(flagged_approved)

    def merge_historical_general_definition(
        self,
        target_element_id: str,
        output_dict: Mapping[str, Any],
    ) -> None:
        key = str(target_element_id)
        existing = self.historical_general_definitions_by_id.get(key)
        if existing is not None and existing.get("branch_run_id") != output_dict.get("branch_run_id"):
            self.historical_general_definition_history_by_id.setdefault(key, []).append(dict(existing))
        self.historical_general_definitions_by_id[key] = dict(output_dict)
        self.updated_at = _utc_now_iso()

    def merge_case_specific_adaptation(
        self,
        target_element_id: str,
        output_dict: Mapping[str, Any],
    ) -> None:
        key = str(target_element_id)
        existing = self.case_specific_adaptations_by_id.get(key)
        if existing is not None and existing.get("branch_run_id") != output_dict.get("branch_run_id"):
            self.case_specific_adaptation_history_by_id.setdefault(key, []).append(dict(existing))
        self.case_specific_adaptations_by_id[key] = dict(output_dict)
        self.updated_at = _utc_now_iso()

    def merge_generated_tanim(
        self,
        target_element_id: str,
        record_dict: Mapping[str, Any],
        *,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        """Merge newly generated Tanım without EVER overwriting an explicitly approved Tanım."""
        key = str(target_element_id)
        existing = self.generated_tanims_by_id.get(key)
        if existing is not None and existing.get("tanim_run_id") != record_dict.get("tanim_run_id"):
            self.generated_tanim_history_by_id.setdefault(key, []).append(dict(existing))
        self.generated_tanims_by_id[key] = dict(record_dict)
        if config is not None:
            self.tanim_generation_config = dict(config)
        self.updated_at = _utc_now_iso()

    def record_tanim_review(
        self,
        target_element_id: str,
        decision_dict: Mapping[str, Any],
        approved_dict: Mapping[str, Any] | None = None,
    ) -> None:
        key = str(target_element_id)
        self.tanim_review_decisions_by_id.setdefault(key, []).append(dict(decision_dict))
        if approved_dict is not None:
            prev_app = self.approved_tanims_by_id.get(key)
            if prev_app is not None and prev_app.get("review_decision_id") != approved_dict.get("review_decision_id"):
                self.approved_tanim_history_by_id.setdefault(key, []).append(dict(prev_app))
            self.approved_tanims_by_id[key] = dict(approved_dict)
        rec = self.generated_tanims_by_id.get(key)
        if rec is not None and rec.get("tanim_run_id") == decision_dict.get("tanim_run_id"):
            action = decision_dict.get("action")
            status_map = {
                "approve": "approved",
                "edit_and_approve": "approved_edited",
                "revise": "revise_requested",
                "reject": "rejected",
            }
            if action in status_map:
                rec = {**rec, "human_review_status": status_map[action]}
                self.generated_tanims_by_id[key] = rec
        self.updated_at = _utc_now_iso()

    def compute_per_element_tanim_status(self) -> dict[str, dict[str, Any]]:
        """Compute independent branch-level readiness and staleness for Stage 11."""
        refs = self.approved_element_refs()
        ref_maps = self.get_reference_mappings()
        ref_by_id = {str(m["element_id"]): m for m in ref_maps}
        all_names_hash = hash_signature(sorted(set(r.target_element_name for r in refs)))
        raw_docs = (self.intake_bundle or {}).get("source_documents") or []
        ia_hash = hash_signature(self.invention_analysis) if self.invention_analysis else None
        docs_hash = hash_signature(
            [
                (d.get("document_id"), d.get("document_type"), hash_signature(d.get("text") or ""), [i.get("image_id") for i in (d.get("images") or [])])
                for d in raw_docs
            ]
        )

        status_map: dict[str, dict[str, Any]] = {}
        for ref in refs:
            tid = ref.target_element_id
            tname = ref.target_element_name
            rmap = ref_by_id.get(tid) or {}
            sels = list(self.selected_historical_definitions_by_id.get(tid) or [])
            gd = self.historical_general_definitions_by_id.get(tid)
            csa = self.case_specific_adaptations_by_id.get(tid)
            gen = self.generated_tanims_by_id.get(tid)
            app = self.approved_tanims_by_id.get(tid)

            cur_sels_hash = hash_signature(
                [
                    (
                        s.get("historical_definition_id", s.get("definition_id")),
                        s.get("historical_patent_id", s.get("patent_id")),
                        s.get("definition_text", s.get("definition")),
                        s.get("retrieval_run_id"),
                    )
                    for s in sels
                ]
            )

            # Branch A staleness (depends ONLY on target + terminology + historical selections)
            gd_stale_reasons: list[str] = []
            if gd is not None and gd.get("execution_status") == "completed":
                dep_a = gd.get("dependency_snapshot") or {}
                if gd.get("target_element_name") != tname:
                    gd_stale_reasons.append(f"Target renamed to {tname!r}.")
                if dep_a.get("selected_historical_definitions_hash") and dep_a["selected_historical_definitions_hash"] != cur_sels_hash:
                    gd_stale_reasons.append("Selected historical Tanımlar changed.")
                if dep_a.get("approved_terminology_hash") and dep_a["approved_terminology_hash"] != all_names_hash:
                    gd_stale_reasons.append("Approved terminology list changed.")

            # Branch B staleness (depends ONLY on target + BBF text/images + analysis; NOT history or ref numbers!)
            csa_stale_reasons: list[str] = []
            if csa is not None and csa.get("execution_status") == "completed":
                dep_b = csa.get("dependency_snapshot") or {}
                if csa.get("target_element_name") != tname:
                    csa_stale_reasons.append(f"Target renamed to {tname!r}.")
                if dep_b.get("invention_analysis_hash") and dep_b["invention_analysis_hash"] != ia_hash:
                    csa_stale_reasons.append("Invention Analysis changed.")

            # Synthesis staleness (depends on effective Branch A/B run IDs & branch staleness)
            gen_stale_reasons: list[str] = []
            if gen is not None and gen.get("execution_status") == "completed":
                dep_s = gen.get("dependency_snapshot") or {}
                if gd is not None and dep_s.get("general_definition_branch_run_id") and dep_s["general_definition_branch_run_id"] != gd.get("branch_run_id"):
                    gen_stale_reasons.append("Branch A (General Definition) updated.")
                if csa is not None and dep_s.get("case_specific_branch_run_id") and dep_s["case_specific_branch_run_id"] != csa.get("branch_run_id"):
                    gen_stale_reasons.append("Branch B (Case-Specific Adaptation) updated.")
                if gd_stale_reasons:
                    gen_stale_reasons.append("Branch A (General Definition) is stale.")
                if csa_stale_reasons:
                    gen_stale_reasons.append("Branch B (Case-Specific Adaptation) is stale.")

            ref_disp = (
                f"[{rmap['reference_number']}]"
                if rmap.get("status") in {"approved", "human_corrected"} and rmap.get("reference_number")
                else f"[{tid}] (unresolved)"
            )
            review_state = (
                "needs_renewed_review"
                if (app and app.get("needs_renewed_review"))
                else (
                    str(gen.get("human_review_status"))
                    if gen
                    else ("approved" if app else "pending")
                )
            )
            status_map[tid] = {
                "target_element_id": tid,
                "target_element_name": tname,
                "reference_display": ref_disp,
                "selected_history_count": len(sels),
                "history_ready": len(sels) > 0,
                "general_def_status": (
                    "stale" if gd_stale_reasons else (str(gd.get("execution_status")) if gd else "not_run")
                ),
                "general_def_cache_hit": bool(gd.get("cache_hit")) if gd else False,
                "general_def_stale_reasons": gd_stale_reasons,
                "case_specific_status": (
                    "stale" if csa_stale_reasons else (str(csa.get("execution_status")) if csa else "not_run")
                ),
                "case_specific_cache_hit": bool(csa.get("cache_hit")) if csa else False,
                "case_specific_stale_reasons": csa_stale_reasons,
                "final_tanim_status": (
                    "stale" if gen_stale_reasons else (str(gen.get("execution_status")) if gen else "not_run")
                ),
                "final_tanim_cache_hit": bool(gen.get("cache_hit")) if gen else False,
                "final_tanim_stale_reasons": gen_stale_reasons,
                "validation_status": str(gen.get("validation_status")) if gen else "—",
                "human_review_status": review_state,
                "has_approved_tanim": bool(app),
                "is_stale": bool(gd_stale_reasons or csa_stale_reasons or gen_stale_reasons),
            }
        return status_map

    def compute_per_element_ka_status(self) -> dict[str, dict[str, Any]]:
        """Compute exact per-Unsur Knowledge Aggregation readiness & staleness."""
        refs = self.approved_element_refs()
        ia_hash = hash_signature(self.invention_analysis) if self.invention_analysis else None
        all_elems_hash = hash_signature(
            [
                (e.get("element_id"), e.get("canonical_name"), e.get("parent_element_id"), e.get("element_type"))
                for e in self.approved_elements
            ]
        )
        raw_docs = (self.intake_bundle or {}).get("source_documents") or []
        docs_hash = hash_signature(
            [
                (d.get("document_id"), d.get("document_type"), d.get("text"), [i.get("image_id") for i in (d.get("images") or [])])
                for d in raw_docs
            ]
        )
        status_map: dict[str, dict[str, Any]] = {}
        for ref in refs:
            tid = ref.target_element_id
            tname = ref.target_element_name
            pkt = self.knowledge_packets_by_id.get(tid)
            sels = list(self.selected_historical_definitions_by_id.get(tid) or [])
            reviews = list(self.knowledge_review_annotations_by_id.get(tid) or [])
            cur_sels_hash = hash_signature(
                [
                    (
                        s.get("historical_definition_id", s.get("definition_id")),
                        s.get("historical_patent_id", s.get("patent_id")),
                        s.get("definition_text", s.get("definition")),
                        s.get("retrieval_run_id"),
                    )
                    for s in sels
                ]
            )
            stale_reasons: list[str] = []
            if pkt is None:
                status_map[tid] = {
                    "target_element_id": tid,
                    "target_element_name": tname,
                    "selected_count": len(sels),
                    "has_packet": False,
                    "readiness_state": "missing_input" if not sels else "human_review_pending",
                    "execution_status": "not_run",
                    "is_stale": False,
                    "stale_reasons": [],
                    "reviewed": bool(reviews),
                }
                continue

            dep = pkt.get("dependency_snapshot") or {}
            if pkt.get("execution_status") == "completed":
                if pkt.get("target_element_name") != tname:
                    stale_reasons.append(f"Target renamed to {tname!r}.")
                if dep.get("shared_invention_analysis_hash") and dep["shared_invention_analysis_hash"] != ia_hash:
                    stale_reasons.append("Shared Invention Analysis changed.")
                if dep.get("all_approved_elements_hash") and dep["all_approved_elements_hash"] != all_elems_hash:
                    stale_reasons.append("Approved Unsur list or hierarchy changed.")
                if dep.get("source_documents_hash") and dep["source_documents_hash"] != docs_hash:
                    stale_reasons.append("Permitted source documents changed.")
                if dep.get("selected_historical_definitions_hash") and dep["selected_historical_definitions_hash"] != cur_sels_hash:
                    stale_reasons.append("Selected historical Tanımlar changed for this target.")

            is_stale = bool(stale_reasons)
            pkt_run_id = pkt.get("packet_run_id")
            matching_reviews = [r for r in reviews if r.get("packet_run_id") == pkt_run_id]
            if is_stale:
                readiness = "stale_input"
            elif matching_reviews:
                readiness = "human_reviewed"
            else:
                readiness = str(pkt.get("readiness_state") or "human_review_pending")

            status_map[tid] = {
                "target_element_id": tid,
                "target_element_name": tname,
                "selected_count": len(sels),
                "has_packet": True,
                "packet_run_id": pkt_run_id,
                "readiness_state": readiness,
                "execution_status": pkt.get("execution_status"),
                "validation_valid": bool((pkt.get("validation_report") or {}).get("is_valid", False)),
                "cache_hit": bool(pkt.get("cache_hit")),
                "is_stale": is_stale,
                "stale_reasons": stale_reasons,
                "reviewed": bool(matching_reviews),
                "latest_review_decision": matching_reviews[-1].get("decision") if matching_reviews else None,
            }
        return status_map

    def _effective_excluded_ids(self) -> list[int]:
        raw = (self.leakage_resolution or {}).get("excluded_db_patent_ids") or []
        return sorted(int(x) for x in raw)

    def _current_scope_for_mode(self, scope_mode: str, top_n_patents: int = 10) -> list[int] | None:
        excl_set = set(self._effective_excluded_ids())
        stage6_ranking = (self.patent_retrieval_result or {}).get("final_ranking") or []
        if scope_mode == "entire_corpus":
            return None
        if scope_mode == "top_n_patents":
            ids = [
                int(r["patent_id"])
                for r in stage6_ranking[: max(1, int(top_n_patents))]
                if r.get("patent_id") is not None and int(r["patent_id"]) not in excl_set
            ]
            return list(dict.fromkeys(ids))
        if scope_mode == "all_retrieved_patents":
            ids = [
                int(r["patent_id"])
                for r in stage6_ranking
                if r.get("patent_id") is not None and int(r["patent_id"]) not in excl_set
            ]
            return list(dict.fromkeys(ids))
        if scope_mode == "manual_patents":
            return [int(x) for x in dict.fromkeys(self.selected_patent_ids) if int(x) not in excl_set]
        return None

    def compute_per_element_dependency_status(self) -> dict[str, dict[str, Any]]:
        """Evaluate exact staleness, readiness, and KA-packet signature for every approved Unsur."""
        refs = self.approved_element_refs()
        all_names = [r.target_element_name for r in refs]
        all_elems_hash = hash_signature({"elems": list(dict.fromkeys(all_names))})
        excl_ids = self._effective_excluded_ids()
        status_map: dict[str, dict[str, Any]] = {}

        for ref in refs:
            tid = ref.target_element_id
            tname = ref.target_element_name
            rec = self.element_retrieval_results_by_id.get(tid)
            sels = list(self.selected_historical_definitions_by_id.get(tid) or [])
            stale_reasons: list[str] = []
            sel_stale_reasons: list[str] = []

            if rec is None:
                status_map[tid] = {
                    "target_element_id": tid,
                    "target_element_name": tname,
                    "status": "not_retrieved",
                    "retrieved_count": 0,
                    "selected_count": len(sels),
                    "is_stale": False,
                    "stale_reasons": [],
                    "selection_stale": bool(sels),
                    "selection_stale_reasons": ["No current retrieval record for target."] if sels else [],
                    "config_fingerprint": None,
                    "config_summary": "—",
                    "cache_hit": False,
                    "ka_input_signature": None,
                }
                continue

            if rec.get("status") == "failed":
                status_map[tid] = {
                    "target_element_id": tid,
                    "target_element_name": tname,
                    "status": "failed",
                    "error_message": rec.get("error_message"),
                    "retrieved_count": 0,
                    "selected_count": len(sels),
                    "is_stale": False,
                    "stale_reasons": [],
                    "selection_stale": bool(sels),
                    "selection_stale_reasons": ["Retrieval failed for this target."] if sels else [],
                    "config_fingerprint": rec.get("config_fingerprint"),
                    "config_summary": f"{rec.get('semantic_query_formulation')}/{rec.get('lexical_query_strategy')}",
                    "cache_hit": bool(rec.get("cache_hit")),
                    "ka_input_signature": None,
                }
                continue

            dep = rec.get("dependency_snapshot") or {}
            # 1. Target renamed?
            if rec.get("target_element_name") != tname:
                stale_reasons.append(
                    f"Target renamed from {rec.get('target_element_name')!r} to {tname!r}."
                )
            # 2. Contextual approved element list changed?
            rec_all_hash = dep.get("all_invention_elements_hash")
            if rec_all_hash is not None and rec_all_hash != all_elems_hash:
                stale_reasons.append("Shared approved element list changed for contextual query.")
            # 3. Filtered patent scope changed? (Global entire_corpus is unaffected by Stage 7!)
            rec_scope_mode = str(rec.get("scope_mode") or "entire_corpus")
            if rec_scope_mode != "entire_corpus":
                cfg = rec.get("retrieval_config") or {}
                cur_scope = self._current_scope_for_mode(rec_scope_mode, int(cfg.get("top_n_patents") or 10))
                if cur_scope != rec.get("scope_patent_ids"):
                    stale_reasons.append(f"Filtered patent scope ({rec_scope_mode}) changed.")
            # 4. Anti-leakage exclusions changed?
            rec_excl = sorted(int(x) for x in (rec.get("excluded_patent_ids") or []))
            if excl_ids != rec_excl:
                stale_reasons.append("Excluded source patent IDs changed.")

            is_stale = bool(stale_reasons)

            # Check selection staleness independently
            if sels:
                for sel in sels:
                    if sel.get("target_element_name") != tname:
                        sel_stale_reasons.append("Selected record references a previous target name.")
                        break
                    if sel.get("retrieval_run_id") and sel.get("retrieval_run_id") != rec.get("retrieval_run_id"):
                        sel_stale_reasons.append("Target retrieval was re-run after selection.")
                        break
                    sel_pid = sel.get("historical_patent_id", sel.get("patent_id"))
                    if sel_pid is not None and int(sel_pid) in set(excl_ids):
                        sel_stale_reasons.append(f"Selected definition leaks excluded patent_id={sel_pid}.")
                        break
            if is_stale and sels and "Target retrieval is stale." not in sel_stale_reasons:
                sel_stale_reasons.append("Target retrieval is stale.")

            sel_stale = bool(sel_stale_reasons)
            if is_stale or sel_stale:
                overall = "stale"
            elif sels:
                overall = "ready"
            else:
                overall = "incomplete_no_selection"

            ka_sig = hash_signature(
                {
                    "target_element_id": tid,
                    "target_element_name": tname,
                    "retrieval_run_id": rec.get("retrieval_run_id"),
                    "selected_def_ids": sorted(
                        int(s.get("historical_definition_id", s.get("definition_id", 0))) for s in sels
                    ),
                }
            )
            cfg = rec.get("retrieval_config") or {}
            status_map[tid] = {
                "target_element_id": tid,
                "target_element_name": tname,
                "status": overall,
                "retrieved_count": len(rec.get("final_ranking") or []),
                "selected_count": len(sels),
                "is_stale": is_stale,
                "stale_reasons": stale_reasons,
                "selection_stale": sel_stale,
                "selection_stale_reasons": sel_stale_reasons,
                "config_fingerprint": rec.get("config_fingerprint"),
                "config_summary": (
                    f"{cfg.get('retrieval_strategy', '?')} | "
                    f"sem={rec.get('semantic_query_formulation')} | "
                    f"bm25={rec.get('lexical_query_strategy')} | "
                    f"scope={rec_scope_mode}"
                ),
                "cache_hit": bool(rec.get("cache_hit")),
                "ka_input_signature": ka_sig,
            }
        return status_map

    def knowledge_aggregation_readiness_summary(self) -> dict[str, Any]:
        """Aggregate per-Unsur readiness counts and detect mixed configurations."""
        per_elem = self.compute_per_element_dependency_status()
        counts = {
            "total": len(per_elem),
            "ready": 0,
            "incomplete_no_selection": 0,
            "not_retrieved": 0,
            "stale": 0,
            "failed": 0,
        }
        fps: set[str] = set()
        for info in per_elem.values():
            st_code = info["status"]
            counts[st_code] = counts.get(st_code, 0) + 1
            if info.get("config_fingerprint"):
                fps.add(str(info["config_fingerprint"]))
        return {
            **counts,
            "has_mixed_configs": len(fps) > 1,
            "distinct_config_fingerprints": sorted(fps),
            "per_target": per_elem,
        }

    def migrate_legacy_name_keyed_state(self) -> None:
        """Migrate unambiguous v1 name-keyed element results & selections to stable IDs.

        Ambiguous or unmatched entries are NEVER silently mapped — they are moved
        into ``legacy_unmigrated_*`` for explicit developer inspection.
        """
        by_name: dict[str, list[TargetUnsurRef]] = {}
        for ref in self.approved_element_refs():
            by_name.setdefault(ref.target_element_name, []).append(ref)

        # 1. Migrate legacy element_retrieval_result.per_element if not already v2
        if not self.element_retrieval_results_by_id and isinstance(self.element_retrieval_result, dict):
            legacy_pe = self.element_retrieval_result.get("per_element") or {}
            if legacy_pe and self.element_retrieval_result.get("schema_version") != RETRIEVAL_SCHEMA_VERSION:
                for key, val in legacy_pe.items():
                    matches = by_name.get(str(key), [])
                    if len(matches) == 1:
                        ref = matches[0]
                        migrated = {
                            **dict(val),
                            "schema_version": "legacy_migrated_v1",
                            "invention_scope_id": self.session_id,
                            "target_element_id": ref.target_element_id,
                            "target_element_name": ref.target_element_name,
                            "status": "stale",
                            "is_stale": True,
                            "stale_reasons": ["Migrated from legacy v1 name-keyed record; re-run recommended for full v2 provenance."],
                        }
                        self.element_retrieval_results_by_id[ref.target_element_id] = migrated
                    else:
                        self.legacy_unmigrated_element_results[str(key)] = {
                            "reason": "ambiguous_duplicate_name" if len(matches) > 1 else "no_matching_approved_element",
                            "data": val,
                        }

        # 2. Migrate legacy selected_historical_definitions
        if not self.selected_historical_definitions_by_id and self.selected_historical_definitions:
            for key, recs in list(self.selected_historical_definitions.items()):
                if not isinstance(recs, list):
                    continue
                matches = by_name.get(str(key), [])
                if len(matches) == 1:
                    ref = matches[0]
                    migrated_list: list[dict[str, Any]] = []
                    for r in recs:
                        if not isinstance(r, dict):
                            continue
                        migrated_list.append(
                            {
                                **r,
                                "schema_version": "legacy_migrated_v1",
                                "invention_scope_id": self.session_id,
                                "target_element_id": ref.target_element_id,
                                "target_element_name": ref.target_element_name,
                                "historical_definition_id": r.get("historical_definition_id", r.get("definition_id")),
                                "historical_element_id": r.get("historical_element_id", r.get("element_id")),
                                "historical_element_name": r.get("historical_element_name", r.get("element_name")),
                                "historical_patent_id": r.get("historical_patent_id", r.get("patent_id")),
                                "historical_patent_code": r.get("historical_patent_code", r.get("patent_code")),
                                "historical_patent_title": r.get("historical_patent_title", r.get("patent_title")),
                                "definition_text": r.get("definition_text", r.get("definition")),
                                "historical_patent_all_elements": r.get("historical_patent_all_elements", r.get("other_patent_elements") or []),
                            }
                        )
                    self.selected_historical_definitions_by_id[ref.target_element_id] = migrated_list
                else:
                    self.legacy_unmigrated_selections[str(key)] = {
                        "reason": "ambiguous_duplicate_name" if len(matches) > 1 else "no_matching_approved_element",
                        "records": recs,
                    }

    def mark_stale_flags(self) -> dict[int, bool]:
        """Compute explicit staleness flags without silently discarding prior outputs."""
        stale: dict[int, bool] = {}
        if self.invention_analysis is not None and self.invention_analysis_signature != self.intake_signature:
            stale[2] = True
        if self.original_ai_extraction is not None and self.extraction_signature and self.intake_signature:
            if not str(self.extraction_signature).startswith(str(self.intake_signature)):
                stale[3] = True
        approved_sig = hash_signature(
            [e.get("canonical_name") or e.get("name") for e in self.approved_elements]
        ) if self.approved_elements else None
        if self.patent_retrieval_result is not None and self.patent_retrieval_signature:
            if approved_sig != self.patent_retrieval_signature:
                stale[6] = True
        pat_res_sig = hash_signature(
            [r.get("patent_id") for r in (self.patent_retrieval_result or {}).get("final_ranking", [])]
        ) if self.patent_retrieval_result else None
        if self.selected_patent_ids and self.selected_patents_signature and pat_res_sig != self.selected_patents_signature:
            stale[7] = True

        # Per-element dependency-aware staleness for Stages 8 & 9
        if self.element_retrieval_results_by_id or self.selected_historical_definitions_by_id:
            per_dep = self.compute_per_element_dependency_status()
            if any(info["is_stale"] for info in per_dep.values()):
                stale[8] = True
            if any(info["selection_stale"] for info in per_dep.values()):
                stale[9] = True
        elif self.element_retrieval_result is not None and self.element_retrieval_signature:
            if approved_sig != self.element_retrieval_signature:
                stale[8] = True
        if self.knowledge_packets_by_id:
            ka_status = self.compute_per_element_ka_status()
            if any(info["is_stale"] for info in ka_status.values()):
                stale[10] = True
        if self.historical_general_definitions_by_id or self.case_specific_adaptations_by_id or self.generated_tanims_by_id:
            tg_status = self.compute_per_element_tanim_status()
            if any(info["is_stale"] for info in tg_status.values()):
                stale[11] = True
        if self.claim_generation_result is not None and self.claim_generation_signature:
            current_claim_sig = hash_signature(
                {
                    "approved_elements": [(e.get("element_id"), e.get("canonical_name")) for e in self.approved_elements],
                    "approved_tanims": {
                        k: (v.get("final_approved_tanim"), v.get("needs_renewed_review"))
                        for k, v in sorted(self.approved_tanims_by_id.items())
                    },
                    "ref_mappings": {
                        k: (v.get("reference_number"), v.get("status"))
                        for k, v in sorted(self.unsur_reference_mappings_by_id.items())
                    },
                }
            )
            if current_claim_sig != self.claim_generation_signature:
                stale[13] = True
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
            8: bool(self.element_retrieval_results_by_id or self.element_retrieval_result),
            9: bool(
                any(self.selected_historical_definitions_by_id.values())
                or any(self.selected_historical_definitions.values())
            ),
            10: bool(self.knowledge_packets_by_id),
            11: bool(self.generated_tanims_by_id or self.approved_tanims_by_id),
            13: bool(self.claim_generation_result),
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "schema_version": self.schema_version,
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
            "element_retrieval_results_by_id": self.element_retrieval_results_by_id,
            "selected_historical_definitions": self.selected_historical_definitions,
            "selected_historical_definitions_by_id": self.selected_historical_definitions_by_id,
            "legacy_unmigrated_element_results": self.legacy_unmigrated_element_results,
            "legacy_unmigrated_selections": self.legacy_unmigrated_selections,
            "knowledge_aggregation_config": self.knowledge_aggregation_config,
            "knowledge_packets_by_id": self.knowledge_packets_by_id,
            "knowledge_packet_history_by_id": self.knowledge_packet_history_by_id,
            "knowledge_review_annotations_by_id": self.knowledge_review_annotations_by_id,
            "tanim_generation_config": self.tanim_generation_config,
            "unsur_reference_mappings_by_id": self.unsur_reference_mappings_by_id,
            "historical_general_definitions_by_id": self.historical_general_definitions_by_id,
            "historical_general_definition_history_by_id": self.historical_general_definition_history_by_id,
            "case_specific_adaptations_by_id": self.case_specific_adaptations_by_id,
            "case_specific_adaptation_history_by_id": self.case_specific_adaptation_history_by_id,
            "generated_tanims_by_id": self.generated_tanims_by_id,
            "generated_tanim_history_by_id": self.generated_tanim_history_by_id,
            "tanim_review_decisions_by_id": self.tanim_review_decisions_by_id,
            "approved_tanims_by_id": self.approved_tanims_by_id,
            "approved_tanim_history_by_id": self.approved_tanim_history_by_id,
            "claim_generation_config": self.claim_generation_config,
            "claim_input_snapshot": self.claim_input_snapshot,
            "claim_feature_analysis": self.claim_feature_analysis,
            "claim_plan": self.claim_plan,
            "claim_dependency_graph": self.claim_dependency_graph,
            "claim_generation_result": self.claim_generation_result,
            "claim_validation_result": self.claim_validation_result,
            "claim_review_decisions": self.claim_review_decisions,
            "claim_generation_signature": self.claim_generation_signature,
            "approved_claim_set": self.approved_claim_set,
            "active_extraction_attempt_id": self.active_extraction_attempt_id,
            "extraction_attempt_ids": self.extraction_attempt_ids,
            "active_semantic_evaluation": self.active_semantic_evaluation,
            "automated_workflow_state": self.automated_workflow_state,
            "available_metrics": self.available_metrics,
            "cache_metadata": self.cache_metadata,
            "trace_events": self.trace_events,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkbenchSession":
        sess = cls(
            session_id=str(data.get("session_id") or f"sess-{uuid.uuid4().hex[:8]}"),
            schema_version=str(data.get("schema_version") or "workbench_session_v1"),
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
            element_retrieval_results_by_id=dict(data.get("element_retrieval_results_by_id") or {}),
            selected_historical_definitions=dict(data.get("selected_historical_definitions") or {}),
            selected_historical_definitions_by_id=dict(data.get("selected_historical_definitions_by_id") or {}),
            legacy_unmigrated_element_results=dict(data.get("legacy_unmigrated_element_results") or {}),
            legacy_unmigrated_selections=dict(data.get("legacy_unmigrated_selections") or {}),
            knowledge_aggregation_config=dict(data.get("knowledge_aggregation_config") or {}),
            knowledge_packets_by_id=dict(data.get("knowledge_packets_by_id") or {}),
            knowledge_packet_history_by_id=dict(data.get("knowledge_packet_history_by_id") or {}),
            knowledge_review_annotations_by_id=dict(data.get("knowledge_review_annotations_by_id") or {}),
            tanim_generation_config=dict(data.get("tanim_generation_config") or {}),
            unsur_reference_mappings_by_id=dict(data.get("unsur_reference_mappings_by_id") or {}),
            historical_general_definitions_by_id=dict(data.get("historical_general_definitions_by_id") or {}),
            historical_general_definition_history_by_id=dict(data.get("historical_general_definition_history_by_id") or {}),
            case_specific_adaptations_by_id=dict(data.get("case_specific_adaptations_by_id") or {}),
            case_specific_adaptation_history_by_id=dict(data.get("case_specific_adaptation_history_by_id") or {}),
            generated_tanims_by_id=dict(data.get("generated_tanims_by_id") or {}),
            generated_tanim_history_by_id=dict(data.get("generated_tanim_history_by_id") or {}),
            tanim_review_decisions_by_id=dict(data.get("tanim_review_decisions_by_id") or {}),
            approved_tanims_by_id=dict(data.get("approved_tanims_by_id") or {}),
            approved_tanim_history_by_id=dict(data.get("approved_tanim_history_by_id") or {}),
            claim_generation_config=dict(data.get("claim_generation_config") or {}),
            claim_input_snapshot=data.get("claim_input_snapshot"),
            claim_feature_analysis=data.get("claim_feature_analysis"),
            claim_plan=data.get("claim_plan"),
            claim_dependency_graph=data.get("claim_dependency_graph"),
            claim_generation_result=data.get("claim_generation_result"),
            claim_validation_result=data.get("claim_validation_result"),
            claim_review_decisions=list(data.get("claim_review_decisions") or []),
            claim_generation_signature=data.get("claim_generation_signature"),
            approved_claim_set=data.get("approved_claim_set"),
            active_extraction_attempt_id=data.get("active_extraction_attempt_id"),
            extraction_attempt_ids=list(data.get("extraction_attempt_ids") or []),
            active_semantic_evaluation=data.get("active_semantic_evaluation"),
            automated_workflow_state=data.get("automated_workflow_state"),
            available_metrics=data.get("available_metrics"),
            cache_metadata=dict(data.get("cache_metadata") or {}),
            trace_events=list(data.get("trace_events") or []),
        )
        sess.migrate_legacy_name_keyed_state()
        sess.schema_version = WORKFLOW_SESSION_SCHEMA_VERSION
        return sess
