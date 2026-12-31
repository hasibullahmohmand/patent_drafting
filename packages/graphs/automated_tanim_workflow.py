"""Composable LangGraph orchestration & deterministic selection policies for Phase 4.5.

Separates shared invention-level processing (approved Tüm Unsurlar, shared Patent-Level
Retrieval, selected patent scope) from independent sequential per-target processing
(Element-Level Retrieval, historical Tanım selection policy, and delegation to Phase 4.3
two-branch Tanım Generation — zero duplicated Branch A/B/C logic).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable, Literal, Mapping, Sequence, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field

from packages.domain.retrieval import SelectedHistoricalDefinitionRecord
from packages.domain.tanim import ExtractionModalityMode
from packages.rag.ingestion.validators import collapse_whitespace, normalize_turkish

AUTOMATED_WORKFLOW_SCHEMA_VERSION = "automated_tanim_workflow_v1"
HISTORICAL_SELECTION_POLICY_VERSION = "deterministic_diverse_top_n_v1"

PatentSelectionPolicy = Literal["manual", "auto_top_n"]
HistoricalSelectionPolicy = Literal["manual", "auto_top_n"]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _norm_def_text(text: str) -> str:
    return collapse_whitespace(normalize_turkish(text or "")).lower()


class AutomatedTanimPolicyConfig(BaseModel):
    """Explicit selection and modality policies for automated per-Unsur Tanım Generation."""

    model_config = ConfigDict(extra="forbid")

    patent_selection_policy: PatentSelectionPolicy = "auto_top_n"
    patent_auto_top_n: int = Field(default=10, ge=1, le=100)
    historical_selection_policy: HistoricalSelectionPolicy = "auto_top_n"
    historical_auto_top_n: int = Field(default=3, ge=1, le=20)
    prefer_distinct_historical_elements: bool = True
    prefer_distinct_historical_patents: bool = True
    max_rank_window_for_diversity: int = Field(default=6, ge=1, le=50)
    extraction_modality_mode: ExtractionModalityMode = "combined_text_and_image"
    include_search_report: bool = False

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            **self.model_dump(),
            "schema_version": AUTOMATED_WORKFLOW_SCHEMA_VERSION,
            "historical_selection_policy_version": HISTORICAL_SELECTION_POLICY_VERSION,
            "patent_selection_is_human_approved": False if self.patent_selection_policy == "auto_top_n" else None,
            "historical_selection_is_human_approved": False if self.historical_selection_policy == "auto_top_n" else None,
        }


# ---------------------------------------------------------------------------
# Deterministic Selection Policies (0 LLM calls, 0 new embeddings)
# ---------------------------------------------------------------------------

def select_patent_scope_by_policy(
    patent_ranking: Sequence[Mapping[str, Any]],
    *,
    policy: PatentSelectionPolicy,
    top_n: int = 10,
    manual_selected_ids: Sequence[int] = (),
    excluded_patent_ids: Sequence[int] = (),
) -> dict[str, Any]:
    """Resolve eligible historical patent scope under explicit manual or automatic Top-N policy."""
    excluded = {int(x) for x in excluded_patent_ids}
    ranking_by_id: dict[int, Mapping[str, Any]] = {}
    ordered_eligible: list[Mapping[str, Any]] = []
    seen_ids: set[int] = set()

    for row in patent_ranking:
        pid_raw = row.get("patent_id", row.get("historical_patent_id"))
        if pid_raw is None:
            continue
        pid = int(pid_raw)
        if pid in excluded:
            raise ValueError(
                f"Anti-leakage violation in patent_ranking: excluded patent_id={pid} present before selection."
            )
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        ranking_by_id[pid] = row
        ordered_eligible.append(row)

    if policy == "manual":
        cleaned_manual: list[int] = []
        for raw_id in manual_selected_ids:
            pid = int(raw_id)
            if pid in excluded:
                raise ValueError(
                    f"Anti-leakage violation in manual patent selection: excluded patent_id={pid}."
                )
            if pid not in cleaned_manual:
                cleaned_manual.append(pid)
        if not cleaned_manual:
            return {
                "status": "awaiting_patent_selection",
                "policy": policy,
                "selected_patent_ids": [],
                "selected_patents_meta": [],
                "requested_count": None,
                "available_eligible_count": len(ordered_eligible),
                "selection_source": "manual_required",
                "is_human_approved": False,
                "notes": ["Manual patent selection policy active; awaiting user patent scope selection."],
            }
        meta = [dict(ranking_by_id[pid]) for pid in cleaned_manual if pid in ranking_by_id]
        return {
            "status": "selected",
            "policy": policy,
            "selected_patent_ids": cleaned_manual,
            "selected_patents_meta": meta,
            "requested_count": len(cleaned_manual),
            "available_eligible_count": len(ordered_eligible),
            "selection_source": "manual_user_selection",
            "is_human_approved": True,
            "notes": [f"Reusing {len(cleaned_manual)} manually selected eligible historical patent(s)."],
        }

    if policy == "auto_top_n":
        req = max(1, int(top_n))
        picked_rows = ordered_eligible[:req]
        picked_ids = [int(r.get("patent_id", r.get("historical_patent_id", 0))) for r in picked_rows]
        notes: list[str] = [
            f"Automatic Top-{req} policy selected {len(picked_ids)} eligible patent(s) (NOT expert-approved)."
        ]
        if len(picked_ids) < req:
            notes.append(
                f"Fewer eligible historical patents available than requested ({len(picked_ids)}/{req})."
            )
        return {
            "status": "selected",
            "policy": policy,
            "selected_patent_ids": picked_ids,
            "selected_patents_meta": [dict(r) for r in picked_rows],
            "requested_count": req,
            "available_eligible_count": len(ordered_eligible),
            "selection_source": "automatic_top_n",
            "is_human_approved": False,
            "notes": notes,
        }

    raise ValueError(f"Unsupported patent_selection_policy {policy!r}.")


def _build_selected_def_record(
    *,
    invention_scope_id: str,
    target_element_id: str,
    target_element_name: str,
    target_retrieval_record: Mapping[str, Any],
    cand: Mapping[str, Any],
    def_row: Mapping[str, Any],
    selection_method: Literal["manual", "explicit_top_n"],
) -> dict[str, Any]:
    rec = SelectedHistoricalDefinitionRecord(
        invention_scope_id=invention_scope_id,
        target_element_id=target_element_id,
        target_element_name=target_element_name,
        historical_definition_id=int(def_row["definition_id"]),
        historical_element_id=int(cand.get("historical_element_id", cand.get("element_id", 0))),
        historical_element_name=str(cand.get("historical_element_name") or cand.get("element_name") or ""),
        historical_patent_id=int(cand.get("historical_patent_id", cand.get("patent_id", 0))),
        historical_patent_code=str(cand.get("historical_patent_code") or cand.get("patent_code") or ""),
        historical_patent_title=cand.get("historical_patent_title") or cand.get("title"),
        definition_text=str(def_row.get("definition") or ""),
        historical_patent_all_elements=list(
            cand.get("historical_patent_all_elements") or cand.get("all_elements") or []
        ),
        source_position=def_row.get("source_position"),
        source_rows=[int(x) for x in (def_row.get("source_rows") or [])],
        source_provenance=list(def_row.get("source_provenance") or []),
        retrieval_run_id=target_retrieval_record.get("retrieval_run_id"),
        config_fingerprint=target_retrieval_record.get("config_fingerprint"),
        retrieval_rank=int(cand["final_rank"]) if cand.get("final_rank") is not None else None,
        retrieval_provenance=str(cand.get("retrieval_provenance") or cand.get("provenance") or "unknown"),
        scores={
            "semantic_score": cand.get("semantic_score"),
            "bm25_score": cand.get("bm25_score"),
            "rrf_score": cand.get("rrf_score"),
            "reranker_score": cand.get("reranker_score"),
        },
        selected_at=_utc_now_iso(),
        selection_method=selection_method,
        selection_dependency_snapshot=dict(target_retrieval_record.get("dependency_snapshot") or {}),
    )
    return rec.model_dump()


def select_historical_definitions_by_policy(
    target_retrieval_record: Mapping[str, Any],
    *,
    invention_scope_id: str,
    target_element_id: str,
    target_element_name: str,
    policy: HistoricalSelectionPolicy,
    top_n: int = 3,
    existing_manual_selections: Sequence[Mapping[str, Any]] = (),
    excluded_patent_ids: Sequence[int] = (),
    prefer_distinct_elements: bool = True,
    prefer_distinct_patents: bool = True,
    max_rank_window: int = 6,
) -> dict[str, Any]:
    """Select eligible historical Tanım records without mutating raw retrieval rankings."""
    excluded = {int(x) for x in excluded_patent_ids}
    final_ranking = list(target_retrieval_record.get("final_ranking") or [])

    # Always validate raw retrieved candidates against anti-leakage exclusions.
    for cand in final_ranking:
        pid_raw = cand.get("historical_patent_id", cand.get("patent_id"))
        if pid_raw is not None and int(pid_raw) in excluded:
            raise ValueError(
                f"Anti-leakage violation in retrieval results for {target_element_id!r}: "
                f"excluded historical_patent_id={int(pid_raw)} present."
            )

    # Validate any existing selections for leakage as well.
    existing_list = [dict(x) for x in existing_manual_selections]
    for sel in existing_list:
        pid_raw = sel.get("historical_patent_id", sel.get("patent_id"))
        if pid_raw is not None and int(pid_raw) in excluded:
            raise ValueError(
                f"Anti-leakage violation in existing selection for {target_element_id!r}: "
                f"excluded historical_patent_id={int(pid_raw)}."
            )

    if policy == "manual":
        if existing_list:
            pat_ids = {int(s.get("historical_patent_id", s.get("patent_id", 0))) for s in existing_list}
            el_ids = {int(s.get("historical_element_id", s.get("element_id", 0))) for s in existing_list}
            return {
                "status": "selected",
                "policy": policy,
                "policy_version": "manual_user_selection_v1",
                "selected_records": existing_list,
                "selection_source": "manual_user_selection",
                "is_human_approved": True,
                "distinct_patent_count": len(pat_ids),
                "distinct_element_count": len(el_ids),
                "diversity_notes": [
                    f"Reusing {len(existing_list)} manual historical Tanım selection(s) across "
                    f"{len(pat_ids)} patent(s) and {len(el_ids)} historical element(s)."
                ],
                "skipped_duplicates_count": 0,
            }
        return {
            "status": "awaiting_historical_selection",
            "policy": policy,
            "policy_version": "manual_user_selection_v1",
            "selected_records": [],
            "selection_source": "manual_required",
            "is_human_approved": False,
            "distinct_patent_count": 0,
            "distinct_element_count": 0,
            "diversity_notes": ["Manual historical Tanım selection required before Branch A execution."],
            "skipped_duplicates_count": 0,
        }

    if policy != "auto_top_n":
        raise ValueError(f"Unsupported historical_selection_policy {policy!r}.")

    # Build deduplicated eligible pool in strict retrieval rank order (never mutating raw rankings).
    req = max(1, int(top_n))
    window_limit = max(req * 2, int(max_rank_window))
    pool: list[dict[str, Any]] = []
    seen_def_ids: set[int] = set()
    seen_norm_texts: set[str] = set()
    skipped_dups = 0

    for rank_idx, cand in enumerate(final_ranking, start=1):
        cand_rank = int(cand.get("final_rank") or rank_idx)
        hist_pid = int(cand.get("historical_patent_id", cand.get("patent_id", 0)))
        hist_eid = int(cand.get("historical_element_id", cand.get("element_id", 0)))
        for def_row in cand.get("definitions") or []:
            did_raw = def_row.get("definition_id")
            def_text = str(def_row.get("definition") or "").strip()
            if did_raw is None or not def_text:
                continue
            did = int(did_raw)
            norm_t = _norm_def_text(def_text)
            if did in seen_def_ids or norm_t in seen_norm_texts:
                skipped_dups += 1
                continue
            seen_def_ids.add(did)
            seen_norm_texts.add(norm_t)
            pool.append(
                {
                    "cand_rank": cand_rank,
                    "historical_patent_id": hist_pid,
                    "historical_element_id": hist_eid,
                    "definition_id": did,
                    "cand": cand,
                    "def_row": def_row,
                }
            )

    chosen: list[dict[str, Any]] = []
    chosen_def_ids: set[int] = set()
    used_patents: set[int] = set()
    used_elements: set[int] = set()

    def _try_add(item: dict[str, Any]) -> None:
        if len(chosen) >= req or item["definition_id"] in chosen_def_ids:
            return
        chosen.append(item)
        chosen_def_ids.add(item["definition_id"])
        used_patents.add(item["historical_patent_id"])
        used_elements.add(item["historical_element_id"])

    # Pass 1 — conservative window: unseen patent AND unseen element (when requested)
    if prefer_distinct_patents or prefer_distinct_elements:
        for item in pool:
            if len(chosen) >= req:
                break
            if item["cand_rank"] > window_limit:
                continue
            pat_ok = (not prefer_distinct_patents) or (item["historical_patent_id"] not in used_patents)
            elem_ok = (not prefer_distinct_elements) or (item["historical_element_id"] not in used_elements)
            if pat_ok and elem_ok:
                _try_add(item)

    # Pass 2 — conservative window: unseen element (even if patent repeated)
    if prefer_distinct_elements and len(chosen) < req:
        for item in pool:
            if len(chosen) >= req:
                break
            if item["cand_rank"] > window_limit:
                continue
            if item["historical_element_id"] not in used_elements:
                _try_add(item)

    # Pass 3 — fallback strictly by retrieval rank across remaining unique-text definitions
    if len(chosen) < req:
        for item in pool:
            if len(chosen) >= req:
                break
            _try_add(item)

    # Preserve original retrieval order in final selected list.
    chosen.sort(key=lambda x: (x["cand_rank"], x["definition_id"]))
    records = [
        _build_selected_def_record(
            invention_scope_id=invention_scope_id,
            target_element_id=target_element_id,
            target_element_name=target_element_name,
            target_retrieval_record=target_retrieval_record,
            cand=item["cand"],
            def_row=item["def_row"],
            selection_method="explicit_top_n",
        )
        for item in chosen
    ]

    distinct_patents = len({int(r["historical_patent_id"]) for r in records})
    distinct_elements = len({int(r["historical_element_id"]) for r in records})
    notes: list[str] = [
        f"Policy `{HISTORICAL_SELECTION_POLICY_VERSION}` selected {len(records)}/{req} unique historical definition(s) "
        f"(NOT human-confirmed common general knowledge)."
    ]
    if skipped_dups:
        notes.append(f"Skipped {skipped_dups} duplicate definition ID / normalized-text candidate(s).")
    if prefer_distinct_elements and len(records) > 1 and distinct_elements < len(records):
        notes.append(
            f"Requested element diversity unavailable: {distinct_elements} distinct historical element(s) "
            f"among {len(records)} selected definition(s)."
        )
    if prefer_distinct_patents and len(records) > 1 and distinct_patents < len(records):
        notes.append(
            f"Requested patent diversity unavailable: {distinct_patents} distinct historical patent(s) "
            f"among {len(records)} selected definition(s)."
        )
    if not records:
        notes.append("No eligible historical definitions available in retrieved candidates.")

    return {
        "status": "selected" if records else "no_eligible_definitions",
        "policy": policy,
        "policy_version": HISTORICAL_SELECTION_POLICY_VERSION,
        "selected_records": records,
        "selection_source": "automatic_diverse_top_n",
        "is_human_approved": False,
        "distinct_patent_count": distinct_patents,
        "distinct_element_count": distinct_elements,
        "diversity_notes": notes,
        "skipped_duplicates_count": skipped_dups,
    }


# ---------------------------------------------------------------------------
# Composable LangGraph Orchestration Graph (Section 12)
# ---------------------------------------------------------------------------

class AutomatedTanimOrchestrationState(TypedDict, total=False):
    """JSON-serializable, checkpointable state for Phase 4.5 orchestration."""

    schema_version: str
    invention_scope_id: str
    source_patent_code: str | None
    excluded_patent_ids: list[int]
    policy_config: dict[str, Any]

    approved_elements: list[dict[str, Any]]
    selected_target_ids: list[str]
    force_recompute_target_ids: list[str]

    shared_patent_retrieval_result: dict[str, Any] | None
    shared_patent_retrieval_reused: bool
    selected_patent_ids: list[int]
    selected_patents_meta: list[dict[str, Any]]
    patent_selection_info: dict[str, Any]

    element_retrieval_by_id: dict[str, dict[str, Any]]
    historical_selections_by_id: dict[str, list[dict[str, Any]]]
    historical_selection_info_by_id: dict[str, dict[str, Any]]
    target_results_by_id: dict[str, dict[str, Any]]
    target_statuses_by_id: dict[str, str]
    target_errors_by_id: dict[str, str]

    workflow_status: str
    paused_reason: str | None
    paused_target_ids: list[str]
    review_decisions_by_id: dict[str, dict[str, Any]]
    summary: dict[str, Any]
    updated_at: str


PatentRetrievalFn = Callable[[AutomatedTanimOrchestrationState], dict[str, Any]]
ElementRetrievalFn = Callable[[str, list[int] | None, AutomatedTanimOrchestrationState], dict[str, Any]]
TanimGenerationFn = Callable[[str, list[dict[str, Any]], AutomatedTanimOrchestrationState], dict[str, Any]]
PersistTargetFn = Callable[[str, dict[str, Any], AutomatedTanimOrchestrationState], None]


def build_automated_tanim_orchestration_graph(
    *,
    patent_retrieval_fn: PatentRetrievalFn | None = None,
    element_retrieval_fn: ElementRetrievalFn | None = None,
    tanim_generation_fn: TanimGenerationFn | None = None,
    persist_target_fn: PersistTargetFn | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    use_interrupts: bool = True,
    enable_review_interrupt: bool = False,
) -> Any:
    """Compile the Phase 4.5 on-demand per-Unsur orchestration StateGraph."""

    def validate_session_node(state: AutomatedTanimOrchestrationState) -> dict[str, Any]:
        scope_id = str(state.get("invention_scope_id") or "").strip()
        if not scope_id:
            raise ValueError("invention_scope_id is required to start Automated Tanım Generation.")
        policy = AutomatedTanimPolicyConfig.model_validate(state.get("policy_config") or {})
        excl = sorted({int(x) for x in (state.get("excluded_patent_ids") or [])})
        return {
            "schema_version": AUTOMATED_WORKFLOW_SCHEMA_VERSION,
            "invention_scope_id": scope_id,
            "policy_config": policy.model_dump(),
            "excluded_patent_ids": excl,
            "workflow_status": "running",
            "paused_reason": None,
            "paused_target_ids": [],
            "updated_at": _utc_now_iso(),
        }

    def resolve_approved_unsurlar_node(state: AutomatedTanimOrchestrationState) -> dict[str, Any]:
        approved = list(state.get("approved_elements") or [])
        if not approved:
            raise ValueError("At least one approved Unsur in Tüm Unsurlar is required.")
        seen: set[str] = set()
        for el in approved:
            eid = str(el.get("element_id") or "").strip()
            if not eid:
                raise ValueError("Every approved Unsur must have a stable non-blank element_id.")
            if eid in seen:
                raise ValueError(f"Duplicate approved element_id {eid!r} detected.")
            seen.add(eid)
        return {"approved_elements": approved}

    def resolve_selected_targets_node(state: AutomatedTanimOrchestrationState) -> dict[str, Any]:
        approved_ids = {str(el["element_id"]) for el in (state.get("approved_elements") or [])}
        selected = [str(tid).strip() for tid in (state.get("selected_target_ids") or []) if str(tid).strip()]
        if not selected:
            raise ValueError("Explicitly select at least one approved target Unsur before starting generation.")
        deduped: list[str] = []
        for tid in selected:
            if tid not in approved_ids:
                raise ValueError(f"Target element_id {tid!r} is not in the approved Tüm Unsurlar list.")
            if tid not in deduped:
                deduped.append(tid)
        return {"selected_target_ids": deduped}

    def resolve_shared_patent_retrieval_node(state: AutomatedTanimOrchestrationState) -> dict[str, Any]:
        existing = state.get("shared_patent_retrieval_result")
        excl = [int(x) for x in (state.get("excluded_patent_ids") or [])]
        if isinstance(existing, dict) and existing.get("final_ranking") is not None:
            # Verify existing shared patent result does not leak excluded source patents.
            excl_set = set(excl)
            for row in existing.get("final_ranking") or []:
                pid = row.get("patent_id", row.get("historical_patent_id"))
                if pid is not None and int(pid) in excl_set:
                    raise ValueError(
                        f"Anti-leakage violation in cached shared Patent-Level Retrieval: excluded patent_id={int(pid)}."
                    )
            return {
                "shared_patent_retrieval_result": existing,
                "shared_patent_retrieval_reused": True,
            }
        if patent_retrieval_fn is None:
            raise ValueError("Shared Patent-Level Retrieval is missing and no patent_retrieval_fn was supplied.")
        res = patent_retrieval_fn(state)
        return {
            "shared_patent_retrieval_result": dict(res),
            "shared_patent_retrieval_reused": bool(res.get("cache_hit", False)),
        }

    def resolve_selected_patent_scope_node(state: AutomatedTanimOrchestrationState) -> dict[str, Any]:
        policy = AutomatedTanimPolicyConfig.model_validate(state.get("policy_config") or {})
        pat_res = state.get("shared_patent_retrieval_result") or {}
        ranking = list(pat_res.get("final_ranking") or [])
        excl = [int(x) for x in (state.get("excluded_patent_ids") or [])]
        manual_ids = [int(x) for x in (state.get("selected_patent_ids") or [])]

        info = select_patent_scope_by_policy(
            ranking,
            policy=policy.patent_selection_policy,
            top_n=policy.patent_auto_top_n,
            manual_selected_ids=manual_ids,
            excluded_patent_ids=excl,
        )
        if info["status"] == "awaiting_patent_selection":
            if use_interrupts:
                resume = interrupt(
                    {
                        "pause_reason": "awaiting_patent_selection",
                        "available_patents": ranking,
                        "message": "Select historical patent IDs to resume scoped Element-Level Retrieval.",
                    }
                )
                picked = [int(x) for x in (resume.get("selected_patent_ids") or [])]
                info = select_patent_scope_by_policy(
                    ranking,
                    policy="manual",
                    manual_selected_ids=picked,
                    excluded_patent_ids=excl,
                )
            else:
                return {
                    "patent_selection_info": info,
                    "workflow_status": "awaiting_patent_selection",
                    "paused_reason": "awaiting_patent_selection",
                }
        return {
            "selected_patent_ids": info["selected_patent_ids"],
            "selected_patents_meta": info["selected_patents_meta"],
            "patent_selection_info": info,
            "paused_reason": None,
        }

    def route_after_patent_scope(
        state: AutomatedTanimOrchestrationState,
    ) -> Literal["process_targets", "pause"]:
        if state.get("workflow_status") == "awaiting_patent_selection":
            return "pause"
        return "process_targets"

    def process_selected_targets_node(state: AutomatedTanimOrchestrationState) -> dict[str, Any]:
        policy = AutomatedTanimPolicyConfig.model_validate(state.get("policy_config") or {})
        scope_id = str(state["invention_scope_id"])
        excl = [int(x) for x in (state.get("excluded_patent_ids") or [])]
        scope_ids = list(state.get("selected_patent_ids") or []) or None
        elem_by_id = {str(e["element_id"]): e for e in (state.get("approved_elements") or [])}
        selected_ids = list(state.get("selected_target_ids") or [])
        force_ids = set(str(x) for x in (state.get("force_recompute_target_ids") or []))

        ret_map = dict(state.get("element_retrieval_by_id") or {})
        sel_map = dict(state.get("historical_selections_by_id") or {})
        sel_info_map = dict(state.get("historical_selection_info_by_id") or {})
        res_map = dict(state.get("target_results_by_id") or {})
        status_map = dict(state.get("target_statuses_by_id") or {})
        err_map = dict(state.get("target_errors_by_id") or {})
        paused_targets: list[str] = []

        for tid in selected_ids:
            target_el = elem_by_id[tid]
            target_name = str(target_el.get("canonical_name") or tid)
            is_forced = tid in force_ids
            try:
                # 1. Per-target Element-Level Retrieval (reuse if valid & not forced)
                t_ret = ret_map.get(tid)
                if is_forced or not isinstance(t_ret, dict) or t_ret.get("status") == "failed":
                    if element_retrieval_fn is None:
                        raise ValueError(
                            f"Element-Level Retrieval missing for {tid!r} and no element_retrieval_fn supplied."
                        )
                    t_ret = dict(element_retrieval_fn(tid, scope_ids, state))
                    ret_map[tid] = t_ret

                if t_ret.get("status") == "failed":
                    raise RuntimeError(str(t_ret.get("error_message") or "Element retrieval failed."))

                # 2. Historical Tanım Selection Policy (manual pause or deterministic diverse Top-N)
                existing_sels = [] if is_forced else list(sel_map.get(tid) or [])
                if existing_sels and policy.historical_selection_policy == "auto_top_n" and not is_forced:
                    # Validate and reuse existing selection for this target (never overwrite silently).
                    sel_info = select_historical_definitions_by_policy(
                        t_ret,
                        invention_scope_id=scope_id,
                        target_element_id=tid,
                        target_element_name=target_name,
                        policy="manual",
                        existing_manual_selections=existing_sels,
                        excluded_patent_ids=excl,
                    )
                else:
                    sel_info = select_historical_definitions_by_policy(
                        t_ret,
                        invention_scope_id=scope_id,
                        target_element_id=tid,
                        target_element_name=target_name,
                        policy=policy.historical_selection_policy,
                        top_n=policy.historical_auto_top_n,
                        existing_manual_selections=existing_sels,
                        excluded_patent_ids=excl,
                        prefer_distinct_elements=policy.prefer_distinct_historical_elements,
                        prefer_distinct_patents=policy.prefer_distinct_historical_patents,
                        max_rank_window=policy.max_rank_window_for_diversity,
                    )
                sel_info_map[tid] = {k: v for k, v in sel_info.items() if k != "selected_records"}

                if sel_info["status"] == "awaiting_historical_selection":
                    if use_interrupts:
                        resume = interrupt(
                            {
                                "pause_reason": "awaiting_historical_selection",
                                "target_element_id": tid,
                                "target_element_name": target_name,
                                "candidates": t_ret.get("final_ranking") or [],
                            }
                        )
                        picked_recs = list(resume.get("selected_historical_definitions") or [])
                        sel_info = select_historical_definitions_by_policy(
                            t_ret,
                            invention_scope_id=scope_id,
                            target_element_id=tid,
                            target_element_name=target_name,
                            policy="manual",
                            existing_manual_selections=picked_recs,
                            excluded_patent_ids=excl,
                        )
                        sel_info_map[tid] = {k: v for k, v in sel_info.items() if k != "selected_records"}
                        if sel_info["status"] == "awaiting_historical_selection":
                            status_map[tid] = "awaiting_selection"
                            paused_targets.append(tid)
                            continue
                    else:
                        status_map[tid] = "awaiting_selection"
                        paused_targets.append(tid)
                        continue

                selected_defs = list(sel_info["selected_records"])
                sel_map[tid] = selected_defs

                # 3. Delegate to Phase 4.3 Two-Branch Generation (A + B + C)
                if tanim_generation_fn is None:
                    raise ValueError(f"No tanim_generation_fn supplied for target {tid!r}.")
                gen_out = dict(tanim_generation_fn(tid, selected_defs, state))
                res_map[tid] = gen_out
                err_map.pop(tid, None)

                gen_errs = gen_out.get("errors") or {}
                gen_rec = gen_out.get("generated_tanim") or {}
                val_status = str(gen_rec.get("validation_status") or "")
                rev_status = str(gen_rec.get("human_review_status") or "pending")
                if gen_errs:
                    status_map[tid] = "failed"
                    err_map[tid] = "; ".join(f"{k}: {v}" for k, v in gen_errs.items())
                elif rev_status in {"approved", "approved_edited"}:
                    status_map[tid] = "approved"
                elif val_status in {"valid_with_warnings", "insufficient_evidence"}:
                    status_map[tid] = "completed_with_warnings"
                elif val_status == "valid":
                    status_map[tid] = "completed"
                elif gen_rec.get("execution_status") == "completed":
                    status_map[tid] = "awaiting_review"
                else:
                    status_map[tid] = "completed_with_warnings"

                if persist_target_fn is not None:
                    persist_target_fn(tid, gen_out, state)
            except Exception as exc:
                status_map[tid] = "failed"
                err_map[tid] = f"{type(exc).__name__}: {exc}"

        return {
            "element_retrieval_by_id": ret_map,
            "historical_selections_by_id": sel_map,
            "historical_selection_info_by_id": sel_info_map,
            "target_results_by_id": res_map,
            "target_statuses_by_id": status_map,
            "target_errors_by_id": err_map,
            "paused_target_ids": paused_targets,
            "paused_reason": "awaiting_historical_selection" if paused_targets else None,
            "updated_at": _utc_now_iso(),
        }

    def aggregate_generation_results_node(state: AutomatedTanimOrchestrationState) -> dict[str, Any]:
        selected = list(state.get("selected_target_ids") or [])
        status_map = dict(state.get("target_statuses_by_id") or {})
        paused = list(state.get("paused_target_ids") or [])
        failed = [tid for tid in selected if status_map.get(tid) == "failed"]
        completed = [
            tid for tid in selected if status_map.get(tid) in {"completed", "completed_with_warnings", "awaiting_review", "approved"}
        ]
        if state.get("workflow_status") == "awaiting_patent_selection":
            wf_status = "awaiting_patent_selection"
        elif paused:
            wf_status = "awaiting_historical_selection"
        elif failed and not completed:
            wf_status = "failed"
        elif failed:
            wf_status = "completed_with_errors"
        else:
            # Never auto-approve generated definitions!
            wf_status = "awaiting_review"
        return {
            "workflow_status": wf_status,
            "summary": {
                "selected_count": len(selected),
                "completed_count": len(completed),
                "paused_count": len(paused),
                "failed_count": len(failed),
                "shared_patent_retrieval_reused": bool(state.get("shared_patent_retrieval_reused")),
                "auto_approved_count": 0,
            },
            "updated_at": _utc_now_iso(),
        }

    def human_review_gate_node(state: AutomatedTanimOrchestrationState) -> dict[str, Any]:
        if enable_review_interrupt and use_interrupts and state.get("workflow_status") == "awaiting_review":
            resume = interrupt(
                {
                    "pause_reason": "awaiting_human_review",
                    "target_statuses": dict(state.get("target_statuses_by_id") or {}),
                    "message": "Review generated Tanım records explicitly; automated generation never auto-approves.",
                }
            )
            return {
                "review_decisions_by_id": dict(resume.get("review_decisions_by_id") or {}),
                "updated_at": _utc_now_iso(),
            }
        return {}

    builder = StateGraph(AutomatedTanimOrchestrationState)
    builder.add_node("validate_session", validate_session_node)
    builder.add_node("resolve_approved_unsurlar", resolve_approved_unsurlar_node)
    builder.add_node("resolve_selected_targets", resolve_selected_targets_node)
    builder.add_node("resolve_shared_patent_retrieval", resolve_shared_patent_retrieval_node)
    builder.add_node("resolve_selected_patent_scope", resolve_selected_patent_scope_node)
    builder.add_node("process_selected_targets", process_selected_targets_node)
    builder.add_node("aggregate_generation_results", aggregate_generation_results_node)
    builder.add_node("human_review_gate", human_review_gate_node)

    builder.add_edge(START, "validate_session")
    builder.add_edge("validate_session", "resolve_approved_unsurlar")
    builder.add_edge("resolve_approved_unsurlar", "resolve_selected_targets")
    builder.add_edge("resolve_selected_targets", "resolve_shared_patent_retrieval")
    builder.add_edge("resolve_shared_patent_retrieval", "resolve_selected_patent_scope")
    builder.add_conditional_edges(
        "resolve_selected_patent_scope",
        route_after_patent_scope,
        {
            "process_targets": "process_selected_targets",
            "pause": "aggregate_generation_results",
        },
    )
    builder.add_edge("process_selected_targets", "aggregate_generation_results")
    builder.add_edge("aggregate_generation_results", "human_review_gate")
    builder.add_edge("human_review_gate", END)

    resolved_checkpointer = checkpointer if checkpointer is not None else InMemorySaver()
    return builder.compile(checkpointer=resolved_checkpointer)
