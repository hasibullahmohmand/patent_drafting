"""UI-independent Phase 4.5 orchestration service for Automated On-Demand Tanım Generation.

Reuses existing retrieval services, Phase 4.3 two-branch Tanım Generation services,
dependency-aware caches, anti-leakage checks, and atomic session persistence without
duplicating Branch A/B/C logic or silently switching strategies/providers/models.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
import uuid

from apps.developer_workbench.services.anti_leakage import (
    SourceIdentityResolution,
    assert_no_leaked_patents,
)
from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.retrieval_service import (
    ElementRetrievalParams,
    PatentRetrievalParams,
    WorkbenchRetrievalService,
)
from apps.developer_workbench.services.session_store import (
    DEFAULT_STATE_STORE_DIR,
    load_automated_workflow_checkpoint,
    load_session_case_specific_adaptations,
    load_session_generated_tanims,
    load_session_historical_general_defs,
    load_session_retrieval_records,
    load_session_selections,
    load_tanim_reviews_and_approvals,
    save_automated_workflow_checkpoint,
    save_target_retrieval_record,
    save_target_selections,
    validate_selections_anti_leakage,
)
from apps.developer_workbench.services.tanim_generation_service import (
    CASE_SPECIFIC_ADAPTATION_CACHE_STAGE,
    HISTORICAL_GENERAL_DEF_CACHE_STAGE,
    TANIM_SYNTHESIS_CACHE_STAGE,
    _case_specific_cache_payload,
    _historical_cache_payload,
    build_branch_a_input,
    build_branch_b_input,
    run_case_specific_adaptation_for_target,
    run_final_tanim_synthesis_for_target,
    run_historical_general_definition_for_target,
    run_missing_tanim_stages_for_target,
)
from apps.developer_workbench.services.trace_recorder import ExecutionTraceRecorder
from apps.developer_workbench.state.session_state import WorkbenchSession, hash_signature
from packages.agents.element_definitions import (
    CaseSpecificAdaptationConfig,
    MultimodalUnsupportedError,
    TanimGenerationConfig,
)
from packages.agents.knowledge_aggregation import (
    HistoricalGeneralDefinitionConfig,
    StructuredOutputIncompatibleError,
)
from packages.domain.retrieval import TargetUnsurRef
from packages.graphs.automated_tanim_workflow import (
    AUTOMATED_WORKFLOW_SCHEMA_VERSION,
    AutomatedTanimPolicyConfig,
    build_automated_tanim_orchestration_graph,
    select_historical_definitions_by_policy,
    select_patent_scope_by_policy,
)
from packages.graphs.unsur_workflow import AgentEventCallback
from packages.prompts.case_specific_adaptation import (
    compute_case_specific_adaptation_prompt_sha256,
)
from packages.prompts.historical_general_definition import (
    compute_historical_general_def_prompt_sha256,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Default MVP Retrieval Configurations (provisional defaults, user-overridable)
# ---------------------------------------------------------------------------

def default_mvp_patent_params() -> PatentRetrievalParams:
    """Return initial Phase 4.5 MVP defaults for shared Patent-Level Retrieval."""
    return PatentRetrievalParams(
        query_formulation="all_elements",
        candidate_representation="all_elements",
        retrieval_strategy="hybrid_rrf",
        model_key="embeddinggemma-2-hf-fp32",
        semantic_depth=50,
        lexical_representation="all_elements",
        bm25_depth=50,
        rrf_k=60,
        rrf_semantic_weight=1.0,
        rrf_bm25_weight=1.0,
        enable_reranker=False,
        top_k=20,
    )


def default_mvp_element_params(scope_mode: str = "manual_patents") -> ElementRetrievalParams:
    """Return initial Phase 4.5 MVP defaults for independent per-Unsur Retrieval."""
    return ElementRetrievalParams(
        scope_mode=scope_mode,
        query_formulation="element_name_only",
        lexical_query_strategy="target_only",
        candidate_representation="name_only",
        lexical_representation="name_only",
        retrieval_strategy="hybrid_rrf",
        model_key="qwen3-embedding-0.6b-hf-fp16",
        semantic_depth=50,
        bm25_depth=50,
        rrf_k=60,
        rrf_semantic_weight=1.0,
        rrf_bm25_weight=1.0,
        enable_reranker=False,
        top_k=10,
    )


def _resolution_from_session(session: WorkbenchSession) -> SourceIdentityResolution:
    data = session.leakage_resolution
    if not data:
        raise ValueError("Anti-leakage identity is not initialized. Visit Stage 1 (Document Intake) first.")
    return SourceIdentityResolution(
        source_patent_code=data.get("source_patent_code"),
        source_title=data.get("source_title"),
        source_file_name=data.get("source_file_name"),
        is_completed_case=bool(data.get("is_completed_case")),
        excluded_db_patent_ids=tuple(int(x) for x in data.get("excluded_db_patent_ids") or []),
        excluded_duplicate_identities=tuple(data.get("excluded_duplicate_identities") or []),
        total_corpus_patents=int(data.get("total_corpus_patents") or 0),
        eligible_patents_count=int(data.get("eligible_patents_count") or 0),
        total_corpus_elements=int(data.get("total_corpus_elements") or 0),
        eligible_elements_count=int(data.get("eligible_elements_count") or 0),
        validation_status=data.get("validation_status") or "BLOCKED",
        blocker_reason=data.get("blocker_reason"),
        notes=tuple(data.get("notes") or []),
    )


def _is_shared_patent_result_compatible(
    session: WorkbenchSession,
    patent_params: PatentRetrievalParams,
    approved_names: Sequence[str],
    excl_ids: Sequence[int],
) -> bool:
    res = session.patent_retrieval_result
    if not isinstance(res, dict) or res.get("final_ranking") is None:
        return False
    expected_sig = hash_signature(list(approved_names))
    if session.patent_retrieval_signature and session.patent_retrieval_signature != expected_sig:
        return False
    res_excl = sorted(int(x) for x in (res.get("excluded_patent_ids") or []))
    if res_excl != sorted(int(x) for x in excl_ids):
        return False
    # Check effective parameters match if stored on result
    saved_params = res.get("params") or session.patent_retrieval_config or {}
    if saved_params:
        for key in ("query_formulation", "candidate_representation", "retrieval_strategy", "top_k", "enable_reranker"):
            if saved_params.get(key) is not None and saved_params.get(key) != getattr(patent_params, key):
                return False
        if patent_params.retrieval_strategy in {"semantic", "hybrid_rrf"}:
            if saved_params.get("model_key") and saved_params.get("model_key") != patent_params.model_key:
                return False
    return True


def recover_automated_session_artifacts(
    session: WorkbenchSession,
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> dict[str, Any] | None:
    """Hydrate persisted retrieval records, selections, Branch A/B/C outputs, and checkpoint (0 API calls)."""
    if not session.element_retrieval_results_by_id:
        recs = load_session_retrieval_records(session.session_id, state_dir=state_dir)
        if recs:
            session.merge_element_retrieval_results(recs)
    if not session.selected_historical_definitions_by_id:
        sels = load_session_selections(session.session_id, state_dir=state_dir)
        for tid, items in sels.items():
            session.set_target_selections(tid, items)
    if not session.historical_general_definitions_by_id:
        gds = load_session_historical_general_defs(session.session_id, state_dir=state_dir)
        for tid, d in gds.items():
            session.merge_historical_general_definition(tid, d)
    if not session.case_specific_adaptations_by_id:
        csas = load_session_case_specific_adaptations(session.session_id, state_dir=state_dir)
        for tid, d in csas.items():
            session.merge_case_specific_adaptation(tid, d)
    if not session.generated_tanims_by_id:
        gens = load_session_generated_tanims(session.session_id, state_dir=state_dir)
        for tid, d in gens.items():
            session.merge_generated_tanim(tid, d)
    if not session.tanim_review_decisions_by_id and not session.approved_tanims_by_id:
        decs, apps = load_tanim_reviews_and_approvals(session.session_id, state_dir=state_dir)
        if decs:
            session.tanim_review_decisions_by_id.update(decs)
        if apps:
            session.approved_tanims_by_id.update(apps)
    ckpt = load_automated_workflow_checkpoint(session.session_id, state_dir=state_dir)
    if ckpt:
        session.automated_workflow_state = ckpt
    return ckpt


# ---------------------------------------------------------------------------
# Dry-Run Workload Estimator (Zero Live Calls)
# ---------------------------------------------------------------------------

def estimate_automated_workflow_workload(
    session: WorkbenchSession,
    selected_target_ids: Sequence[str],
    *,
    policy_config: AutomatedTanimPolicyConfig,
    patent_params: PatentRetrievalParams,
    element_params: ElementRetrievalParams,
    historical_config: HistoricalGeneralDefinitionConfig,
    case_specific_config: CaseSpecificAdaptationConfig,
    synthesis_config: TanimGenerationConfig,
    cache: WorkbenchCacheStore,
    retrieval_service: WorkbenchRetrievalService | None = None,
    force_recompute_target_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Estimate cache hits, misses, embedding/reranker workload, and LLM calls before execution."""
    approved_refs = session.approved_element_refs()
    approved_names = [r.target_element_name for r in approved_refs]
    ref_by_id = {r.target_element_id: r for r in approved_refs}
    valid_targets = [tid for tid in selected_target_ids if tid in ref_by_id]
    force_set = set(force_recompute_target_ids)

    excl_ids = sorted(int(x) for x in ((session.leakage_resolution or {}).get("excluded_db_patent_ids") or []))
    est_emb_calls = 0
    est_bge_pairs = 0
    est_llm_calls = 0
    cache_hits = 0
    cache_misses = 0

    # Shared Patent-Level Retrieval status
    if _is_shared_patent_result_compatible(session, patent_params, approved_names, excl_ids):
        shared_patent_status = "REUSE_SESSION"
        cache_hits += 1
    else:
        shared_patent_status = "WILL_RUN"
        cache_misses += 1
        if retrieval_service is not None and session.leakage_resolution:
            try:
                resolution = _resolution_from_session(session)
                p_est = retrieval_service.estimate_patent_remote_calls(
                    approved_names, session.invention_title, patent_params, resolution
                )
                if p_est["stage_cache_status"] == "HIT":
                    shared_patent_status = "CACHE_HIT"
                    cache_hits += 1
                    cache_misses -= 1
                est_emb_calls += int(p_est.get("estimated_embedding_calls") or 0)
                est_bge_pairs += int(p_est.get("estimated_bge_pairs_max") or 0)
            except Exception:
                est_emb_calls += 1 if patent_params.retrieval_strategy in {"semantic", "hybrid_rrf"} else 0
        else:
            est_emb_calls += 1 if patent_params.retrieval_strategy in {"semantic", "hybrid_rrf"} else 0
            if patent_params.enable_reranker:
                est_bge_pairs += patent_params.rerank_depth

    tanim_status_map = session.compute_per_element_tanim_status()
    ret_status_map = session.compute_per_element_dependency_status()
    per_target: list[dict[str, Any]] = []

    h_sha = compute_historical_general_def_prompt_sha256(
        historical_config.prompt_version,
        custom_prompts=historical_config.resolved_custom_prompts(),
    )
    c_sha = compute_case_specific_adaptation_prompt_sha256(
        case_specific_config.prompt_version,
        custom_prompts=case_specific_config.resolved_custom_prompts(),
    )

    for tid in valid_targets:
        is_forced = tid in force_set
        r_info = ret_status_map.get(tid) or {}
        t_info = tanim_status_map.get(tid) or {}

        # Retrieval estimate
        ret_stat = "WILL_RUN"
        if not is_forced and r_info.get("status") in {"ready", "incomplete_no_selection"}:
            ret_stat = "REUSE_SESSION"
            cache_hits += 1
        else:
            cache_misses += 1
            if element_params.retrieval_strategy in {"semantic", "hybrid_rrf"}:
                est_emb_calls += 1
            if element_params.enable_reranker:
                est_bge_pairs += element_params.rerank_depth

        # Historical selection estimate
        sels = session.selected_historical_definitions_by_id.get(tid, [])
        if not is_forced and sels and not r_info.get("selection_stale"):
            hist_stat = "REUSE_SESSION"
        elif policy_config.historical_selection_policy == "manual":
            hist_stat = "AWAITING_MANUAL_SELECTION"
        else:
            hist_stat = "AUTO_TOP_N"

        # Branch A estimate
        a_stat = "WILL_RUN"
        if not is_forced and t_info.get("general_def_status") in {"completed", "insufficient_evidence"}:
            a_stat = "REUSE_SESSION"
            cache_hits += 1
        elif not is_forced and sels:
            try:
                hg_in = build_branch_a_input(session, tid)
                hp = _historical_cache_payload(hg_in, historical_config, prompt_sha256=h_sha)
                if cache.check_stage(HISTORICAL_GENERAL_DEF_CACHE_STAGE, hp).status == "HIT":
                    a_stat = "CACHE_HIT"
                    cache_hits += 1
            except Exception:
                pass
        if a_stat == "WILL_RUN":
            if hist_stat != "AWAITING_MANUAL_SELECTION":
                est_llm_calls += 1
                cache_misses += 1

        # Branch B estimate
        b_stat = "WILL_RUN"
        if not is_forced and t_info.get("case_specific_status") in {"completed", "insufficient_evidence"}:
            b_stat = "REUSE_SESSION"
            cache_hits += 1
        elif not is_forced and session.invention_analysis and session.intake_bundle:
            try:
                csa_in = build_branch_b_input(
                    session,
                    tid,
                    extraction_modality_mode=policy_config.extraction_modality_mode,
                    include_search_report=policy_config.include_search_report,
                )
                cp = _case_specific_cache_payload(csa_in, case_specific_config, prompt_sha256=c_sha)
                if cache.check_stage(CASE_SPECIFIC_ADAPTATION_CACHE_STAGE, cp).status == "HIT":
                    b_stat = "CACHE_HIT"
                    cache_hits += 1
            except Exception:
                pass
        if b_stat == "WILL_RUN":
            if hist_stat != "AWAITING_MANUAL_SELECTION":
                est_llm_calls += 1
                cache_misses += 1

        # Branch C estimate
        c_stat = "WILL_RUN"
        if not is_forced and t_info.get("final_tanim_status") in {"completed", "insufficient_evidence"}:
            c_stat = "REUSE_SESSION"
            cache_hits += 1
        elif hist_stat != "AWAITING_MANUAL_SELECTION":
            est_llm_calls += 1
            cache_misses += 1

        per_target.append(
            {
                "target_element_id": tid,
                "target_element_name": ref_by_id[tid].target_element_name,
                "retrieval": ret_stat,
                "historical_selection": hist_stat,
                "branch_a": a_stat,
                "branch_b": b_stat,
                "branch_c": c_stat,
            }
        )

    return {
        "selected_target_ids": valid_targets,
        "selected_target_count": len(valid_targets),
        "shared_patent_status": shared_patent_status,
        "expected_cache_hits": cache_hits,
        "expected_cache_misses": cache_misses,
        "estimated_embedding_requests": est_emb_calls,
        "estimated_reranker_pairs_max": est_bge_pairs,
        "estimated_llm_calls": est_llm_calls,
        "requires_remote_authorization": bool(est_emb_calls > 0 or est_bge_pairs > 0 or est_llm_calls > 0),
        "per_target_estimate": per_target,
        "estimate_note": (
            "Dry-run estimate only. Structured-output repair retries or transient API retries may exceed estimated LLM calls."
        ),
    }


# ---------------------------------------------------------------------------
# Execution, Resume, Single-Target Revision & Export
# ---------------------------------------------------------------------------

def run_automated_tanim_workflow(
    session: WorkbenchSession,
    selected_target_ids: Sequence[str],
    *,
    policy_config: AutomatedTanimPolicyConfig,
    patent_params: PatentRetrievalParams,
    element_params: ElementRetrievalParams,
    historical_config: HistoricalGeneralDefinitionConfig,
    case_specific_config: CaseSpecificAdaptationConfig,
    synthesis_config: TanimGenerationConfig,
    cache: WorkbenchCacheStore,
    recorder: ExecutionTraceRecorder,
    retrieval_service: WorkbenchRetrievalService | None = None,
    historical_llm: Any | None = None,
    case_specific_llm: Any | None = None,
    synthesis_llm: Any | None = None,
    authorize_remote_calls: bool = False,
    force_recompute_target_ids: Sequence[str] = (),
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
    on_agent_event: AgentEventCallback | None = None,
    instance_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Execute the Phase 4.5 automated on-demand workflow reusing existing services & caches."""
    if not session.intake_bundle or not session.invention_analysis:
        raise ValueError("Complete Document Intake and Invention Analysis before running Automated Tanım Generation.")
    approved_refs = session.approved_element_refs()
    if not approved_refs:
        raise ValueError("Approve Tüm Unsurlar before running Automated Tanım Generation.")

    approved_names = [r.target_element_name for r in approved_refs]
    ref_by_id = {r.target_element_id: r for r in approved_refs}
    resolution = _resolution_from_session(session)
    excl_ids = list(resolution.excluded_db_patent_ids)
    force_set = {str(x) for x in force_recompute_target_ids}

    workload = estimate_automated_workflow_workload(
        session,
        selected_target_ids,
        policy_config=policy_config,
        patent_params=patent_params,
        element_params=element_params,
        historical_config=historical_config,
        case_specific_config=case_specific_config,
        synthesis_config=synthesis_config,
        cache=cache,
        retrieval_service=retrieval_service,
        force_recompute_target_ids=force_recompute_target_ids,
    )
    if workload["requires_remote_authorization"] and not authorize_remote_calls:
        raise PermissionError(
            "Explicit remote authorization is required before transmitting inputs to embedding, reranker, or LLM services."
        )

    # Prepare compatible shared patent retrieval seed (reuse session if valid!)
    existing_shared_patent = (
        session.patent_retrieval_result
        if _is_shared_patent_result_compatible(session, patent_params, approved_names, excl_ids)
        else None
    )
    if existing_shared_patent is not None:
        assert_no_leaked_patents(
            [int(r["patent_id"]) for r in (existing_shared_patent.get("final_ranking") or []) if r.get("patent_id") is not None],
            resolution,
            stage_label="automated_shared_patent_reuse",
        )

    # Prepare compatible existing per-target retrieval records & selections (only for selected non-forced targets!)
    ret_status_map = session.compute_per_element_dependency_status()
    seed_ret_by_id: dict[str, dict[str, Any]] = {}
    seed_sel_by_id: dict[str, list[dict[str, Any]]] = {}
    for tid in selected_target_ids:
        if tid in force_set or tid not in ref_by_id:
            continue
        r_info = ret_status_map.get(tid) or {}
        if tid in session.element_retrieval_results_by_id and r_info.get("status") in {"ready", "incomplete_no_selection"}:
            rec = session.element_retrieval_results_by_id[tid]
            assert_no_leaked_patents(
                [int(c.get("historical_patent_id", c.get("patent_id", 0))) for c in (rec.get("final_ranking") or [])],
                resolution,
                stage_label=f"automated_elem_reuse_{tid}",
            )
            seed_ret_by_id[tid] = dict(rec)
        if tid in session.selected_historical_definitions_by_id and session.selected_historical_definitions_by_id[tid] and not r_info.get("selection_stale"):
            sels = list(session.selected_historical_definitions_by_id[tid])
            validate_selections_anti_leakage({tid: sels}, excl_ids)
            seed_sel_by_id[tid] = sels

    def _patent_retrieval_fn(_state: Mapping[str, Any]) -> dict[str, Any]:
        if retrieval_service is None:
            raise RuntimeError("No retrieval service configured for Patent-Level Retrieval.")
        res = retrieval_service.run_patent_retrieval(
            approved_names,
            title=session.invention_title,
            params=patent_params,
            resolution=resolution,
            recorder=recorder,
            instance_fingerprint=instance_fingerprint,
        )
        session.patent_retrieval_config = patent_params.to_dict()
        session.patent_retrieval_result = dict(res)
        session.patent_retrieval_signature = hash_signature(approved_names)
        return dict(res)

    def _element_retrieval_fn(tid: str, scope_ids: list[int] | None, _state: Mapping[str, Any]) -> dict[str, Any]:
        if retrieval_service is None:
            raise RuntimeError(f"No retrieval service configured for Element-Level Retrieval ({tid}).")
        eff_scope_mode = "manual_patents" if scope_ids else element_params.scope_mode
        eff_elem_params = ElementRetrievalParams(**{**element_params.__dict__, "scope_mode": eff_scope_mode})
        stage6_ranking = (session.patent_retrieval_result or {}).get("final_ranking") or []
        out = retrieval_service.run_element_retrieval(
            [ref_by_id[tid]],
            all_invention_elements=approved_names,
            params=eff_elem_params,
            resolution=resolution,
            stage6_ranking=stage6_ranking,
            stage7_selected_ids=scope_ids or [],
            recorder=recorder,
            invention_scope_id=session.session_id,
            force_recompute=(tid in force_set),
            instance_fingerprint=instance_fingerprint,
            on_target_complete=lambda t_id, rec: save_target_retrieval_record(
                session.session_id, t_id, rec, state_dir=state_dir
            ),
        )
        per_id = out.get("per_element_by_id") or {}
        if tid not in per_id:
            raise RuntimeError(f"Element-Level Retrieval did not return a record for {tid!r}.")
        t_rec = dict(per_id[tid])
        if t_rec.get("status") != "failed":
            session.merge_element_retrieval_results({tid: t_rec}, config=eff_elem_params.to_dict())
        return t_rec

    def _tanim_generation_fn(tid: str, selected_defs: list[dict[str, Any]], _state: Mapping[str, Any]) -> dict[str, Any]:
        validate_selections_anti_leakage({tid: selected_defs}, excl_ids)
        session.set_target_selections(tid, selected_defs)
        save_target_selections(
            session.session_id,
            session.selected_historical_definitions_by_id,
            state_dir=state_dir,
        )
        if tid in force_set:
            errors: dict[str, str] = {}
            ran: list[str] = []
            try:
                run_historical_general_definition_for_target(
                    session,
                    tid,
                    config=historical_config,
                    cache=cache,
                    recorder=recorder,
                    llm=historical_llm,
                    force_recompute=True,
                    state_dir=state_dir,
                    on_agent_event=on_agent_event,
                )
                ran.append("general_definition")
            except (StructuredOutputIncompatibleError, MultimodalUnsupportedError):
                raise
            except Exception as exc:
                errors["general_definition"] = f"{type(exc).__name__}: {exc}"
            try:
                run_case_specific_adaptation_for_target(
                    session,
                    tid,
                    config=case_specific_config,
                    cache=cache,
                    recorder=recorder,
                    extraction_modality_mode=policy_config.extraction_modality_mode,
                    include_search_report=policy_config.include_search_report,
                    llm=case_specific_llm,
                    force_recompute=True,
                    state_dir=state_dir,
                    on_agent_event=on_agent_event,
                )
                ran.append("case_specific_adaptation")
            except (StructuredOutputIncompatibleError, MultimodalUnsupportedError):
                raise
            except Exception as exc:
                errors["case_specific_adaptation"] = f"{type(exc).__name__}: {exc}"
            if not errors:
                try:
                    run_final_tanim_synthesis_for_target(
                        session,
                        tid,
                        config=synthesis_config,
                        cache=cache,
                        recorder=recorder,
                        llm=synthesis_llm,
                        force_recompute=True,
                        state_dir=state_dir,
                        on_agent_event=on_agent_event,
                    )
                    ran.append("final_tanim")
                except (StructuredOutputIncompatibleError, MultimodalUnsupportedError):
                    raise
                except Exception as exc:
                    errors["final_tanim"] = f"{type(exc).__name__}: {exc}"
            return {
                "target_element_id": tid,
                "stages_executed": ran,
                "errors": errors,
                "generated_tanim": session.generated_tanims_by_id.get(tid),
            }

        return run_missing_tanim_stages_for_target(
            session,
            tid,
            historical_config=historical_config,
            case_specific_config=case_specific_config,
            synthesis_config=synthesis_config,
            cache=cache,
            recorder=recorder,
            extraction_modality_mode=policy_config.extraction_modality_mode,
            include_search_report=policy_config.include_search_report,
            historical_llm=historical_llm,
            case_specific_llm=case_specific_llm,
            synthesis_llm=synthesis_llm,
            state_dir=state_dir,
            on_agent_event=on_agent_event,
        )

    graph = build_automated_tanim_orchestration_graph(
        patent_retrieval_fn=_patent_retrieval_fn,
        element_retrieval_fn=_element_retrieval_fn,
        tanim_generation_fn=_tanim_generation_fn,
        use_interrupts=False,
        enable_review_interrupt=False,
    )
    run_id = f"autowf-{uuid.uuid4().hex[:8]}"
    init_state = {
        "schema_version": AUTOMATED_WORKFLOW_SCHEMA_VERSION,
        "invention_scope_id": session.session_id,
        "source_patent_code": session.source_patent_code,
        "excluded_patent_ids": excl_ids,
        "policy_config": policy_config.model_dump(),
        "approved_elements": list(session.approved_elements),
        "selected_target_ids": list(selected_target_ids),
        "force_recompute_target_ids": sorted(force_set),
        "shared_patent_retrieval_result": existing_shared_patent,
        "selected_patent_ids": list(session.selected_patent_ids),
        "selected_patents_meta": list(session.selected_patents_meta),
        "element_retrieval_by_id": seed_ret_by_id,
        "historical_selections_by_id": seed_sel_by_id,
    }
    final_state = dict(graph.invoke(init_state, config={"configurable": {"thread_id": run_id}}))

    # Sync selected patent scope back to session (preserving human-approved labeling honestly)
    if final_state.get("selected_patent_ids"):
        session.selected_patent_ids = [int(x) for x in final_state["selected_patent_ids"]]
        session.selected_patents_meta = list(final_state.get("selected_patents_meta") or [])
        session.selected_patents_signature = hash_signature(
            [r.get("patent_id") for r in ((session.patent_retrieval_result or {}).get("final_ranking") or [])]
        )

    # Compact serializable checkpoint (exclude bulky duplicated payloads already persisted per-target)
    checkpoint = {
        "schema_version": AUTOMATED_WORKFLOW_SCHEMA_VERSION,
        "run_id": run_id,
        "updated_at": _utc_now_iso(),
        "workflow_status": final_state.get("workflow_status"),
        "paused_reason": final_state.get("paused_reason"),
        "paused_target_ids": list(final_state.get("paused_target_ids") or []),
        "selected_target_ids": list(final_state.get("selected_target_ids") or []),
        "shared_patent_retrieval_reused": bool(final_state.get("shared_patent_retrieval_reused")),
        "patent_selection_info": final_state.get("patent_selection_info") or {},
        "historical_selection_info_by_id": final_state.get("historical_selection_info_by_id") or {},
        "target_statuses_by_id": final_state.get("target_statuses_by_id") or {},
        "target_errors_by_id": final_state.get("target_errors_by_id") or {},
        "summary": final_state.get("summary") or {},
        "policy_metadata": policy_config.to_metadata_dict(),
        "patent_params": patent_params.to_dict(),
        "element_params": element_params.to_dict(),
    }
    session.automated_workflow_state = checkpoint
    save_automated_workflow_checkpoint(session.session_id, checkpoint, state_dir=state_dir)
    session.sync_recorder(recorder)
    return checkpoint


def resume_automated_tanim_workflow(
    session: WorkbenchSession,
    *,
    policy_config: AutomatedTanimPolicyConfig,
    patent_params: PatentRetrievalParams,
    element_params: ElementRetrievalParams,
    historical_config: HistoricalGeneralDefinitionConfig,
    case_specific_config: CaseSpecificAdaptationConfig,
    synthesis_config: TanimGenerationConfig,
    cache: WorkbenchCacheStore,
    recorder: ExecutionTraceRecorder,
    retrieval_service: WorkbenchRetrievalService | None = None,
    historical_llm: Any | None = None,
    case_specific_llm: Any | None = None,
    synthesis_llm: Any | None = None,
    authorize_remote_calls: bool = False,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
    on_agent_event: AgentEventCallback | None = None,
    instance_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Resume from saved checkpoint, skipping already-completed valid targets."""
    ckpt = recover_automated_session_artifacts(session, state_dir=state_dir) or {}
    targets = list(ckpt.get("selected_target_ids") or [])
    if not targets:
        raise ValueError("No saved automated workflow targets found to resume.")
    prev_statuses = ckpt.get("target_statuses_by_id") or {}
    # Re-run only targets that are NOT already completed/approved (completed ones are reused via state/cache).
    pending_or_paused = [
        tid
        for tid in targets
        if prev_statuses.get(tid) not in {"completed", "completed_with_warnings", "approved"}
    ]
    run_targets = pending_or_paused or targets
    return run_automated_tanim_workflow(
        session,
        run_targets,
        policy_config=policy_config,
        patent_params=patent_params,
        element_params=element_params,
        historical_config=historical_config,
        case_specific_config=case_specific_config,
        synthesis_config=synthesis_config,
        cache=cache,
        recorder=recorder,
        retrieval_service=retrieval_service,
        historical_llm=historical_llm,
        case_specific_llm=case_specific_llm,
        synthesis_llm=synthesis_llm,
        authorize_remote_calls=authorize_remote_calls,
        state_dir=state_dir,
        on_agent_event=on_agent_event,
        instance_fingerprint=instance_fingerprint,
    )


def revise_single_target_tanim(
    session: WorkbenchSession,
    target_element_id: str,
    *,
    feedback: str,
    synthesis_config: TanimGenerationConfig,
    cache: WorkbenchCacheStore,
    recorder: ExecutionTraceRecorder,
    synthesis_llm: Any | None = None,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
    on_agent_event: AgentEventCallback | None = None,
) -> dict[str, Any]:
    """Regenerate ONLY one target's Final Tanım synthesis with revision feedback."""
    from apps.developer_workbench.services.tanim_generation_service import apply_tanim_human_review

    if not feedback or not feedback.strip():
        raise ValueError("Provide explicit revision feedback before revising a target Tanım.")
    apply_tanim_human_review(
        session,
        target_element_id=target_element_id,
        action="revise",
        feedback=feedback.strip(),
        state_dir=state_dir,
    )
    return run_final_tanim_synthesis_for_target(
        session,
        target_element_id,
        config=synthesis_config,
        cache=cache,
        recorder=recorder,
        revision_feedback=feedback.strip(),
        llm=synthesis_llm,
        force_recompute=True,
        state_dir=state_dir,
        on_agent_event=on_agent_event,
    )


def build_target_progress_rows(
    session: WorkbenchSession,
    selected_target_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Build compact per-target progress rows combining retrieval, selection & Phase 4.3 states."""
    ret_map = session.compute_per_element_dependency_status()
    tanim_map = session.compute_per_element_tanim_status()
    wf_state = session.automated_workflow_state or {}
    wf_statuses = wf_state.get("target_statuses_by_id") or {}
    wf_errors = wf_state.get("target_errors_by_id") or {}
    target_order = [r.target_element_id for r in session.approved_element_refs()]
    if selected_target_ids is not None:
        sel_set = set(selected_target_ids)
        target_order = [tid for tid in target_order if tid in sel_set]

    rows: list[dict[str, Any]] = []
    for tid in target_order:
        ri = ret_map.get(tid) or {}
        ti = tanim_map.get(tid) or {}
        ret_rec = session.element_retrieval_results_by_id.get(tid) or {}
        gd = session.historical_general_definitions_by_id.get(tid) or {}
        csa = session.case_specific_adaptations_by_id.get(tid) or {}
        gen = session.generated_tanims_by_id.get(tid) or {}

        def _stage_lbl(raw: str | None, cached: bool) -> str:
            if raw == "completed" and cached:
                return "cached"
            if raw == "not_run" or not raw:
                return "pending"
            return str(raw)

        hist_sel_status = (
            "awaiting_selection"
            if wf_statuses.get(tid) == "awaiting_selection"
            else ("stale" if ri.get("selection_stale") else (f"selected ({ti.get('selected_history_count', 0)})" if ti.get("history_ready") else "pending"))
        )
        rows.append(
            {
                "ID": tid,
                "Target": ti.get("target_element_name") or ri.get("target_element_name") or tid,
                "Retrieval": (
                    "failed"
                    if ri.get("status") == "failed"
                    else ("stale" if ri.get("is_stale") else ("cached" if ret_rec.get("cache_hit") else ("completed" if ret_rec else "pending")))
                ),
                "Hist. Sel": hist_sel_status,
                "A": _stage_lbl(ti.get("general_def_status"), bool(gd.get("cache_hit"))),
                "B": _stage_lbl(ti.get("case_specific_status"), bool(csa.get("cache_hit"))),
                "Final": _stage_lbl(ti.get("final_tanim_status"), bool(gen.get("cache_hit"))),
                "Validation": ti.get("validation_status") or "pending",
                "Review": ti.get("human_review_status") or "pending",
                "Error": wf_errors.get(tid) or "",
            }
        )
    return rows


def export_approved_tanims_for_istem_generation(session: WorkbenchSession) -> dict[str, Any]:
    """Export ONLY explicitly human-approved Tanım records for future Phase 5.1 İstem Generation."""
    approved_records: list[dict[str, Any]] = []
    skipped_unapproved: list[str] = []
    for ref in session.approved_element_refs():
        tid = ref.target_element_id
        app = session.approved_tanims_by_id.get(tid)
        if not app or app.get("needs_renewed_review"):
            skipped_unapproved.append(tid)
            continue
        approved_records.append(
            {
                "invention_scope_id": session.session_id,
                "target_element_id": tid,
                "target_element_name": app.get("target_element_name") or ref.target_element_name,
                "tanim_run_id": app.get("tanim_run_id"),
                "review_decision_id": app.get("review_decision_id"),
                "original_generated_tanim": app.get("original_generated_tanim"),
                "final_approved_tanim": app.get("final_approved_tanim"),
                "was_human_edited": bool(app.get("was_human_edited")),
                "has_unresolved_references": bool(app.get("has_unresolved_references")),
                "reference_mapping_snapshot": list(app.get("reference_mapping_snapshot") or []),
                "validation_report": app.get("validation_report"),
                "approved_at": app.get("approved_at"),
            }
        )
    return {
        "schema_version": "approved_tanims_export_for_istem_v1",
        "exported_at": _utc_now_iso(),
        "session_id": session.session_id,
        "source_patent_code": session.source_patent_code,
        "entry_mode": session.entry_mode,
        "approved_count": len(approved_records),
        "skipped_unapproved_or_stale_count": len(skipped_unapproved),
        "skipped_unapproved_target_ids": skipped_unapproved,
        "ready_for_istem_generation": bool(
            approved_records and not any(r["has_unresolved_references"] for r in approved_records)
        ),
        "approved_tanims": approved_records,
    }
