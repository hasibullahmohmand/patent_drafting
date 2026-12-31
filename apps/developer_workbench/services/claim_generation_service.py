"""Developer Workbench service layer for Phase 5 Claim Generation (İstemler)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping
import uuid

from apps.developer_workbench.services.session_store import (
    DEFAULT_STATE_STORE_DIR,
    load_claim_generation_artifacts,
    save_claim_generation_artifacts,
)
from apps.developer_workbench.services.trace_recorder import ExecutionTraceRecorder
from apps.developer_workbench.state.session_state import WorkbenchSession, hash_signature
from packages.agents.claims import (
    AgentEventCallback,
    ClaimGenerationConfig,
    apply_claim_review_decision,
)
from packages.domain.claims import (
    ClaimFeatureAnalysisResult,
    ClaimGenerationInput,
    ClaimGenerationResult,
    ClaimInputPriorArtContext,
    ClaimReviewAction,
    ClaimReviewDecision,
    ClaimStyle,
    DependencyMode,
    assemble_claim_generation_input,
)
from packages.graphs.claim_generation_workflow import build_claim_generation_graph
from packages.models.llms.base import LLMConfig, create_chat_model, load_llm_config


def compute_claim_generation_signature(session: WorkbenchSession) -> str:
    """Compute dependency signature for Stage 13 staleness tracking."""
    return hash_signature(
        {
            "approved_elements": [
                (e.get("element_id"), e.get("canonical_name"))
                for e in session.approved_elements
            ],
            "approved_tanims": {
                k: (v.get("final_approved_tanim"), v.get("needs_renewed_review"))
                for k, v in sorted(session.approved_tanims_by_id.items())
            },
            "ref_mappings": {
                k: (v.get("reference_number"), v.get("status"))
                for k, v in sorted(session.unsur_reference_mappings_by_id.items())
            },
        }
    )


def build_claim_input_from_session(
    session: WorkbenchSession,
    *,
    include_unapproved_drafts: bool = False,
    claim_style: ClaimStyle = "ile_karakterize_edilen",
) -> ClaimGenerationInput:
    """Construct ClaimGenerationInput directly from Phase 4.5 WorkbenchSession state."""
    if not session.invention_analysis:
        raise ValueError("Invention Analysis (Stage 2) is required before Phase 5 Claim Generation.")
    if not session.approved_elements:
        raise ValueError("Approved Unsurlar (Stage 3) are required before Phase 5 Claim Generation.")

    intake_docs = (session.intake_bundle or {}).get("source_documents") or []
    leak_info = session.leakage_resolution or {}
    excluded_ids = [int(x) for x in (leak_info.get("excluded_db_patent_ids") or [])]

    retrieved_patents: list[dict[str, Any]] = []
    for meta in session.selected_patents_meta or []:
        retrieved_patents.append(
            {
                "patent_id": meta.get("patent_id"),
                "patent_code": meta.get("patent_code"),
                "title": meta.get("title"),
                "source": "retrieved_reference_patent_not_current_invention",
            }
        )

    pa_ctx = ClaimInputPriorArtContext(
        prior_art_summary=(session.invention_analysis or {}).get("prior_art_summary"),
        retrieved_reference_patents=retrieved_patents,
        confirmed_distinguishing_points=[],
        uncertain_distinctions=[],
        excluded_patent_ids=excluded_ids,
    )

    title = (
        session.invention_title
        or (session.intake_bundle or {}).get("invention_title")
        or session.source_patent_code
        or session.session_id
    )
    inv_id = session.source_patent_code or session.session_id

    return assemble_claim_generation_input(
        invention_id=inv_id,
        invention_scope_id=session.session_id,
        invention_title=str(title),
        invention_analysis=session.invention_analysis,
        approved_elements=session.approved_elements,
        approved_tanims=session.approved_tanims_by_id,
        generated_tanims=session.generated_tanims_by_id,
        case_specific_adaptations=session.case_specific_adaptations_by_id,
        reference_mappings=session.get_reference_mappings(),
        source_documents=intake_docs,
        prior_art_context=pa_ctx,
        claim_style=claim_style,
        source_patent_code=session.source_patent_code,
        include_unapproved_drafts=include_unapproved_drafts,
    )


def run_claim_generation_for_session(
    session: WorkbenchSession,
    *,
    config: ClaimGenerationConfig | None = None,
    llm: Any | None = None,
    include_unapproved_drafts: bool = False,
    authorize_remote_calls: bool = False,
    recorder: ExecutionTraceRecorder | None = None,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
    on_agent_event: AgentEventCallback | None = None,
) -> ClaimGenerationResult:
    """Execute Phase 5 LangGraph workflow on session state without mutating Phase 4.5 outputs."""
    if llm is None and not authorize_remote_calls:
        raise PermissionError(
            "Explicit authorize_remote_calls=True is required before invoking the configured LLM for Phase 5."
        )

    eff_cfg = config
    eff_llm = llm
    if eff_llm is None:
        env_cfg: LLMConfig = load_llm_config()
        eff_llm = create_chat_model(env_cfg)
        if eff_cfg is None:
            eff_cfg = ClaimGenerationConfig(
                provider=env_cfg.provider,
                model=env_cfg.model,
                reasoning_effort=env_cfg.reasoning_effort,
                temperature=env_cfg.temperature,
                max_tokens=env_cfg.max_tokens,
                timeout_seconds=env_cfg.timeout_seconds,
                max_retries=env_cfg.max_retries,
            )
    elif eff_cfg is None:
        eff_cfg = ClaimGenerationConfig()

    claim_input = build_claim_input_from_session(
        session,
        include_unapproved_drafts=include_unapproved_drafts,
        claim_style=eff_cfg.claim_style,
    )
    if not claim_input.tanims:
        raise ValueError(
            "No finalized/approved Tanımlar found for Phase 5. Approve Tanımlar in Stage 11 "
            "(or explicitly enable unapproved draft Tanımlar for developer preview)."
        )

    run_id = f"claims-{uuid.uuid4().hex[:8]}"
    graph = build_claim_generation_graph(
        eff_llm,
        config=eff_cfg,
        enable_review_interrupt=False,
        on_agent_event=on_agent_event,
    )

    rec = recorder or session.get_recorder()
    rec.record(
        stage_name="İstem Generation (Phase 5)",
        service_or_agent="claim_generation_workflow",
        symbol_name="build_claim_generation_graph",
        file_path="packages/graphs/claim_generation_workflow.py",
        langgraph_node="prepare_claim_input",
        operation_status="executed",
        model=f"{eff_cfg.provider}:{eff_cfg.model}" if eff_cfg.provider else eff_cfg.model,
        inputs_summary={"run_id": run_id, "tanim_count": len(claim_input.tanims)},
    )

    try:
        final_state = dict(
            graph.invoke(
                {"claim_input": claim_input.model_dump()},
                config={"configurable": {"thread_id": run_id}},
            )
        )
    except Exception as exc:
        rec.record(
            stage_name="İstem Generation (Phase 5)",
            service_or_agent="claim_generation_workflow",
            symbol_name="build_claim_generation_graph",
            file_path="packages/graphs/claim_generation_workflow.py",
            langgraph_node="error",
            operation_status="failed",
            error_detail=f"{type(exc).__name__}: {exc}",
        )
        session.sync_recorder(rec)
        raise

    result = ClaimGenerationResult.model_validate(final_state["generation_result"])
    session.claim_generation_config = eff_cfg.to_safe_dict()
    session.claim_input_snapshot = claim_input.model_dump()
    session.claim_feature_analysis = final_state.get("feature_analysis")
    session.claim_plan = final_state.get("claim_plan")
    session.claim_dependency_graph = final_state.get("dependency_graph")
    session.claim_generation_result = result.model_dump()
    session.claim_validation_result = final_state.get("validation_result")
    session.claim_review_decisions = [d.model_dump() for d in result.review_decisions]
    session.claim_generation_signature = compute_claim_generation_signature(session)
    session.sync_recorder(rec)

    save_claim_generation_artifacts(
        session.session_id,
        input_snapshot=session.claim_input_snapshot,
        feature_analysis=session.claim_feature_analysis,
        claim_plan=session.claim_plan,
        dependency_graph=session.claim_dependency_graph,
        generation_result=session.claim_generation_result,
        validation_report=session.claim_validation_result,
        review_decisions=session.claim_review_decisions,
        istemler_text=result.istemler_text,
        state_dir=state_dir,
    )
    return result


def recover_claim_generation_artifacts(
    session: WorkbenchSession,
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> dict[str, Any]:
    """Hydrate session Phase 5 fields from atomic disk persistence if empty in memory."""
    loaded = load_claim_generation_artifacts(session.session_id, state_dir=state_dir)
    if not loaded:
        return {}
    if not session.claim_input_snapshot and loaded.get("input_snapshot"):
        session.claim_input_snapshot = loaded["input_snapshot"]
    if not session.claim_feature_analysis and loaded.get("feature_analysis"):
        session.claim_feature_analysis = loaded["feature_analysis"]
    if not session.claim_plan and loaded.get("claim_plan"):
        session.claim_plan = loaded["claim_plan"]
    if not session.claim_dependency_graph and loaded.get("dependency_graph"):
        session.claim_dependency_graph = loaded["dependency_graph"]
    if not session.claim_generation_result and loaded.get("generation_result"):
        session.claim_generation_result = loaded["generation_result"]
    if not session.claim_validation_result and loaded.get("validation_report"):
        session.claim_validation_result = loaded["validation_report"]
    if not session.claim_review_decisions and loaded.get("review_decisions"):
        session.claim_review_decisions = list(loaded["review_decisions"])
    return loaded


def apply_session_claim_review(
    session: WorkbenchSession,
    *,
    action: ClaimReviewAction,
    claim_number: int | None = None,
    edited_claim_text: str | None = None,
    updated_depends_on: list[int] | None = None,
    updated_dependency_mode: DependencyMode | None = None,
    feedback: str | None = None,
    reviewer_role: str = "developer",
    llm: Any | None = None,
    config: ClaimGenerationConfig | None = None,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> ClaimGenerationResult:
    """Apply an HITL review decision to session claims, revalidate, and persist."""
    if not session.claim_generation_result or not session.claim_input_snapshot or not session.claim_feature_analysis:
        raise ValueError("No Phase 5 claim generation result exists in the current session.")
    current = ClaimGenerationResult.model_validate(session.claim_generation_result)
    claim_input = ClaimGenerationInput.model_validate(session.claim_input_snapshot)
    fa = ClaimFeatureAnalysisResult.model_validate(session.claim_feature_analysis)
    role_literal = "domain_expert" if reviewer_role == "domain_expert" else "developer"
    decision = ClaimReviewDecision(
        review_id=f"crev-{uuid.uuid4().hex[:8]}",
        action=action,
        claim_number=claim_number,
        edited_claim_text=edited_claim_text,
        updated_depends_on=updated_depends_on,
        updated_dependency_mode=updated_dependency_mode,
        feedback=feedback,
        reviewer_role=role_literal,
    )
    updated = apply_claim_review_decision(
        current,
        decision,
        claim_input,
        fa,
        llm=llm,
        config=config,
    )
    session.claim_generation_result = updated.model_dump()
    session.claim_dependency_graph = updated.dependency_graph.model_dump()
    session.claim_validation_result = (
        updated.validation_result.model_dump() if updated.validation_result else None
    )
    session.claim_review_decisions = [d.model_dump() for d in updated.review_decisions]
    if updated.review_status == "expert_approved":
        session.approved_claim_set = updated.model_dump()
    save_claim_generation_artifacts(
        session.session_id,
        dependency_graph=session.claim_dependency_graph,
        generation_result=session.claim_generation_result,
        validation_report=session.claim_validation_result,
        review_decisions=session.claim_review_decisions,
        istemler_text=updated.istemler_text,
        state_dir=state_dir,
    )
    return updated


def load_read_only_ground_truth_claims_for_comparison(
    session: WorkbenchSession,
    *,
    eval_root: Path | str = Path("data/evaluation"),
) -> dict[str, Any] | None:
    """Mode B post-generation read-only ground truth loader (NEVER exposed before generation)."""
    if session.entry_mode != "completed_case" or not session.source_patent_code:
        return None
    if not session.claim_generation_result:
        return None
    from packages.evaluation.claim_ground_truth import extract_patent_ground_truth_claims

    try:
        gt = extract_patent_ground_truth_claims(
            session.source_patent_code,
            eval_root=eval_root,
        )
        return gt.model_dump()
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "patent_id": session.source_patent_code}
