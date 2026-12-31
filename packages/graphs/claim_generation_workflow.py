"""LangGraph StateGraph for Phase 5 Evidence-Grounded Turkish Patent Claim Generation."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from packages.agents.claims import (
    AgentEventCallback,
    ClaimGenerationConfig,
    apply_claim_review_decision,
    build_and_validate_claim_dependency_graph,
    run_claim_draft_revision,
    run_claim_drafting,
    run_claim_feature_analysis,
    run_claim_planning,
    run_claim_validation,
)
from packages.domain.claims import (
    ClaimDependencyGraph,
    ClaimFeatureAnalysisResult,
    ClaimGenerationInput,
    ClaimGenerationResult,
    ClaimPlan,
    ClaimReviewDecision,
    ClaimValidationResult,
    DraftedClaim,
    render_istemler_text,
)
from packages.models.llms.base import StructuredChatModel


class ClaimGenerationWorkflowState(TypedDict, total=False):
    """JSON-serializable state for the Phase 5 LangGraph workflow."""

    claim_input: dict[str, Any]
    feature_analysis: dict[str, Any]
    claim_plan: dict[str, Any]
    dependency_graph: dict[str, Any]
    drafted_claims: list[dict[str, Any]]
    validation_result: dict[str, Any]
    generation_result: dict[str, Any]
    review_decisions: list[dict[str, Any]]

    plan_revision_count: int
    draft_revision_count: int
    plan_revision_feedback: list[str]
    plan_revision_requested: bool
    plan_revision_reason: str | None
    last_review_action: str | None
    lifecycle_status: str
    error_message: str | None


def build_claim_generation_graph(
    llm: StructuredChatModel,
    *,
    config: ClaimGenerationConfig | None = None,
    feature_llm: StructuredChatModel | None = None,
    planner_llm: StructuredChatModel | None = None,
    drafter_llm: StructuredChatModel | None = None,
    validator_llm: StructuredChatModel | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    enable_review_interrupt: bool = False,
    on_agent_event: AgentEventCallback | None = None,
) -> Any:
    """Build and compile the Phase 5 LangGraph StateGraph.

    Flow:
        prepare_claim_input -> analyze_claim_features -> plan_claims
        -> build_dependency_graph -> validate_dependency_graph
        --(invalid & retries left)--> plan_claims
        --(valid)--> draft_claims
        --(plan_revision_requested & retries left)--> plan_claims
        --> validate_claims
        --(plan_revision_needed & retries left)--> plan_claims
        --(repairable & retries left)--> revise_draft -> validate_claims
        --> human_claim_review (optional HITL interrupt)
        --(expert edit/regen/deps)--> revalidate_after_review -> human_claim_review
        --> finalize_istemler -> END
    """
    cfg = config or ClaimGenerationConfig()
    f_llm = feature_llm or llm
    p_llm = planner_llm or llm
    d_llm = drafter_llm or llm
    v_llm = validator_llm or llm

    def prepare_claim_input_node(state: ClaimGenerationWorkflowState) -> dict[str, Any]:
        inp = ClaimGenerationInput.model_validate(state["claim_input"])
        return {
            "claim_input": inp.model_dump(),
            "plan_revision_count": int(state.get("plan_revision_count") or 0),
            "draft_revision_count": int(state.get("draft_revision_count") or 0),
            "plan_revision_feedback": list(state.get("plan_revision_feedback") or []),
            "review_decisions": list(state.get("review_decisions") or []),
            "plan_revision_requested": False,
            "plan_revision_reason": None,
            "lifecycle_status": "generated_draft",
        }

    def analyze_claim_features_node(state: ClaimGenerationWorkflowState) -> dict[str, Any]:
        inp = ClaimGenerationInput.model_validate(state["claim_input"])
        existing = state.get("feature_analysis")
        if existing:
            fa = ClaimFeatureAnalysisResult.model_validate(existing)
            return {"feature_analysis": fa.model_dump()}
        fa = run_claim_feature_analysis(inp, f_llm, config=cfg, on_agent_event=on_agent_event)
        return {"feature_analysis": fa.model_dump()}

    def plan_claims_node(state: ClaimGenerationWorkflowState) -> dict[str, Any]:
        inp = ClaimGenerationInput.model_validate(state["claim_input"])
        fa = ClaimFeatureAnalysisResult.model_validate(state["feature_analysis"])
        rev_count = int(state.get("plan_revision_count") or 0)
        feedback = list(state.get("plan_revision_feedback") or [])
        plan = run_claim_planning(
            inp,
            fa,
            p_llm,
            config=cfg,
            revision_feedback=feedback or None,
            revision_number=rev_count,
            on_agent_event=on_agent_event,
        )
        return {
            "claim_plan": plan.model_dump(),
            "plan_revision_requested": False,
            "plan_revision_reason": None,
        }

    def build_dependency_graph_node(state: ClaimGenerationWorkflowState) -> dict[str, Any]:
        plan = ClaimPlan.model_validate(state["claim_plan"])
        fa = ClaimFeatureAnalysisResult.model_validate(state["feature_analysis"])
        graph = build_and_validate_claim_dependency_graph(plan, fa)
        return {"dependency_graph": graph.model_dump()}

    def validate_dependency_graph_node(state: ClaimGenerationWorkflowState) -> dict[str, Any]:
        graph = ClaimDependencyGraph.model_validate(state["dependency_graph"])
        if graph.is_valid:
            return {"error_message": None}
        errs = [f"[{e.code}] {e.message}" for e in graph.errors]
        rev_count = int(state.get("plan_revision_count") or 0)
        return {
            "plan_revision_count": rev_count + 1,
            "plan_revision_feedback": errs,
            "lifecycle_status": "needs_review",
            "error_message": "; ".join(errs[:5]),
        }

    def route_after_graph_validation(
        state: ClaimGenerationWorkflowState,
    ) -> Literal["draft_claims", "plan_claims", "human_claim_review"]:
        graph = ClaimDependencyGraph.model_validate(state["dependency_graph"])
        if graph.is_valid:
            return "draft_claims"
        if int(state.get("plan_revision_count") or 0) <= cfg.max_plan_revisions:
            return "plan_claims"
        return "human_claim_review"

    def draft_claims_node(state: ClaimGenerationWorkflowState) -> dict[str, Any]:
        inp = ClaimGenerationInput.model_validate(state["claim_input"])
        fa = ClaimFeatureAnalysisResult.model_validate(state["feature_analysis"])
        plan = ClaimPlan.model_validate(state["claim_plan"])
        graph = ClaimDependencyGraph.model_validate(state["dependency_graph"])
        drafted, raw_out, _meta = run_claim_drafting(
            inp,
            fa,
            plan,
            graph,
            d_llm,
            config=cfg,
            on_agent_event=on_agent_event,
        )
        if raw_out.plan_revision_requested:
            rev_count = int(state.get("plan_revision_count") or 0)
            reason = raw_out.plan_revision_reason or "Drafting agent requested plan revision."
            return {
                "plan_revision_requested": True,
                "plan_revision_reason": reason,
                "plan_revision_count": rev_count + 1,
                "plan_revision_feedback": [f"Drafting agent inconsistency: {reason}"],
            }
        return {
            "drafted_claims": [c.model_dump() for c in drafted],
            "plan_revision_requested": False,
            "plan_revision_reason": None,
            "lifecycle_status": "generated_draft",
        }

    def route_after_drafting(
        state: ClaimGenerationWorkflowState,
    ) -> Literal["plan_claims", "validate_claims"]:
        if state.get("plan_revision_requested") and int(state.get("plan_revision_count") or 0) <= cfg.max_plan_revisions:
            return "plan_claims"
        return "validate_claims"

    def validate_claims_node(state: ClaimGenerationWorkflowState) -> dict[str, Any]:
        inp = ClaimGenerationInput.model_validate(state["claim_input"])
        fa = ClaimFeatureAnalysisResult.model_validate(state["feature_analysis"])
        graph = ClaimDependencyGraph.model_validate(state["dependency_graph"])
        claims = [DraftedClaim.model_validate(c) for c in state.get("drafted_claims") or []]
        val_res = run_claim_validation(
            claims,
            graph,
            inp,
            fa,
            llm=v_llm if cfg.enable_semantic_validation else None,
            config=cfg,
            on_agent_event=on_agent_event,
        )
        status = (
            "needs_review"
            if val_res.blocks_export or val_res.validation_status == "invalid"
            else "validated_draft"
        )
        updates: dict[str, Any] = {
            "validation_result": val_res.model_dump(),
            "lifecycle_status": status,
        }
        if val_res.plan_revision_needed:
            updates["plan_revision_feedback"] = list(val_res.revision_instructions) or [
                e.message for e in val_res.errors[:5]
            ]
        return updates

    def route_after_validation(
        state: ClaimGenerationWorkflowState,
    ) -> Literal["plan_claims", "revise_draft", "human_claim_review"]:
        val_raw = state.get("validation_result")
        if not val_raw:
            return "human_claim_review"
        val_res = ClaimValidationResult.model_validate(val_raw)
        if val_res.is_valid:
            return "human_claim_review"
        if val_res.plan_revision_needed and int(state.get("plan_revision_count") or 0) < cfg.max_plan_revisions:
            return "plan_claims"
        if int(state.get("draft_revision_count") or 0) < cfg.max_draft_revisions and state.get("drafted_claims"):
            return "revise_draft"
        return "human_claim_review"

    def revise_draft_node(state: ClaimGenerationWorkflowState) -> dict[str, Any]:
        inp = ClaimGenerationInput.model_validate(state["claim_input"])
        fa = ClaimFeatureAnalysisResult.model_validate(state["feature_analysis"])
        plan = ClaimPlan.model_validate(state["claim_plan"])
        graph = ClaimDependencyGraph.model_validate(state["dependency_graph"])
        claims = [DraftedClaim.model_validate(c) for c in state.get("drafted_claims") or []]
        val_res = ClaimValidationResult.model_validate(state["validation_result"])
        rev_claims, meta = run_claim_draft_revision(
            claims,
            val_res,
            inp,
            fa,
            plan,
            graph,
            d_llm,
            config=cfg,
            on_agent_event=on_agent_event,
        )
        d_count = int(state.get("draft_revision_count") or 0) + 1
        updates: dict[str, Any] = {
            "drafted_claims": [c.model_dump() for c in rev_claims],
            "draft_revision_count": d_count,
        }
        if meta.get("plan_revision_requested"):
            updates["plan_revision_requested"] = True
            updates["plan_revision_count"] = int(state.get("plan_revision_count") or 0) + 1
            updates["plan_revision_feedback"] = [str(meta.get("plan_revision_reason") or "Revision requested plan update.")]
        return updates

    def _build_result(state: ClaimGenerationWorkflowState) -> ClaimGenerationResult:
        inp = ClaimGenerationInput.model_validate(state["claim_input"])
        graph = ClaimDependencyGraph.model_validate(state["dependency_graph"])
        claims = [DraftedClaim.model_validate(c) for c in state.get("drafted_claims") or []]
        val_res = (
            ClaimValidationResult.model_validate(state["validation_result"])
            if state.get("validation_result")
            else None
        )
        decisions = [ClaimReviewDecision.model_validate(d) for d in state.get("review_decisions") or []]
        istemler = render_istemler_text(claims) if claims else ""
        lifecycle = state.get("lifecycle_status") or ("validated_draft" if (val_res and val_res.is_valid) else "needs_review")
        return ClaimGenerationResult(
            invention_id=inp.invention_id,
            invention_scope_id=inp.invention_scope_id,
            claim_style=inp.claim_style,
            claims=claims,
            dependency_graph=graph,
            validation_status=val_res.validation_status if val_res else "invalid",
            validation_result=val_res,
            review_status=lifecycle,  # type: ignore[arg-type]
            review_decisions=decisions,
            istemler_text=istemler,
            execution_metadata={
                "provider": cfg.provider,
                "model": cfg.model,
                "prompt_version": cfg.prompt_version,
                "plan_revision_count": int(state.get("plan_revision_count") or 0),
                "draft_revision_count": int(state.get("draft_revision_count") or 0),
            },
        )

    def human_claim_review_node(state: ClaimGenerationWorkflowState) -> dict[str, Any]:
        result = _build_result(state)
        if not enable_review_interrupt:
            # Never auto-approve unreviewed claims.
            honest_status = "validated_draft" if (result.validation_result and result.validation_result.is_valid) else "needs_review"
            result = result.model_copy(update={"review_status": honest_status})
            return {
                "generation_result": result.model_dump(),
                "lifecycle_status": honest_status,
                "last_review_action": None,
            }

        inp = ClaimGenerationInput.model_validate(state["claim_input"])
        fa = ClaimFeatureAnalysisResult.model_validate(state["feature_analysis"])
        payload = {
            "invention_id": result.invention_id,
            "claim_count": len(result.claims),
            "validation_status": result.validation_status,
            "review_status": result.review_status,
            "allowed_actions": ["accept", "edit", "reject", "regenerate", "modify_dependencies", "approve_all"],
        }
        resume = interrupt(payload)
        decision = ClaimReviewDecision.model_validate(resume)
        updated = apply_claim_review_decision(
            result,
            decision,
            inp,
            fa,
            llm=d_llm if decision.action == "regenerate" else None,
            config=cfg if decision.action == "regenerate" else None,
        )
        return {
            "drafted_claims": [c.model_dump() for c in updated.claims],
            "dependency_graph": updated.dependency_graph.model_dump(),
            "validation_result": updated.validation_result.model_dump() if updated.validation_result else None,
            "generation_result": updated.model_dump(),
            "review_decisions": [d.model_dump() for d in updated.review_decisions],
            "lifecycle_status": updated.review_status,
            "last_review_action": decision.action,
        }

    def route_after_review(
        state: ClaimGenerationWorkflowState,
    ) -> Literal["revalidate_after_review", "finalize_istemler"]:
        action = state.get("last_review_action")
        if action in {"edit", "modify_dependencies", "regenerate", "accept"}:
            return "revalidate_after_review"
        return "finalize_istemler"

    def revalidate_after_review_node(state: ClaimGenerationWorkflowState) -> dict[str, Any]:
        # Deterministic revalidation already ran inside apply_claim_review_decision; sync result
        result = _build_result(state)
        return {"generation_result": result.model_dump()}

    def finalize_istemler_node(state: ClaimGenerationWorkflowState) -> dict[str, Any]:
        result = _build_result(state)
        return {"generation_result": result.model_dump()}

    builder = StateGraph(ClaimGenerationWorkflowState)
    builder.add_node("prepare_claim_input", prepare_claim_input_node)
    builder.add_node("analyze_claim_features", analyze_claim_features_node)
    builder.add_node("plan_claims", plan_claims_node)
    builder.add_node("build_dependency_graph", build_dependency_graph_node)
    builder.add_node("validate_dependency_graph", validate_dependency_graph_node)
    builder.add_node("draft_claims", draft_claims_node)
    builder.add_node("validate_claims", validate_claims_node)
    builder.add_node("revise_draft", revise_draft_node)
    builder.add_node("human_claim_review", human_claim_review_node)
    builder.add_node("revalidate_after_review", revalidate_after_review_node)
    builder.add_node("finalize_istemler", finalize_istemler_node)

    builder.add_edge(START, "prepare_claim_input")
    builder.add_edge("prepare_claim_input", "analyze_claim_features")
    builder.add_edge("analyze_claim_features", "plan_claims")
    builder.add_edge("plan_claims", "build_dependency_graph")
    builder.add_edge("build_dependency_graph", "validate_dependency_graph")
    builder.add_conditional_edges(
        "validate_dependency_graph",
        route_after_graph_validation,
        {
            "draft_claims": "draft_claims",
            "plan_claims": "plan_claims",
            "human_claim_review": "human_claim_review",
        },
    )
    builder.add_conditional_edges(
        "draft_claims",
        route_after_drafting,
        {"plan_claims": "plan_claims", "validate_claims": "validate_claims"},
    )
    builder.add_conditional_edges(
        "validate_claims",
        route_after_validation,
        {
            "plan_claims": "plan_claims",
            "revise_draft": "revise_draft",
            "human_claim_review": "human_claim_review",
        },
    )
    builder.add_edge("revise_draft", "validate_claims")
    builder.add_conditional_edges(
        "human_claim_review",
        route_after_review,
        {
            "revalidate_after_review": "revalidate_after_review",
            "finalize_istemler": "finalize_istemler",
        },
    )
    builder.add_edge("revalidate_after_review", "human_claim_review")
    builder.add_edge("finalize_istemler", END)

    saver = checkpointer if checkpointer is not None else InMemorySaver()
    return builder.compile(checkpointer=saver)
