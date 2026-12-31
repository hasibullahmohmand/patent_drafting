"""LangGraph StateGraph for Phase 4.3 Two-Branch Tanım Generation with HITL interrupt/resume."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from packages.agents.element_definitions import (
    CaseSpecificAdaptationConfig,
    TanimGenerationConfig,
    build_case_specific_dependency_snapshot,
    rerender_tanim_with_updated_references,
    run_case_specific_adaptation,
    run_tanim_generation,
)
from packages.agents.knowledge_aggregation import (
    HistoricalGeneralDefinitionConfig,
    build_historical_general_def_dependency_snapshot,
    run_historical_general_definition,
)
from packages.domain.tanim import (
    ApprovedTanimRecord,
    CaseSpecificAdaptationInput,
    CaseSpecificAdaptationOutput,
    GeneratedTanimRecord,
    HistoricalGeneralDefinitionInput,
    HistoricalGeneralDefinitionOutput,
    TanimGenerationInput,
    TanimReviewDecision,
    UnsurReferenceMapping,
    build_initial_reference_mappings,
    extract_historical_reference_numbers,
    validate_generated_tanim_record,
    validate_human_edited_tanim,
)
from packages.domain.unsur import ExtractedElement
from packages.graphs.unsur_workflow import AgentEventCallback
from packages.models.llms.base import StructuredChatModel
from packages.prompts.case_specific_adaptation import (
    compute_case_specific_adaptation_prompt_sha256,
)
from packages.prompts.historical_general_definition import (
    compute_historical_general_def_prompt_sha256,
)


class TanimWorkflowState(TypedDict, total=False):
    """JSON-serializable state shared across two-branch Tanım Generation nodes."""

    invention_scope_id: str
    target_element_id: str
    target_element_name: str
    all_approved_elements: list[dict[str, Any]]
    reference_mappings: list[dict[str, Any]]
    historical_input: dict[str, Any]
    case_specific_input: dict[str, Any]
    terminology_notes: list[str]
    revision_feedback: str | None

    general_definition: dict[str, Any]
    case_specific_adaptation: dict[str, Any]
    branches_ready: bool
    branch_failure_reason: str | None

    generated_tanim_record: dict[str, Any]
    validation_status: str
    human_review_status: str
    review_decision: dict[str, Any]
    approved_tanim_record: dict[str, Any]


def route_after_branch_validation(state: TanimWorkflowState) -> Literal["synthesize", "stop_failed"]:
    return "synthesize" if state.get("branches_ready") else "stop_failed"


def route_after_tanim_review(state: TanimWorkflowState) -> Literal["end", "revise"]:
    if state.get("human_review_status") == "revise_requested":
        return "revise"
    return "end"


def build_tanim_generation_graph(
    llm: StructuredChatModel,
    *,
    historical_llm: StructuredChatModel | None = None,
    case_specific_llm: StructuredChatModel | None = None,
    synthesis_llm: StructuredChatModel | None = None,
    historical_config: HistoricalGeneralDefinitionConfig | None = None,
    case_specific_config: CaseSpecificAdaptationConfig | None = None,
    synthesis_config: TanimGenerationConfig | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    on_agent_event: AgentEventCallback | None = None,
) -> Any:
    """Build and compile the Phase 4.3 two-branch Tanım Generation StateGraph."""
    h_llm = historical_llm or llm
    c_llm = case_specific_llm or llm
    s_llm = synthesis_llm or llm
    h_cfg = historical_config or HistoricalGeneralDefinitionConfig()
    c_cfg = case_specific_config or CaseSpecificAdaptationConfig()
    s_cfg = synthesis_config or TanimGenerationConfig()

    def prepare_target_context_node(state: TanimWorkflowState) -> dict[str, Any]:
        hg_in = HistoricalGeneralDefinitionInput.model_validate(state["historical_input"])
        csa_in = CaseSpecificAdaptationInput.model_validate(state["case_specific_input"])
        if hg_in.target_element_id != csa_in.target_element.element_id:
            raise ValueError(
                f"Target mismatch between branches: {hg_in.target_element_id!r} != {csa_in.target_element.element_id!r}."
            )
        synced_maps = build_initial_reference_mappings(
            csa_in.all_approved_elements,
            state.get("reference_mappings") or csa_in.reference_mappings,
        )
        return {
            "invention_scope_id": csa_in.invention_scope_id,
            "target_element_id": csa_in.target_element.element_id,
            "target_element_name": csa_in.target_element.canonical_name,
            "all_approved_elements": [e.model_dump() for e in csa_in.all_approved_elements],
            "reference_mappings": [m.model_dump() for m in synced_maps],
        }

    def resolve_historical_general_definition_node(state: TanimWorkflowState) -> dict[str, Any]:
        hg_in = HistoricalGeneralDefinitionInput.model_validate(state["historical_input"])
        h_sha = compute_historical_general_def_prompt_sha256(
            h_cfg.prompt_version,
            custom_prompts=h_cfg.resolved_custom_prompts(),
        )
        expected_dep = build_historical_general_def_dependency_snapshot(hg_in, h_cfg, prompt_sha256=h_sha)

        existing = state.get("general_definition")
        if isinstance(existing, dict):
            try:
                parsed_ex = HistoricalGeneralDefinitionOutput.model_validate(existing)
                if (
                    parsed_ex.execution_status in {"completed", "insufficient_evidence"}
                    and not parsed_ex.is_stale
                    and parsed_ex.dependency_snapshot == expected_dep
                ):
                    return {"general_definition": parsed_ex.model_dump()}
            except Exception:
                pass

        out = run_historical_general_definition(
            hg_in,
            h_llm,
            config=h_cfg,
            on_agent_event=on_agent_event,
        )
        return {"general_definition": out.model_dump()}

    def resolve_case_specific_adaptation_node(state: TanimWorkflowState) -> dict[str, Any]:
        csa_in = CaseSpecificAdaptationInput.model_validate(state["case_specific_input"])
        c_sha = compute_case_specific_adaptation_prompt_sha256(
            c_cfg.prompt_version,
            custom_prompts=c_cfg.resolved_custom_prompts(),
        )
        expected_dep = build_case_specific_dependency_snapshot(csa_in, c_cfg, prompt_sha256=c_sha)

        existing = state.get("case_specific_adaptation")
        if isinstance(existing, dict):
            try:
                parsed_ex = CaseSpecificAdaptationOutput.model_validate(existing)
                if (
                    parsed_ex.execution_status in {"completed", "insufficient_evidence"}
                    and not parsed_ex.is_stale
                    and parsed_ex.dependency_snapshot == expected_dep
                ):
                    return {"case_specific_adaptation": parsed_ex.model_dump()}
            except Exception:
                pass

        out = run_case_specific_adaptation(
            csa_in,
            c_llm,
            config=c_cfg,
            on_agent_event=on_agent_event,
        )
        return {"case_specific_adaptation": out.model_dump()}

    def validate_branch_results_node(state: TanimWorkflowState) -> dict[str, Any]:
        gd = HistoricalGeneralDefinitionOutput.model_validate(state["general_definition"])
        csa = CaseSpecificAdaptationOutput.model_validate(state["case_specific_adaptation"])
        reasons: list[str] = []
        if gd.execution_status == "failed":
            reasons.append(f"Branch A failed: {gd.error_message or 'unknown'}")
        if csa.execution_status == "failed":
            reasons.append(f"Branch B failed: {csa.error_message or 'unknown'}")
        return {
            "branches_ready": len(reasons) == 0,
            "branch_failure_reason": "; ".join(reasons) if reasons else None,
        }

    def synthesize_tanim_node(state: TanimWorkflowState) -> dict[str, Any]:
        hg_in = HistoricalGeneralDefinitionInput.model_validate(state["historical_input"])
        gd = HistoricalGeneralDefinitionOutput.model_validate(state["general_definition"])
        csa = CaseSpecificAdaptationOutput.model_validate(state["case_specific_adaptation"])
        elems = [ExtractedElement.model_validate(e) for e in state.get("all_approved_elements") or []]
        maps = [UnsurReferenceMapping.model_validate(m) for m in state.get("reference_mappings") or []]
        tanim_in = TanimGenerationInput(
            invention_scope_id=str(state["invention_scope_id"]),
            target_element_id=str(state["target_element_id"]),
            target_element_name=str(state["target_element_name"]),
            general_definition=gd,
            case_specific_adaptation=csa,
            all_approved_elements=elems,
            reference_mappings=maps,
            terminology_notes=list(state.get("terminology_notes") or []),
            revision_feedback=state.get("revision_feedback"),
        )
        hist_nums = extract_historical_reference_numbers(hg_in.selected_historical_definitions)
        rec = run_tanim_generation(
            tanim_in,
            s_llm,
            config=s_cfg,
            historical_reference_numbers=hist_nums,
            on_agent_event=on_agent_event,
        )
        return {
            "generated_tanim_record": rec.model_dump(),
            "validation_status": rec.validation_status,
            "human_review_status": rec.human_review_status,
        }

    def resolve_unsur_references_node(state: TanimWorkflowState) -> dict[str, Any]:
        hg_in = HistoricalGeneralDefinitionInput.model_validate(state["historical_input"])
        rec = GeneratedTanimRecord.model_validate(state["generated_tanim_record"])
        elems = [ExtractedElement.model_validate(e) for e in state.get("all_approved_elements") or []]
        maps = [UnsurReferenceMapping.model_validate(m) for m in state.get("reference_mappings") or []]
        hist_nums = extract_historical_reference_numbers(hg_in.selected_historical_definitions)
        rerendered = rerender_tanim_with_updated_references(
            rec,
            elems,
            maps,
            historical_reference_numbers=hist_nums,
        )
        return {"generated_tanim_record": rerendered.model_dump()}

    def validate_tanim_node(state: TanimWorkflowState) -> dict[str, Any]:
        hg_in = HistoricalGeneralDefinitionInput.model_validate(state["historical_input"])
        rec = GeneratedTanimRecord.model_validate(state["generated_tanim_record"])
        elems = [ExtractedElement.model_validate(e) for e in state.get("all_approved_elements") or []]
        maps = [UnsurReferenceMapping.model_validate(m) for m in state.get("reference_mappings") or []]
        tanim_in = TanimGenerationInput(
            invention_scope_id=str(state["invention_scope_id"]),
            target_element_id=str(state["target_element_id"]),
            target_element_name=str(state["target_element_name"]),
            general_definition=rec.general_definition,
            case_specific_adaptation=rec.case_specific_adaptation,
            all_approved_elements=elems,
            reference_mappings=maps,
            terminology_notes=list(state.get("terminology_notes") or []),
            revision_feedback=state.get("revision_feedback"),
        )
        hist_nums = extract_historical_reference_numbers(hg_in.selected_historical_definitions)
        report = validate_generated_tanim_record(rec, tanim_in, historical_reference_numbers=hist_nums)
        status = (
            "failed"
            if rec.execution_status == "failed"
            else (
                "insufficient_evidence"
                if rec.generation_status == "insufficient_evidence"
                else ("invalid" if not report.is_valid else ("valid_with_warnings" if report.warnings else "valid"))
            )
        )
        updated = rec.model_copy(update={"validation_report": report, "validation_status": status})
        return {
            "generated_tanim_record": updated.model_dump(),
            "validation_status": status,
        }

    def human_review_node(state: TanimWorkflowState) -> dict[str, Any]:
        rec = GeneratedTanimRecord.model_validate(state["generated_tanim_record"])
        payload = {
            "invention_scope_id": rec.invention_scope_id,
            "target_element_id": rec.target_element_id,
            "target_element_name": rec.target_element_name,
            "tanim_run_id": rec.tanim_run_id,
            "generated_tanim": rec.generated_tanim,
            "validation_status": rec.validation_status,
            "allowed_actions": ["approve", "edit_and_approve", "revise", "reject"],
        }
        resume = interrupt(payload)
        decision = TanimReviewDecision.model_validate(resume)

        if decision.action == "revise":
            updated_rec = rec.model_copy(update={"human_review_status": "revise_requested"})
            return {
                "generated_tanim_record": updated_rec.model_dump(),
                "human_review_status": "revise_requested",
                "revision_feedback": decision.feedback,
                "review_decision": decision.model_dump(),
            }

        if decision.action == "reject":
            updated_rec = rec.model_copy(update={"human_review_status": "rejected"})
            return {
                "generated_tanim_record": updated_rec.model_dump(),
                "human_review_status": "rejected",
                "review_decision": decision.model_dump(),
            }

        elems = [ExtractedElement.model_validate(e) for e in state.get("all_approved_elements") or []]
        maps = (
            list(decision.updated_reference_mappings)
            if decision.updated_reference_mappings is not None
            else [UnsurReferenceMapping.model_validate(m) for m in state.get("reference_mappings") or []]
        )
        hg_in = HistoricalGeneralDefinitionInput.model_validate(state["historical_input"])
        hist_nums = extract_historical_reference_numbers(hg_in.selected_historical_definitions)

        was_edited = decision.action == "edit_and_approve" and bool(decision.edited_tanim_text)
        final_text = decision.edited_tanim_text.strip() if was_edited and decision.edited_tanim_text else rec.generated_tanim
        val_rep = (
            validate_human_edited_tanim(
                final_text,
                elems,
                maps,
                historical_reference_numbers=hist_nums,
            )
            if was_edited
            else rec.validation_report
        )
        h_status = "approved_edited" if was_edited else "approved"
        approved = ApprovedTanimRecord(
            invention_scope_id=rec.invention_scope_id,
            target_element_id=rec.target_element_id,
            target_element_name=rec.target_element_name,
            tanim_run_id=rec.tanim_run_id,
            review_decision_id=decision.review_id,
            original_general_definition_text=rec.general_definition.candidate_general_definition_phrase,
            original_case_specific_adaptation_text=rec.case_specific_adaptation.case_specific_adaptation_phrase,
            original_synthesized_tanim_with_ids=rec.synthesized_tanim_with_element_ids,
            original_generated_tanim=rec.generated_tanim,
            final_approved_tanim=final_text,
            was_human_edited=was_edited,
            reference_mapping_snapshot=maps,
            has_unresolved_references=bool(val_rep and val_rep.unresolved_reference_element_ids),
            validation_report=val_rep,
        )
        updated_rec = rec.model_copy(update={"human_review_status": h_status})
        return {
            "generated_tanim_record": updated_rec.model_dump(),
            "human_review_status": h_status,
            "review_decision": decision.model_copy(update={"post_edit_validation_report": val_rep}).model_dump(),
            "approved_tanim_record": approved.model_dump(),
        }

    builder = StateGraph(TanimWorkflowState)
    builder.add_node("prepare_target_context", prepare_target_context_node)
    builder.add_node("resolve_historical_general_definition", resolve_historical_general_definition_node)
    builder.add_node("resolve_case_specific_adaptation", resolve_case_specific_adaptation_node)
    builder.add_node("validate_branch_results", validate_branch_results_node)
    builder.add_node("synthesize_tanim", synthesize_tanim_node)
    builder.add_node("resolve_unsur_references", resolve_unsur_references_node)
    builder.add_node("validate_tanim", validate_tanim_node)
    builder.add_node("human_review", human_review_node)

    builder.add_edge(START, "prepare_target_context")
    builder.add_edge("prepare_target_context", "resolve_historical_general_definition")
    builder.add_edge("resolve_historical_general_definition", "resolve_case_specific_adaptation")
    builder.add_edge("resolve_case_specific_adaptation", "validate_branch_results")
    builder.add_conditional_edges(
        "validate_branch_results",
        route_after_branch_validation,
        {
            "synthesize": "synthesize_tanim",
            "stop_failed": END,
        },
    )
    builder.add_edge("synthesize_tanim", "resolve_unsur_references")
    builder.add_edge("resolve_unsur_references", "validate_tanim")
    builder.add_edge("validate_tanim", "human_review")
    builder.add_conditional_edges(
        "human_review",
        route_after_tanim_review,
        {
            "revise": "synthesize_tanim",
            "end": END,
        },
    )

    resolved_checkpointer = checkpointer if checkpointer is not None else InMemorySaver()
    return builder.compile(checkpointer=resolved_checkpointer)
