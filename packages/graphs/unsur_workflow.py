"""Initial LangGraph StateGraph for multi-document Unsur extraction with HITL."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Callable, Literal, TypedDict
import unicodedata

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from packages.agents.element_suggestions import run_element_suggestions
from packages.agents.invention_analysis import run_invention_analysis
from packages.domain.unsur import (
    ElementReviewDecision,
    InventionAnalysisResult,
    SourceDocument,
)
from packages.models.llms.base import StructuredChatModel
from packages.prompts.unsur_extraction import DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION
from packages.rag.ingestion.validators import collapse_whitespace

ReviewStatus = Literal["pending", "approved", "revise_requested", "cancelled"]
RouteDecision = Literal["approve", "revise", "cancel"]
AgentEventStatus = Literal["started", "completed", "failed"]
AgentEventCallback = Callable[[dict[str, Any]], None]

INVENTION_ANALYSIS_AGENT_NAME = "Invention Analysis Agent"
UNSUR_SUGGESTIONS_AGENT_NAME = "Unsur Suggestions Agent"


def _emit_agent_event(
    callback: AgentEventCallback | None,
    *,
    status: AgentEventStatus,
    agent_name: str,
    node_name: str,
    latency_seconds: float | None = None,
    error: str | None = None,
) -> None:
    if callback is None:
        return
    payload: dict[str, Any] = {
        "status": status,
        "agent_name": agent_name,
        "node_name": node_name,
    }
    if latency_seconds is not None:
        payload["latency_seconds"] = round(float(latency_seconds), 4)
    if error is not None:
        payload["error"] = error
    callback(payload)


class UnsurWorkflowState(TypedDict, total=False):
    """JSON-serializable state shared across Unsur extraction workflow nodes."""

    project_id: str
    source_documents: list[dict[str, Any]]
    normalized_documents: list[dict[str, Any]]
    invention_analysis: dict[str, Any]
    prompt_version: str
    suggested_elements: dict[str, Any]
    revision_count: int
    review_status: ReviewStatus
    review_feedback: str | None
    approved_elements: list[dict[str, Any]]


def _normalize_document_text(text: str) -> str:
    """Apply minimal NFC and whitespace cleanup without parsing PDFs or OCR."""
    nfc = unicodedata.normalize("NFC", text)
    return collapse_whitespace(nfc)


def _document_intake(state: UnsurWorkflowState) -> dict[str, Any]:
    raw_documents = state.get("source_documents") or []
    if not raw_documents:
        raise ValueError("source_documents must contain at least one document.")

    seen_ids: set[str] = set()
    seen_image_ids: set[str] = set()
    normalized_documents: list[dict[str, Any]] = []
    for raw_doc in raw_documents:
        doc = SourceDocument.model_validate(raw_doc)
        if doc.document_id in seen_ids:
            raise ValueError(f"Duplicate document_id in source_documents: {doc.document_id!r}")
        seen_ids.add(doc.document_id)

        for img in doc.images:
            if img.image_id in seen_image_ids:
                raise ValueError(
                    f"Duplicate image_id across source_documents: {img.image_id!r}"
                )
            seen_image_ids.add(img.image_id)
            if not Path(img.local_path).is_file():
                raise FileNotFoundError(
                    f"Source image file not found for {img.image_id!r}: {img.local_path}"
                )

        normalized_text = _normalize_document_text(doc.text)
        normalized_doc = doc.model_copy(update={"text": normalized_text})
        normalized_documents.append(normalized_doc.model_dump())

    return {
        "normalized_documents": normalized_documents,
        "revision_count": state.get("revision_count", 0),
        "review_status": "pending",
    }


def _load_normalized_documents(state: UnsurWorkflowState) -> list[SourceDocument]:
    raw_docs = state.get("normalized_documents") or []
    return [SourceDocument.model_validate(item) for item in raw_docs]


def route_after_review(state: UnsurWorkflowState) -> RouteDecision:
    """Map persisted review status to the next conditional edge after review."""
    status = state.get("review_status")
    if status == "approved":
        return "approve"
    if status == "revise_requested":
        return "revise"
    if status == "cancelled":
        return "cancel"
    raise ValueError(f"Unexpected review_status for routing: {status!r}")


def build_unsur_workflow(
    llm: StructuredChatModel,
    *,
    prompt_version: str = DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    on_agent_event: AgentEventCallback | None = None,
) -> Any:
    """Build and compile the Phase 2.1 Unsur extraction StateGraph."""

    def invention_analysis_node(state: UnsurWorkflowState) -> dict[str, Any]:
        documents = _load_normalized_documents(state)
        _emit_agent_event(
            on_agent_event,
            status="started",
            agent_name=INVENTION_ANALYSIS_AGENT_NAME,
            node_name="invention_analysis",
        )
        t0 = time.perf_counter()
        try:
            result = run_invention_analysis(documents, llm)
        except Exception as exc:
            _emit_agent_event(
                on_agent_event,
                status="failed",
                agent_name=INVENTION_ANALYSIS_AGENT_NAME,
                node_name="invention_analysis",
                latency_seconds=time.perf_counter() - t0,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        _emit_agent_event(
            on_agent_event,
            status="completed",
            agent_name=INVENTION_ANALYSIS_AGENT_NAME,
            node_name="invention_analysis",
            latency_seconds=time.perf_counter() - t0,
        )
        return {"invention_analysis": result.model_dump()}

    def suggest_elements_node(state: UnsurWorkflowState) -> dict[str, Any]:
        documents = _load_normalized_documents(state)
        raw_analysis = state.get("invention_analysis")
        analysis = (
            InventionAnalysisResult.model_validate(raw_analysis)
            if raw_analysis is not None
            else None
        )
        _emit_agent_event(
            on_agent_event,
            status="started",
            agent_name=UNSUR_SUGGESTIONS_AGENT_NAME,
            node_name="suggest_elements",
        )
        t0 = time.perf_counter()
        try:
            used_version, result = run_element_suggestions(
                documents,
                llm,
                invention_analysis=analysis,
                review_feedback=state.get("review_feedback"),
                prompt_version=prompt_version,
            )
        except Exception as exc:
            _emit_agent_event(
                on_agent_event,
                status="failed",
                agent_name=UNSUR_SUGGESTIONS_AGENT_NAME,
                node_name="suggest_elements",
                latency_seconds=time.perf_counter() - t0,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        _emit_agent_event(
            on_agent_event,
            status="completed",
            agent_name=UNSUR_SUGGESTIONS_AGENT_NAME,
            node_name="suggest_elements",
            latency_seconds=time.perf_counter() - t0,
        )
        return {
            "prompt_version": used_version,
            "suggested_elements": result.model_dump(),
            "revision_count": state.get("revision_count", 0) + 1,
            "review_status": "pending",
        }

    def review_elements_node(state: UnsurWorkflowState) -> dict[str, Any]:
        # Keep everything before interrupt() pure and side-effect-free because
        # LangGraph re-runs the node from the start upon Command(resume=...).
        review_payload = {
            "project_id": state.get("project_id"),
            "revision_count": state.get("revision_count", 0),
            "prompt_version": state.get("prompt_version"),
            "invention_analysis": state.get("invention_analysis"),
            "suggested_elements": state.get("suggested_elements"),
            "allowed_actions": ["approve", "revise", "cancel"],
        }
        resume_payload = interrupt(review_payload)
        decision = ElementReviewDecision.model_validate(resume_payload)

        if decision.action == "approve":
            if decision.approved_elements is not None:
                approved = [elem.model_dump() for elem in decision.approved_elements]
            else:
                suggested = state.get("suggested_elements") or {}
                approved = list(suggested.get("elements") or [])
            return {
                "review_status": "approved",
                "review_feedback": decision.feedback,
                "approved_elements": approved,
            }

        if decision.action == "revise":
            return {
                "review_status": "revise_requested",
                "review_feedback": decision.feedback,
                "approved_elements": [],
            }

        return {
            "review_status": "cancelled",
            "review_feedback": decision.feedback,
            "approved_elements": [],
        }

    builder = StateGraph(UnsurWorkflowState)
    builder.add_node("document_intake", _document_intake)
    builder.add_node("invention_analysis", invention_analysis_node)
    builder.add_node("suggest_elements", suggest_elements_node)
    builder.add_node("review_elements", review_elements_node)

    builder.add_edge(START, "document_intake")
    builder.add_edge("document_intake", "invention_analysis")
    builder.add_edge("invention_analysis", "suggest_elements")
    builder.add_edge("suggest_elements", "review_elements")
    builder.add_conditional_edges(
        "review_elements",
        route_after_review,
        {
            "approve": END,
            "revise": "suggest_elements",
            "cancel": END,
        },
    )

    resolved_checkpointer = checkpointer if checkpointer is not None else InMemorySaver()
    return builder.compile(checkpointer=resolved_checkpointer)
