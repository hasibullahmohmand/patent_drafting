"""LangGraph subgraph for checkpointable per-Unsur Knowledge Aggregation (Phase 4.1)."""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from packages.agents.knowledge_aggregation import (
    KnowledgeAggregationConfig,
    run_knowledge_aggregation,
)
from packages.domain.retrieval import TargetKnowledgeAggregationInput
from packages.graphs.unsur_workflow import AgentEventCallback
from packages.models.llms.base import StructuredChatModel
from packages.prompts.knowledge_aggregation import prepare_knowledge_aggregation_context


class KnowledgeAggregationGraphState(TypedDict, total=False):
    """JSON-serializable state for one per-Unsur Knowledge Aggregation execution."""

    ka_input: dict[str, Any]
    context_summary: dict[str, Any]
    knowledge_packet: dict[str, Any]
    readiness_state: str
    is_valid: bool


def build_knowledge_aggregation_graph(
    llm: StructuredChatModel,
    *,
    config: KnowledgeAggregationConfig,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    on_agent_event: AgentEventCallback | None = None,
) -> Any:
    """Build and compile the independent per-Unsur Knowledge Aggregation StateGraph."""

    def prepare_context_node(state: KnowledgeAggregationGraphState) -> dict[str, Any]:
        ka_input = TargetKnowledgeAggregationInput.model_validate(state["ka_input"])
        prepared = prepare_knowledge_aggregation_context(
            ka_input,
            max_historical_references=config.max_historical_references,
            max_input_tokens=config.max_input_tokens,
            configured_output_budget=int(config.max_tokens or 0),
            context_preparation_strategy=config.context_preparation_strategy,
        )
        return {"context_summary": prepared.to_summary_dict()}

    def aggregate_knowledge_node(state: KnowledgeAggregationGraphState) -> dict[str, Any]:
        ka_input = TargetKnowledgeAggregationInput.model_validate(state["ka_input"])
        packet = run_knowledge_aggregation(
            ka_input,
            llm,
            config=config,
            on_agent_event=on_agent_event,
        )
        return {"knowledge_packet": packet.model_dump()}

    def validate_packet_node(state: KnowledgeAggregationGraphState) -> dict[str, Any]:
        pkt = state.get("knowledge_packet") or {}
        rep = pkt.get("validation_report") or {}
        return {
            "readiness_state": str(pkt.get("readiness_state") or "execution_failed"),
            "is_valid": bool(rep.get("is_valid", False)),
        }

    builder = StateGraph(KnowledgeAggregationGraphState)
    builder.add_node("prepare_context", prepare_context_node)
    builder.add_node("aggregate_knowledge", aggregate_knowledge_node)
    builder.add_node("validate_packet", validate_packet_node)

    builder.add_edge(START, "prepare_context")
    builder.add_edge("prepare_context", "aggregate_knowledge")
    builder.add_edge("aggregate_knowledge", "validate_packet")
    builder.add_edge("validate_packet", END)

    return builder.compile(checkpointer=checkpointer)
