"""Build the element-definition slice of the drafting workflow as a LangGraph ``StateGraph``.

``build_drafting_graph`` wires the six nodes in order and stops early when intake finds no usable
input or review approves no elements. ``build_single_node_graph`` wraps one node in its own graph so
an agent can be evaluated independently on oracle inputs, with the same tracing as end-to-end runs.
Hosted tracing is refused before any graph is built. Later stages (claims, critic, paraphrase,
specification) can be appended through ``extra_nodes`` without touching the existing nodes.
"""

from __future__ import annotations

from collections.abc import Callable

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from evaluation.tracing.guard import ensure_no_hosted_tracing
from graphs.drafting.config import DraftingConfig
from graphs.drafting.nodes import DraftingDeps, make_nodes
from graphs.drafting.state import DraftingState

NODE_ORDER = ("document_intake", "suggest_elements", "review_elements", "contextual_rag", "element_definitions", "review_definitions")


def _after_intake(state: dict) -> str:
    return "suggest_elements" if (state.get("intake") or {}).get("status") == "ok" else END


def _after_element_review(state: dict) -> str:
    return "contextual_rag" if state.get("approved_elements") else END


def build_drafting_graph(cfg: DraftingConfig, deps: DraftingDeps, *, checkpointer=None,
                         extra_nodes: list[tuple[str, Callable]] | None = None):
    ensure_no_hosted_tracing()
    nodes = make_nodes(cfg, deps)
    graph = StateGraph(DraftingState)
    for name in NODE_ORDER:
        graph.add_node(name, nodes[name])
    graph.add_edge(START, "document_intake")
    graph.add_conditional_edges("document_intake", _after_intake, ["suggest_elements", END])
    graph.add_edge("suggest_elements", "review_elements")
    graph.add_conditional_edges("review_elements", _after_element_review, ["contextual_rag", END])
    graph.add_edge("contextual_rag", "element_definitions")
    graph.add_edge("element_definitions", "review_definitions")
    last = "review_definitions"
    for name, fn in extra_nodes or []:  # future stages, e.g. ("draft_claims", fn)
        graph.add_node(name, fn)
        graph.add_edge(last, name)
        last = name
    graph.add_edge(last, END)
    return graph.compile(checkpointer=checkpointer or InMemorySaver())


def build_single_node_graph(node_name: str, cfg: DraftingConfig, deps: DraftingDeps, *, checkpointer=None):
    ensure_no_hosted_tracing()
    graph = StateGraph(DraftingState)
    graph.add_node(node_name, make_nodes(cfg, deps)[node_name])
    graph.add_edge(START, node_name)
    graph.add_edge(node_name, END)
    return graph.compile(checkpointer=checkpointer or InMemorySaver())
