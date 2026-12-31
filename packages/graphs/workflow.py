"""Real 26-node Multi-Agent LangGraph HITL Workflow & DAG Selective Recompute (Sections 7–10)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

WORKFLOW_SCHEMA_VERSION = "2.0"

WorkflowStage = Literal[
    "source_registration",
    "document_parsing",
    "invention_analysis",
    "visual_analysis",
    "technical_extraction",
    "reconciliation",
    "missing_information",
    "expert_technical_review",
    "corporate_retrieval",
    "element_suggestion",
    "element_definition",
    "terminology_review",
    "prior_art_analysis",
    "protection_strategy",
    "protection_strategy_review",
    "claim_generation",
    "claim_assembly",
    "claim_paraphrase",
    "deterministic_claim_validation",
    "claim_critic",
    "specification_generation",
    "specification_paraphrase",
    "specification_validation",
    "final_consistency_review",
    "final_expert_review",
    "completed",
    # Legacy aliases preserved for backwards-compatible checkpoint migration
    "missing_info_resolution",
    "validation_and_critic",
]

MULTI_AGENT_NODES: tuple[str, ...] = (
    "source_registration",
    "document_parsing",
    "invention_analysis",
    "visual_analysis",
    "technical_extraction",
    "reconciliation",
    "missing_information",
    "expert_technical_review",
    "corporate_retrieval",
    "element_suggestion",
    "element_definition",
    "terminology_review",
    "prior_art_analysis",
    "protection_strategy",
    "protection_strategy_review",
    "claim_generation",
    "claim_assembly",
    "claim_paraphrase",
    "deterministic_claim_validation",
    "claim_critic",
    "specification_generation",
    "specification_paraphrase",
    "specification_validation",
    "final_consistency_review",
    "final_expert_review",
    "completed",
)

# Backwards-compatible alias
WORKFLOW_ORDER: tuple[str, ...] = MULTI_AGENT_NODES

_LEGACY_STAGE_MAP: dict[str, str] = {
    "missing_info_resolution": "missing_information",
    "validation_and_critic": "deterministic_claim_validation",
}


def migrate_legacy_checkpoint_stage(stage: str | None) -> str:
    """Safely map legacy 1.0 workflow checkpoint stages to 2.0 named nodes."""
    if not stage:
        return "source_registration"
    mapped = _LEGACY_STAGE_MAP.get(stage, stage)
    return mapped if mapped in MULTI_AGENT_NODES else "source_registration"


HUMAN_INTERRUPT_STAGES: frozenset[str] = frozenset(
    {
        "expert_technical_review",
        "terminology_review",
        "protection_strategy_review",
        "final_expert_review",
    }
)

StageExecutionStatus = Literal[
    "pending",
    "running",
    "waiting_for_input",
    "waiting_for_expert",
    "completed",
    "failed",
    "stale",
    "blocked",
    "not_applicable",
]

NodeExecutionMode = Literal[
    "executed",
    "reused",
    "reused_persisted",
    "waiting_for_input",
    "waiting_for_expert",
    "paused_for_expert",
    "paused_for_input",
    "not_applicable",
    "blocked",
    "failed",
]


class DraftingGraphState(TypedDict, total=False):
    project_key: str
    workflow_schema_version: str
    current_stage: str
    waiting_for_expert: bool
    waiting_for_input: bool
    completed_stages: list[str]
    stage_statuses: dict[str, StageExecutionStatus]
    stage_notes: dict[str, str]
    node_execution_modes: dict[str, NodeExecutionMode]
    step_count: int
    max_steps: int
    repair_attempts: int
    max_repair_attempts: int
    repair_target: str | None
    processed_decision_ids: list[str]
    incoming_decision_id: str | None
    needs_repair: bool
    has_visual_sources: bool
    paraphrase_claims_requested: bool
    paraphrase_spec_requested: bool
    analysis_version: int | None
    strategy_version: int | None
    claim_draft_version: int | None
    specification_version: int | None
    analysis_approved_by: str | None
    terminology_approved_by: str | None
    strategy_approved_by: str | None
    draft_approved_by: str | None
    specification_approved_by: str | None
    verified_approvals: dict[str, bool]
    require_specification_approval: bool
    validation_passed: bool
    terminal_error: str | None


def _gate_is_satisfied(state: DraftingGraphState, stage: str) -> bool:
    """Fail-closed authoritative approval gate verification.

    Requires an explicit `verified_approvals[stage] is True` populated from authoritative
    persistence (PostgreSQL), in addition to the actor/validation fields. Raw approval
    strings alone can NEVER satisfy a human-in-the-loop gate.
    """
    verified = state.get("verified_approvals")
    if not isinstance(verified, dict) or verified.get(stage) is not True:
        return False
    if stage == "expert_technical_review":
        return bool(state.get("analysis_approved_by"))
    if stage == "terminology_review":
        return bool(state.get("terminology_approved_by"))
    if stage == "protection_strategy_review":
        return bool(state.get("strategy_approved_by"))
    if stage == "final_expert_review":
        claims_ok = bool(state.get("draft_approved_by")) and bool(state.get("validation_passed"))
        if state.get("require_specification_approval"):
            return claims_ok and bool(state.get("specification_approved_by"))
        return claims_ok
    return True


def _make_named_node(
    stage: str,
    handler: Callable[[DraftingGraphState], DraftingGraphState] | None,
    *,
    allow_noop_handler: bool = False,
) -> Callable[[DraftingGraphState], DraftingGraphState]:
    """Create a real individually named LangGraph node function for `stage`.

    A missing handler on any operational node MUST fail explicitly rather than
    reporting completed/executed without performing work.
    """

    def _node_fn(state: DraftingGraphState) -> DraftingGraphState:
        completed = list(state.get("completed_stages", []))
        statuses: dict[str, StageExecutionStatus] = dict(state.get("stage_statuses", {}))
        notes: dict[str, str] = dict(state.get("stage_notes", {}))
        modes: dict[str, NodeExecutionMode] = dict(state.get("node_execution_modes", {}))
        steps = int(state.get("step_count", 0))
        max_steps = int(state.get("max_steps", 80))
        repairs = int(state.get("repair_attempts", 0))
        max_repairs = int(state.get("max_repair_attempts", 3))
        processed_decisions = list(state.get("processed_decision_ids", []))
        incoming_decision = state.get("incoming_decision_id")

        if incoming_decision:
            if incoming_decision in processed_decisions:
                raise ValueError(f"Duplicate expert decision '{incoming_decision}' rejected.")
            processed_decisions.append(incoming_decision)

        if stage == "completed":
            statuses["completed"] = "completed"
            modes["completed"] = "executed"
            return {
                **state,
                "workflow_schema_version": WORKFLOW_SCHEMA_VERSION,
                "current_stage": "completed",
                "waiting_for_expert": False,
                "waiting_for_input": False,
                "stage_statuses": statuses,
                "stage_notes": notes,
                "node_execution_modes": modes,
                "processed_decision_ids": processed_decisions,
                "incoming_decision_id": None,
            }

        if steps >= max_steps:
            statuses[stage] = "failed"
            modes[stage] = "failed"
            return {
                **state,
                "current_stage": stage,
                "waiting_for_expert": False,
                "waiting_for_input": False,
                "stage_statuses": statuses,
                "stage_notes": notes,
                "node_execution_modes": modes,
                "terminal_error": f"Workflow exceeded bounded step limit ({max_steps}).",
                "processed_decision_ids": processed_decisions,
                "incoming_decision_id": None,
            }

        # Human-in-the-loop gate enforcement
        if stage in HUMAN_INTERRUPT_STAGES and not _gate_is_satisfied(state, stage):
            statuses[stage] = "waiting_for_expert"
            modes[stage] = "paused_for_expert"
            return {
                **state,
                "workflow_schema_version": WORKFLOW_SCHEMA_VERSION,
                "current_stage": stage,
                "waiting_for_expert": True,
                "waiting_for_input": False,
                "stage_statuses": statuses,
                "stage_notes": notes,
                "node_execution_modes": modes,
                "processed_decision_ids": processed_decisions,
                "incoming_decision_id": None,
            }

        statuses[stage] = "running"
        state_in: DraftingGraphState = {
            **state,
            "workflow_schema_version": WORKFLOW_SCHEMA_VERSION,
            "current_stage": stage,
            "stage_statuses": statuses,
            "stage_notes": notes,
            "node_execution_modes": modes,
            "processed_decision_ids": processed_decisions,
            "incoming_decision_id": None,
        }

        if handler is None and stage not in HUMAN_INTERRUPT_STAGES and not allow_noop_handler:
            statuses[stage] = "failed"
            modes[stage] = "failed"
            notes[stage] = f"No operational handler registered for node '{stage}'."
            return {
                **state_in,
                "waiting_for_expert": False,
                "waiting_for_input": False,
                "terminal_error": notes[stage],
                "stage_statuses": statuses,
                "stage_notes": notes,
                "node_execution_modes": modes,
            }

        updated = handler(state_in) if handler is not None else state_in
        statuses = dict(updated.get("stage_statuses", statuses))
        notes = dict(updated.get("stage_notes", notes))
        modes = dict(updated.get("node_execution_modes", modes))

        # Targeted bounded repair routing
        if updated.get("needs_repair"):
            if repairs >= max_repairs:
                statuses[stage] = "failed"
                modes[stage] = "failed"
                return {
                    **updated,
                    "current_stage": stage,
                    "waiting_for_expert": False,
                    "waiting_for_input": False,
                    "needs_repair": False,
                    "repair_target": None,
                    "terminal_error": (
                        f"Workflow exceeded bounded repair loop limit ({max_repairs})."
                    ),
                    "stage_statuses": statuses,
                    "stage_notes": notes,
                    "node_execution_modes": modes,
                }
            target = updated.get("repair_target") or "expert_technical_review"
            statuses[stage] = "stale"
            modes[stage] = "executed"
            waiting_target = target in HUMAN_INTERRUPT_STAGES
            if waiting_target:
                statuses[target] = "waiting_for_expert"
            return {
                **updated,
                "current_stage": target,
                "waiting_for_expert": waiting_target,
                "waiting_for_input": False,
                "needs_repair": False,
                "repair_target": target,
                "repair_attempts": repairs + 1,
                "step_count": steps + 1,
                "stage_statuses": statuses,
                "stage_notes": notes,
                "node_execution_modes": modes,
            }

        stage_status = statuses.get(stage, "completed")
        if stage_status in ("waiting_for_input", "waiting_for_expert", "failed", "blocked"):
            modes.setdefault(
                stage,
                "paused_for_expert"
                if stage_status == "waiting_for_expert"
                else "paused_for_input"
                if stage_status == "waiting_for_input"
                else "blocked"
                if stage_status == "blocked"
                else "failed",
            )
            return {
                **updated,
                "current_stage": stage,
                "waiting_for_input": stage_status == "waiting_for_input",
                "waiting_for_expert": stage_status == "waiting_for_expert",
                "terminal_error": (
                    notes.get(stage) if stage_status in ("failed", "blocked") else None
                ),
                "stage_statuses": statuses,
                "stage_notes": notes,
                "node_execution_modes": modes,
            }

        if stage_status == "not_applicable":
            modes.setdefault(stage, "not_applicable")
        else:
            statuses[stage] = "completed"
            modes.setdefault(stage, "executed")
            if stage not in completed:
                completed.append(stage)

        return {
            **updated,
            "current_stage": stage,
            "waiting_for_expert": False,
            "waiting_for_input": False,
            "repair_target": None,
            "completed_stages": completed,
            "stage_statuses": statuses,
            "stage_notes": notes,
            "node_execution_modes": modes,
            "step_count": steps + 1,
        }

    _node_fn.__name__ = stage
    return _node_fn


def build_patent_drafting_graph(
    *,
    checkpointer=None,
    stage_handlers: dict[str, Callable[[DraftingGraphState], DraftingGraphState]] | None = None,
    allow_noop_handlers: bool = False,
):
    """Compile the real 26-node Multi-Agent LangGraph StateGraph with conditional & repair edges."""
    handlers = dict(stage_handlers or {})
    # Support legacy handler keys cleanly
    if "missing_info_resolution" in handlers and "missing_information" not in handlers:
        handlers["missing_information"] = handlers["missing_info_resolution"]
    if "validation_and_critic" in handlers and "deterministic_claim_validation" not in handlers:
        handlers["deterministic_claim_validation"] = handlers["validation_and_critic"]

    builder = StateGraph(DraftingGraphState)
    for node_name in MULTI_AGENT_NODES:
        builder.add_node(
            node_name,
            _make_named_node(
                node_name,
                handlers.get(node_name),
                allow_noop_handler=allow_noop_handlers,
            ),
        )

    # Entry router: start or resume directly at the saved named node
    def _entry_router(state: DraftingGraphState) -> str:
        return migrate_legacy_checkpoint_stage(state.get("current_stage"))

    builder.add_conditional_edges(
        START,
        _entry_router,
        {n: n for n in MULTI_AGENT_NODES},
    )

    def _should_stop(state: DraftingGraphState) -> bool:
        return bool(
            state.get("waiting_for_expert")
            or state.get("waiting_for_input")
            or state.get("terminal_error")
        )

    def _linear_or_stop(next_node: str) -> Callable[[DraftingGraphState], str]:
        def _route(state: DraftingGraphState) -> str:
            if _should_stop(state):
                return END
            return next_node

        return _route

    # Wire sequential & conditional edges across all 26 named nodes
    linear_pairs = (
        ("source_registration", "document_parsing"),
        ("document_parsing", "invention_analysis"),
        ("invention_analysis", "visual_analysis"),
        ("visual_analysis", "technical_extraction"),
        ("technical_extraction", "reconciliation"),
        ("reconciliation", "missing_information"),
        ("missing_information", "expert_technical_review"),
        ("expert_technical_review", "corporate_retrieval"),
        ("corporate_retrieval", "element_suggestion"),
        ("element_suggestion", "element_definition"),
        ("element_definition", "terminology_review"),
        ("terminology_review", "prior_art_analysis"),
        ("prior_art_analysis", "protection_strategy"),
        ("protection_strategy", "protection_strategy_review"),
        ("protection_strategy_review", "claim_generation"),
        ("claim_generation", "claim_assembly"),
        ("claim_paraphrase", "deterministic_claim_validation"),
        ("specification_paraphrase", "specification_validation"),
        ("final_expert_review", "completed"),
    )
    for src, dst in linear_pairs:
        builder.add_conditional_edges(src, _linear_or_stop(dst), {dst: dst, END: END})

    # Conditional paraphrase after claim_assembly
    def _after_claim_assembly(state: DraftingGraphState) -> str:
        if _should_stop(state):
            return END
        if state.get("paraphrase_claims_requested"):
            return "claim_paraphrase"
        return "deterministic_claim_validation"

    builder.add_conditional_edges(
        "claim_assembly",
        _after_claim_assembly,
        {
            "claim_paraphrase": "claim_paraphrase",
            "deterministic_claim_validation": "deterministic_claim_validation",
            END: END,
        },
    )

    # Targeted repair after deterministic_claim_validation
    def _after_claim_validation(state: DraftingGraphState) -> str:
        if _should_stop(state):
            return END
        target = state.get("repair_target")
        if target in (
            "claim_assembly",
            "claim_generation",
            "corporate_retrieval",
            "expert_technical_review",
            "protection_strategy_review",
        ):
            return target
        return "claim_critic"

    builder.add_conditional_edges(
        "deterministic_claim_validation",
        _after_claim_validation,
        {
            "claim_critic": "claim_critic",
            "claim_assembly": "claim_assembly",
            "claim_generation": "claim_generation",
            "corporate_retrieval": "corporate_retrieval",
            "protection_strategy_review": "protection_strategy_review",
            "expert_technical_review": "expert_technical_review",
            END: END,
        },
    )

    # Targeted repair or proceed after claim_critic
    def _after_claim_critic(state: DraftingGraphState) -> str:
        if _should_stop(state):
            return END
        target = state.get("repair_target")
        if target in ("claim_generation", "claim_assembly", "expert_technical_review"):
            return target
        return "specification_generation"

    builder.add_conditional_edges(
        "claim_critic",
        _after_claim_critic,
        {
            "specification_generation": "specification_generation",
            "claim_generation": "claim_generation",
            "claim_assembly": "claim_assembly",
            "expert_technical_review": "expert_technical_review",
            END: END,
        },
    )

    # Conditional paraphrase after specification_generation
    def _after_spec_gen(state: DraftingGraphState) -> str:
        if _should_stop(state):
            return END
        if state.get("paraphrase_spec_requested"):
            return "specification_paraphrase"
        return "specification_validation"

    builder.add_conditional_edges(
        "specification_generation",
        _after_spec_gen,
        {
            "specification_paraphrase": "specification_paraphrase",
            "specification_validation": "specification_validation",
            END: END,
        },
    )

    # Targeted repair after specification_validation
    def _after_spec_val(state: DraftingGraphState) -> str:
        if _should_stop(state):
            return END
        target = state.get("repair_target")
        if target == "specification_generation":
            return "specification_generation"
        return "final_consistency_review"

    builder.add_conditional_edges(
        "specification_validation",
        _after_spec_val,
        {
            "final_consistency_review": "final_consistency_review",
            "specification_generation": "specification_generation",
            END: END,
        },
    )

    # A version mismatch regenerates the specification instead of reaching the expert gate
    def _after_final_consistency(state: DraftingGraphState) -> str:
        if _should_stop(state):
            return END
        if state.get("repair_target") == "specification_generation":
            return "specification_generation"
        return "final_expert_review"

    builder.add_conditional_edges(
        "final_consistency_review",
        _after_final_consistency,
        {
            "final_expert_review": "final_expert_review",
            "specification_generation": "specification_generation",
            END: END,
        },
    )

    builder.add_edge("completed", END)
    return builder.compile(checkpointer=checkpointer or MemorySaver())


def get_compiled_graph_topology(compiled_graph) -> dict[str, Any]:
    """Inspect the actual compiled LangGraph topology (nodes + edges)."""
    g = compiled_graph.get_graph()
    nodes = [n for n in g.nodes if n not in ("__start__", "__end__")]
    edges = [
        {"source": e.source, "target": e.target, "conditional": bool(e.conditional)}
        for e in g.edges
    ]
    return {
        "workflow_schema_version": WORKFLOW_SCHEMA_VERSION,
        "node_count": len(nodes),
        "nodes": nodes,
        "edge_count": len(edges),
        "edges": edges,
    }


def export_compiled_graph_mermaid(compiled_graph) -> str:
    """Export the authentic Mermaid diagram generated directly from the compiled LangGraph."""
    return str(compiled_graph.get_graph().draw_mermaid())


@dataclass
class DependencyNode:
    node_key: str
    node_type: str
    version: int = 1
    stale: bool = False
    upstream_keys: tuple[str, ...] = ()


class DependencyTracker:
    """DAG dependency tracker with cycle rejection, stale propagation, and version fencing."""

    def __init__(self) -> None:
        self._nodes: dict[str, DependencyNode] = {}

    def register(
        self,
        *,
        node_key: str,
        node_type: str,
        upstream_keys: tuple[str, ...] = (),
        version: int = 1,
    ) -> DependencyNode:
        for up in upstream_keys:
            if up == node_key:
                raise ValueError(f"Self-dependency forbidden for '{node_key}'.")
            if up not in self._nodes:
                raise ValueError(f"Unknown upstream dependency '{up}' for '{node_key}'.")

        node = DependencyNode(
            node_key=node_key,
            node_type=node_type,
            version=version,
            stale=False,
            upstream_keys=upstream_keys,
        )
        self._nodes[node_key] = node
        self._assert_acyclic()
        return node

    def _assert_acyclic(self) -> None:
        state: dict[str, int] = {}

        def _visit(key: str) -> None:
            st = state.get(key, 0)
            if st == 1:
                raise ValueError(f"Cyclic dependency detected at '{key}'.")
            if st == 2:
                return
            state[key] = 1
            for up in self._nodes[key].upstream_keys:
                _visit(up)
            state[key] = 2

        for key in self._nodes:
            _visit(key)

    def get(self, node_key: str) -> DependencyNode:
        return self._nodes[node_key]

    def all_nodes(self) -> tuple[DependencyNode, ...]:
        return tuple(self._nodes.values())

    def mark_updated(self, node_key: str) -> tuple[str, ...]:
        """Increment node version and propagate stale flag strictly to downstream dependents."""
        node = self._nodes[node_key]
        node.version += 1
        node.stale = False

        downstream: dict[str, list[str]] = {}
        for candidate in self._nodes.values():
            for up in candidate.upstream_keys:
                downstream.setdefault(up, []).append(candidate.node_key)

        affected: list[str] = []
        queue = list(downstream.get(node_key, ()))
        visited: set[str] = set()
        while queue:
            current = queue.pop(0)
            if current in visited:
                continue
            visited.add(current)
            self._nodes[current].stale = True
            affected.append(current)
            queue.extend(downstream.get(current, ()))

        return tuple(sorted(affected))

    def stale_nodes(self) -> tuple[str, ...]:
        return tuple(sorted(k for k, v in self._nodes.items() if v.stale))

    def mark_recomputed(
        self,
        node_key: str,
        *,
        expected_upstream_versions: dict[str, int] | None = None,
    ) -> None:
        """Publish recomputed node only if upstream versions still match (version fencing)."""
        node = self._nodes[node_key]
        if expected_upstream_versions is not None:
            for up_key, expected_ver in expected_upstream_versions.items():
                actual_ver = self._nodes[up_key].version
                if actual_ver != expected_ver:
                    raise ValueError(
                        f"Stale recompute rejected for '{node_key}': upstream '{up_key}' "
                        f"is at v{actual_ver}, expected v{expected_ver}."
                    )
        node.version += 1
        node.stale = False


@dataclass
class WorkflowCheckpoint:
    project_key: str
    current_stage: str = "source_registration"
    waiting_for_expert: bool = False
    completed_stages: list[str] = field(default_factory=list)
    step_count: int = 0
    max_steps: int = 80


class PatentDraftingWorkflow:
    """Backwards-compatible HITL workflow controller backed by the 26-node LangGraph StateGraph."""

    def __init__(self, checkpoint: WorkflowCheckpoint) -> None:
        self._checkpoint = checkpoint
        self._graph = build_patent_drafting_graph(allow_noop_handlers=True)

    @property
    def checkpoint(self) -> WorkflowCheckpoint:
        return self._checkpoint

    def advance(self, *, expert_approved: bool = False) -> WorkflowCheckpoint:
        """Advance one deterministic stage, pausing on HITL review gates unless approved."""
        stage = migrate_legacy_checkpoint_stage(self._checkpoint.current_stage)
        if stage == "completed":
            return self._checkpoint
        if self._checkpoint.step_count >= self._checkpoint.max_steps:
            raise RuntimeError("Workflow exceeded bounded step limit.")

        if stage in HUMAN_INTERRUPT_STAGES and not expert_approved:
            self._checkpoint.waiting_for_expert = True
            return self._checkpoint

        self._checkpoint.waiting_for_expert = False
        self._checkpoint.completed_stages.append(stage)
        self._checkpoint.step_count += 1

        next_idx = MULTI_AGENT_NODES.index(stage) + 1
        self._checkpoint.current_stage = MULTI_AGENT_NODES[next_idx]
        if self._checkpoint.current_stage in HUMAN_INTERRUPT_STAGES:
            self._checkpoint.waiting_for_expert = True

        return self._checkpoint

    def run_until_interrupt(
        self,
        *,
        analysis_approved_by: str | None = None,
        terminology_approved_by: str | None = None,
        strategy_approved_by: str | None = None,
        draft_approved_by: str | None = None,
        validation_passed: bool = False,
        verified_approvals: dict[str, bool] | None = None,
    ) -> WorkflowCheckpoint:
        """Run the compiled 26-node LangGraph until an unapproved HITL gate or completion."""
        state: DraftingGraphState = {
            "project_key": self._checkpoint.project_key,
            "current_stage": migrate_legacy_checkpoint_stage(self._checkpoint.current_stage),
            "waiting_for_expert": self._checkpoint.waiting_for_expert,
            "completed_stages": list(self._checkpoint.completed_stages),
            "step_count": self._checkpoint.step_count,
            "max_steps": self._checkpoint.max_steps,
            "analysis_approved_by": analysis_approved_by,
            "terminology_approved_by": terminology_approved_by,
            "strategy_approved_by": strategy_approved_by,
            "draft_approved_by": draft_approved_by,
            "validation_passed": validation_passed,
            "verified_approvals": verified_approvals or {},
        }
        result = self._graph.invoke(
            state,
            config={"configurable": {"thread_id": self._checkpoint.project_key}},
        )
        self._checkpoint.current_stage = result["current_stage"]
        self._checkpoint.waiting_for_expert = bool(result["waiting_for_expert"])
        self._checkpoint.completed_stages = list(result["completed_stages"])
        self._checkpoint.step_count = int(result["step_count"])
        return self._checkpoint

    def return_to_stage(self, stage: str) -> WorkflowCheckpoint:
        """Allow expert to return to an earlier stage (e.g., technical analysis)."""
        mapped = migrate_legacy_checkpoint_stage(stage)
        self._checkpoint.current_stage = mapped
        self._checkpoint.waiting_for_expert = mapped in HUMAN_INTERRUPT_STAGES
        return self._checkpoint
