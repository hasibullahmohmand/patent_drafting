"""Uniform step-by-step view of a workflow state, shared by saved replays and live sessions."""

from __future__ import annotations

STEPS = [
    ("invention_analysis", "Invention analysis", "analysis"),
    ("element_extraction", "Element extraction", "extraction"),
    ("visual_evidence", "Visual evidence (drawings)", "visual"),
    ("contextual_rag", "Contextual RAG", "retrieval"),
    ("element_naming", "Element naming", "naming"),
    ("element_approval", "Element & name approval", "element_review"),
    ("knowledge_research", "General & case-specific knowledge", "research"),
    ("definition_alternatives", "Three alternative definitions", "definitions"),
    ("definition_selection", "Definition selection", "definition_selection"),
    ("definition_grounding_gate", "Source-grounding gate (definitions)", "definition_grounding"),
    ("claims_generation", "Claims generation", "claims"),
    ("claims_grounding_gate", "Source-grounding gate (claims)", "claims_grounding"),
    ("specification_generation", "Specification generation", "specification"),
    ("critic", "Critic", "critique"),
    ("revision", "Revision (max 1)", "revision"),
    ("finalize", "Final draft", "final"),
]
REVIEW_STAGES = {"element_approval": "element_approval", "definition_selection": "definition_selection",
                 "definition_grounding": "definition_grounding_gate"}


def steps(state: dict, *, mode: str, pending_stage: str | None = None, running: bool = False, failed: bool = False,
          rechecked: bool = False) -> list[dict]:
    out, reached_missing = [], False
    pending_node = REVIEW_STAGES.get(pending_stage or "")
    finished = bool(state.get("final"))
    for node, label, key in STEPS:
        if node == pending_node:
            status = "awaiting_review"
        elif state.get(key) not in (None, {}, []):
            status = "done"
        elif node == "revision" and finished:
            status = "skipped"
        elif mode == "saved_replay" and finished and rechecked and node.endswith("grounding_gate"):
            status = "offline_recheck"
        elif mode == "saved_replay" and finished:
            status = "not_in_saved_run"  # step added to the workflow after this run was recorded
        elif failed and not reached_missing:
            status = "failed"
        elif running and not reached_missing:
            status = "running"
        else:
            status = "pending"
        if status in ("running", "failed", "pending", "awaiting_review"):
            reached_missing = True
        out.append({"node": node, "label": label, "state_key": key, "status": status})
    return out


def token_summary(state: dict) -> dict:
    calls = state.get("calls") or []
    attempts = [a for c in calls for a in c.get("attempts") or []]
    return {"calls": len(calls), "attempts": len(attempts), "cache_hits": sum(bool(a.get("cache_hit")) for a in attempts),
            "budget_retries": sum(bool(c.get("budget_retry")) for c in calls),
            "input_tokens": sum(a.get("input_tokens") or 0 for a in attempts if not a.get("cache_hit")),
            "output_tokens": sum(a.get("output_tokens") or 0 for a in attempts if not a.get("cache_hit")),
            "reasoning_tokens": sum(a.get("reasoning_tokens") or 0 for a in attempts if not a.get("cache_hit")),
            "model_latency_s": round(sum(a.get("latency_s") or 0 for a in attempts), 2),
            "cost_usd": round(sum(a.get("cost_usd") or 0 for a in attempts), 6)}
