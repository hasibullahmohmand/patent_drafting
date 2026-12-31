"""Record of one user action: the nodes that ran and the model calls inside them.

Development aid behind PATENT_TRACING_ENABLED. It keeps prompts and answers, so it stays in
the project's own database rows and is never written to log files.
"""

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from time import perf_counter
from typing import Any
from uuid import uuid4

ARTIFACT_TYPE = "run_trace"


@dataclass(slots=True)
class RunTrace:
    action: str
    run_id: str = field(default_factory=lambda: uuid4().hex[:12])
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    nodes: list[dict[str, Any]] = field(default_factory=list)
    llm_calls: list[dict[str, Any]] = field(default_factory=list)
    # The node at work now; a request may still be answering while a person watches.
    stage: str | None = None
    # Until when requests stand still because the provider refused more of them.
    waiting_until: float = 0.0
    _clock: float = field(default_factory=perf_counter)

    def payload(self, *, status_code: int) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "action": self.action,
            "started_at": self.started_at,
            "duration_ms": round((perf_counter() - self._clock) * 1000, 1),
            "status_code": status_code,
            "nodes": self.nodes,
            "llm_calls": self.llm_calls,
        }


    def progress(self) -> dict[str, Any]:
        """What the waiting page shows; no prompts and no answers."""
        return {
            "active": True,
            "action": self.action,
            "stage": self.stage,
            "elapsed_ms": round((perf_counter() - self._clock) * 1000),
            "finished_nodes": len(self.nodes),
            "llm_calls": len(self.llm_calls),
            "rate_limited": perf_counter() < self.waiting_until,
        }


# Actions that are still running, by project. The page of a long action asks for them.
_active: dict[str, RunTrace] = {}
_run: ContextVar[RunTrace | None] = ContextVar("patent_run_trace", default=None)
_node: ContextVar[str | None] = ContextVar("patent_run_node", default=None)


def begin(action: str, project_key: str = "") -> RunTrace:
    trace = RunTrace(action)
    _run.set(trace)
    if project_key:
        _active[project_key] = trace
    return trace


def finish(trace: RunTrace, project_key: str) -> None:
    if _active.get(project_key) is trace:
        del _active[project_key]


def progress(project_key: str) -> dict[str, Any]:
    trace = _active.get(project_key)
    return trace.progress() if trace is not None else {"active": False}


def record_llm_call(event: dict[str, Any]) -> None:
    """Hook for LLMGateway; does nothing outside a recorded action."""
    trace = _run.get()
    if trace is not None:
        trace.llm_calls.append({**event, "node": _node.get()})


def note_wait(seconds: float) -> None:
    """Hook for LLMGateway: a request waits for the provider's rate limit."""
    trace = _run.get()
    if trace is not None:
        trace.waiting_until = max(trace.waiting_until, perf_counter() + seconds)


def traced_node[S: dict[str, Any]](stage: str, handler: Callable[[S], S]) -> Callable[[S], S]:
    """Measure one workflow node and keep what it reported."""

    def run(state: S) -> S:
        trace = _run.get()
        if trace is None:
            return handler(state)
        token, clock, status, note = _node.set(stage), perf_counter(), "error", ""
        trace.stage = stage
        try:
            result = handler(state)
            status = str(result.get("stage_statuses", {}).get(stage, ""))
            note = str(result.get("stage_notes", {}).get(stage, ""))
            return result
        except Exception as error:
            note = f"{type(error).__name__}: {error}"[:500]
            raise
        finally:
            _node.reset(token)
            trace.nodes.append(
                {
                    "stage": stage,
                    "status": status,
                    "note": note,
                    "duration_ms": round((perf_counter() - clock) * 1000, 1),
                }
            )

    return run
