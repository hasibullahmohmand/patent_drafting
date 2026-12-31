"""Local trace and span collector for LangGraph, LangChain, and direct domain/HTTP services.

Strictly offline/local (NO LangSmith cloud dependency). Disabled by default in production
unless explicitly enabled via PATENT_TRACING_ENABLED=1 or instantiated in dev/eval runners.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import os
import threading
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

from packages.governance.security import sanitize_log_text

DOMAIN_OPERATIONS: tuple[str, ...] = (
    "source_registration",
    "document_parsing",
    "ocr",
    "visual_analysis",
    "technical_extraction",
    "element_extraction",
    "property_extraction",
    "proposition_and_relation_extraction",
    "reconciliation",
    "missing_information_generation",
    "expert_review",
    "query_generation",
    "bm25_retrieval",
    "dense_retrieval",
    "hybrid_retrieval",
    "retrieval_reranking",
    "corporate_definition_selection",
    "prior_art_analysis",
    "protection_strategy",
    "claim_assembly",
    "claim_validation",
    "critic",
    "specification_generation",
    "specification_validation",
    "final_expert_review",
    "export",
)


def is_tracing_enabled() -> bool:
    """Return True only when local dev tracing is explicitly enabled."""
    return os.getenv("PATENT_TRACING_ENABLED", "0").strip() == "1"


def is_evaluation_enabled() -> bool:
    """Return True only when development evaluation mode is explicitly enabled."""
    return os.getenv("PATENT_EVAL_ENABLED", "0").strip() == "1"


def canonical_payload_hash(payload: Any) -> str:
    """Compute a deterministic SHA-256 hash of any JSON-serializable object."""
    try:
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    except Exception:
        raw = repr(payload)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(slots=True)
class SpanRecord:
    """Complete structured span record persisted to local JSONL."""

    trace_id: str
    span_id: str
    parent_span_id: str | None
    workflow_node: str
    operation: str
    case_id: str
    experiment_id: str
    repetition: int
    attempt_number: int
    start_time: str
    end_time: str
    duration_ms: float
    input_reference: str
    output_reference: str
    input_hash: str
    output_hash: str
    model_id: str | None
    actual_provider: str | None
    prompt_version: str | None
    configuration_fingerprint: str
    token_usage: dict[str, int] = field(
        default_factory=lambda: {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    )
    status: str = "ok"
    error_type: str | None = None
    sanitized_error_message: str | None = None
    estimated_cost_usd: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TraceSummary:
    """Top-level trace record linking all spans for one end-to-end execution."""

    trace_id: str
    experiment_id: str
    case_id: str
    repetition: int
    evaluation_mode: str
    configuration_fingerprint: str
    start_time: str
    end_time: str | None = None
    duration_ms: float = 0.0
    status: str = "running"
    span_count: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_ACTIVE_SPAN_STACK: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "patent_eval_active_span_stack",
    default=(),
)


class LocalTraceCollector:
    """Thread-safe & async-safe local span/trace collector persisting to JSONL."""

    def __init__(
        self,
        *,
        experiment_id: str,
        case_id: str,
        repetition: int = 1,
        evaluation_mode: str = "end_to_end",
        configuration_fingerprint: str = "",
        storage_dir: Path | None = None,
        enabled: bool = True,
    ) -> None:
        self.trace_id = f"tr-{uuid.uuid4().hex[:16]}"
        self.experiment_id = experiment_id
        self.case_id = case_id
        self.repetition = repetition
        self.evaluation_mode = evaluation_mode
        self.configuration_fingerprint = (
            configuration_fingerprint
            or canonical_payload_hash({"experiment_id": experiment_id, "mode": evaluation_mode})[
                :16
            ]
        )
        self.enabled = enabled
        self._lock = threading.Lock()
        self._spans: list[SpanRecord] = []
        self._seen_events: set[tuple[str, str]] = set()
        self._trace_t0 = perf_counter()
        self._summary = TraceSummary(
            trace_id=self.trace_id,
            experiment_id=experiment_id,
            case_id=case_id,
            repetition=repetition,
            evaluation_mode=evaluation_mode,
            configuration_fingerprint=self.configuration_fingerprint,
            start_time=datetime.now(UTC).isoformat(),
        )
        self._storage_dir = storage_dir
        if self._storage_dir is not None and self.enabled:
            self._storage_dir.mkdir(parents=True, exist_ok=True)

    @property
    def spans(self) -> tuple[SpanRecord, ...]:
        with self._lock:
            return tuple(self._spans)

    @property
    def summary(self) -> TraceSummary:
        with self._lock:
            return self._summary

    def current_parent_span_id(self) -> str | None:
        stack = _ACTIVE_SPAN_STACK.get()
        return stack[-1] if stack else None

    def _append_span(self, record: SpanRecord) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._spans.append(record)
            self._summary.span_count = len(self._spans)
            self._summary.total_tokens += int(record.token_usage.get("total_tokens", 0))
            self._summary.estimated_cost_usd = round(
                self._summary.estimated_cost_usd + float(record.estimated_cost_usd or 0.0),
                8,
            )
            if self._storage_dir is not None:
                spans_file = self._storage_dir / "spans.jsonl"
                with spans_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

    def finalize(self, *, status: str = "ok") -> TraceSummary:
        with self._lock:
            self._summary.end_time = datetime.now(UTC).isoformat()
            self._summary.duration_ms = round((perf_counter() - self._trace_t0) * 1000.0, 3)
            self._summary.status = status
            if self._storage_dir is not None and self.enabled:
                traces_file = self._storage_dir / "traces.jsonl"
                with traces_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(self._summary.to_dict(), ensure_ascii=False) + "\n")
            return self._summary

    @contextmanager
    def span(
        self,
        *,
        workflow_node: str,
        operation: str,
        input_payload: Any = None,
        input_reference: str = "",
        attempt_number: int = 1,
        model_id: str | None = None,
        actual_provider: str | None = None,
        prompt_version: str | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        """Instrument any domain service, non-Runnable function, retry, or interrupt."""
        span_id = f"sp-{uuid.uuid4().hex[:14]}"
        parent_id = self.current_parent_span_id()
        start_iso = datetime.now(UTC).isoformat()
        t0 = perf_counter()
        in_hash = canonical_payload_hash(input_payload) if input_payload is not None else ""
        holder: dict[str, Any] = {
            "output_payload": None,
            "output_reference": "",
            "model_id": model_id,
            "actual_provider": actual_provider,
            "prompt_version": prompt_version,
            "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            "estimated_cost_usd": 0.0,
            "status": "ok",
            "metadata": dict(metadata or {}),
        }

        token = _ACTIVE_SPAN_STACK.set((*_ACTIVE_SPAN_STACK.get(), span_id))
        err_type: str | None = None
        err_msg: str | None = None
        try:
            yield holder
        except Exception as exc:
            holder["status"] = "error"
            err_type = type(exc).__name__
            err_msg = sanitize_log_text(str(exc))
            raise
        finally:
            _ACTIVE_SPAN_STACK.reset(token)
            end_iso = datetime.now(UTC).isoformat()
            dur_ms = round((perf_counter() - t0) * 1000.0, 3)
            out_payload = holder.get("output_payload")
            out_hash = canonical_payload_hash(out_payload) if out_payload is not None else ""
            rec = SpanRecord(
                trace_id=self.trace_id,
                span_id=span_id,
                parent_span_id=parent_id,
                workflow_node=workflow_node,
                operation=operation,
                case_id=self.case_id,
                experiment_id=self.experiment_id,
                repetition=self.repetition,
                attempt_number=attempt_number,
                start_time=start_iso,
                end_time=end_iso,
                duration_ms=dur_ms,
                input_reference=input_reference or f"{workflow_node}:input",
                output_reference=str(holder.get("output_reference") or f"{workflow_node}:output"),
                input_hash=in_hash,
                output_hash=out_hash,
                model_id=holder.get("model_id"),
                actual_provider=holder.get("actual_provider"),
                prompt_version=holder.get("prompt_version"),
                configuration_fingerprint=self.configuration_fingerprint,
                token_usage=dict(holder.get("token_usage") or {}),
                status=str(holder.get("status") or "ok"),
                error_type=err_type,
                sanitized_error_message=err_msg,
                estimated_cost_usd=float(holder.get("estimated_cost_usd") or 0.0),
                metadata=dict(holder.get("metadata") or {}),
            )
            self._append_span(rec)

    def make_llm_trace_hook(self):
        """Return a trace_hook callback for LLMGateway capturing every direct HTTP LLM attempt."""

        def _hook(event: dict[str, Any]) -> None:
            if not self.enabled:
                return
            now_iso = datetime.now(UTC).isoformat()
            rec = SpanRecord(
                trace_id=self.trace_id,
                span_id=f"sp-{uuid.uuid4().hex[:14]}",
                parent_span_id=self.current_parent_span_id(),
                workflow_node="llm_gateway",
                operation=str(event.get("operation") or "llm_call"),
                case_id=self.case_id,
                experiment_id=self.experiment_id,
                repetition=self.repetition,
                attempt_number=int(event.get("attempt_number") or 1),
                start_time=now_iso,
                end_time=now_iso,
                duration_ms=float(event.get("duration_ms") or 0.0),
                input_reference=f"llm:{event.get('provider_key', 'unknown')}",
                output_reference=f"llm:{event.get('operation', 'output')}",
                input_hash="",
                output_hash="",
                model_id=event.get("model_id"),
                actual_provider=event.get("actual_provider") or event.get("provider_id"),
                prompt_version=event.get("prompt_version"),
                configuration_fingerprint=self.configuration_fingerprint,
                token_usage=dict(
                    event.get("token_usage")
                    or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
                ),
                status=str(event.get("status") or "ok"),
                error_type=event.get("error_type"),
                sanitized_error_message=event.get("sanitized_error_message"),
                estimated_cost_usd=float(event.get("estimated_cost_usd") or 0.0),
            )
            self._append_span(rec)

        return _hook

    def record_deduplicated_event(self, run_key: str, event_kind: str) -> bool:
        """Return True the first time (run_key, event_kind) is seen; False on duplicates."""
        with self._lock:
            pair = (run_key, event_kind)
            if pair in self._seen_events:
                return False
            self._seen_events.add(pair)
            return True


class LocalTraceCallbackHandler(BaseCallbackHandler):
    """LangChain/LangGraph callback handler writing deduplicated spans into LocalTraceCollector."""

    def __init__(self, collector: LocalTraceCollector) -> None:
        super().__init__()
        self._collector = collector
        self._active_runs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        rid = str(run_id)
        if not self._collector.record_deduplicated_event(rid, "chain_start"):
            return
        name = (
            kwargs.get("name")
            or (serialized.get("name") if isinstance(serialized, dict) else None)
            or (
                serialized.get("id", ["langgraph"])[-1]
                if isinstance(serialized, dict) and serialized.get("id")
                else "langgraph_chain"
            )
        )
        with self._lock:
            self._active_runs[rid] = {
                "span_id": f"sp-lc-{rid}",
                "parent_span_id": (
                    f"sp-lc-{parent_run_id}"
                    if parent_run_id is not None
                    else self._collector.current_parent_span_id()
                ),
                "workflow_node": str(name),
                "start_time": datetime.now(UTC).isoformat(),
                "t0": perf_counter(),
                "input_hash": canonical_payload_hash(inputs),
                "metadata": dict(metadata or {}),
            }

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        rid = str(run_id)
        if not self._collector.record_deduplicated_event(rid, "chain_end"):
            return
        with self._lock:
            ctx = self._active_runs.pop(rid, None)
        if ctx is None:
            return
        stage_name = (
            outputs.get("current_stage")
            if isinstance(outputs, dict) and outputs.get("current_stage")
            else ctx["workflow_node"]
        )
        status = (
            "interrupted"
            if isinstance(outputs, dict)
            and (outputs.get("waiting_for_expert") or outputs.get("waiting_for_input"))
            else "ok"
        )
        rec = SpanRecord(
            trace_id=self._collector.trace_id,
            span_id=ctx["span_id"],
            parent_span_id=ctx["parent_span_id"],
            workflow_node=ctx["workflow_node"],
            operation=f"langgraph:{stage_name}",
            case_id=self._collector.case_id,
            experiment_id=self._collector.experiment_id,
            repetition=self._collector.repetition,
            attempt_number=1,
            start_time=ctx["start_time"],
            end_time=datetime.now(UTC).isoformat(),
            duration_ms=round((perf_counter() - ctx["t0"]) * 1000.0, 3),
            input_reference=f"langgraph:{ctx['workflow_node']}:in",
            output_reference=f"langgraph:{stage_name}:out",
            input_hash=ctx["input_hash"],
            output_hash=canonical_payload_hash(outputs),
            model_id=None,
            actual_provider=None,
            prompt_version=None,
            configuration_fingerprint=self._collector.configuration_fingerprint,
            status=status,
            metadata=ctx["metadata"],
        )
        self._collector._append_span(rec)

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        rid = str(run_id)
        if not self._collector.record_deduplicated_event(rid, "chain_error"):
            return
        with self._lock:
            ctx = self._active_runs.pop(rid, None)
        if ctx is None:
            return
        rec = SpanRecord(
            trace_id=self._collector.trace_id,
            span_id=ctx["span_id"],
            parent_span_id=ctx["parent_span_id"],
            workflow_node=ctx["workflow_node"],
            operation=f"langgraph:{ctx['workflow_node']}",
            case_id=self._collector.case_id,
            experiment_id=self._collector.experiment_id,
            repetition=self._collector.repetition,
            attempt_number=1,
            start_time=ctx["start_time"],
            end_time=datetime.now(UTC).isoformat(),
            duration_ms=round((perf_counter() - ctx["t0"]) * 1000.0, 3),
            input_reference=f"langgraph:{ctx['workflow_node']}:in",
            output_reference=f"langgraph:{ctx['workflow_node']}:error",
            input_hash=ctx["input_hash"],
            output_hash="",
            model_id=None,
            actual_provider=None,
            prompt_version=None,
            configuration_fingerprint=self._collector.configuration_fingerprint,
            status="error",
            error_type=type(error).__name__,
            sanitized_error_message=sanitize_log_text(str(error)),
            metadata=ctx["metadata"],
        )
        self._collector._append_span(rec)
