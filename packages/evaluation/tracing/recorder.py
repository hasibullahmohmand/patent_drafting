"""Local trace recorder and LangChain callback handler (JSONL output, no network).

Why this module exists
----------------------
LangChain runnables, chat models, retrievers and LangGraph nodes all report their lifecycle through
callbacks. ``LocalTraceCallbackHandler`` turns those callbacks into ``Span`` records with parent-child
links (LangChain run IDs), LangGraph node names and steps (from run metadata), model IDs, prompt
versions, retry attempts, input hashes, outputs, latency, token usage, cost and classified errors.
Validators and judges report through LangChain custom events (``dispatch_custom_event``), so their
results become child spans of the node that produced them.

``TraceRecorder`` owns one output directory (``traces.jsonl``, ``spans.jsonl``) and one active trace
at a time; writing is append-only and thread-safe because LangGraph may run nodes in threads.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from evaluation.tracing.records import ErrorClass, Span, SpanKind, Trace, classify_exception, preview, stable_hash

CUSTOM_EVENT_KINDS = {"validator_result": SpanKind.VALIDATOR, "judge_result": SpanKind.JUDGE, "node_note": SpanKind.CHAIN}


class TraceRecorder:
    def __init__(self, out_dir: Path, *, experiment_id: str | None = None, store_input_previews: bool = True):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_id = experiment_id
        self.store_input_previews = store_input_previews
        self._lock = threading.Lock()
        self.trace: Trace | None = None
        self.spans: dict[str, Span] = {}
        self.finished_traces: list[Trace] = []

    # ------------------------------------------------------------------ trace lifecycle
    def start_trace(self, name: str, *, case_id: str | None = None, data_classification: str | None = None,
                    run_label: str | None = None, metadata: dict | None = None) -> Trace:
        if self.trace is not None:
            raise RuntimeError("a trace is already active; end it first")
        self.trace = Trace(trace_id=f"trace_{uuid.uuid4().hex}", name=name, start_time=time.time(), experiment_id=self.experiment_id,
                           run_label=run_label, case_id=case_id, data_classification=data_classification, metadata=metadata or {})
        self.spans = {}
        return self.trace

    def handler(self) -> LocalTraceCallbackHandler:
        if self.trace is None:
            raise RuntimeError("start a trace before requesting a handler")
        return LocalTraceCallbackHandler(self)

    def end_trace(self, status: str | None = None) -> Trace:
        trace = self.trace
        if trace is None:
            raise RuntimeError("no active trace")
        with self._lock:
            for span in self.spans.values():  # spans never closed (e.g. interrupted graph) are flushed as-is
                if span.end_time is None:
                    self._write_span(span)
            trace.end_time = time.time()
            trace.latency_ms = round((trace.end_time - trace.start_time) * 1000, 2)
            spans = list(self.spans.values())
            trace.span_count = len(spans)
            trace.error_count = sum(1 for s in spans if s.status == "error")
            trace.total_tokens = sum(int(s.token_usage.get("total_tokens", 0)) for s in spans if s.kind == SpanKind.LLM.value)
            costs = [s.cost_usd for s in spans if s.cost_usd is not None]
            trace.total_cost_usd = round(sum(costs), 6) if costs else None
            graph_spans = sorted((s for s in spans if s.kind == SpanKind.GRAPH.value), key=lambda s: s.start_time)
            last = graph_spans[-1].status if graph_spans else None
            trace.status = status or ("error" if trace.error_count and last != "ok" else
                                      "interrupted" if last in ("interrupted", "running") else "ok")
            self._append("traces.jsonl", trace.to_dict())
            self.finished_traces.append(trace)
            self.trace = None
        return trace

    def spans_for_trace(self, trace_id: str) -> list[dict]:
        path = self.out_dir / "spans.jsonl"
        if not path.exists():
            return []
        return [r for r in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()) if r["trace_id"] == trace_id]

    # ------------------------------------------------------------------ span operations (used by the handler)
    def open_span(self, run_id, parent_run_id, name: str, kind: SpanKind, *, inputs: Any = None, metadata: dict | None = None,
                  tags: list | None = None, **fields) -> Span:
        metadata = dict(metadata or {})
        with self._lock:
            parent = str(parent_run_id) if parent_run_id is not None and str(parent_run_id) in self.spans else None
            span = Span(
                span_id=str(run_id), trace_id=self.trace.trace_id if self.trace else "no_trace", parent_span_id=parent, name=name,
                kind=kind.value, start_time=time.time(), node_name=metadata.get("langgraph_node"), graph_step=metadata.get("langgraph_step"),
                prompt_version=metadata.get("prompt_version"), attempt=metadata.get("attempt"),
                input_hash=stable_hash(inputs) if inputs is not None else None,
                input_preview=preview(inputs) if (inputs is not None and self.store_input_previews) else None,
                tags=list(tags or []), metadata={k: v for k, v in metadata.items() if isinstance(v, (str, int, float, bool)) or v is None},
                **fields,
            )
            self.spans[span.span_id] = span
            return span

    def close_span(self, run_id, *, outputs: Any = None, error: BaseException | None = None, **fields) -> Span | None:
        with self._lock:
            span = self.spans.get(str(run_id))
            if span is None or span.end_time is not None:
                return span
            span.end_time = time.time()
            span.latency_ms = round((span.end_time - span.start_time) * 1000, 2)
            for key, value in fields.items():
                if value is not None:
                    setattr(span, key, value)
            if outputs is not None:
                span.output_preview = preview(outputs)
            if error is not None:
                cls = classify_exception(error)
                span.error_class = cls.value
                span.status = "interrupted" if cls is ErrorClass.INTERRUPTED else "error"
                span.error_message = preview(f"{type(error).__name__}: {error}", 500)
            elif span.status == "running":
                span.status = "ok"
            self._write_span(span)
            return span

    def record_event_span(self, parent_run_id, name: str, kind: SpanKind, data: dict) -> Span:
        span = self.open_span(uuid.uuid4(), parent_run_id, name, kind, inputs=data.get("inputs"), metadata=data.get("metadata"))
        passed = data.get("passed", True)
        with self._lock:
            span.output_preview = preview(data.get("outputs", data))
            if not passed:
                span.error_class = data.get("error_class", ErrorClass.VALIDATION_ERROR.value)
                span.error_message = preview(data.get("message", ""), 500)
            span.status = "ok" if passed else "error"
            span.end_time = span.start_time
            span.latency_ms = float(data.get("latency_ms", 0.0))
            span.model_id = data.get("model_id")
            self._write_span(span)
        return span

    # ------------------------------------------------------------------ io
    def _write_span(self, span: Span) -> None:
        self._append("spans.jsonl", span.to_dict())

    def _append(self, filename: str, row: dict) -> None:
        with (self.out_dir / filename).open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _usage_from_response(response) -> tuple[dict, float | None, str | None, str | None, Any]:
    usage, cost, model, provider, text = {}, None, None, None, None
    try:
        generation = response.generations[0][0]
        message = getattr(generation, "message", None)
        text = getattr(generation, "text", None)
        if message is not None:
            usage = dict(getattr(message, "usage_metadata", None) or {})
            meta = getattr(message, "response_metadata", None) or {}
            cost, model, provider = meta.get("cost_usd"), meta.get("model_name"), meta.get("provider")
    except (IndexError, AttributeError):
        pass
    if not usage and response.llm_output:
        tu = response.llm_output.get("token_usage") or {}
        pt, ct = int(tu.get("prompt_tokens", 0)), int(tu.get("completion_tokens", 0))
        usage = {"input_tokens": pt, "output_tokens": ct, "total_tokens": pt + ct}
    return usage, cost, model, provider, text


class LocalTraceCallbackHandler(BaseCallbackHandler):
    """Writes LangChain/LangGraph lifecycle events as local spans. Never sends data anywhere."""

    raise_error = False

    def __init__(self, recorder: TraceRecorder):
        self.recorder = recorder

    # chains, graph and nodes ---------------------------------------------------------------
    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, tags=None, metadata=None, **kwargs):
        metadata = metadata or {}
        name = kwargs.get("name") or (serialized or {}).get("name") or "chain"
        if parent_run_id is None:
            kind = SpanKind.GRAPH
        elif metadata.get("langgraph_node") == name:
            kind = SpanKind.NODE
        else:
            kind = SpanKind.CHAIN
        self.recorder.open_span(run_id, parent_run_id, name, kind, inputs=inputs, metadata=metadata, tags=tags)

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        self.recorder.close_span(run_id, outputs=outputs)

    def on_chain_error(self, error, *, run_id, **kwargs):
        self.recorder.close_span(run_id, error=error)

    # chat models ---------------------------------------------------------------------------
    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, tags=None, metadata=None, **kwargs):
        metadata = metadata or {}
        params = kwargs.get("invocation_params") or {}
        flat = [{"type": m.type, "content": m.content} for batch in messages for m in batch]
        self.recorder.open_span(run_id, parent_run_id, kwargs.get("name") or params.get("model_name") or "chat_model", SpanKind.LLM,
                                inputs=flat, metadata=metadata, tags=tags, model_id=params.get("model_name") or metadata.get("ls_model_name"),
                                provider=params.get("provider"))

    def on_llm_start(self, serialized, prompts, *, run_id, parent_run_id=None, tags=None, metadata=None, **kwargs):
        params = kwargs.get("invocation_params") or {}
        self.recorder.open_span(run_id, parent_run_id, params.get("model_name") or "llm", SpanKind.LLM, inputs=prompts,
                                metadata=metadata, tags=tags, model_id=params.get("model_name"))

    def on_llm_end(self, response, *, run_id, **kwargs):
        usage, cost, model, provider, text = _usage_from_response(response)
        self.recorder.close_span(run_id, outputs=text, token_usage=usage, cost_usd=cost, model_id=model, provider=provider)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self.recorder.close_span(run_id, error=error)

    # retrievers and tools ------------------------------------------------------------------
    def on_retriever_start(self, serialized, query, *, run_id, parent_run_id=None, tags=None, metadata=None, **kwargs):
        self.recorder.open_span(run_id, parent_run_id, kwargs.get("name") or "retriever", SpanKind.RETRIEVER, inputs=query, metadata=metadata, tags=tags)

    def on_retriever_end(self, documents, *, run_id, **kwargs):
        self.recorder.close_span(run_id, outputs=[{"id": d.metadata.get("definition_id"), "score": d.metadata.get("score")} for d in documents])

    def on_retriever_error(self, error, *, run_id, **kwargs):
        self.recorder.close_span(run_id, error=error)

    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, tags=None, metadata=None, **kwargs):
        self.recorder.open_span(run_id, parent_run_id, (serialized or {}).get("name", "tool"), SpanKind.TOOL, inputs=input_str, metadata=metadata, tags=tags)

    def on_tool_end(self, output, *, run_id, **kwargs):
        self.recorder.close_span(run_id, outputs=output)

    def on_tool_error(self, error, *, run_id, **kwargs):
        self.recorder.close_span(run_id, error=error)

    # validators and judges (custom events) ---------------------------------------------------
    def on_custom_event(self, name, data, *, run_id, tags=None, metadata=None, **kwargs):
        kind = CUSTOM_EVENT_KINDS.get(name)
        if kind is None or not isinstance(data, dict):
            return
        self.recorder.record_event_span(run_id, data.get("name", name), kind, data)
