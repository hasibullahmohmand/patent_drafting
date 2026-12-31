"""Trace and span recorder built on LangChain callbacks. Everything stays on this computer.

One trace is one full run of one invention. Each span is one step inside it: a LangGraph
node, a retrieval operation or a model call. `parent_id` tells which step contains which.
"""

import json
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler


def _plain(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, default=str))
    except (TypeError, ValueError):
        return str(value)


class TraceRecorder(BaseCallbackHandler):
    """Attach with config={"callbacks": [recorder]}; LangGraph passes it to every step."""

    raise_error = True

    def __init__(self, folder: Path, *, experiment: str, case_id: str, repetition: int) -> None:
        self.trace_id = uuid.uuid4().hex[:16]
        self.base = {
            "trace_id": self.trace_id,
            "experiment": experiment,
            "case_id": case_id,
            "repetition": repetition,
        }
        self.spans: list[dict[str, Any]] = []
        self._open: dict[str, dict[str, Any]] = {}
        self._parents: dict[str, str | None] = {}
        self._lock = threading.Lock()
        self._file = folder / "spans.jsonl"
        folder.mkdir(parents=True, exist_ok=True)

    # LangGraph wraps nodes in helper runnables; their children attach to the real step.
    def _visible_parent(self, run_id: UUID | None) -> str | None:
        key = str(run_id) if run_id else None
        while key and key not in self._open:
            key = self._parents.get(key)
        return self._open[key]["span_id"] if key else None

    def _start(self, run_id: UUID, parent: UUID | None, name: str, kind: str, data: Any) -> None:
        with self._lock:
            self._open[str(run_id)] = {
                **self.base,
                "span_id": str(run_id),
                "parent_id": self._visible_parent(parent),
                "name": name,
                "kind": kind,
                "start": datetime.now(UTC).isoformat(),
                "_clock": time.perf_counter(),
                "input": _plain(data),
            }
            self._parents[str(run_id)] = str(parent) if parent else None

    def _finish(
        self, run_id: UUID, *, output: Any = None, error: str | None = None, **extra
    ) -> None:
        with self._lock:
            span = self._open.pop(str(run_id), None)
            if span is None:
                return
            span["duration_ms"] = round((time.perf_counter() - span.pop("_clock")) * 1000, 1)
            span |= {"output": _plain(output), "status": "error" if error else "ok"}
            span |= {"error": error, **extra}
            self.spans.append(span)
            with self._file.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(span, ensure_ascii=False) + "\n")

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, **kwargs) -> None:
        name = kwargs.get("name") or "chain"
        metadata = kwargs.get("metadata") or {}
        self._parents[str(run_id)] = str(parent_run_id) if parent_run_id else None
        if parent_run_id is None:
            self._start(run_id, None, name, "trace", inputs)
        elif name == metadata.get("langgraph_node"):
            self._start(run_id, parent_run_id, name, "node", inputs)
        elif ":" in name:
            self._start(run_id, parent_run_id, name, "operation", inputs)

    def on_chain_end(self, outputs, *, run_id, **kwargs) -> None:
        self._finish(run_id, output=outputs)

    def on_chain_error(self, error, *, run_id, **kwargs) -> None:
        self._finish(run_id, error=f"{type(error).__name__}: {error}"[:500])

    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, **kwargs):
        def shown(content):
            # Pictures stay in the case folder; the trace only says how many were sent.
            if isinstance(content, str):
                return content
            texts = [c["text"] for c in content if c["type"] == "text"]
            return "\n".join([*texts, f"[{len(content) - len(texts)} çizim eklendi]"])

        text = [{"role": m.type, "content": shown(m.content)} for b in messages for m in b]
        self._start(run_id, parent_run_id, "llm", "llm", text)

    def on_llm_end(self, response, *, run_id, **kwargs) -> None:
        message = response.generations[0][0].message
        meta = message.response_metadata or {}
        usage = message.usage_metadata or {}
        self._finish(
            run_id,
            output=message.content,
            model=meta.get("model_name"),
            finish_reason=meta.get("finish_reason"),
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            cost_usd=(meta.get("token_usage") or {}).get("cost") or 0.0,
        )

    def on_llm_error(self, error, *, run_id, **kwargs) -> None:
        self._finish(run_id, error=f"{type(error).__name__}: {error}"[:500])
