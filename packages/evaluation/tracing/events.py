"""Record LangGraph stream events (node tasks, updates, interrupts) to a local JSONL file.

Callbacks (``recorder.py``) give the span tree; LangGraph's ``tasks`` and ``updates`` stream modes
give the graph's own view of execution order, failed tasks and human-review interrupts. Both are
written locally for each run so the two views can be cross-checked.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from evaluation.tracing.records import preview

STREAM_MODES = ["updates", "tasks"]


def _summarise(mode: str, chunk: Any) -> dict:
    if mode == "updates" and isinstance(chunk, dict):
        nodes = list(chunk)
        interrupt = "__interrupt__" in chunk
        keys = {n: (sorted(v) if isinstance(v, dict) else type(v).__name__) for n, v in chunk.items() if n != "__interrupt__"}
        return {"nodes": nodes, "updated_keys": keys, "interrupt": interrupt,
                "interrupt_payload": preview([getattr(i, "value", None) for i in chunk.get("__interrupt__", ())], 800) if interrupt else None}
    if mode == "tasks" and isinstance(chunk, dict):
        return {"task_id": chunk.get("id"), "node": chunk.get("name"), "phase": "result" if "result" in chunk or "error" in chunk else "start",
                "error": preview(chunk.get("error"), 500) if chunk.get("error") else None,
                "interrupts": len(chunk.get("interrupts") or ()), "triggers": chunk.get("triggers")}
    return {"chunk": preview(chunk, 500)}


def stream_with_events(graph, graph_input, config: dict, events_path: Path, *, run_label: str = "") -> dict:
    """Run ``graph`` through ``stream`` while appending event summaries; returns the final state values."""
    events_path = Path(events_path)
    events_path.parent.mkdir(parents=True, exist_ok=True)
    with events_path.open("a", encoding="utf-8", newline="\n") as handle:
        for seq, item in enumerate(graph.stream(graph_input, config, stream_mode=STREAM_MODES)):
            mode, chunk = item if isinstance(item, tuple) and len(item) == 2 else ("unknown", item)
            row = {"run_label": run_label, "thread_id": config.get("configurable", {}).get("thread_id"), "seq": seq,
                   "time": time.time(), "mode": mode, **_summarise(mode, chunk)}
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    return graph.get_state(config).values
