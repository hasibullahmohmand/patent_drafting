"""Lightweight execution trace recorder and prompt-inspecting LLM wrapper."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import inspect
from pathlib import Path
import time
from typing import Any, Mapping, Sequence, TypeVar
import uuid

from langchain_core.messages import BaseMessage
from pydantic import BaseModel

TModel = TypeVar("TModel", bound=BaseModel)

_SECRET_KEYS = ("api_key", "password", "secret", "token", "authorization", "dsn")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sanitize_mapping(data: Mapping[str, Any] | None) -> dict[str, Any]:
    """Recursively redact secret-looking keys from trace/config snapshots."""
    if not data:
        return {}
    out: dict[str, Any] = {}
    for k, v in data.items():
        lk = str(k).lower()
        if any(tok in lk for tok in _SECRET_KEYS):
            out[str(k)] = "[REDACTED]" if v else None
        elif isinstance(v, Mapping):
            out[str(k)] = sanitize_mapping(v)
        elif isinstance(v, (list, tuple)):
            out[str(k)] = [
                sanitize_mapping(x) if isinstance(x, Mapping) else x for x in v
            ]
        else:
            out[str(k)] = v
    return out


def resolve_symbol_location(obj: Any) -> tuple[str | None, str | None, int | None]:
    """Return ``(repo_relative_path, qualname, first_line_no)`` if reliably available."""
    try:
        file_path = inspect.getsourcefile(obj)
        qualname = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", None)
        _, line_no = inspect.getsourcelines(obj)
        rel_path = file_path
        if file_path:
            try:
                rel_path = str(Path(file_path).resolve().relative_to(Path.cwd().resolve())).replace("\\", "/")
            except ValueError:
                rel_path = str(file_path).replace("\\", "/")
        return rel_path, qualname, int(line_no)
    except (OSError, TypeError):
        return None, getattr(obj, "__qualname__", None) or getattr(obj, "__name__", None), None


def serialize_prompt_messages(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    """Convert LangChain messages into secret-safe, base64-free inspectable records."""
    serialized: list[dict[str, Any]] = []
    for msg in messages:
        role = getattr(msg, "type", msg.__class__.__name__)
        content = msg.content
        if isinstance(content, str):
            serialized.append({"role": role, "text": content, "images": []})
        elif isinstance(content, list):
            text_parts: list[str] = []
            images: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, Mapping):
                    text_parts.append(str(block))
                    continue
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(str(block.get("text") or ""))
                elif btype == "image_url":
                    img_obj = block.get("image_url") or {}
                    url_str = str(img_obj.get("url") or "")
                    mime = url_str.split(";")[0].replace("data:", "") if url_str.startswith("data:") else "url"
                    approx_bytes = int(len(url_str.split(",", 1)[1]) * 0.75) if "," in url_str else None
                    images.append(
                        {
                            "mime_type": mime,
                            "detail": img_obj.get("detail"),
                            "approx_bytes": approx_bytes,
                            "data_omitted": True,
                        }
                    )
            serialized.append(
                {
                    "role": role,
                    "text": "\n".join(text_parts),
                    "images": images,
                }
            )
        else:
            serialized.append({"role": role, "text": str(content), "images": []})
    return serialized


@dataclass
class TraceEvent:
    """Single recorded execution, cache hit, skip, or failure event."""

    event_id: str
    stage_name: str
    operation_status: str  # executed | cached | skipped | failed | planned
    service_or_agent: str
    langgraph_node: str | None = None
    file_path: str | None = None
    symbol_name: str | None = None
    line_number: int | None = None
    model: str | None = None
    cache_hit: bool = False
    config_snapshot: dict[str, Any] = field(default_factory=dict)
    inputs_summary: dict[str, Any] = field(default_factory=dict)
    outputs_summary: dict[str, Any] = field(default_factory=dict)
    prompt_messages: list[dict[str, Any]] | None = None
    structured_output_schema: dict[str, Any] | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    retrieval_details: dict[str, Any] | None = None
    started_at: str = field(default_factory=_utc_now_iso)
    ended_at: str = field(default_factory=_utc_now_iso)
    latency_seconds: float = 0.0
    error_detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExecutionTraceRecorder:
    """Append-only recorder backing the persistent Architecture Inspector panel."""

    def __init__(self, initial_events: Sequence[dict[str, Any]] | None = None) -> None:
        self._events: list[TraceEvent] = []
        if initial_events:
            for raw in initial_events:
                self._events.append(TraceEvent(**dict(raw)))

    @property
    def events(self) -> list[TraceEvent]:
        return list(self._events)

    def clear(self) -> None:
        self._events.clear()

    def record(
        self,
        *,
        stage_name: str,
        operation_status: str,
        service_or_agent: str,
        symbol_obj: Any | None = None,
        langgraph_node: str | None = None,
        file_path: str | None = None,
        symbol_name: str | None = None,
        line_number: int | None = None,
        model: str | None = None,
        cache_hit: bool = False,
        config_snapshot: Mapping[str, Any] | None = None,
        inputs_summary: Mapping[str, Any] | None = None,
        outputs_summary: Mapping[str, Any] | None = None,
        prompt_messages: list[dict[str, Any]] | None = None,
        structured_output_schema: dict[str, Any] | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        retrieval_details: Mapping[str, Any] | None = None,
        started_at: str | None = None,
        ended_at: str | None = None,
        latency_seconds: float = 0.0,
        error_detail: str | None = None,
    ) -> TraceEvent:
        if symbol_obj is not None:
            rf, rs, rl = resolve_symbol_location(symbol_obj)
            file_path = file_path or rf
            symbol_name = symbol_name or rs
            line_number = line_number if line_number is not None else rl

        event = TraceEvent(
            event_id=f"tr-{uuid.uuid4().hex[:10]}",
            stage_name=stage_name,
            operation_status=operation_status,
            service_or_agent=service_or_agent,
            langgraph_node=langgraph_node,
            file_path=file_path,
            symbol_name=symbol_name,
            line_number=line_number,
            model=model,
            cache_hit=bool(cache_hit),
            config_snapshot=sanitize_mapping(config_snapshot),
            inputs_summary=sanitize_mapping(inputs_summary),
            outputs_summary=sanitize_mapping(outputs_summary),
            prompt_messages=prompt_messages,
            structured_output_schema=structured_output_schema,
            tool_calls=list(tool_calls or ()),
            retrieval_details=sanitize_mapping(retrieval_details) if retrieval_details else None,
            started_at=started_at or _utc_now_iso(),
            ended_at=ended_at or _utc_now_iso(),
            latency_seconds=round(float(latency_seconds), 4),
            error_detail=error_detail,
        )
        self._events.append(event)
        return event

    def to_list(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self._events]

    def for_stage(self, stage_name: str) -> list[TraceEvent]:
        return [e for e in self._events if e.stage_name == stage_name]


class _TracingRunnableWrapper:
    def __init__(
        self,
        owner: "TracingChatModelWrapper",
        schema: type[TModel],
        inner: Any,
    ) -> None:
        self._owner = owner
        self._schema = schema
        self._inner = inner

    def invoke(self, messages: Sequence[BaseMessage]) -> TModel:
        started_iso = _utc_now_iso()
        t0 = time.perf_counter()
        prompt_msgs = serialize_prompt_messages(messages)
        schema_json = self._schema.model_json_schema()
        records_before = len(getattr(self._owner.inner, "call_records", []))
        stage = self._owner.active_stage
        node_name = (
            "invention_analysis"
            if "InventionAnalysis" in self._schema.__name__
            else "suggest_elements"
            if "UnsurExtraction" in self._schema.__name__
            else "resolve_historical_general_definition"
            if "HistoricalGeneralDefinition" in self._schema.__name__
            else "resolve_case_specific_adaptation"
            if "CaseSpecificAdaptation" in self._schema.__name__
            else "synthesize_tanim"
            if "TanimGeneration" in self._schema.__name__
            else stage
        )

        try:
            result = self._inner.invoke(messages)
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            self._owner.recorder.record(
                stage_name=stage,
                operation_status="failed",
                service_or_agent=self._owner.inner.__class__.__name__,
                symbol_obj=self._owner.inner.__class__,
                langgraph_node=node_name,
                model=self._owner.model_label,
                prompt_messages=prompt_msgs,
                structured_output_schema=schema_json,
                inputs_summary={"message_count": len(messages), "schema": self._schema.__name__},
                started_at=started_iso,
                ended_at=_utc_now_iso(),
                latency_seconds=elapsed,
                error_detail=f"{type(exc).__name__}: {exc}",
            )
            raise

        elapsed = time.perf_counter() - t0
        all_recs = getattr(self._owner.inner, "call_records", [])
        latest_rec = all_recs[records_before:]
        out_dict = result.model_dump() if isinstance(result, BaseModel) else {"value": result}
        rec_summary = latest_rec[-1].to_dict() if latest_rec else {}
        self._owner.recorder.record(
            stage_name=stage,
            operation_status="executed",
            service_or_agent=self._owner.inner.__class__.__name__,
            symbol_obj=self._owner.inner.__class__,
            langgraph_node=node_name,
            model=rec_summary.get("returned_model") or self._owner.model_label,
            config_snapshot=rec_summary,
            inputs_summary={"message_count": len(messages), "schema": self._schema.__name__},
            outputs_summary=out_dict,
            prompt_messages=prompt_msgs,
            structured_output_schema=schema_json,
            started_at=started_iso,
            ended_at=_utc_now_iso(),
            latency_seconds=elapsed,
        )
        return result


class TracingChatModelWrapper:
    """Transparently captures real LLM prompts, schemas, outputs, and telemetry."""

    def __init__(
        self,
        inner: Any,
        recorder: ExecutionTraceRecorder,
        *,
        active_stage: str = "unsur_extraction",
        model_label: str | None = None,
    ) -> None:
        self.inner = inner
        self.recorder = recorder
        self.active_stage = active_stage
        cfg = getattr(inner, "config", None)
        self.model_label = model_label or (getattr(cfg, "model", None) if cfg else None)

    @property
    def call_records(self) -> list[Any]:
        return list(getattr(self.inner, "call_records", []))

    def with_structured_output(self, schema: type[TModel]) -> _TracingRunnableWrapper:
        return _TracingRunnableWrapper(
            self,
            schema,
            self.inner.with_structured_output(schema),
        )
