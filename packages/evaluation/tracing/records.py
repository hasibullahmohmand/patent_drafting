"""Local Trace and Span records for development-time evaluation (no hosted tracing).

Why this module exists
----------------------
Experiments need run-level evidence (which node ran, with which model and prompt, how often it was
retried, what it cost, where it failed) without sending anything to a hosted tracing service. A
``Trace`` is one graph or agent run; a ``Span`` is one step inside it (graph, node, chat model,
retriever, validator, judge), linked to its parent so errors can be followed through the graph.
Inputs are stored as a SHA-256 hash plus an optional size-limited preview; outputs are stored
size-limited. Both are written as JSONL under ``data/`` only.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

PREVIEW_CHARS = 2000


class SpanKind(str, Enum):
    GRAPH = "graph"
    NODE = "node"
    CHAIN = "chain"
    LLM = "llm"
    RETRIEVER = "retriever"
    TOOL = "tool"
    VALIDATOR = "validator"
    JUDGE = "judge"


class ErrorClass(str, Enum):
    NONE = "none"
    MODEL_ERROR = "model_error"  # provider/API failure
    PARSE_ERROR = "parse_error"  # output not valid JSON / schema
    VALIDATION_ERROR = "validation_error"  # deterministic validator failed
    RETRIEVAL_ERROR = "retrieval_error"
    TIMEOUT = "timeout"
    RATE_LIMITED = "rate_limited"
    POLICY_BLOCKED = "policy_blocked"  # external call refused (data class, kill switch, key)
    MODEL_MISMATCH = "model_mismatch"
    LEAKAGE_VIOLATION = "leakage_violation"
    INTERRUPTED = "interrupted"  # human-in-the-loop pause, not a failure
    UNKNOWN = "unknown"


def stable_hash(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def preview(value: Any, limit: int = PREVIEW_CHARS) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + f"...[truncated {len(text) - limit} chars]"


def classify_exception(exc: BaseException) -> ErrorClass:
    name = type(exc).__name__
    text = str(exc).lower()
    if name == "GraphInterrupt":
        return ErrorClass.INTERRUPTED
    if name == "ExternalCallBlocked":
        return ErrorClass.POLICY_BLOCKED
    if name == "ModelMismatchError":
        return ErrorClass.MODEL_MISMATCH
    if name in ("LeakageViolation",):
        return ErrorClass.LEAKAGE_VIOLATION
    if name in ("ParseError", "JSONDecodeError"):
        return ErrorClass.PARSE_ERROR
    if name in ("ValidationFailed",):
        return ErrorClass.VALIDATION_ERROR
    if "http_429" in text or "rate-limited" in text or "rate limited" in text:
        return ErrorClass.RATE_LIMITED
    if "timeout" in name.lower() or "timed out" in text:
        return ErrorClass.TIMEOUT
    if "openrouter" in text or name in ("HTTPError", "URLError", "ConnectionError"):
        return ErrorClass.MODEL_ERROR
    if name == "RetrievalError":
        return ErrorClass.RETRIEVAL_ERROR
    return ErrorClass.UNKNOWN


@dataclass
class Span:
    span_id: str
    trace_id: str
    parent_span_id: str | None
    name: str
    kind: str
    start_time: float
    end_time: float | None = None
    latency_ms: float | None = None
    node_name: str | None = None
    graph_step: int | None = None
    model_id: str | None = None
    provider: str | None = None
    prompt_version: str | None = None
    attempt: int | None = None
    input_hash: str | None = None
    input_preview: Any = None
    output_preview: Any = None
    token_usage: dict = field(default_factory=dict)
    cost_usd: float | None = None
    status: str = "running"  # running | ok | error | interrupted
    error_class: str = ErrorClass.NONE.value
    error_message: str | None = None
    tags: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Trace:
    trace_id: str
    name: str
    start_time: float
    experiment_id: str | None = None
    run_label: str | None = None
    case_id: str | None = None
    data_classification: str | None = None
    end_time: float | None = None
    latency_ms: float | None = None
    status: str = "running"
    span_count: int = 0
    error_count: int = 0
    total_tokens: int = 0
    total_cost_usd: float | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
