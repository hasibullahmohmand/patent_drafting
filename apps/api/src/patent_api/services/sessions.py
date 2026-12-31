"""Live drafting sessions: the real LangGraph workflow with human checkpoints (``interrupt``).

A session runs the graph in a background thread until it reaches a checkpoint (element and name
approval, definition selection, source-grounding resolution) or finishes. The reviewer's decision is
sent back with ``Command(resume=...)`` and must carry the reviewer's name; it is recorded as given.
Nothing is approved on the reviewer's behalf. Model outputs come from the shared on-disk cache when the
same step was already run with identical inputs (no new API call), otherwise from the configured free
model. External calls need ``ARIES_ALLOW_EXTERNAL_CALLS=1`` and are refused for non-synthetic,
non-authorized documents by the model adapter itself.
"""

from __future__ import annotations

import json
import threading
import time
import traceback
import uuid
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from evaluation.tracing import TraceRecorder
from graphs.drafting.e2e import E2EConfig, E2EDeps, build_e2e_graph
from graphs.drafting.sources import CaseInput, InMemoryCaseSource
from models.base import DataClassification
from models.cache import ResponseCache
from models.openrouter import OpenRouterChatModel, fetch_catalog
from patent_api.config import DEFAULT_MODEL, LIVE_DIR
from patent_api.services import documents, retrieval
from patent_api.services.workflow_view import steps, token_summary

_sessions: dict[str, "Session"] = {}
_catalog: dict = {}


def _verify_free(model_id: str) -> dict:
    if model_id.startswith(("openrouter/", "~")) or not model_id.endswith(":free"):
        raise ValueError("only explicit ':free' model IDs are allowed (no routers, aliases or paid models)")
    if model_id not in _catalog:
        _catalog.update({m["id"]: m for m in fetch_catalog()["data"]})
    m = _catalog.get(model_id)
    if m is None:
        raise ValueError(f"{model_id} is not listed in the OpenRouter catalog")
    if not all(_is_zero(v) for v in (m.get("pricing") or {}).values()):
        raise ValueError(f"{model_id} is not free; paid models are not used")
    return m


def _is_zero(v) -> bool:
    try:
        return float(v) == 0.0
    except (TypeError, ValueError):
        return False


class Session:
    def __init__(self, source: dict, model_id: str, element_policy: str, selection_policy: str):
        self.id = "live_" + time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        self.dir = LIVE_DIR / self.id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.model_id, self.source_spec = model_id, source
        self.status, self.error, self.pending, self.decisions = "starting", None, None, []
        self.trace_ids: list[str] = []
        self.lock = threading.Lock()
        env = retrieval.environment()
        if source["type"] == "synthetic":
            self.case_id = source["case_id"]
            case_source = env["source"]
            case = case_source.load(self.case_id)
        else:
            meta, text = documents.load(source["document_id"])
            self.case_id = f"upload:{meta['document_id']}"
            case = CaseInput(self.case_id, DataClassification(meta["data_classification"]), None,
                             [{"document_id": meta["document_id"], "role": meta["role"], "text": text, "images": []}], meta.get("title"))
            case_source = InMemoryCaseSource({self.case_id: case})
        self.data_classification = case.data_classification.value
        entry = _verify_free(model_id)
        params = entry.get("supported_parameters") or []
        llm = OpenRouterChatModel(model_id=model_id, temperature=0.0, seed=42 if "seed" in params else None,
                                  json_mode="response_format" in params, reasoning_effort="low" if "reasoning" in params else None,
                                  require_parameters=True, timeout_seconds=300)
        self.cfg = E2EConfig(model_id=model_id, reasoning_effort=llm.reasoning_effort, element_policy=element_policy, selection_policy=selection_policy,
                             retrieval_method="R5_context_fusion" if env.get("dense_meta") else "R5_lexical_fusion")
        self.graph = build_e2e_graph(self.cfg, E2EDeps(llm=llm, kb_index=env["index"], case_source=case_source, cache=ResponseCache()),
                                     checkpointer=InMemorySaver())
        self.recorder = TraceRecorder(self.dir, experiment_id=f"live_session:{self.id}")
        self.conf = {"configurable": {"thread_id": self.id}}
        self.started = time.time()
        self._save_meta()

    def _save_meta(self):
        (self.dir / "session.json").write_text(json.dumps({"session_id": self.id, "model_id": self.model_id, "source": self.source_spec,
                                                           "case_id": self.case_id, "data_classification": self.data_classification,
                                                           "e2e_config": self.cfg.to_dict(), "decisions": self.decisions, "status": self.status,
                                                           "started": self.started}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def _run(self, graph_input):
        with self.lock:
            self.status, self.error = "running", None
            self.recorder.start_trace(f"live|{self.case_id}|segment{len(self.trace_ids) + 1}", case_id=self.case_id,
                                      data_classification=self.data_classification, run_label=self.model_id)
            try:
                self.graph.invoke(graph_input, {**self.conf, "callbacks": [self.recorder.handler()]})
                snap = self.graph.get_state(self.conf)
                interrupts = [i for t in snap.tasks for i in t.interrupts]
                self.pending = interrupts[0].value if interrupts else None
                self.status = "awaiting_review" if self.pending else "completed"
            except Exception as exc:  # recorded and shown; never retried with another model
                self.status, self.error = "failed", f"{type(exc).__name__}: {exc}"[:1500]
                (self.dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            finally:
                self.trace_ids.append(self.recorder.end_trace().trace_id)
                self._persist()

    def _persist(self):
        st = dict(self.graph.get_state(self.conf).values)
        view = {"case_id": self.case_id, "status": self.status, "error": self.error, "trace_ids": self.trace_ids,
                "trace_id": self.trace_ids[-1] if self.trace_ids else None, "model_id": self.model_id,
                "wall_seconds": round(time.time() - self.started, 1), "decisions": self.decisions, "state": st}
        (self.dir / f"workflow_{self.case_id.replace(':', '_')}.json").write_text(json.dumps(view, ensure_ascii=False, indent=2, default=str),
                                                                                 encoding="utf-8")
        self._save_meta()

    def start(self):
        threading.Thread(target=self._run, args=({"case_id": self.case_id},), daemon=True).start()

    def resume(self, decision: dict):
        if self.status != "awaiting_review":
            raise ValueError(f"session is {self.status}, not awaiting review")
        reviewer = (decision.get("reviewer") or "").strip()
        if not reviewer:
            raise ValueError("a reviewer name is required: decisions are recorded as human review")
        self.decisions.append({"stage": self.pending.get("stage"), "reviewer": reviewer, "time": time.time(), "decision": decision})
        self.pending, self.status = None, "running"
        threading.Thread(target=self._run, args=(Command(resume=decision),), daemon=True).start()

    def view(self) -> dict:
        st = dict(self.graph.get_state(self.conf).values)
        return {"session_id": self.id, "run_id": self.id, "mode": "live", "case_id": self.case_id, "status": self.status, "error": self.error,
                "model_id": self.model_id, "data_classification": self.data_classification, "pending": self.pending,
                "decisions": self.decisions, "trace_ids": self.trace_ids, "config": {"e2e_config": self.cfg.to_dict()},
                "steps": steps(st, mode="live", pending_stage=(self.pending or {}).get("stage"), running=self.status == "running",
                               failed=self.status == "failed"),
                "tokens": token_summary(st), "state": st,
                "label": "LIVE - real workflow; review decisions are recorded with the reviewer name you enter"}


def create(source: dict, model_id: str | None, element_policy: str, selection_policy: str) -> Session:
    s = Session(source, model_id or DEFAULT_MODEL, element_policy, selection_policy)
    _sessions[s.id] = s
    s.start()
    return s


def get(session_id: str) -> Session:
    return _sessions[session_id]


def list_sessions() -> list[dict]:
    return [{"session_id": s.id, "case_id": s.case_id, "status": s.status, "model_id": s.model_id, "started": s.started}
            for s in sorted(_sessions.values(), key=lambda s: s.started, reverse=True)]


def session_dir(session_id: str) -> Path:
    return _sessions[session_id].dir
