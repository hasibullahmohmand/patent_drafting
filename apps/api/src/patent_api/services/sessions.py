"""Live drafting sessions: the real LangGraph workflow with human checkpoints (``interrupt``), persisted locally.

A session runs the graph in a background thread until it reaches a checkpoint (element and name
approval, definition selection, source-grounding resolution) or finishes. The reviewer's decision is
sent back with ``Command(resume=...)`` and must carry the reviewer's name; it is recorded as given.
Nothing is approved on the reviewer's behalf.

Persistence: graph checkpoints are written to a local SQLite database (``data/runs/checkpoints.sqlite``,
ignored by git) through LangGraph's ``SqliteSaver``; session metadata, decisions and the latest state
snapshot are written to ``data/runs/live/<id>/``. After a backend restart a session is restored from
these files on first access: a session waiting for review can be resumed, and a session that was
running when the process stopped can be continued from its last completed node. Sessions created
before persistence existed (no checkpoint) are shown read-only from their saved snapshot.

Model outputs come from the shared on-disk cache when the same step was already run with identical
inputs (no new API call), otherwise from the configured free model. External calls need
``ARIES_ALLOW_EXTERNAL_CALLS=1`` and are refused for non-synthetic, non-authorized documents by the
model adapter itself.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import traceback
import uuid
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from evaluation.tracing import TraceRecorder
from graphs.drafting.e2e import GRAPH_VERSION, E2EConfig, E2EDeps, build_e2e_graph
from graphs.drafting.sources import CaseInput, InMemoryCaseSource, held_out_for_family
from rag.retrieval.corpus import family_key
from models.base import DataClassification
from models.cache import ResponseCache
from models.openrouter import OpenRouterChatModel, fetch_catalog
from patent_api.config import DEFAULT_MODEL, LIVE_DIR, VISION_MODEL
from patent_api.services import documents, retrieval
from patent_api.services.workflow_view import steps, token_summary

CHECKPOINT_DB = LIVE_DIR.parent / "checkpoints.sqlite"
_sessions: dict[str, "Session"] = {}
_catalog: dict = {}
_saver_lock = threading.Lock()
_saver: SqliteSaver | None = None


def checkpointer() -> SqliteSaver:
    global _saver
    with _saver_lock:
        if _saver is None:
            CHECKPOINT_DB.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False)
            _saver = SqliteSaver(conn)
            _saver.setup()
        return _saver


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


def build_llm(model_id: str, entry: dict | None = None) -> OpenRouterChatModel:
    params = (entry or {}).get("supported_parameters") or []
    return OpenRouterChatModel(model_id=model_id, temperature=0.0, seed=42 if "seed" in params else None,
                               json_mode="response_format" in params, reasoning_effort="low" if "reasoning" in params else None,
                               require_parameters=True, timeout_seconds=300)


class Session:
    def __init__(self, source: dict, model_id: str, element_policy: str, selection_policy: str, *, restore: dict | None = None):
        if restore:
            self.id = restore["session_id"]
            self.dir = LIVE_DIR / self.id
        else:
            self.id = "live_" + time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
            self.dir = LIVE_DIR / self.id
            self.dir.mkdir(parents=True, exist_ok=False)
        self.model_id, self.source_spec = model_id, source
        self.element_policy, self.selection_policy = element_policy, selection_policy
        self.status, self.error, self.pending = "starting", None, None
        self.decisions: list[dict] = list((restore or {}).get("decisions") or [])
        self.trace_ids: list[str] = list((restore or {}).get("trace_ids") or [])
        self.started = (restore or {}).get("started") or time.time()
        self.graph_version = (restore or {}).get("graph_version") or GRAPH_VERSION
        self.restored = bool(restore)
        self.lock = threading.Lock()
        self.case_id, self.case_source, case = self._case(source)
        self.data_classification = case.data_classification.value
        self.entry = None if restore else _verify_free(model_id)
        self.llm = build_llm(model_id, self.entry or (restore or {}).get("model_entry"))
        env = retrieval.environment()
        self.cfg = E2EConfig(model_id=model_id, reasoning_effort=self.llm.reasoning_effort, element_policy=element_policy,
                             selection_policy=selection_policy,
                             retrieval_method="R5_context_fusion" if env.get("dense_meta") else "R5_lexical_fusion")
        if restore and restore.get("e2e_config", {}).get("retrieval_method"):
            self.cfg.retrieval_method = restore["e2e_config"]["retrieval_method"]
        self.vision_model = (restore or {}).get("vision_model", VISION_MODEL) if restore else VISION_MODEL
        vision = None
        if self.vision_model:
            ventry = None if restore else _verify_free(self.vision_model)
            if ventry is None or "image" in ((ventry.get("architecture") or {}).get("input_modalities") or []):
                vision = build_llm(self.vision_model, ventry).model_copy(update={"accepts_images": True, "reasoning_effort": None})
        self.graph = build_e2e_graph(self.cfg, E2EDeps(llm=self.llm, kb_index=env["index"], case_source=self.case_source, cache=ResponseCache(),
                                                       vision_llm=vision), checkpointer=checkpointer())
        self.recorder = TraceRecorder(self.dir, experiment_id=f"live_session:{self.id}")
        self.conf = {"configurable": {"thread_id": self.id}}
        if restore:
            self._restore_status(restore)
        else:
            self._save_meta()

    @staticmethod
    def _case(source: dict):
        env = retrieval.environment()
        if source["type"] == "synthetic":
            return source["case_id"], env["source"], env["source"].load(source["case_id"])
        ids = list(source.get("document_ids") or [source["document_id"]])
        docs, combined, classification, title = documents.bundle(ids)
        case_id = f"upload:{ids[0]}"
        primary_role = next(d["role"] for d in docs if d["role"] in documents.PRIMARY_ROLES)
        images = [im for d in docs for im in d["images"]]
        # Leakage exclusion: the reviewer-supplied patent/invention ID becomes the case family; its family's historical
        # definitions are removed from retrieval (same mechanism as the benchmark cases). Unknown IDs exclude nothing.
        fam = family_key((source.get("exclude_family") or "").strip() or None)
        auth = source.get("authorization")
        if auth and auth.get("declared_classification") in ("public_authorized", "synthetic"):
            classification = auth["declared_classification"]  # uploader's recorded declaration (see main.create_session)
        case = CaseInput(case_id, DataClassification(classification), fam,
                         [{"document_id": ids[0], "role": primary_role, "text": combined, "images": images}], title,
                         held_out_for_family(env["corpus"], fam))
        return case_id, InMemoryCaseSource({case_id: case}), case

    def _restore_status(self, meta: dict):
        snap = self.graph.get_state(self.conf)
        if not snap.values:
            self.status = "read_only_no_checkpoint"
            self.error = "created before persistent checkpoints (or with another graph version); shown from its saved snapshot"
            return
        interrupts = [i for t in snap.tasks for i in t.interrupts]
        if interrupts:
            self.status, self.pending = "awaiting_review", interrupts[0].value
        elif snap.next:
            self.status = "interrupted"  # the process stopped while a node was running; continue from the last checkpoint
        else:
            self.status = meta.get("status") if meta.get("status") in ("completed", "failed") else "completed"
            self.error = meta.get("error")

    def _save_meta(self):
        (self.dir / "session.json").write_text(json.dumps({
            "session_id": self.id, "model_id": self.model_id, "source": self.source_spec, "case_id": self.case_id,
            "data_classification": self.data_classification, "e2e_config": self.cfg.to_dict(), "graph_version": self.graph_version,
            "vision_model": self.vision_model,
            "decisions": self.decisions, "status": self.status, "error": self.error, "trace_ids": self.trace_ids, "started": self.started,
            "updated": time.time(), "checkpoint_db": str(CHECKPOINT_DB.name),
            "model_entry": {"supported_parameters": (self.entry or {}).get("supported_parameters")} if self.entry else None,
        }, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def _run(self, graph_input):
        with self.lock:
            self.status, self.error = "running", None
            self._save_meta()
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

    def state(self) -> dict:
        st = dict(self.graph.get_state(self.conf).values)
        if not st:
            f = next(iter(self.dir.glob("workflow_*.json")), None)
            st = json.loads(f.read_text(encoding="utf-8")).get("state", {}) if f else {}
        return st

    def _persist(self):
        st = self.state()
        view = {"case_id": self.case_id, "status": self.status, "error": self.error, "trace_ids": self.trace_ids,
                "trace_id": self.trace_ids[-1] if self.trace_ids else None, "model_id": self.model_id, "graph_version": self.graph_version,
                "wall_seconds": round(time.time() - self.started, 1), "decisions": self.decisions, "state": st}
        (self.dir / f"workflow_{self.case_id.replace(':', '_')}.json").write_text(json.dumps(view, ensure_ascii=False, indent=2, default=str),
                                                                                 encoding="utf-8")
        self._save_meta()

    def _ensure_model(self):
        if self.entry is None:
            self.entry = _verify_free(self.model_id)

    def start(self):
        threading.Thread(target=self._run, args=({"case_id": self.case_id},), daemon=True).start()

    def resume(self, decision: dict):
        if self.status != "awaiting_review":
            raise ValueError(f"session is {self.status}, not awaiting review")
        reviewer = (decision.get("reviewer") or "").strip()
        if not reviewer:
            raise ValueError("a reviewer name is required: decisions are recorded with the reviewer name given")
        self._ensure_model()
        self.decisions.append({"stage": self.pending.get("stage"), "reviewer": reviewer, "time": time.time(), "decision": decision})
        self.pending, self.status = None, "running"
        threading.Thread(target=self._run, args=(Command(resume=decision),), daemon=True).start()

    def continue_run(self):
        if self.status not in ("interrupted", "failed"):
            raise ValueError(f"session is {self.status}; only interrupted or failed sessions can be continued")
        snap = self.graph.get_state(self.conf)
        if not snap.next:
            raise ValueError("nothing to continue: no pending node in the checkpoint")
        self._ensure_model()
        self.status = "running"
        threading.Thread(target=self._run, args=(None,), daemon=True).start()

    def view(self) -> dict:
        st = self.state()
        return {"session_id": self.id, "run_id": self.id, "mode": "live", "case_id": self.case_id, "status": self.status, "error": self.error,
                "model_id": self.model_id, "data_classification": self.data_classification, "pending": self.pending,
                "decisions": self.decisions, "trace_ids": self.trace_ids, "config": {"e2e_config": self.cfg.to_dict()},
                "graph_version": self.graph_version, "restored_after_restart": self.restored, "source": self.source_spec,
                "vision_model": self.vision_model,
                "persistence": {"checkpoint_db": f"data/runs/{CHECKPOINT_DB.name}", "session_dir": f"data/runs/live/{self.id}"},
                "steps": steps(st, mode="live", pending_stage=(self.pending or {}).get("stage"), running=self.status == "running",
                               failed=self.status == "failed"),
                "tokens": token_summary(st), "state": st,
                "label": "LIVE - real workflow; review decisions are recorded with the reviewer name entered"}


def create(source: dict, model_id: str | None, element_policy: str, selection_policy: str) -> Session:
    s = Session(source, model_id or DEFAULT_MODEL, element_policy, selection_policy)
    _sessions[s.id] = s
    s.start()
    return s


def _meta(session_id: str) -> dict:
    f = LIVE_DIR / session_id / "session.json"
    if not f.exists():
        raise KeyError(session_id)
    return json.loads(f.read_text(encoding="utf-8"))


def get(session_id: str) -> Session:
    if session_id not in _sessions:
        meta = _meta(session_id)
        cfg = meta.get("e2e_config") or {}
        _sessions[session_id] = Session(meta["source"], meta["model_id"], cfg.get("element_policy", "interrupt"),
                                        cfg.get("selection_policy", "interrupt"), restore=meta)
    return _sessions[session_id]


def list_sessions() -> list[dict]:
    out = {}
    for f in LIVE_DIR.glob("*/session.json") if LIVE_DIR.exists() else []:
        try:
            m = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out[m["session_id"]] = {"session_id": m["session_id"], "case_id": m.get("case_id"), "status": m.get("status"), "model_id": m.get("model_id"),
                                "started": m.get("started"), "graph_version": m.get("graph_version"), "decisions": len(m.get("decisions") or [])}
    for s in _sessions.values():
        out[s.id] = {**out.get(s.id, {}), "session_id": s.id, "case_id": s.case_id, "status": s.status, "model_id": s.model_id, "started": s.started,
                     "graph_version": s.graph_version, "decisions": len(s.decisions)}
    return sorted(out.values(), key=lambda s: s.get("started") or 0, reverse=True)


def session_dir(session_id: str) -> Path:
    return get(session_id).dir
