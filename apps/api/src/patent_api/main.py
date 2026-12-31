"""ARIES Patent Studio API (local only).

    uvicorn patent_api.main:app --app-dir apps/api/src --port 8000

Endpoints: health, saved runs (replay), live sessions with checkpoints, documents, retrieval explorer,
traces, experiment results. Hosted tracing is refused at startup; no telemetry is sent anywhere.
"""

from __future__ import annotations

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from evaluation.tracing.guard import ensure_no_hosted_tracing
from patent_api.config import CORS_ORIGINS, DEFAULT_MODEL, dense_enabled, external_calls_enabled
from patent_api.services import documents, experiments, replay, retrieval, sessions

ensure_no_hosted_tracing()
app = FastAPI(title="ARIES Patent Studio API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])


def _404(exc: Exception):
    raise HTTPException(status_code=404, detail=f"not found: {exc}")


@app.get("/api/health")
def health():
    return {"status": "ok", "external_calls_enabled": external_calls_enabled(), "dense_enabled": dense_enabled(), "default_model": DEFAULT_MODEL,
            "tracing": "local files only (no LangSmith, no hosted tracing)"}


# ------------------------------------------------------------------ saved runs (replay) and live records
@app.get("/api/runs")
def runs():
    return replay.list_runs()


@app.get("/api/runs/{run_id}/cases/{case_id}")
def run_case(run_id: str, case_id: str):
    try:
        return replay.case_view(run_id, case_id)
    except (KeyError, FileNotFoundError) as exc:
        _404(exc)


@app.get("/api/runs/{run_id}/cases/{case_id}/spans")
def run_case_spans(run_id: str, case_id: str):
    try:
        return replay.case_spans(run_id, case_id)
    except (KeyError, FileNotFoundError) as exc:
        _404(exc)


# ------------------------------------------------------------------ live sessions
class SessionRequest(BaseModel):
    source_type: str  # "synthetic" | "document"
    case_id: str | None = None
    document_id: str | None = None
    model_id: str | None = None
    element_policy: str = "interrupt"
    selection_policy: str = "interrupt"


class ResumeRequest(BaseModel):
    decision: dict


@app.get("/api/sessions")
def list_sessions():
    return sessions.list_sessions()


@app.post("/api/sessions")
def create_session(req: SessionRequest):
    if not external_calls_enabled():
        raise HTTPException(status_code=409, detail="external model calls are disabled on this server (start it with ARIES_ALLOW_EXTERNAL_CALLS=1); "
                                                    "use saved replay instead")
    if req.element_policy not in ("interrupt", "auto") or req.selection_policy not in ("interrupt", "ai_recommendation"):
        raise HTTPException(status_code=400, detail="unknown review policy")
    source = {"type": req.source_type, "case_id": req.case_id, "document_id": req.document_id}
    try:
        s = sessions.create(source, req.model_id, req.element_policy, req.selection_policy)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return s.view()


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str):
    try:
        return sessions.get(session_id).view()
    except KeyError as exc:
        _404(exc)


@app.post("/api/sessions/{session_id}/resume")
def resume_session(session_id: str, req: ResumeRequest):
    try:
        s = sessions.get(session_id)
    except KeyError as exc:
        _404(exc)
    try:
        s.resume(req.decision)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return s.view()


@app.get("/api/sessions/{session_id}/spans")
def session_spans(session_id: str):
    try:
        s = sessions.get(session_id)
    except KeyError as exc:
        _404(exc)
    return {"session_id": session_id, "trace_ids": s.trace_ids, "spans": replay.spans(s.dir, s.trace_ids)}


# ------------------------------------------------------------------ documents
@app.post("/api/documents")
async def upload_document(file: UploadFile = File(...), role: str = Form("invention_disclosure_form"),
                          data_classification: str = Form("corporate_confidential"), title: str = Form("")):
    try:
        return documents.save(file.filename or "upload.txt", await file.read(), role, data_classification, title)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/documents")
def list_documents():
    return documents.list_documents()


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: str):
    try:
        return documents.preview(doc_id)
    except KeyError as exc:
        _404(exc)


@app.get("/api/synthetic-cases")
def synthetic_cases():
    from evaluation.benchmarks import synthetic_cases as SC

    return [{"case_id": c.case_id, "title": c.title, "role": c.role, "text": c.text} for c in SC.CASES]


# ------------------------------------------------------------------ retrieval explorer
@app.get("/api/retrieval/status")
def retrieval_status():
    return retrieval.status()


@app.get("/api/retrieval/patents")
def retrieval_patents():
    return retrieval.patents()


@app.get("/api/retrieval/search")
def retrieval_search(q: str, element_name: str | None = None, case_id: str | None = None, k: int = 5,
                     methods: str = "R1_exact_name,R2_bm25,R3_dense,R4_hybrid_rrf,R5_context_fusion"):
    ms = [m for m in methods.split(",") if m in retrieval.METHODS]
    return retrieval.search(q, element_name, case_id, max(1, min(k, 20)), ms)


# ------------------------------------------------------------------ experiments (saved results only)
@app.get("/api/experiments")
def experiment_results():
    return {"model_comparisons": experiments.model_comparisons(), "token_optimisation": experiments.token_optimisation(),
            "judge_validation": experiments.judge_validation(),
            "note": "Read from saved files; nothing is re-run. Synthetic cases; judge scores are provisional."}
