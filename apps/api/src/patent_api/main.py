"""ARIES Patent Studio API (local only).

    uvicorn patent_api.main:app --app-dir apps/api/src --port 8000

Endpoints: health, saved runs (replay), live sessions with checkpoints, documents, retrieval explorer,
traces, experiment results. Hosted tracing is refused at startup; no telemetry is sent anywhere.
"""

from __future__ import annotations

import re
import time

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from evaluation.tracing.guard import ensure_no_hosted_tracing
from patent_api.config import CORS_ORIGINS, DEFAULT_MODEL, dense_enabled, external_calls_enabled
from patent_api.services import documents, evaluation, experiments, inspector, replay, retrieval, sessions, visual_review

ensure_no_hosted_tracing()
app = FastAPI(title="ARIES Patent Studio API", version="0.1.0")
app.include_router(visual_review.router)  # human visual-association decisions, stored separately from model predictions
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])


def _404(exc: Exception):
    raise HTTPException(status_code=404, detail=f"not found: {exc}")


@app.get("/api/health")
def health():
    return {"status": "ok", "external_calls_enabled": external_calls_enabled(), "dense_enabled": dense_enabled(), "default_model": DEFAULT_MODEL,
            "tracing": "local files only (no LangSmith, no hosted tracing)", "ocr": documents.ocr_status(),
            "persistence": f"SQLite checkpoints: data/runs/{sessions.CHECKPOINT_DB.name}"}


@app.get("/api/inspector/registry")
def inspector_registry():
    return inspector.registry()


# ------------------------------------------------------------------ saved runs (replay) and live records
@app.get("/api/runs")
def runs():
    return replay.list_runs()


@app.get("/api/runs/{run_id}/cases/{case_id}")
def run_case(run_id: str, case_id: str):
    try:
        v = replay.case_view(run_id, case_id)
    except (KeyError, FileNotFoundError) as exc:
        _404(exc)
    v = {**v, "evaluation": evaluation.get(run_id, case_id)}
    return inspector.link_view(v, replay._find(run_id)[0], evaluation.trace_dir(run_id, case_id))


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
    document_ids: list[str] | None = None
    model_id: str | None = None
    element_policy: str = "interrupt"
    selection_policy: str = "interrupt"
    exclude_family: str | None = None  # patent/invention ID whose family is excluded from retrieval (leakage protection)
    execution_mode: str = "openrouter"  # "local" (no local generator installed: refused) | "openrouter" (authorized external only)
    authorization: dict | None = None  # {"name", "statement", "declared_classification": "public_authorized"|"synthetic"}


AUTH_STATEMENT = ("Bu belgeler kendi yüklediğim kamuya açık veya sentetik test belgeleridir; harici işlemeye izin veriyorum")


class ResumeRequest(BaseModel):
    decision: dict


@app.get("/api/sessions")
def list_sessions():
    return sessions.list_sessions()


@app.post("/api/sessions")
def create_session(req: SessionRequest):
    if req.execution_mode == "local":
        raise HTTPException(status_code=501, detail="Yerel üretici model bu kurulumda yüklü değil: belgeler yerel olarak işlendi ve önizlenebilir, "
                                                    "ancak yerel taslak üretimi kullanılamaz. (no local generator installed)")
    if req.execution_mode != "openrouter":
        raise HTTPException(status_code=400, detail="unknown execution mode")
    if not external_calls_enabled():
        raise HTTPException(status_code=409, detail="external model calls are disabled on this server (start it with ARIES_ALLOW_EXTERNAL_CALLS=1); "
                                                    "use saved replay instead")
    if req.element_policy not in ("interrupt", "auto") or req.selection_policy not in ("interrupt", "ai_recommendation"):
        raise HTTPException(status_code=400, detail="unknown review policy")
    source = {"type": req.source_type, "case_id": req.case_id, "document_id": req.document_id,
              "document_ids": req.document_ids or ([req.document_id] if req.document_id else None),
              "exclude_family": (req.exclude_family or "").strip()[:64] or None, "execution_mode": req.execution_mode}
    auth = None
    if req.source_type != "synthetic":
        a = req.authorization or {}
        if a:
            # Explicit, recorded declaration by the uploader that these are their own public or synthetic test documents.
            # It is never a route for company content: confidential material needs a separate data-sharing approval.
            if (a.get("statement") or "").strip() != AUTH_STATEMENT or not (a.get("name") or "").strip() \
                    or a.get("declared_classification") not in ("public_authorized", "synthetic"):
                raise HTTPException(status_code=400, detail="authorization requires the exact declaration statement, the authorizer name "
                                                            "and declared_classification public_authorized or synthetic")
            auth = {"name": a["name"].strip()[:120], "statement": AUTH_STATEMENT, "declared_classification": a["declared_classification"],
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "scope": "uploaded documents of this session only"}
            source["authorization"] = auth
    if req.source_type != "synthetic" and auth is None:
        for doc_id in source["document_ids"] or []:
            try:
                meta, _ = documents.load(doc_id)
            except KeyError:
                raise HTTPException(status_code=400, detail=f"unknown document {doc_id}")
            if not meta.get("external_calls_allowed"):
                # confidential uploads stay local: refuse before any model call instead of failing mid-run
                raise HTTPException(status_code=403, detail=f"{doc_id} is {meta.get('data_classification')}: gizli kurum belgeleri harici modellere "
                                                            "gönderilmez (confidential documents are never sent to external models). Kurum içeriği için ayrı, "
                                                            "kayıtlı bir veri paylaşım onayı gerekir ve bu sürümde etkin değildir.")
    try:
        s = sessions.create(source, req.model_id, req.element_policy, req.selection_policy)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _session_view(s)


def _session_view(s):
    v = {**s.view(), "evaluation": evaluation.get(s.id, s.case_id)}
    return inspector.link_view(v, s.dir, evaluation.trace_dir(s.id, s.case_id))


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str):
    try:
        return _session_view(sessions.get(session_id))
    except KeyError as exc:
        _404(exc)


@app.post("/api/sessions/{session_id}/continue")
def continue_session(session_id: str):
    try:
        s = sessions.get(session_id)
    except KeyError as exc:
        _404(exc)
    try:
        s.continue_run()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _session_view(s)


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
    return _session_view(s)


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
                          data_classification: str = Form("corporate_confidential"), title: str = Form(""), case_group: str = Form("")):
    try:
        return documents.save(file.filename or "upload.txt", await file.read(), role, data_classification, title, case_group)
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


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    """Remove one upload (its folder under the uploads directory only; ids are validated, no path input)."""
    import shutil

    if not re.fullmatch(r"doc_[0-9a-f]{10}", doc_id):
        raise HTTPException(status_code=404, detail="unknown document")
    root = documents.UPLOAD_DIR.resolve()
    d = (root / doc_id).resolve()
    if d.parent != root or not (d / "meta.json").exists():
        raise HTTPException(status_code=404, detail="unknown document")
    shutil.rmtree(d)
    return {"deleted": doc_id}


@app.get("/api/documents/{doc_id}/image")
def document_image(doc_id: str, path: str):
    try:
        return FileResponse(documents.image_path(doc_id, path))
    except KeyError as exc:
        _404(exc)


@app.get("/api/document-roles")
def document_roles():
    return {"roles": documents.UPLOAD_ROLES, "primary": documents.PRIMARY_ROLES, "supplementary": documents.SUPPLEMENTARY_ROLES,
            "accepted": documents.ALLOWED_EXT, "ocr": documents.ocr_status()}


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


@app.get("/api/retrieval/real/status")
def real_retrieval_status():
    return retrieval.real_status()


@app.get("/api/retrieval/real/search")
def real_retrieval_search(q: str, element_name: str | None = None, k: int = 5, methods: str = "R1_exact_name,R2_bm25,R5_lexical_fusion"):
    return retrieval.real_search(q, element_name, max(1, min(k, 20)), [m for m in methods.split(",") if m])


# ------------------------------------------------------------------ independent evaluation (LLM-as-a-judge)
class EvaluationRequest(BaseModel):
    source: str  # "run" | "session"
    run_id: str
    case_id: str | None = None
    judge_model: str = "particle-ai/particle-1:free"
    stages: list[str] | None = None


@app.post("/api/evaluations")
def start_evaluation(req: EvaluationRequest):
    if not external_calls_enabled():
        raise HTTPException(status_code=409, detail="external model calls are disabled on this server")
    try:
        if req.source == "session":
            s = sessions.get(req.run_id)
            state, case_id, gen = s.state(), s.case_id, s.model_id
        else:
            v = replay.case_view(req.run_id, req.case_id or "")
            state, case_id, gen = v["state"], v["case_id"], v.get("model_id") or (v.get("config") or {}).get("model", {}).get("model_id")
    except (KeyError, FileNotFoundError) as exc:
        _404(exc)
    try:
        return evaluation.start(req.run_id, case_id, state, gen, req.judge_model, req.stages)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/evaluations/{run_id}/{case_id}")
def get_evaluation(run_id: str, case_id: str):
    return evaluation.get(run_id, case_id)


# ------------------------------------------------------------------ experiments (saved results only)
@app.get("/api/experiments")
def experiment_results():
    return {"model_comparisons": experiments.model_comparisons(), "token_optimisation": experiments.token_optimisation(),
            "judge_validation": experiments.judge_validation(), "vision": experiments.latest("vision", "vision_*"),
            "crosslingual": experiments.latest("crosslingual", "crosslingual_*"),
            "stage_judge_validation": experiments.latest("judge_validation", "stage_judge_*"), "colab_retrieval": retrieval.colab_artifacts(),
            "note": "Read from saved files; nothing is re-run. Synthetic cases; judge scores are provisional."}
