"""Standalone Google Colab FastAPI server for BAAI/bge-reranker-v2-m3 (port 8001).

Designed to run alongside the existing ARIES embedding service (port 8000) WITHOUT
restarting, reloading, or modifying the embedding service or its Cloudflare tunnel.

Usage inside Google Colab:
    # Cell 1 (install once if missing):
    # !pip install -q fastapi uvicorn transformers accelerate

    # Cell 2 (start server + Cloudflare quick tunnel on port 8001):
    # !python colab_reranker_server.py &
    # !cloudflared tunnel --url http://127.0.0.1:8001 --no-autoupdate
"""

import math
import os
import time
from typing import Any

from pydantic import BaseModel, Field

MODEL_ID = os.environ.get("RERANKER_MODEL_ID", "BAAI/bge-reranker-v2-m3")
API_KEY = os.environ.get("RERANKER_API_KEY", "").strip() or None
DEFAULT_MAX_LENGTH = int(os.environ.get("RERANKER_MAX_LENGTH", "1024"))
PORT = int(os.environ.get("RERANKER_PORT", "8001"))


class DocItem(BaseModel):
    id: str
    text: str


class RerankRequest(BaseModel):
    model: str = MODEL_ID
    query: str
    documents: list[DocItem] = Field(default_factory=list)
    max_length: int = Field(default=DEFAULT_MAX_LENGTH, ge=16, le=8192)
    normalize: bool = False


def _gpu_memory_allocated_mb(torch_module: Any, device: str) -> float | None:
    if device != "cuda":
        return None
    try:
        return round(float(torch_module.cuda.memory_allocated()) / (1024.0 * 1024.0), 2)
    except Exception:
        return None


def _create_app() -> Any:
    import torch
    from fastapi import Depends, FastAPI, Header, HTTPException
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else None
    dtype = torch.float16 if device == "cuda" else torch.float32
    precision = "fp16" if device == "cuda" else "fp32"

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, torch_dtype=dtype)
    model.to(device)
    model.eval()
    init_seconds = round(time.perf_counter() - t0, 3)

    model_revision = getattr(model.config, "_commit_hash", None)

    app = FastAPI(title="ARIES BGE-Reranker-v2-M3 Service")

    def verify_auth(authorization: str | None = Header(default=None)) -> None:
        if API_KEY is None:
            return
        if not authorization or authorization != f"Bearer {API_KEY}":
            raise HTTPException(status_code=401, detail="Invalid or missing Bearer token.")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "device": device,
            "gpu": gpu_name,
            "model": MODEL_ID,
            "model_revision": model_revision,
            "precision": precision,
            "max_length": DEFAULT_MAX_LENGTH,
            "default_normalize": False,
            "auth_required": API_KEY is not None,
            "gpu_memory_allocated_mb": _gpu_memory_allocated_mb(torch, device),
            "loaded": True,
            "init_seconds": init_seconds,
        }

    def _run_rerank(req: RerankRequest) -> dict[str, Any]:
        if req.model.strip().lower() != MODEL_ID.strip().lower():
            raise HTTPException(
                status_code=404,
                detail=f"Model {req.model!r} not loaded. Active reranker model: {MODEL_ID!r}.",
            )
        if not req.documents:
            return {
                "model": MODEL_ID,
                "model_revision": model_revision,
                "precision": precision,
                "max_length": req.max_length,
                "normalized": req.normalize,
                "inference_seconds": 0.0,
                "gpu_memory_allocated_mb": _gpu_memory_allocated_mb(torch, device),
                "truncation_stats": {
                    "truncated_pairs": 0,
                    "query_truncated": 0,
                    "candidate_truncated": 0,
                    "max_pair_tokens_untruncated": 0,
                    "telemetry_source": "tokenizer",
                },
                "results": [],
            }

        pairs = [(req.query, d.text) for d in req.documents]
        q_raw_len = len(tokenizer.encode(req.query, add_special_tokens=False))
        d_raw_lens = [len(tokenizer.encode(d.text, add_special_tokens=False)) for d in req.documents]

        inputs = tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=req.max_length,
            return_tensors="pt",
        ).to(device)

        t_inf = time.perf_counter()
        with torch.inference_mode():
            logits = model(**inputs, return_dict=True).logits.view(-1).float()
            if req.normalize:
                scores_tensor = torch.sigmoid(logits)
            else:
                scores_tensor = logits
            scores = scores_tensor.cpu().tolist()
        infer_elapsed = time.perf_counter() - t_inf

        results = []
        trunc_pairs = q_trunc_cnt = c_trunc_cnt = 0
        for doc, score, d_len in zip(req.documents, scores, d_raw_lens):
            fscore = float(score)
            if not math.isfinite(fscore):
                raise HTTPException(status_code=500, detail="Non-finite reranker score produced.")
            # XLM-RoBERTa pair adds 4 special tokens: <s> Q </s></s> D </s>
            total_untruncated = q_raw_len + d_len + 4
            is_trunc = total_untruncated > req.max_length
            half_budget = max(1, (req.max_length - 4) // 2)
            q_trunc = is_trunc and q_raw_len > half_budget
            c_trunc = is_trunc and d_len > (req.max_length - 4 - min(q_raw_len, half_budget))
            if is_trunc:
                trunc_pairs += 1
            if q_trunc:
                q_trunc_cnt += 1
            if c_trunc:
                c_trunc_cnt += 1
            results.append(
                {
                    "id": doc.id,
                    "score": fscore,
                    "token_length": min(total_untruncated, req.max_length),
                    "query_token_length": q_raw_len,
                    "candidate_token_length": d_len,
                    "untruncated_token_length": total_untruncated,
                    "truncated": is_trunc,
                    "query_truncated": q_trunc,
                    "candidate_truncated": c_trunc,
                    "telemetry_source": "tokenizer",
                }
            )

        return {
            "model": MODEL_ID,
            "model_revision": model_revision,
            "precision": precision,
            "max_length": req.max_length,
            "normalized": req.normalize,
            "inference_seconds": round(infer_elapsed, 6),
            "gpu_memory_allocated_mb": _gpu_memory_allocated_mb(torch, device),
            "truncation_stats": {
                "truncated_pairs": trunc_pairs,
                "query_truncated": q_trunc_cnt,
                "candidate_truncated": c_trunc_cnt,
                "max_pair_tokens_untruncated": max((q_raw_len + dl + 4) for dl in d_raw_lens),
                "telemetry_source": "tokenizer",
            },
            "results": results,
        }

    @app.post("/rerank", dependencies=[Depends(verify_auth)])
    def rerank(req: RerankRequest) -> dict[str, Any]:
        return _run_rerank(req)

    @app.post("/v1/rerank", dependencies=[Depends(verify_auth)])
    def rerank_v1(req: RerankRequest) -> dict[str, Any]:
        return _run_rerank(req)

    return app


if __name__ == "__main__":
    import uvicorn

    app = _create_app()
    uvicorn.run(app, host="127.0.0.1", port=PORT)
