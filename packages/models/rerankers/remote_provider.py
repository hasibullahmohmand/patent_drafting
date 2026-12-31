"""Remote HTTP Cross-Encoder reranker client and provider.

Targets a standalone FastAPI reranker service (``GET /health``, ``POST /rerank``)
running ``BAAI/bge-reranker-v2-m3`` without touching or restarting the embedding
service. Enforces strict candidate ID/count/score/model validation and never logs
confidential query or candidate text payloads.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import socket
import time
from typing import Any, Sequence
from urllib import error as urllib_error
from urllib import request as urllib_request

from packages.models.rerankers.base import (
    RerankerBatchResult,
    RerankerConnectionError,
    RerankerModelUnavailableError,
    RerankerPairScore,
    RerankerResponseValidationError,
    RerankerServiceError,
    RerankerTimeoutError,
    validate_scores,
)
from packages.models.rerankers.config import (
    RerankerConfig,
    validate_reranker_endpoint_url,
)

_TRANSIENT_HTTP_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504})


@dataclass(frozen=True)
class RemoteRerankerHealth:
    """Snapshot returned by ``GET /health`` on the remote reranker server."""

    status: str
    device: str | None
    gpu: str | None
    model: str | None
    model_revision: str | None
    precision: str | None
    max_length: int | None
    loaded: bool
    endpoint_url: str
    latency_seconds: float
    auth_required: bool | None = None
    default_normalize: bool | None = None
    gpu_memory_allocated_mb: float | None = None


def _sanitize_error_detail(raw: str, *, api_key: str | None = None, limit: int = 240) -> str:
    detail = " ".join(raw.split())
    if api_key:
        detail = detail.replace(api_key, "[REDACTED]")
    return detail[:limit] + ("..." if len(detail) > limit else "")


def _is_timeout_reason(reason: Any) -> bool:
    return isinstance(reason, (TimeoutError, socket.timeout)) or "timed out" in str(reason).lower()


def _parse_rerank_response(
    payload: Any,
    *,
    expected_model: str,
    expected_ids: Sequence[str],
    default_max_length: int,
    default_normalize: bool,
    elapsed: float,
) -> RerankerBatchResult:
    if not isinstance(payload, dict):
        raise RerankerResponseValidationError(
            f"Malformed /rerank response: expected JSON object, got {type(payload).__name__}."
        )
    returned_model = payload.get("model")
    if returned_model is not None:
        if not isinstance(returned_model, str):
            raise RerankerResponseValidationError("Malformed /rerank response: 'model' must be a string.")
        if returned_model.strip().lower() != expected_model.strip().lower():
            raise RerankerResponseValidationError(
                f"Remote reranker returned unexpected model {returned_model!r} "
                f"for requested model {expected_model!r}. Refusing silent model substitution."
            )

    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        raise RerankerResponseValidationError("Malformed /rerank response: missing 'results' list.")
    if len(raw_results) != len(expected_ids):
        raise RerankerResponseValidationError(
            f"Malformed /rerank response: expected {len(expected_ids)} results, got {len(raw_results)}."
        )

    expected_set = set(str(cid) for cid in expected_ids)
    by_id: dict[str, RerankerPairScore] = {}
    raw_scores: list[Any] = []
    for pos, entry in enumerate(raw_results):
        if not isinstance(entry, dict):
            raise RerankerResponseValidationError(
                f"Malformed /rerank entry at position {pos}: expected object."
            )
        cid = entry.get("id")
        if cid is None or not str(cid).strip():
            raise RerankerResponseValidationError(
                f"Malformed /rerank entry at position {pos}: missing 'id'."
            )
        cid_str = str(cid)
        if cid_str not in expected_set:
            raise RerankerResponseValidationError(
                f"Unexpected candidate id {cid_str!r} returned by /rerank."
            )
        if cid_str in by_id:
            raise RerankerResponseValidationError(
                f"Duplicate candidate id {cid_str!r} returned by /rerank."
            )
        raw_scores.append(entry.get("score"))
        root_tel_src = (
            str(payload["truncation_stats"]["telemetry_source"])
            if isinstance(payload.get("truncation_stats"), dict)
            and payload["truncation_stats"].get("telemetry_source") is not None
            else None
        )
        entry_tel_src = (
            str(entry["telemetry_source"])
            if entry.get("telemetry_source") is not None
            else root_tel_src
        )
        by_id[cid_str] = RerankerPairScore(
            candidate_id=cid_str,
            score=0.0,  # filled after validate_scores
            token_length=int(entry["token_length"]) if entry.get("token_length") is not None else None,
            truncated=bool(entry["truncated"]) if entry.get("truncated") is not None else None,
            query_truncated=bool(entry["query_truncated"]) if entry.get("query_truncated") is not None else None,
            candidate_truncated=bool(entry["candidate_truncated"]) if entry.get("candidate_truncated") is not None else None,
            query_token_length=int(entry["query_token_length"]) if entry.get("query_token_length") is not None else None,
            candidate_token_length=int(entry["candidate_token_length"]) if entry.get("candidate_token_length") is not None else None,
            untruncated_token_length=int(entry["untruncated_token_length"]) if entry.get("untruncated_token_length") is not None else None,
            telemetry_source=entry_tel_src,
        )

    validated_scores = validate_scores(raw_scores, expected_count=len(expected_ids))
    # Reattach scores in the exact order returned, then reorder to match expected_ids.
    scored_by_id: dict[str, RerankerPairScore] = {}
    for entry, fscore in zip(raw_results, validated_scores):
        cid_str = str(entry["id"])
        meta = by_id[cid_str]
        scored_by_id[cid_str] = RerankerPairScore(
            candidate_id=cid_str,
            score=fscore,
            token_length=meta.token_length,
            truncated=meta.truncated,
            query_truncated=meta.query_truncated,
            candidate_truncated=meta.candidate_truncated,
            query_token_length=meta.query_token_length,
            candidate_token_length=meta.candidate_token_length,
            untruncated_token_length=meta.untruncated_token_length,
            telemetry_source=meta.telemetry_source,
        )

    ordered = tuple(scored_by_id[str(cid)] for cid in expected_ids)
    server_infer = payload.get("inference_seconds")
    gpu_mem = payload.get("gpu_memory_allocated_mb")
    return RerankerBatchResult(
        model=str(returned_model or expected_model),
        model_revision=str(payload["model_revision"]) if payload.get("model_revision") else None,
        precision=str(payload["precision"]) if payload.get("precision") else None,
        max_length=int(payload["max_length"]) if payload.get("max_length") is not None else default_max_length,
        normalized=bool(payload.get("normalized", default_normalize)),
        latency_seconds=elapsed,
        results=ordered,
        truncation_stats=dict(payload.get("truncation_stats") or {}),
        server_inference_seconds=(
            float(server_infer)
            if isinstance(server_infer, (int, float)) and not isinstance(server_infer, bool)
            else None
        ),
        gpu_memory_allocated_mb=(
            float(gpu_mem)
            if isinstance(gpu_mem, (int, float)) and not isinstance(gpu_mem, bool)
            else None
        ),
    )


class RemoteHttpRerankerClient:
    """Standard-library HTTP client for remote Cross-Encoder scoring."""

    def __init__(self, config: RerankerConfig) -> None:
        self.config = config
        self.base_url = validate_reranker_endpoint_url(config.api_base_url)
        self.total_retries_used: int = 0

    def _headers(self, *, has_body: bool) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "User-Agent": "ARIES-Patent-RAG/1.0",
        }
        if has_body:
            headers["Content-Type"] = "application/json; charset=utf-8"
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[Any, float]:
        url = f"{self.base_url}{path}"
        body_bytes = (
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if payload is not None
            else None
        )
        headers = self._headers(has_body=body_bytes is not None)
        max_attempts = 1 + int(self.config.max_retries)

        last_exc: RerankerServiceError | None = None
        for attempt in range(1, max_attempts + 1):
            req = urllib_request.Request(url, data=body_bytes, headers=headers, method=method)
            t0 = time.perf_counter()
            try:
                with urllib_request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                    raw = resp.read().decode("utf-8")
                elapsed = time.perf_counter() - t0
                try:
                    return json.loads(raw), elapsed
                except json.JSONDecodeError as exc:
                    raise RerankerResponseValidationError(
                        f"Invalid JSON returned by reranker service at {path} (HTTP 200)."
                    ) from exc
            except urllib_error.HTTPError as exc:
                err_text = ""
                try:
                    err_text = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    err_text = ""
                safe_detail = _sanitize_error_detail(err_text, api_key=self.config.api_key)
                if exc.code in {404, 503} and path in {"/rerank", "/v1/rerank"}:
                    raise RerankerModelUnavailableError(
                        f"Remote reranker unavailable at {path} (HTTP {exc.code}): "
                        f"{safe_detail or 'no details'}."
                    ) from exc
                if exc.code in _TRANSIENT_HTTP_STATUSES and attempt < max_attempts:
                    last_exc = RerankerConnectionError(
                        f"Transient HTTP {exc.code} at {path}: {safe_detail or exc.reason}."
                    )
                elif exc.code in {401, 403}:
                    raise RerankerServiceError(
                        f"Authentication failed at reranker {path} (HTTP {exc.code}). "
                        "Verify RERANKER_API_KEY configuration."
                    ) from exc
                else:
                    raise RerankerServiceError(
                        f"Reranker service returned HTTP {exc.code} at {path}: "
                        f"{safe_detail or exc.reason}."
                    ) from exc
            except (TimeoutError, socket.timeout) as exc:
                last_exc = RerankerTimeoutError(
                    f"Reranker request to {path} timed out after "
                    f"{self.config.timeout_seconds:.1f}s (attempt {attempt}/{max_attempts})."
                )
                if attempt >= max_attempts:
                    raise last_exc from exc
            except urllib_error.URLError as exc:
                if _is_timeout_reason(exc.reason):
                    last_exc = RerankerTimeoutError(
                        f"Reranker request to {path} timed out after "
                        f"{self.config.timeout_seconds:.1f}s (attempt {attempt}/{max_attempts})."
                    )
                    if attempt >= max_attempts:
                        raise last_exc from exc
                else:
                    last_exc = RerankerConnectionError(
                        f"Cannot reach remote reranker at {self.base_url} ({exc.reason})."
                    )
                    if attempt >= max_attempts:
                        raise last_exc from exc
            except OSError as exc:
                last_exc = RerankerConnectionError(
                    f"Network error contacting remote reranker at {self.base_url}: {exc}"
                )
                if attempt >= max_attempts:
                    raise last_exc from exc

            self.total_retries_used += 1
            time.sleep(min(2.0 ** (attempt - 1) * 0.5, 4.0))

        assert last_exc is not None
        raise last_exc

    def health_check(self) -> RemoteRerankerHealth:
        payload, elapsed = self._request_json("GET", "/health")
        if not isinstance(payload, dict) or not payload.get("status"):
            raise RerankerResponseValidationError("Malformed reranker /health response.")
        return RemoteRerankerHealth(
            status=str(payload["status"]),
            device=str(payload["device"]) if payload.get("device") is not None else None,
            gpu=str(payload["gpu"]) if payload.get("gpu") is not None else None,
            model=str(payload["model"]) if payload.get("model") is not None else None,
            model_revision=str(payload["model_revision"]) if payload.get("model_revision") is not None else None,
            precision=str(payload["precision"]) if payload.get("precision") is not None else None,
            max_length=int(payload["max_length"]) if payload.get("max_length") is not None else None,
            loaded=bool(payload.get("loaded", False)),
            endpoint_url=self.base_url,
            latency_seconds=elapsed,
            auth_required=bool(payload["auth_required"]) if payload.get("auth_required") is not None else None,
            default_normalize=bool(payload["default_normalize"]) if payload.get("default_normalize") is not None else None,
            gpu_memory_allocated_mb=(
                float(payload["gpu_memory_allocated_mb"])
                if isinstance(payload.get("gpu_memory_allocated_mb"), (int, float))
                and not isinstance(payload.get("gpu_memory_allocated_mb"), bool)
                else None
            ),
        )

    def fetch_openapi(self) -> tuple[bool, Any]:
        """Non-fatal GET /openapi.json probe for endpoint schema verification."""
        url = f"{self.base_url}/openapi.json"
        req = urllib_request.Request(url, headers=self._headers(has_body=False), method="GET")
        try:
            with urllib_request.urlopen(req, timeout=min(self.config.timeout_seconds, 30.0)) as resp:
                raw = resp.read().decode("utf-8")
            return True, json.loads(raw)
        except urllib_error.HTTPError as exc:
            detail = ""
            try:
                detail = _sanitize_error_detail(
                    exc.read().decode("utf-8", errors="replace"),
                    api_key=self.config.api_key,
                )
            except Exception:
                detail = str(exc.reason)
            return False, f"HTTP {exc.code}: {detail}"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def rerank(
        self,
        *,
        model: str,
        query: str,
        documents: Sequence[tuple[str, str]],
        max_length: int,
        normalize: bool,
    ) -> RerankerBatchResult:
        if not documents:
            return RerankerBatchResult(
                model=model,
                model_revision=None,
                precision=None,
                max_length=max_length,
                normalized=normalize,
                latency_seconds=0.0,
                results=(),
            )
        expected_ids = [str(cid) for cid, _ in documents]
        if len(set(expected_ids)) != len(expected_ids):
            raise ValueError("Duplicate candidate IDs passed to /rerank request.")
        body = {
            "model": model,
            "query": query,
            "documents": [{"id": str(cid), "text": str(text)} for cid, text in documents],
            "max_length": int(max_length),
            "normalize": bool(normalize),
        }
        payload, elapsed = self._request_json("POST", "/rerank", body)
        return _parse_rerank_response(
            payload,
            expected_model=model,
            expected_ids=expected_ids,
            default_max_length=max_length,
            default_normalize=normalize,
            elapsed=elapsed,
        )


class RemoteRerankerProvider:
    """Provider-independent Cross-Encoder facade backed by ``RemoteHttpRerankerClient``."""

    def __init__(
        self,
        config: RerankerConfig,
        *,
        client: RemoteHttpRerankerClient | None = None,
    ) -> None:
        self.config = config
        self.client = client if client is not None else RemoteHttpRerankerClient(config)
        self.last_latency_seconds: float = 0.0

    def health_check(self) -> RemoteRerankerHealth:
        return self.client.health_check()

    def rerank_documents(
        self,
        query: str,
        documents: Sequence[tuple[str, str]],
        *,
        max_length: int | None = None,
        normalize: bool | None = None,
        batch_size: int | None = None,
    ) -> RerankerBatchResult:
        """Score candidate documents for one query across bounded HTTP batches."""
        if not documents:
            self.last_latency_seconds = 0.0
            return RerankerBatchResult(
                model=self.config.model,
                model_revision=None,
                precision=None,
                max_length=max_length or self.config.max_length,
                normalized=self.config.normalize if normalize is None else normalize,
                latency_seconds=0.0,
                results=(),
            )
        eff_max_len = int(max_length or self.config.max_length)
        eff_norm = self.config.normalize if normalize is None else bool(normalize)
        eff_bs = max(1, int(batch_size or self.config.batch_size))

        all_results: list[RerankerPairScore] = []
        total_latency = 0.0
        server_infer_total = 0.0
        has_server_infer = False
        max_gpu_mem: float | None = None
        model_name = self.config.model
        model_rev: str | None = None
        precision: str | None = None
        trunc_totals = {"truncated_pairs": 0, "query_truncated": 0, "candidate_truncated": 0, "max_token_length": 0}

        for start in range(0, len(documents), eff_bs):
            chunk = documents[start : start + eff_bs]
            res = self.client.rerank(
                model=self.config.model,
                query=query,
                documents=chunk,
                max_length=eff_max_len,
                normalize=eff_norm,
            )
            total_latency += res.latency_seconds
            if res.server_inference_seconds is not None:
                server_infer_total += res.server_inference_seconds
                has_server_infer = True
            if res.gpu_memory_allocated_mb is not None:
                max_gpu_mem = (
                    res.gpu_memory_allocated_mb
                    if max_gpu_mem is None
                    else max(max_gpu_mem, res.gpu_memory_allocated_mb)
                )
            model_name = res.model
            model_rev = res.model_revision or model_rev
            precision = res.precision or precision
            for item in res.results:
                all_results.append(item)
                if item.truncated:
                    trunc_totals["truncated_pairs"] += 1
                if item.query_truncated:
                    trunc_totals["query_truncated"] += 1
                if item.candidate_truncated:
                    trunc_totals["candidate_truncated"] += 1
                if item.token_length is not None and item.token_length > trunc_totals["max_token_length"]:
                    trunc_totals["max_token_length"] = item.token_length

        self.last_latency_seconds = total_latency
        return RerankerBatchResult(
            model=model_name,
            model_revision=model_rev,
            precision=precision,
            max_length=eff_max_len,
            normalized=eff_norm,
            latency_seconds=total_latency,
            results=tuple(all_results),
            truncation_stats=trunc_totals,
            server_inference_seconds=round(server_infer_total, 6) if has_server_infer else None,
            gpu_memory_allocated_mb=max_gpu_mem,
        )

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Score arbitrary ``(query, candidate_text)`` pairs grouped by identical query."""
        if not pairs:
            return []
        grouped: dict[str, list[tuple[int, str]]] = {}
        for idx, (q, d) in enumerate(pairs):
            grouped.setdefault(q, []).append((idx, d))
        scores: list[float] = [0.0] * len(pairs)
        for q, items in grouped.items():
            docs = [(str(idx), text) for idx, text in items]
            batch_res = self.rerank_documents(q, docs)
            for item in batch_res.results:
                scores[int(item.candidate_id)] = item.score
        return scores
