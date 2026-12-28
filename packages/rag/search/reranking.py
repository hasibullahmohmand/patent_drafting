"""Reusable Cross-Encoder reranking service and isolated score cache.

Reranks an existing candidate list (e.g., Phase 3.3 Hybrid RRF Top-50) strictly by
Cross-Encoder relevance score while preserving exact candidate-set membership,
upstream provenance, original ranks, and original scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from packages.models.rerankers.base import RerankerProvider

RERANKER_CACHE_SCHEMA = "phase_3_4_score_cache_v1"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def compute_reranker_cache_key(
    *,
    reranker_model_id: str,
    model_revision: str | None,
    numerical_precision: str | None,
    inference_configuration: str,
    max_sequence_length: int,
    score_normalization: bool,
    query_text: str,
    candidate_text: str,
) -> str:
    """Compute a retrieval-method-independent SHA-256 cache key for one pair."""
    payload = {
        "reranker_model_id": str(reranker_model_id),
        "model_revision": str(model_revision or "unknown"),
        "numerical_precision": str(numerical_precision or "unknown"),
        "inference_configuration": str(inference_configuration),
        "max_sequence_length": int(max_sequence_length),
        "score_normalization": bool(score_normalization),
        "query_text_hash": _sha256_text(query_text),
        "candidate_text_hash": _sha256_text(candidate_text),
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class RerankerScoreCache:
    """Incremental JSON score cache enabling resume and cross-config pair reuse."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._entries: dict[str, dict[str, Any]] = {}
        if self.path.is_file():
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("scores"), dict):
                self._entries = {str(k): dict(v) for k, v in loaded["scores"].items()}

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str) -> dict[str, Any] | None:
        return self._entries.get(key)

    def set(
        self,
        key: str,
        *,
        score: float,
        token_length: int | None = None,
        truncated: bool | None = None,
        query_truncated: bool | None = None,
        candidate_truncated: bool | None = None,
        query_token_length: int | None = None,
        candidate_token_length: int | None = None,
        untruncated_token_length: int | None = None,
        telemetry_source: str | None = None,
        model_revision: str | None = None,
        precision: str | None = None,
    ) -> None:
        self._entries[key] = {
            "score": float(score),
            "token_length": token_length,
            "truncated": truncated,
            "query_truncated": query_truncated,
            "candidate_truncated": candidate_truncated,
            "query_token_length": query_token_length,
            "candidate_token_length": candidate_token_length,
            "untruncated_token_length": untruncated_token_length,
            "telemetry_source": telemetry_source,
            "model_revision": model_revision,
            "precision": precision,
        }

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": RERANKER_CACHE_SCHEMA,
            "entry_count": len(self._entries),
            "scores": self._entries,
        }
        tmp_path = self.path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(self.path)


@dataclass(frozen=True)
class RerankedCandidate:
    """Candidate after Cross-Encoder reranking preserving upstream metadata."""

    candidate_id: str
    reranked_rank: int
    reranker_score: float
    original_rank: int
    original_semantic_score: float | None
    original_bm25_score: float | None
    original_rrf_score: float | None
    retrieval_provenance: str
    token_length: int | None = None
    truncated: bool | None = None
    query_truncated: bool | None = None
    candidate_truncated: bool | None = None
    query_token_length: int | None = None
    candidate_token_length: int | None = None
    untruncated_token_length: int | None = None
    telemetry_source: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.metadata,
            "rank": self.reranked_rank,
            "reranked_rank": self.reranked_rank,
            "candidate_id": self.candidate_id,
            "reranker_score": round(self.reranker_score, 6),
            "original_rank": self.original_rank,
            "original_semantic_score": (
                round(self.original_semantic_score, 6)
                if self.original_semantic_score is not None
                else None
            ),
            "original_bm25_score": (
                round(self.original_bm25_score, 6)
                if self.original_bm25_score is not None
                else None
            ),
            "original_rrf_score": (
                round(self.original_rrf_score, 8)
                if self.original_rrf_score is not None
                else None
            ),
            "retrieval_provenance": self.retrieval_provenance,
            "token_length": self.token_length,
            "truncated": self.truncated,
            "query_truncated": self.query_truncated,
            "candidate_truncated": self.candidate_truncated,
            "query_token_length": self.query_token_length,
            "candidate_token_length": self.candidate_token_length,
            "untruncated_token_length": self.untruncated_token_length,
            "telemetry_source": self.telemetry_source,
        }


def rerank_candidates_with_scores(
    candidates: Sequence[Mapping[str, Any]],
    scores_by_id: Mapping[str, Mapping[str, Any] | float],
    *,
    final_top_k: int | None = None,
) -> list[RerankedCandidate]:
    """Deterministically sort existing candidates by descending reranker score.

    Enforces exact candidate-set preservation: raises ``ValueError`` if any
    candidate is missing a score or has a duplicate ``candidate_id``.
    """
    if not candidates:
        return []
    seen_ids: set[str] = set()
    entries: list[tuple[tuple[float, int, str], RerankedCandidate]] = []

    for pos, cand in enumerate(candidates, start=1):
        cid = str(cand.get("candidate_id") or "").strip()
        if not cid:
            raise ValueError(f"Candidate at position {pos} missing 'candidate_id'.")
        if cid in seen_ids:
            raise ValueError(f"Duplicate candidate_id {cid!r} in reranking input.")
        seen_ids.add(cid)
        if cid not in scores_by_id:
            raise ValueError(f"Missing reranker score for candidate_id {cid!r}.")

        raw_entry = scores_by_id[cid]
        if isinstance(raw_entry, Mapping):
            score_val = float(raw_entry["score"])
            token_len = raw_entry.get("token_length")
            truncated = raw_entry.get("truncated")
            q_trunc = raw_entry.get("query_truncated")
            c_trunc = raw_entry.get("candidate_truncated")
            q_tok_len = raw_entry.get("query_token_length")
            c_tok_len = raw_entry.get("candidate_token_length")
            untrunc_tok_len = raw_entry.get("untruncated_token_length")
            tel_src = raw_entry.get("telemetry_source")
        else:
            score_val = float(raw_entry)
            token_len = truncated = q_trunc = c_trunc = None
            q_tok_len = c_tok_len = untrunc_tok_len = tel_src = None

        orig_rank = int(cand.get("rank", pos))
        orig_sem = cand.get("semantic_score", cand.get("cosine_similarity"))
        orig_bm25 = cand.get("bm25_score")
        orig_rrf = cand.get("rrf_score")
        prov = str(cand.get("provenance") or cand.get("retrieval_method") or "unknown")

        extra_meta = {
            k: v
            for k, v in cand.items()
            if k not in {
                "rank", "reranked_rank", "reranker_score", "original_rank",
                "original_semantic_score", "original_bm25_score", "original_rrf_score",
                "retrieval_provenance", "token_length", "truncated", "query_truncated",
                "candidate_truncated", "query_token_length", "candidate_token_length",
                "untruncated_token_length", "telemetry_source",
            }
        }
        sort_key = (-round(score_val, 12), orig_rank, cid)
        entries.append(
            (
                sort_key,
                RerankedCandidate(
                    candidate_id=cid,
                    reranked_rank=0,
                    reranker_score=score_val,
                    original_rank=orig_rank,
                    original_semantic_score=float(orig_sem) if orig_sem is not None else None,
                    original_bm25_score=float(orig_bm25) if orig_bm25 is not None else None,
                    original_rrf_score=float(orig_rrf) if orig_rrf is not None else None,
                    retrieval_provenance=prov,
                    token_length=int(token_len) if token_len is not None else None,
                    truncated=bool(truncated) if truncated is not None else None,
                    query_truncated=bool(q_trunc) if q_trunc is not None else None,
                    candidate_truncated=bool(c_trunc) if c_trunc is not None else None,
                    query_token_length=int(q_tok_len) if q_tok_len is not None else None,
                    candidate_token_length=int(c_tok_len) if c_tok_len is not None else None,
                    untruncated_token_length=int(untrunc_tok_len) if untrunc_tok_len is not None else None,
                    telemetry_source=str(tel_src) if tel_src is not None else None,
                    metadata=extra_meta,
                ),
            )
        )

    entries.sort(key=lambda pair: pair[0])
    limit = len(entries) if final_top_k is None else min(len(entries), max(1, int(final_top_k)))
    return [
        RerankedCandidate(
            candidate_id=item.candidate_id,
            reranked_rank=rank,
            reranker_score=item.reranker_score,
            original_rank=item.original_rank,
            original_semantic_score=item.original_semantic_score,
            original_bm25_score=item.original_bm25_score,
            original_rrf_score=item.original_rrf_score,
            retrieval_provenance=item.retrieval_provenance,
            token_length=item.token_length,
            truncated=item.truncated,
            query_truncated=item.query_truncated,
            candidate_truncated=item.candidate_truncated,
            query_token_length=item.query_token_length,
            candidate_token_length=item.candidate_token_length,
            untruncated_token_length=item.untruncated_token_length,
            telemetry_source=item.telemetry_source,
            metadata=item.metadata,
        )
        for rank, (_, item) in enumerate(entries[:limit], start=1)
    ]


def rerank_prefix_with_scores(
    candidates: Sequence[Mapping[str, Any]],
    scores_by_id: Mapping[str, Mapping[str, Any] | float],
    *,
    rerank_depth: int,
) -> list[str]:
    """Rerank only the first ``rerank_depth`` candidates and preserve tail ordering.

    Used for offline reranking depth sensitivity experiments (e.g. Top-10/20/30/50)
    reusing already-computed scores without additional remote inference. Enforces
    unique candidate IDs and complete score coverage for the reranked prefix.
    """
    if rerank_depth <= 0:
        raise ValueError(f"rerank_depth must be positive, got {rerank_depth}.")
    if not candidates:
        return []
    all_ids = [str(c.get("candidate_id") or "").strip() for c in candidates]
    if any(not cid for cid in all_ids):
        raise ValueError("Candidate list contains empty candidate_id.")
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Candidate list contains duplicate candidate_id values.")

    depth = min(int(rerank_depth), len(candidates))
    prefix = candidates[:depth]
    tail_ids = all_ids[depth:]
    reranked_prefix = rerank_candidates_with_scores(prefix, scores_by_id, final_top_k=None)
    return [r.candidate_id for r in reranked_prefix] + tail_ids


class CrossEncoderRerankingService:
    """Reranks existing candidates using a ``RerankerProvider`` and optional score cache."""

    def __init__(
        self,
        provider: RerankerProvider,
        *,
        model_id: str,
        max_length: int = 1024,
        normalize: bool = False,
        model_revision: str | None = None,
        precision: str | None = "fp16",
        cache: RerankerScoreCache | None = None,
    ) -> None:
        self.provider = provider
        self.model_id = model_id
        self.max_length = max_length
        self.normalize = normalize
        self.model_revision = model_revision
        self.precision = precision
        self.cache = cache

    def rerank(
        self,
        query_text: str,
        candidates: Sequence[Mapping[str, Any]],
        candidate_texts: Mapping[str, str],
        *,
        final_top_k: int | None = None,
        inference_configuration: str = "primary_pair_scoring",
    ) -> tuple[list[RerankedCandidate], dict[str, Any]]:
        """Score and rerank candidates strictly by text content (no ranks/grades in input)."""
        if not candidates:
            return [], {"latency_seconds": 0.0, "cache_hits": 0, "scored_pairs": 0}

        scores_by_id: dict[str, dict[str, Any]] = {}
        missing_docs: list[tuple[str, str]] = []
        missing_key_to_cids: dict[str, list[str]] = {}
        cache_keys: dict[str, str] = {}
        cache_hits = 0

        for cand in candidates:
            cid = str(cand["candidate_id"])
            if cid not in candidate_texts:
                raise ValueError(f"Missing candidate text for candidate_id {cid!r}.")
            ctext = candidate_texts[cid]
            ckey = compute_reranker_cache_key(
                reranker_model_id=self.model_id,
                model_revision=self.model_revision,
                numerical_precision=self.precision,
                inference_configuration=inference_configuration,
                max_sequence_length=self.max_length,
                score_normalization=self.normalize,
                query_text=query_text,
                candidate_text=ctext,
            )
            cache_keys[cid] = ckey
            cached = self.cache.get(ckey) if self.cache is not None else None
            if cached is not None:
                scores_by_id[cid] = cached
                cache_hits += 1
            elif ckey in missing_key_to_cids:
                missing_key_to_cids[ckey].append(cid)
                cache_hits += 1
            else:
                missing_key_to_cids[ckey] = [cid]
                missing_docs.append((cid, ctext))

        latency = 0.0
        server_infer: float | None = None
        gpu_mem: float | None = None
        if missing_docs:
            batch_res = self.provider.rerank_documents(
                query_text,
                missing_docs,
                max_length=self.max_length,
                normalize=self.normalize,
            )
            latency = batch_res.latency_seconds
            server_infer = getattr(batch_res, "server_inference_seconds", None)
            gpu_mem = getattr(batch_res, "gpu_memory_allocated_mb", None)
            rev = batch_res.model_revision or self.model_revision
            prec = batch_res.precision or self.precision
            for item in batch_res.results:
                entry = {
                    "score": item.score,
                    "token_length": item.token_length,
                    "truncated": item.truncated,
                    "query_truncated": item.query_truncated,
                    "candidate_truncated": item.candidate_truncated,
                    "query_token_length": getattr(item, "query_token_length", None),
                    "candidate_token_length": getattr(item, "candidate_token_length", None),
                    "untruncated_token_length": getattr(item, "untruncated_token_length", None),
                    "telemetry_source": getattr(item, "telemetry_source", None),
                    "model_revision": rev,
                    "precision": prec,
                }
                ckey = cache_keys[item.candidate_id]
                for dup_cid in missing_key_to_cids.get(ckey, [item.candidate_id]):
                    scores_by_id[dup_cid] = entry
                if self.cache is not None:
                    self.cache.set(ckey, **entry)
            if self.cache is not None:
                self.cache.save()

        reranked = rerank_candidates_with_scores(candidates, scores_by_id, final_top_k=final_top_k)
        telemetry = {
            "latency_seconds": round(latency, 6),
            "server_inference_seconds": round(server_infer, 6) if server_infer is not None else None,
            "gpu_memory_allocated_mb": gpu_mem,
            "cache_hits": cache_hits,
            "scored_pairs": len(missing_docs),
            "total_pairs": len(candidates),
        }
        return reranked, telemetry
