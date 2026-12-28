"""Reciprocal Rank Fusion (RRF) for combining semantic and lexical rankings.

Uses the rank-based RRF formulation (never combining raw cosine similarity and BM25 scores):

    RRF(d) = w_sem / (k_rrf + rank_sem(d)) + w_bm25 / (k_rrf + rank_bm25(d))

where absent candidates contribute ``0.0`` from the missing retriever.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class RRFConfig:
    """Configuration for Reciprocal Rank Fusion."""

    k_rrf: int = 60
    semantic_weight: float = 1.0
    bm25_weight: float = 1.0
    semantic_candidate_depth: int = 50
    bm25_candidate_depth: int = 50

    def __post_init__(self) -> None:
        if self.k_rrf <= 0:
            raise ValueError(f"k_rrf must be positive, got {self.k_rrf}.")
        if self.semantic_weight < 0.0 or self.bm25_weight < 0.0:
            raise ValueError("RRF weights must be non-negative.")
        if self.semantic_candidate_depth <= 0 or self.bm25_candidate_depth <= 0:
            raise ValueError("Candidate depths must be positive.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "formula": "RRF(d) = w_sem / (k_rrf + rank_sem(d)) + w_bm25 / (k_rrf + rank_bm25(d))",
            "k_rrf": self.k_rrf,
            "semantic_weight": self.semantic_weight,
            "bm25_weight": self.bm25_weight,
            "semantic_candidate_depth": self.semantic_candidate_depth,
            "bm25_candidate_depth": self.bm25_candidate_depth,
            "missing_candidate_policy": "absent candidates receive 0.0 contribution from that retriever",
            "tie_break_policy": "rrf_score DESC (12 dec), min_source_rank ASC, candidate_id ASC",
        }


DEFAULT_RRF_CONFIG = RRFConfig()


@dataclass(frozen=True)
class FusedCandidate:
    """One ranked candidate produced by Reciprocal Rank Fusion."""

    candidate_id: str
    rank: int
    rrf_score: float
    semantic_rank: int | None
    bm25_rank: int | None
    semantic_score: float | None
    bm25_score: float | None
    semantic_contribution: float
    bm25_contribution: float
    provenance: str  # "semantic_only" | "bm25_only" | "both"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.metadata,
            "rank": self.rank,
            "candidate_id": self.candidate_id,
            "rrf_score": round(self.rrf_score, 8),
            "semantic_rank": self.semantic_rank,
            "bm25_rank": self.bm25_rank,
            "semantic_score": round(self.semantic_score, 6) if self.semantic_score is not None else None,
            "bm25_score": round(self.bm25_score, 6) if self.bm25_score is not None else None,
            "semantic_contribution": round(self.semantic_contribution, 8),
            "bm25_contribution": round(self.bm25_contribution, 8),
            "provenance": self.provenance,
        }


def _extract_candidate_id(item: Mapping[str, Any]) -> str:
    cid = item.get("candidate_id")
    if cid is None or not str(cid).strip():
        raise ValueError(f"Fusion candidate item missing non-empty 'candidate_id': {item!r}")
    return str(cid).strip()


def reciprocal_rank_fusion(
    semantic_items: Sequence[Mapping[str, Any]],
    bm25_items: Sequence[Mapping[str, Any]],
    *,
    config: RRFConfig = DEFAULT_RRF_CONFIG,
    top_k: int = 50,
) -> list[FusedCandidate]:
    """Fuse ranked semantic and BM25 candidate lists via Reciprocal Rank Fusion.

    Deduplicates each source list by ``candidate_id`` keeping the earliest rank,
    truncates to configured candidate depths, and breaks ties deterministically by
    ``(-round(rrf_score, 12), min_source_rank, candidate_id)``.
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")

    sem_by_id: dict[str, tuple[int, float | None, dict[str, Any]]] = {}
    for pos, raw in enumerate(semantic_items, start=1):
        cid = _extract_candidate_id(raw)
        if cid in sem_by_id:
            continue
        rank = int(pos)
        if len(sem_by_id) >= config.semantic_candidate_depth:
            break
        raw_score = raw.get("cosine_similarity", raw.get("semantic_score"))
        score_val = float(raw_score) if raw_score is not None else None
        meta = {
            k: v
            for k, v in raw.items()
            if k not in {"rank", "cosine_similarity", "cosine_distance", "semantic_score", "bm25_score"}
        }
        sem_by_id[cid] = (rank, score_val, meta)

    bm25_by_id: dict[str, tuple[int, float | None, dict[str, Any]]] = {}
    for pos, raw in enumerate(bm25_items, start=1):
        cid = _extract_candidate_id(raw)
        if cid in bm25_by_id:
            continue
        rank = int(pos)
        if len(bm25_by_id) >= config.bm25_candidate_depth:
            break
        raw_score = raw.get("bm25_score")
        score_val = float(raw_score) if raw_score is not None else None
        meta = {
            k: v
            for k, v in raw.items()
            if k not in {"rank", "bm25_score", "retrieval_method", "representation"}
        }
        bm25_by_id[cid] = (rank, score_val, meta)

    all_ids = set(sem_by_id) | set(bm25_by_id)
    if not all_ids:
        return []

    fused_entries: list[tuple[tuple[float, int, str], FusedCandidate]] = []
    for cid in all_ids:
        sem_entry = sem_by_id.get(cid)
        bm25_entry = bm25_by_id.get(cid)

        sem_rank = sem_entry[0] if sem_entry is not None else None
        sem_score = sem_entry[1] if sem_entry is not None else None
        bm25_rank = bm25_entry[0] if bm25_entry is not None else None
        bm25_score = bm25_entry[1] if bm25_entry is not None else None

        sem_contrib = (
            config.semantic_weight / float(config.k_rrf + sem_rank)
            if sem_rank is not None
            else 0.0
        )
        bm25_contrib = (
            config.bm25_weight / float(config.k_rrf + bm25_rank)
            if bm25_rank is not None
            else 0.0
        )
        rrf_score = sem_contrib + bm25_contrib

        if sem_rank is not None and bm25_rank is not None:
            provenance = "both"
            min_rank = min(sem_rank, bm25_rank)
            merged_meta = dict(bm25_entry[2])  # type: ignore[index]
            merged_meta.update(sem_entry[2])  # type: ignore[index]
        elif sem_rank is not None:
            provenance = "semantic_only"
            min_rank = sem_rank
            merged_meta = dict(sem_entry[2])  # type: ignore[index]
        else:
            provenance = "bm25_only"
            min_rank = bm25_rank  # type: ignore[assignment]
            merged_meta = dict(bm25_entry[2])  # type: ignore[index]

        sort_key = (-round(rrf_score, 12), min_rank, cid)
        fused_entries.append(
            (
                sort_key,
                FusedCandidate(
                    candidate_id=cid,
                    rank=0,
                    rrf_score=rrf_score,
                    semantic_rank=sem_rank,
                    bm25_rank=bm25_rank,
                    semantic_score=sem_score,
                    bm25_score=bm25_score,
                    semantic_contribution=sem_contrib,
                    bm25_contribution=bm25_contrib,
                    provenance=provenance,
                    metadata=merged_meta,
                ),
            )
        )

    fused_entries.sort(key=lambda pair: pair[0])
    results: list[FusedCandidate] = []
    for final_rank, (_, item) in enumerate(fused_entries[:top_k], start=1):
        results.append(
            FusedCandidate(
                candidate_id=item.candidate_id,
                rank=final_rank,
                rrf_score=item.rrf_score,
                semantic_rank=item.semantic_rank,
                bm25_rank=item.bm25_rank,
                semantic_score=item.semantic_score,
                bm25_score=item.bm25_score,
                semantic_contribution=item.semantic_contribution,
                bm25_contribution=item.bm25_contribution,
                provenance=item.provenance,
                metadata=item.metadata,
            )
        )
    return results
