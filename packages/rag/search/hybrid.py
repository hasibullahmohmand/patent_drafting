"""Reusable Hybrid Retrieval service combining semantic KNN and Turkish-aware BM25 via RRF."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Mapping, Sequence

from packages.rag.search.bm25 import BM25SearchResult, BM25SearchService
from packages.rag.search.fusion import (
    DEFAULT_RRF_CONFIG,
    FusedCandidate,
    RRFConfig,
    reciprocal_rank_fusion,
)


@dataclass(frozen=True)
class HybridRetrievalResponse:
    """Structured output for one hybrid retrieval query."""

    scope: str
    representation: str
    semantic_model: str
    retrieval_method: str
    rrf_config: RRFConfig
    top_k: int
    semantic_latency_seconds: float | None
    bm25_latency_seconds: float
    fusion_latency_seconds: float
    results: tuple[FusedCandidate, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "representation": self.representation,
            "semantic_model": self.semantic_model,
            "retrieval_method": self.retrieval_method,
            "rrf_config": self.rrf_config.to_dict(),
            "top_k": self.top_k,
            "semantic_latency_seconds": (
                round(self.semantic_latency_seconds, 6)
                if self.semantic_latency_seconds is not None
                else None
            ),
            "bm25_latency_seconds": round(self.bm25_latency_seconds, 6),
            "fusion_latency_seconds": round(self.fusion_latency_seconds, 6),
            "results": [r.to_dict() for r in self.results],
        }


def _bm25_results_to_dicts(items: Sequence[BM25SearchResult]) -> list[dict[str, Any]]:
    return [r.to_dict() for r in items]


def fuse_precomputed_rankings(
    semantic_items: Sequence[Mapping[str, Any]],
    bm25_items: Sequence[Mapping[str, Any]],
    *,
    scope: str,
    representation: str,
    semantic_model: str,
    config: RRFConfig = DEFAULT_RRF_CONFIG,
    top_k: int = 50,
    semantic_latency_seconds: float | None = None,
    bm25_latency_seconds: float = 0.0,
) -> HybridRetrievalResponse:
    """Fuse already-computed semantic and BM25 candidate lists using RRF."""
    t0 = time.perf_counter()
    fused = reciprocal_rank_fusion(
        semantic_items,
        bm25_items,
        config=config,
        top_k=top_k,
    )
    fusion_elapsed = time.perf_counter() - t0
    return HybridRetrievalResponse(
        scope=scope,
        representation=representation,
        semantic_model=semantic_model,
        retrieval_method="hybrid_rrf",
        rrf_config=config,
        top_k=top_k,
        semantic_latency_seconds=semantic_latency_seconds,
        bm25_latency_seconds=bm25_latency_seconds,
        fusion_latency_seconds=fusion_elapsed,
        results=tuple(fused),
    )


class HybridRetrievalService:
    """Coordinates independent semantic KNN + Turkish BM25 + RRF fusion."""

    def __init__(
        self,
        bm25_service: BM25SearchService,
        semantic_service: Any | None = None,
        *,
        rrf_config: RRFConfig = DEFAULT_RRF_CONFIG,
    ) -> None:
        self.bm25_service = bm25_service
        self.semantic_service = semantic_service
        self.rrf_config = rrf_config

    def retrieve_similar_patents(
        self,
        elements: Sequence[str],
        *,
        model_key: str,
        representation_name: str = "all_elements",
        query_representation: str | None = None,
        lexical_representation: str | None = None,
        title: str | None = None,
        top_k: int = 10,
        patent_ids: Sequence[int] | None = None,
        exclude_patent_ids: Sequence[int] | None = None,
        rrf_config: RRFConfig | None = None,
    ) -> HybridRetrievalResponse:
        """Run online patent-level Hybrid RRF."""
        if self.semantic_service is None:
            raise RuntimeError(
                "HybridRetrievalService requires a semantic_service for online retrieval. "
                "Use fuse_precomputed_rankings() for offline evaluation."
            )
        cfg = rrf_config or self.rrf_config

        sem_kwargs: dict[str, Any] = {
            "model_key": model_key,
            "representation_name": representation_name,
            "top_k": cfg.semantic_candidate_depth,
            "patent_ids": patent_ids,
            "exclude_patent_ids": exclude_patent_ids,
        }
        if query_representation is not None:
            sem_kwargs["query_representation"] = query_representation
        if title is not None:
            sem_kwargs["title"] = title
        sem_resp = self.semantic_service.retrieve_similar_patents(elements, **sem_kwargs)
        sem_dicts = [
            {
                "candidate_id": f"PAT_{r.patent_id}",
                "patent_id": r.patent_id,
                "patent_code": r.patent_code,
                "file_name": r.file_name,
                "title": r.title,
                "all_elements": list(r.all_elements),
                "embedded_text": getattr(r, "embedded_text", ""),
                "cosine_similarity": r.cosine_similarity,
                "cosine_distance": r.cosine_distance,
            }
            for r in sem_resp.results
        ]

        t_bm25 = time.perf_counter()
        bm25_kwargs: dict[str, Any] = {
            "top_k": cfg.bm25_candidate_depth,
            "patent_ids": patent_ids,
            "exclude_patent_ids": exclude_patent_ids,
        }
        if title is not None:
            bm25_kwargs["title"] = title
        if lexical_representation is not None:
            bm25_kwargs["query_representation"] = lexical_representation
        bm25_hits = self.bm25_service.search_patents(elements, **bm25_kwargs)
        bm25_elapsed = time.perf_counter() - t_bm25

        return fuse_precomputed_rankings(
            sem_dicts,
            _bm25_results_to_dicts(bm25_hits),
            scope="patent",
            representation=representation_name,
            semantic_model=model_key,
            config=cfg,
            top_k=top_k,
            semantic_latency_seconds=sem_resp.end_to_end_latency_seconds,
            bm25_latency_seconds=bm25_elapsed,
        )

    def retrieve_similar_elements(
        self,
        element_name: str,
        *,
        model_key: str,
        representation_name: str = "name_only",
        query_formulation: str = "element_name_only",
        patent_elements: Sequence[str] | None = None,
        lexical_strategy: str | None = None,
        bm25_target_weight: float = 1.0,
        bm25_context_weight: float = 0.25,
        bm25_require_target_match: bool = True,
        top_k: int = 10,
        patent_ids: Sequence[int] | None = None,
        exclude_patent_ids: Sequence[int] | None = None,
        exclude_element_ids: Sequence[int] | None = None,
        rrf_config: RRFConfig | None = None,
    ) -> HybridRetrievalResponse:
        """Run online element-level Hybrid RRF."""
        if self.semantic_service is None:
            raise RuntimeError(
                "HybridRetrievalService requires a semantic_service for online retrieval. "
                "Use fuse_precomputed_rankings() for offline evaluation."
            )
        cfg = rrf_config or self.rrf_config

        sem_kwargs: dict[str, Any] = {
            "model_key": model_key,
            "representation_name": representation_name,
            "top_k": cfg.semantic_candidate_depth,
            "patent_ids": patent_ids,
            "exclude_patent_ids": exclude_patent_ids,
            "exclude_element_ids": exclude_element_ids,
            "deduplicate_by_element": True,
        }
        if query_formulation != "element_name_only":
            sem_kwargs["query_formulation"] = query_formulation
            sem_kwargs["patent_elements"] = patent_elements
        sem_resp = self.semantic_service.retrieve_similar_elements(element_name, **sem_kwargs)
        sem_dicts = [
            {
                "candidate_id": f"ELEM_{r.element_id}",
                "element_id": r.element_id,
                "element_name": r.element_name,
                "reference_number": r.reference_number,
                "patent_id": r.patent_id,
                "patent_code": r.patent_code,
                "title": r.title,
                "matched_definition_id": getattr(r, "matched_definition_id", None),
                "all_elements": list(getattr(r, "all_elements", ())),
                "definitions": list(r.definitions),
                "definition_count": len(r.definitions),
                "definition_preview": r.definitions[0]["definition"][:240] if r.definitions else "",
                "embedded_text": getattr(r, "embedded_text", ""),
                "cosine_similarity": r.cosine_similarity,
                "cosine_distance": r.cosine_distance,
            }
            for r in sem_resp.results
        ]

        t_bm25 = time.perf_counter()
        bm25_kwargs: dict[str, Any] = {
            "top_k": cfg.bm25_candidate_depth,
            "patent_ids": patent_ids,
            "exclude_patent_ids": exclude_patent_ids,
            "exclude_element_ids": exclude_element_ids,
            "target_weight": bm25_target_weight,
            "context_weight": bm25_context_weight,
            "require_target_match": bm25_require_target_match,
        }
        if lexical_strategy is not None:
            bm25_kwargs["lexical_strategy"] = lexical_strategy
        if query_formulation != "element_name_only" or lexical_strategy == "weighted_target_context":
            bm25_kwargs["query_formulation"] = query_formulation
            bm25_kwargs["patent_elements"] = patent_elements
        bm25_hits = self.bm25_service.search_elements(element_name, **bm25_kwargs)
        bm25_elapsed = time.perf_counter() - t_bm25

        return fuse_precomputed_rankings(
            sem_dicts,
            _bm25_results_to_dicts(bm25_hits),
            scope="definition",
            representation=representation_name,
            semantic_model=model_key,
            config=cfg,
            top_k=top_k,
            semantic_latency_seconds=sem_resp.end_to_end_latency_seconds,
            bm25_latency_seconds=bm25_elapsed,
        )
