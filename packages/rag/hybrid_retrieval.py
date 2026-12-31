"""Rank-based hybrid retrieval fusing BM25 and dense search via RRF (DEV-015)."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from packages.domain.enums import RetrievalMethod, SearchRepresentationType
from packages.domain.raw_sources import PositiveInteger, RawSourceModel
from packages.domain.retrieval import (
    MAX_TOP_K,
    BM25IndexManifest,
    SearchQuery,
)
from packages.ingestion.errors import SourceDataIntegrityError
from packages.rag.bm25 import LexicalRetrievalService
from packages.rag.dense_retrieval import DenseCorpusSnapshot, DenseRetrievalService


class HybridConfig(RawSourceModel):
    """Configuration for Reciprocal Rank Fusion (RRF)."""

    rrf_k: Annotated[int, Field(ge=1, le=1000)] = 60
    lexical_weight: Annotated[float, Field(gt=0.0, allow_inf_nan=False)] = 1.0
    dense_weight: Annotated[float, Field(gt=0.0, allow_inf_nan=False)] = 1.0
    candidate_pool_size: Annotated[int, Field(ge=1, le=MAX_TOP_K)] = 50


class HybridSearchHit(RawSourceModel):
    """Fused candidate retaining separate lexical, dense, and fused rank provenance."""

    representation_id: PositiveInteger
    definition_id: PositiveInteger
    representation_type: SearchRepresentationType
    rank: PositiveInteger
    fused_score: Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
    lexical_rank: PositiveInteger | None = None
    lexical_score: float | None = None
    dense_rank: PositiveInteger | None = None
    dense_similarity: float | None = None
    retrieval_method: Literal[RetrievalMethod.HYBRID] = RetrievalMethod.HYBRID

    @model_validator(mode="after")
    def validate_provenance(self):
        if self.lexical_rank is None and self.dense_rank is None:
            raise ValueError("Hybrid hit must have at least one source rank.")
        return self


class HybridSearchResult(RawSourceModel):
    """Validated hybrid retrieval result bound to a shared corpus snapshot."""

    query: SearchQuery
    config: HybridConfig
    lexical_manifest: BM25IndexManifest
    dense_snapshot: DenseCorpusSnapshot
    hits: tuple[HybridSearchHit, ...] = ()

    @property
    def hit_count(self) -> int:
        return len(self.hits)

    @property
    def has_hits(self) -> bool:
        return bool(self.hits)

    @model_validator(mode="after")
    def validate_alignment(self):
        if (
            self.lexical_manifest.corpus_fingerprint
            != self.dense_snapshot.corpus_fingerprint
        ):
            raise ValueError("Lexical and dense corpus fingerprints do not match.")
        if len(self.hits) > self.query.top_k:
            raise ValueError("Hybrid result exceeds top_k.")
        return self


class HybridRetrievalService:
    """Combine BM25 and dense search over the exact same immutable corpus snapshot."""

    def __init__(
        self,
        *,
        lexical_service: LexicalRetrievalService,
        dense_service: DenseRetrievalService,
        config: HybridConfig | None = None,
    ) -> None:
        self._lexical = lexical_service
        self._dense = dense_service
        self._config = config or HybridConfig()
        self._validate_snapshot_compatibility()

    def _validate_snapshot_compatibility(self) -> None:
        lex = self._lexical.manifest
        den = self._dense.snapshot
        if (
            lex.source_import_id != den.source_import_id
            or lex.representation_type != den.representation_type
            or lex.representation_version != den.representation_version
            or lex.normalization_version != den.normalization_version
            or lex.quality_rule_version != den.quality_rule_version
            or lex.context_version != den.context_version
            or lex.document_count != den.document_count
            or lex.corpus_fingerprint != den.corpus_fingerprint
        ):
            raise SourceDataIntegrityError(
                "BM25 index and dense snapshot do not match the same corpus."
            )

    def search(self, query: SearchQuery) -> HybridSearchResult:
        """Execute lexical + dense candidate retrieval and fuse via RRF."""
        self._validate_snapshot_compatibility()

        pool_k = min(MAX_TOP_K, max(query.top_k, self._config.candidate_pool_size))
        pool_query = query.model_copy(update={"top_k": pool_k})

        lexical_result = self._lexical.search(pool_query)
        dense_result = self._dense.search(pool_query)

        # Merge by definition_id (corporate definition is the retrieval unit).
        merged: dict[int, dict[str, object]] = {}

        for hit in lexical_result.hits:
            entry = merged.setdefault(
                hit.definition_id,
                {
                    "representation_id": hit.representation_id,
                    "definition_id": hit.definition_id,
                    "representation_type": hit.representation_type,
                    "lexical_rank": None,
                    "lexical_score": None,
                    "dense_rank": None,
                    "dense_similarity": None,
                    "fused_score": 0.0,
                },
            )
            entry["lexical_rank"] = hit.rank
            entry["lexical_score"] = hit.score
            entry["fused_score"] = float(entry["fused_score"]) + (
                self._config.lexical_weight / (self._config.rrf_k + hit.rank)
            )

        for hit in dense_result.hits:
            entry = merged.setdefault(
                hit.definition_id,
                {
                    "representation_id": hit.representation_id,
                    "definition_id": hit.definition_id,
                    "representation_type": hit.representation_type,
                    "lexical_rank": None,
                    "lexical_score": None,
                    "dense_rank": None,
                    "dense_similarity": None,
                    "fused_score": 0.0,
                },
            )
            entry["dense_rank"] = hit.rank
            entry["dense_similarity"] = hit.cosine_similarity
            entry["fused_score"] = float(entry["fused_score"]) + (
                self._config.dense_weight / (self._config.rrf_k + hit.rank)
            )

        def _sort_key(item: dict[str, object]) -> tuple[float, int, int]:
            ranks = [
                r
                for r in (item["lexical_rank"], item["dense_rank"])
                if isinstance(r, int)
            ]
            best_rank = min(ranks) if ranks else 10**9
            return (
                -float(item["fused_score"]),
                best_rank,
                int(item["representation_id"]),
            )

        ordered = sorted(merged.values(), key=_sort_key)[: query.top_k]

        hits = tuple(
            HybridSearchHit(
                representation_id=int(item["representation_id"]),
                definition_id=int(item["definition_id"]),
                representation_type=item["representation_type"],  # type: ignore[arg-type]
                rank=idx,
                fused_score=float(item["fused_score"]),
                lexical_rank=item["lexical_rank"],  # type: ignore[arg-type]
                lexical_score=item["lexical_score"],  # type: ignore[arg-type]
                dense_rank=item["dense_rank"],  # type: ignore[arg-type]
                dense_similarity=item["dense_similarity"],  # type: ignore[arg-type]
            )
            for idx, item in enumerate(ordered, start=1)
        )

        return HybridSearchResult(
            query=query,
            config=self._config,
            lexical_manifest=self._lexical.manifest,
            dense_snapshot=self._dense.snapshot,
            hits=hits,
        )
