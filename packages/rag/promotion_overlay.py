"""Searchable overlay for expert-approved corporate memory promotions.

The immutable Excel corpus is never touched. Promotions form their own small corpus
with the same A/B/C text formats, lexical tokenizer, and embedding space as the main
corpus, so both layers produce comparable reciprocal-rank-fusion scores.
"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import bm25s

from packages.domain.enums import SearchRepresentationType
from packages.domain.retrieval import SearchQuery
from packages.models.gateway import ModelGateway
from packages.rag.model_selection import fingerprint
from packages.rag.tokenizer import (
    build_query_text,
    tokenize,
    tokenize_query,
    tokenize_representation,
)

# Overlay hits need identifiers that can never collide with corporate definition ids.
PROMOTION_ID_OFFSET = 1_000_000_000
_MIN_LEXICAL_COVERAGE = 0.25
_FALLBACK_MIN_SIMILARITY = 0.45


@dataclass(frozen=True, slots=True)
class PromotionHit:
    promotion_id: int
    promotion_key: str
    version_number: int
    canonical_term: str
    definition_text: str
    lexical_rank: int | None
    lexical_score: float | None
    dense_rank: int | None
    dense_similarity: float | None
    fused_score: float

    @property
    def overlay_id(self) -> int:
        return PROMOTION_ID_OFFSET + self.promotion_id

    @property
    def source_label(self) -> str:
        return f"corporate_memory_promotion:v{self.version_number}:{self.promotion_key}"


def promotion_search_text(
    promotion: Mapping[str, Any],
    representation_type: SearchRepresentationType,
) -> str:
    """Render a promotion with the exact text format of the corporate corpus."""
    if representation_type == SearchRepresentationType.DEFINITION_ONLY:
        return str(promotion["definition_text"])
    lines = [
        f"Unsur: {promotion['canonical_term']}",
        f"Tanım: {promotion['definition_text']}",
    ]
    aliases = [str(a) for a in promotion.get("aliases") or () if str(a).strip()]
    if representation_type == SearchRepresentationType.CONTEXTUAL and aliases:
        lines.append("Bağlam unsurları: " + ", ".join(aliases))
    return "\n".join(lines)


def promotion_set_fingerprint(promotions: Sequence[Mapping[str, Any]]) -> str:
    """Revision of the active promotion corpus visible to one caller."""
    return fingerprint(
        sorted(
            (
                int(p["id"]),
                int(p["version_number"]),
                str(p["canonical_term"]),
                str(p["definition_text"]),
                sorted(str(a) for a in p.get("aliases") or ()),
            )
            for p in promotions
        )
    )


class PromotionOverlay:
    """BM25 + optional dense search over active promotions, fused by rank."""

    def __init__(self, *, rrf_k: int = 60) -> None:
        self._rrf_k = rrf_k
        self._vectors: dict[tuple[str, str, str], tuple[float, ...]] = {}

    def clear(self) -> None:
        self._vectors.clear()

    def _document_vectors(
        self,
        texts: tuple[str, ...],
        gateway: ModelGateway,
        model_key: str,
    ) -> list[tuple[float, ...]]:
        """Embed in gateway-sized batches; failures propagate instead of degrading silently."""
        config, artifact, batch_size = gateway.describe(model_key)

        def _key(text: str) -> tuple[str, str, str]:
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            return (config.fingerprint, artifact, digest)

        missing = [t for t in dict.fromkeys(texts) if _key(t) not in self._vectors]
        for start in range(0, len(missing), batch_size):
            chunk = tuple(missing[start : start + batch_size])
            batch = gateway.embed(model_key, chunk, purpose="document")
            for text, vector in zip(chunk, batch.vectors, strict=True):
                self._vectors[_key(text)] = vector
        return [self._vectors[_key(t)] for t in texts]

    def search(
        self,
        *,
        query: SearchQuery,
        promotions: Sequence[Mapping[str, Any]],
        gateway: ModelGateway | None = None,
        model_key: str | None = None,
        min_similarity: float | None = None,
        top_k: int = 5,
    ) -> tuple[PromotionHit, ...]:
        """Return relevant promotions; an unrelated promotion is never padded in.

        ``min_similarity`` should be the weakest dense similarity of the corporate hits for
        the same query and model, so a promotion must be at least that close to be shown.
        """
        if not promotions:
            return ()
        texts = tuple(promotion_search_text(p, query.representation_type) for p in promotions)
        query_tokens = tuple(dict.fromkeys(tokenize_query(query)))
        name_tokens = {t for t in tokenize(query.element_name) if len(t) >= 3}

        engine = bm25s.BM25(method="lucene", idf_method="lucene", backend="numpy")
        doc_tokens = [
            list(tokenize_representation(t, query.representation_type)) or ["-"] for t in texts
        ]
        engine.index(doc_tokens, show_progress=False)
        scores = engine.get_scores(list(query_tokens)) if query_tokens else [0.0] * len(texts)

        content = {t for t in query_tokens if len(t) >= 3}
        lexical: list[tuple[int, float]] = []
        for idx, tokens in enumerate(doc_tokens):
            present = set(tokens)
            covered = len(content & present) / max(1, len(content))
            if float(scores[idx]) > 0 and (
                covered >= _MIN_LEXICAL_COVERAGE or (name_tokens and name_tokens <= present)
            ):
                lexical.append((idx, float(scores[idx])))
        lexical.sort(key=lambda item: (-item[1], int(promotions[item[0]]["id"])))
        lexical_rank = {idx: rank for rank, (idx, _) in enumerate(lexical, start=1)}

        similarity: dict[int, float] = {}
        if gateway is not None and model_key is not None:
            q_vec = gateway.embed(
                model_key, (build_query_text(query),), purpose="query"
            ).vectors[0]
            floor = min_similarity if min_similarity is not None else _FALLBACK_MIN_SIMILARITY
            for idx, vector in enumerate(self._document_vectors(texts, gateway, model_key)):
                sim = sum(a * b for a, b in zip(q_vec, vector, strict=True))
                if sim >= floor or idx in lexical_rank:
                    similarity[idx] = sim
        dense = sorted(similarity.items(), key=lambda i: (-i[1], int(promotions[i[0]]["id"])))
        dense_rank = {idx: rank for rank, (idx, _) in enumerate(dense, start=1)}

        hits: list[PromotionHit] = []
        lexical_score = dict(lexical)
        for idx in {*lexical_rank, *dense_rank}:
            promotion = promotions[idx]
            fused = sum(
                1.0 / (self._rrf_k + ranks[idx])
                for ranks in (lexical_rank, dense_rank)
                if idx in ranks
            )
            hits.append(
                PromotionHit(
                    promotion_id=int(promotion["id"]),
                    promotion_key=str(promotion["promotion_key"]),
                    version_number=int(promotion["version_number"]),
                    canonical_term=str(promotion["canonical_term"]),
                    definition_text=str(promotion["definition_text"]),
                    lexical_rank=lexical_rank.get(idx),
                    lexical_score=lexical_score.get(idx),
                    dense_rank=dense_rank.get(idx),
                    dense_similarity=similarity.get(idx),
                    fused_score=fused,
                )
            )
        hits.sort(key=lambda h: (-h.fused_score, h.promotion_id))
        return tuple(hits[:top_k])
