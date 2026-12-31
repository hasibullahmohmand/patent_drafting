"""Controlled RAG Ablation Studies (corpus representation vs query/context design, Phase 8)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any, Literal

from packages.drafting.terminology import (
    CORPUS_REPRESENTATIONS as CORPUS_REPRESENTATIONS,
)
from packages.drafting.terminology import (
    QUERY_VARIATIONS as QUERY_VARIATIONS,
)
from packages.drafting.terminology import (
    QueryVariation,
    build_context_query_text,
)
from packages.knowledge.representation import (
    TechnicalKnowledgeSnapshot,
    UniversalElement,
)


def build_ablation_query_text(
    *,
    element: UniversalElement,
    snapshot: TechnicalKnowledgeSnapshot,
    variation: QueryVariation,
) -> str:
    """Delegate ablation query construction to the production terminology module."""
    return build_context_query_text(
        element=element,
        snapshot=snapshot,
        variation=variation,
    )


@dataclass(frozen=True, slots=True)
class AblationResultRow:
    """Single controlled ablation row keeping corpus representation and query design separate."""

    experiment_id: str
    ablation_axis: Literal["corpus_representation", "retrieval_method", "query_variation"]
    retrieval_method: Literal["bm25", "dense", "hybrid"]
    corpus_representation: Literal["A", "B", "C"]
    corpus_representation_label: str
    query_variation: QueryVariation
    corpus_source: Literal["synthetic_open", "local_corporate"]
    query_count: int
    coverage: float
    mean_latency_ms: float
    recall_at_5: float | None
    mrr: float | None
    ndcg_at_5: float | None
    top_hit_sample: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tokenize_simple(text: str) -> set[str]:
    tr_map = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosucgiosu")
    cleaned = text.translate(tr_map).lower()
    tokens = []
    cur = []
    for ch in cleaned:
        if ch.isalnum():
            cur.append(ch)
        else:
            if len(cur) >= 2:
                tokens.append("".join(cur))
            cur = []
    if len(cur) >= 2:
        tokens.append("".join(cur))
    return set(tokens)


def run_synthetic_corpus_ablation(
    *,
    experiment_id: str,
    corpus: tuple[dict[str, str | int], ...],
    queries: list[tuple[str, str, int]],  # (element_name, query_text, expected_def_id)
    corpus_representation: Literal["A", "B", "C"],
    query_variation: QueryVariation,
    ablation_axis: Literal["corpus_representation", "retrieval_method", "query_variation"],
    k: int = 5,
) -> AblationResultRow:
    """Run controlled lexical ablation on synthetic open corpus (deterministic, 0 API cost)."""
    # Build representation-specific corpus texts without mixing query design
    docs: list[tuple[int, str, set[str]]] = []
    for row in corpus:
        did = int(row["definition_id"])
        el_name = str(row["element_name"])
        defn = str(row["definition"])
        ctx = str(row["patent_context"])
        if corpus_representation == "A":
            rep_text = defn
        elif corpus_representation == "B":
            rep_text = f"{el_name} {defn}"
        else:
            rep_text = f"{el_name} {defn} {ctx}"
        docs.append((did, el_name, _tokenize_simple(rep_text)))

    latencies: list[float] = []
    hits_found = 0
    recalls: list[float] = []
    rrs: list[float] = []
    ndcgs: list[float] = []
    top_sample = ""

    for _el_name, q_text, expected_did in queries:
        t0 = perf_counter()
        q_toks = _tokenize_simple(q_text)
        scored: list[tuple[float, int, str]] = []
        for did, name, d_toks in docs:
            overlap = len(q_toks & d_toks)
            score = overlap / (len(q_toks | d_toks) + 1e-6) if q_toks else 0.0
            scored.append((score, did, name))
        scored.sort(key=lambda x: (-x[0], x[1]))
        top_k = scored[:k]
        latencies.append((perf_counter() - t0) * 1000.0)

        if top_k and top_k[0][0] > 0:
            hits_found += 1
            if not top_sample:
                top_sample = f"{top_k[0][1]}:{top_k[0][2]}"

        ranked_ids = [item[1] for item in top_k]
        if expected_did in ranked_ids:
            rank = ranked_ids.index(expected_did) + 1
            recalls.append(1.0)
            rrs.append(1.0 / rank)
            import math

            ndcgs.append(1.0 / math.log2(rank + 1))
        else:
            recalls.append(0.0)
            rrs.append(0.0)
            ndcgs.append(0.0)

    n = len(queries) or 1
    return AblationResultRow(
        experiment_id=experiment_id,
        ablation_axis=ablation_axis,
        retrieval_method="bm25",
        corpus_representation=corpus_representation,
        corpus_representation_label=CORPUS_REPRESENTATIONS[corpus_representation],
        query_variation=query_variation,
        corpus_source="synthetic_open",
        query_count=len(queries),
        coverage=round(hits_found / n, 4),
        mean_latency_ms=round(sum(latencies) / n, 4),
        recall_at_5=round(sum(recalls) / n, 4),
        mrr=round(sum(rrs) / n, 4),
        ndcg_at_5=round(sum(ndcgs) / n, 4),
        top_hit_sample=top_sample,
        notes=(
            "Controlled synthetic open corpus ablation "
            "(synthetic dev references, not expert gold)."
        ),
    )
