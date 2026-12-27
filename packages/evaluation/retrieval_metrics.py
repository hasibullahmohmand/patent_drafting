"""Ranking metrics for retrieval evaluation: Hit@K, Recall@K, Precision@K, MRR, nDCG@K.

Why this module exists
----------------------
Metric definitions must be explicit and identical for every method. Relevance is graded
(0 irrelevant, 1 partially relevant, 2 technically relevant/reusable). Binary metrics use a
configurable threshold (default: grade >= 2). nDCG uses gains ``2**grade - 1`` and the ideal
ranking over *all* judged relevant items of the query.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import mean


def hit_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int, threshold: int = 2) -> float:
    return float(any(qrels.get(d, 0) >= threshold for d in ranked[:k]))


def precision_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int, threshold: int = 2) -> float:
    return sum(1 for d in ranked[:k] if qrels.get(d, 0) >= threshold) / k


def recall_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int, threshold: int = 2) -> float | None:
    relevant = sum(1 for g in qrels.values() if g >= threshold)
    if relevant == 0:
        return None
    return sum(1 for d in ranked[:k] if qrels.get(d, 0) >= threshold) / relevant


def reciprocal_rank(ranked: Sequence[str], qrels: Mapping[str, int], k: int, threshold: int = 2) -> float:
    for rank, d in enumerate(ranked[:k], start=1):
        if qrels.get(d, 0) >= threshold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int) -> float | None:
    def dcg(grades):
        return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades))

    ideal = dcg(sorted((g for g in qrels.values() if g > 0), reverse=True)[:k])
    if ideal == 0:
        return None
    return dcg([qrels.get(d, 0) for d in ranked[:k]]) / ideal


def evaluate_run(
    run: Mapping[str, Sequence[str]], qrels: Mapping[str, Mapping[str, int]], ks: Sequence[int] = (1, 5, 10), threshold: int = 2
) -> dict:
    """Macro-averaged metrics over queries that have at least one judged relevant item."""
    per_query = {}
    for qid, ranked in run.items():
        rel = qrels.get(qid, {})
        if not any(g > 0 for g in rel.values()):
            continue
        row = {"mrr@10": reciprocal_rank(ranked, rel, 10, threshold)}
        for k in ks:
            row[f"hit@{k}"] = hit_at_k(ranked, rel, k, threshold)
            row[f"precision@{k}"] = precision_at_k(ranked, rel, k, threshold)
            r = recall_at_k(ranked, rel, k, threshold)
            if r is not None:
                row[f"recall@{k}"] = r
            n = ndcg_at_k(ranked, rel, k)
            if n is not None:
                row[f"ndcg@{k}"] = n
        per_query[qid] = row
    keys = sorted({key for row in per_query.values() for key in row})
    summary = {key: round(mean(row[key] for row in per_query.values() if key in row), 4) for key in keys}
    summary["evaluated_queries"] = len(per_query)
    return {"summary": summary, "per_query": per_query}
