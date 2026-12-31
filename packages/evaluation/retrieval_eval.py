"""Retrieval evaluation metrics and gold-dataset harness (DEV-017).

Separates synthetic/operational measurements from expert-labeled relevance
evaluations. Never fabricates recall or accuracy when gold judgments are absent.
"""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from packages.domain.raw_sources import NonEmptyString, PositiveInteger, RawSourceModel


class GoldRelevanceJudgment(RawSourceModel):
    """Expert-labeled relevance judgment for one query-definition pair."""

    query_id: NonEmptyString
    definition_id: PositiveInteger
    relevance_grade: int  # 0=irrelevant, 1=marginal, 2=relevant, 3=exact
    expert_id: NonEmptyString
    notes: str = ""


class GoldEvaluationDataset(RawSourceModel):
    """Versioned expert-labeled relevance dataset."""

    dataset_version: NonEmptyString
    judgments: tuple[GoldRelevanceJudgment, ...] = ()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            self.model_dump_json(indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "GoldEvaluationDataset":
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


def recall_at_k(
    retrieved_ids: tuple[int, ...],
    relevant_ids: set[int],
    k: int,
) -> float:
    if not relevant_ids or k <= 0:
        return 0.0
    top = set(retrieved_ids[:k])
    return len(top & relevant_ids) / len(relevant_ids)


def precision_at_k(
    retrieved_ids: tuple[int, ...],
    relevant_ids: set[int],
    k: int,
) -> float:
    if k <= 0:
        return 0.0
    top = retrieved_ids[:k]
    if not top:
        return 0.0
    return sum(1 for item in top if item in relevant_ids) / k


def reciprocal_rank(
    retrieved_ids: tuple[int, ...],
    relevant_ids: set[int],
) -> float:
    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: tuple[int, ...],
    grades_by_id: dict[int, int],
    k: int,
) -> float:
    if k <= 0 or not grades_by_id:
        return 0.0

    def _dcg(rels: list[int]) -> float:
        return sum(
            ((2**rel) - 1) / math.log2(idx + 2)
            for idx, rel in enumerate(rels)
            if rel > 0
        )

    actual = [grades_by_id.get(item, 0) for item in retrieved_ids[:k]]
    ideal = sorted(grades_by_id.values(), reverse=True)[:k]
    idcg = _dcg(ideal)
    if idcg == 0.0:
        return 0.0
    return _dcg(actual) / idcg


@dataclass(frozen=True, slots=True)
class RetrievalEvalMetrics:
    evaluation_kind: Literal["expert_labeled", "synthetic_only"]
    method: str
    representation_type: str
    query_count: int
    k: int
    recall_at_k: float | None
    precision_at_k: float | None
    mrr: float | None
    ndcg_at_k: float | None
    coverage: float
    mean_latency_ms: float
    p95_latency_ms: float

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2, sort_keys=True)


def evaluate_retrieval_runs(
    *,
    method: str,
    representation_type: str,
    retrieved_by_query: dict[str, tuple[int, ...]],
    latencies_ms: tuple[float, ...],
    dataset: GoldEvaluationDataset | None,
    k: int = 10,
    min_relevant_grade: int = 1,
) -> RetrievalEvalMetrics:
    """Compute retrieval metrics; returns None for relevance metrics if unlabeled."""
    query_count = len(retrieved_by_query)
    if query_count == 0:
        raise ValueError("Cannot evaluate empty query set.")

    non_empty = sum(1 for hits in retrieved_by_query.values() if hits)
    coverage = non_empty / query_count

    sorted_lat = sorted(latencies_ms)
    mean_lat = sum(sorted_lat) / max(1, len(sorted_lat))
    p95_idx = min(len(sorted_lat) - 1, int(math.ceil(0.95 * len(sorted_lat))) - 1)
    p95_lat = sorted_lat[max(0, p95_idx)] if sorted_lat else 0.0

    if dataset is None or not dataset.judgments:
        return RetrievalEvalMetrics(
            evaluation_kind="synthetic_only",
            method=method,
            representation_type=representation_type,
            query_count=query_count,
            k=k,
            recall_at_k=None,
            precision_at_k=None,
            mrr=None,
            ndcg_at_k=None,
            coverage=coverage,
            mean_latency_ms=mean_lat,
            p95_latency_ms=p95_lat,
        )

    grades_by_query: dict[str, dict[int, int]] = {}
    for judgment in dataset.judgments:
        grades_by_query.setdefault(judgment.query_id, {})[
            judgment.definition_id
        ] = judgment.relevance_grade

    recalls, precisions, mrrs, ndcgs = [], [], [], []
    for query_id, retrieved in retrieved_by_query.items():
        grades = grades_by_query.get(query_id, {})
        relevant = {
            def_id for def_id, grade in grades.items() if grade >= min_relevant_grade
        }
        recalls.append(recall_at_k(retrieved, relevant, k))
        precisions.append(precision_at_k(retrieved, relevant, k))
        mrrs.append(reciprocal_rank(retrieved, relevant))
        ndcgs.append(ndcg_at_k(retrieved, grades, k))

    return RetrievalEvalMetrics(
        evaluation_kind="expert_labeled",
        method=method,
        representation_type=representation_type,
        query_count=query_count,
        k=k,
        recall_at_k=sum(recalls) / query_count,
        precision_at_k=sum(precisions) / query_count,
        mrr=sum(mrrs) / query_count,
        ndcg_at_k=sum(ndcgs) / query_count,
        coverage=coverage,
        mean_latency_ms=mean_lat,
        p95_latency_ms=p95_lat,
    )
