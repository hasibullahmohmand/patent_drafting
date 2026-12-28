"""Information Retrieval evaluation metrics for ARIES Phase 3.2 benchmarks.

All metric functions preserve a strict distinction between:
  - **Confirmed/provisional grade 0**: candidate key is present in ``qrels`` with value ``0``.
  - **Unjudged**: candidate key is absent from ``qrels`` (or has ``relevance_grade=None``).

Zero-denominator handling:
  - ``recall_at_k``, ``hit_rate_at_k``, and ``mrr_at_k`` return ``None`` when a query
    has ``0`` known relevant items (grade >= ``threshold``). They are excluded from
    macro averages rather than silently imputed as ``0.0``.
  - ``ndcg_at_k`` returns ``None`` when ``IDCG@K == 0`` (no known positive grades > 0).
  - ``condensed_precision_at_k`` returns ``None`` when ``0`` candidates in top-K are judged.
  - ``precision_at_k`` uses the conservative TREC denominator ``k`` (unjudged treated
    as non-relevant) so models cannot inflate precision by surfacing unjudged items.
    ``judgment_coverage_at_k`` is always reported alongside it.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

PRIMARY_RELEVANCE_THRESHOLD: int = 2
VALID_RELEVANCE_GRADES: tuple[int, ...] = (0, 1, 2, 3)
DEFAULT_EVAL_KS: tuple[int, ...] = (5, 10, 20)
DEFAULT_COVERAGE_KS: tuple[int, ...] = (50,)

ALLOWED_JUDGMENT_SOURCES: frozenset[str] = frozenset(
    {
        "expert_assessment",
        "research_report",
        "ai_assisted_contextual_assessment",
        "provisional_lexical_context_proposal",
        "human_review",
        "unjudged",
    }
)
ALLOWED_HUMAN_REVIEW_STATUSES: frozenset[str] = frozenset(
    {"unjudged", "pending", "confirmed", "rejected", "needs_discussion"}
)
HUMAN_CONFIRMED_SOURCES: frozenset[str] = frozenset(
    {"expert_assessment", "human_review"}
)

DEFAULT_UNJUDGED_POLICY: dict[str, str] = {
    "precision_at_k": (
        "Conservative TREC mode: unjudged candidates are treated as non-relevant; "
        "denominator is K."
    ),
    "condensed_precision_at_k": (
        "Diagnostic over judged candidates only within top-K; returns None if 0 judged."
    ),
    "recall_at_k": (
        "Pooled Recall@K over known relevant items (grade >= threshold) in qrels; "
        "returns None if a query has 0 known relevant items."
    ),
    "hit_rate_at_k": (
        "1.0 if at least one known relevant item appears in top-K else 0.0; "
        "returns None if a query has 0 known relevant items."
    ),
    "mrr_at_k": (
        "Reciprocal rank (1/rank) of first known relevant item in top-K else 0.0; "
        "returns None if a query has 0 known relevant items."
    ),
    "ndcg_at_k": (
        "Graded gain (2^grade - 1) / log2(rank + 1); unjudged items receive gain 0.0 "
        "in DCG; IDCG uses all known positive grades (> 0) in qrels; returns None if IDCG == 0."
    ),
    "judgment_coverage_at_k": (
        "Fraction of retrieved items in top min(K, len(ranked)) that have a judgment in qrels."
    ),
}


def validate_qrel_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a single TREC-style relevance judgment record strictly."""
    for required_key in ("query_id", "candidate_id", "judgment_source", "human_review_status"):
        if required_key not in record or not str(record[required_key]).strip():
            raise ValueError(f"Qrel record missing non-empty field {required_key!r}: {record!r}")

    source = str(record["judgment_source"]).strip()
    if source not in ALLOWED_JUDGMENT_SOURCES:
        raise ValueError(
            f"Invalid judgment_source {source!r}. Allowed: {sorted(ALLOWED_JUDGMENT_SOURCES)}"
        )

    review_status = str(record["human_review_status"]).strip()
    if review_status not in ALLOWED_HUMAN_REVIEW_STATUSES:
        raise ValueError(
            f"Invalid human_review_status {review_status!r}. "
            f"Allowed: {sorted(ALLOWED_HUMAN_REVIEW_STATUSES)}"
        )

    grade = record.get("relevance_grade")
    if grade is not None:
        if isinstance(grade, bool) or not isinstance(grade, int) or grade not in VALID_RELEVANCE_GRADES:
            raise ValueError(
                f"Invalid relevance_grade {grade!r} for query={record['query_id']!r}, "
                f"candidate={record['candidate_id']!r}. Must be an int in {VALID_RELEVANCE_GRADES} or None."
            )

    if review_status == "unjudged" and grade is not None:
        raise ValueError(
            f"Unjudged qrel record cannot have a numeric relevance_grade ({grade!r}): "
            f"query={record['query_id']!r}, candidate={record['candidate_id']!r}."
        )

    if review_status == "confirmed":
        if grade is None:
            raise ValueError(
                f"Confirmed qrel record must have a numeric relevance_grade: "
                f"query={record['query_id']!r}, candidate={record['candidate_id']!r}."
            )
        if source not in HUMAN_CONFIRMED_SOURCES:
            raise ValueError(
                f"Confirmed qrel record requires human judgment_source in {sorted(HUMAN_CONFIRMED_SOURCES)}, "
                f"got {source!r} for query={record['query_id']!r}, candidate={record['candidate_id']!r}."
            )

    return dict(record)


def _dedupe_preserve_order(ids: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in ids:
        key = str(raw)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _judged_grades_only(qrels: Mapping[str, int | None]) -> dict[str, int]:
    """Return a clean dict excluding unjudged (``None``) entries."""
    out: dict[str, int] = {}
    for cid, grade in qrels.items():
        if grade is None:
            continue
        if isinstance(grade, bool) or not isinstance(grade, int) or grade not in VALID_RELEVANCE_GRADES:
            raise ValueError(f"Invalid relevance grade {grade!r} for candidate {cid!r}.")
        out[str(cid)] = grade
    return out


def precision_at_k(
    ranked_ids: Sequence[str],
    qrels: Mapping[str, int | None],
    k: int,
    *,
    threshold: int = PRIMARY_RELEVANCE_THRESHOLD,
) -> float:
    """Conservative TREC Precision@K (unjudged treated as non-relevant, denominator K)."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    judged = _judged_grades_only(qrels)
    top = _dedupe_preserve_order(ranked_ids)[:k]
    rel_hits = sum(1 for cid in top if judged.get(cid, -1) >= threshold)
    return rel_hits / float(k)


def condensed_precision_at_k(
    ranked_ids: Sequence[str],
    qrels: Mapping[str, int | None],
    k: int,
    *,
    threshold: int = PRIMARY_RELEVANCE_THRESHOLD,
) -> float | None:
    """Diagnostic Precision@K restricted to judged items in top-K (None if 0 judged)."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    judged = _judged_grades_only(qrels)
    top = _dedupe_preserve_order(ranked_ids)[:k]
    judged_in_top = [cid for cid in top if cid in judged]
    if not judged_in_top:
        return None
    rel_hits = sum(1 for cid in judged_in_top if judged[cid] >= threshold)
    return rel_hits / float(len(judged_in_top))


def recall_at_k(
    ranked_ids: Sequence[str],
    qrels: Mapping[str, int | None],
    k: int,
    *,
    threshold: int = PRIMARY_RELEVANCE_THRESHOLD,
) -> float | None:
    """Pooled Recall@K over known relevant items; returns None when denominator is 0."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    judged = _judged_grades_only(qrels)
    relevant_set = {cid for cid, g in judged.items() if g >= threshold}
    if not relevant_set:
        return None
    top = _dedupe_preserve_order(ranked_ids)[:k]
    rel_hits = sum(1 for cid in top if cid in relevant_set)
    return rel_hits / float(len(relevant_set))


def hit_rate_at_k(
    ranked_ids: Sequence[str],
    qrels: Mapping[str, int | None],
    k: int,
    *,
    threshold: int = PRIMARY_RELEVANCE_THRESHOLD,
) -> float | None:
    """Hit Rate@K (1.0 if >= 1 relevant in top-K else 0.0; None if 0 known relevant)."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    judged = _judged_grades_only(qrels)
    relevant_set = {cid for cid, g in judged.items() if g >= threshold}
    if not relevant_set:
        return None
    top = _dedupe_preserve_order(ranked_ids)[:k]
    return 1.0 if any(cid in relevant_set for cid in top) else 0.0


def mrr_at_k(
    ranked_ids: Sequence[str],
    qrels: Mapping[str, int | None],
    k: int,
    *,
    threshold: int = PRIMARY_RELEVANCE_THRESHOLD,
) -> float | None:
    """Reciprocal rank of the first relevant candidate in top-K (None if 0 known relevant)."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    judged = _judged_grades_only(qrels)
    relevant_set = {cid for cid, g in judged.items() if g >= threshold}
    if not relevant_set:
        return None
    top = _dedupe_preserve_order(ranked_ids)[:k]
    for rank, cid in enumerate(top, start=1):
        if cid in relevant_set:
            return 1.0 / float(rank)
    return 0.0


def _dcg(grades: Sequence[int]) -> float:
    return sum((2.0**g - 1.0) / math.log2(rank + 1) for rank, g in enumerate(grades, start=1) if g > 0)


def ndcg_at_k(
    ranked_ids: Sequence[str],
    qrels: Mapping[str, int | None],
    k: int,
) -> float | None:
    """Graded nDCG@K using gain (2^grade - 1) / log2(rank + 1); None when IDCG == 0."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    judged = _judged_grades_only(qrels)
    ideal_grades = sorted((g for g in judged.values() if g > 0), reverse=True)[:k]
    idcg = _dcg(ideal_grades)
    if idcg <= 0.0:
        return None
    top = _dedupe_preserve_order(ranked_ids)[:k]
    actual_grades = [judged.get(cid, 0) for cid in top]
    return _dcg(actual_grades) / idcg


def judgment_coverage_at_k(
    ranked_ids: Sequence[str],
    qrels: Mapping[str, int | None],
    k: int,
) -> float:
    """Proportion of retrieved candidates in top min(K, len(ranked)) that are judged."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    judged = _judged_grades_only(qrels)
    top = _dedupe_preserve_order(ranked_ids)[:k]
    if not top:
        return 0.0
    hits = sum(1 for cid in top if cid in judged)
    return hits / float(len(top))


def _mean_defined(values: Sequence[float | None]) -> tuple[float | None, int]:
    defined = [v for v in values if v is not None]
    if not defined:
        return None, 0
    return round(sum(defined) / float(len(defined)), 6), len(defined)


def _aggregate_subset(
    query_ids: Sequence[str],
    per_query: Mapping[str, dict[str, Any]],
    ks: Sequence[int],
    coverage_ks: Sequence[int],
) -> dict[str, Any]:
    with_rel = sum(1 for qid in query_ids if per_query[qid]["num_known_relevant"] > 0)
    with_pos = sum(1 for qid in query_ids if per_query[qid]["num_known_positive"] > 0)
    summary: dict[str, Any] = {
        "queries_total": len(query_ids),
        "queries_with_relevant": with_rel,
        "queries_without_relevant": len(query_ids) - with_rel,
        "queries_with_positive_grade": with_pos,
        "metrics": {},
        "coverage_metrics": {},
    }
    for k in ks:
        p_val, p_n = _mean_defined([per_query[qid]["precision"].get(str(k)) for qid in query_ids])
        cp_val, cp_n = _mean_defined(
            [per_query[qid]["condensed_precision"].get(str(k)) for qid in query_ids]
        )
        r_val, r_n = _mean_defined([per_query[qid]["recall"].get(str(k)) for qid in query_ids])
        hr_val, hr_n = _mean_defined([per_query[qid]["hit_rate"].get(str(k)) for qid in query_ids])
        mrr_val, mrr_n = _mean_defined([per_query[qid]["mrr"].get(str(k)) for qid in query_ids])
        ndcg_val, ndcg_n = _mean_defined([per_query[qid]["ndcg"].get(str(k)) for qid in query_ids])
        cov_val, cov_n = _mean_defined(
            [per_query[qid]["judgment_coverage"].get(str(k)) for qid in query_ids]
        )
        summary["metrics"][str(k)] = {
            f"P@{k}": p_val,
            f"P@{k}_n": p_n,
            f"CondensedP@{k}": cp_val,
            f"CondensedP@{k}_n": cp_n,
            f"R@{k}": r_val,
            f"R@{k}_n": r_n,
            f"HitRate@{k}": hr_val,
            f"HitRate@{k}_n": hr_n,
            f"MRR@{k}": mrr_val,
            f"MRR@{k}_n": mrr_n,
            f"nDCG@{k}": ndcg_val,
            f"nDCG@{k}_n": ndcg_n,
            f"JudgmentCoverage@{k}": cov_val,
            f"JudgmentCoverage@{k}_n": cov_n,
        }
    for ck in coverage_ks:
        r_val, r_n = _mean_defined([per_query[qid]["recall"].get(str(ck)) for qid in query_ids])
        hr_val, hr_n = _mean_defined([per_query[qid]["hit_rate"].get(str(ck)) for qid in query_ids])
        cov_val, cov_n = _mean_defined(
            [per_query[qid]["judgment_coverage"].get(str(ck)) for qid in query_ids]
        )
        summary["coverage_metrics"][str(ck)] = {
            f"R@{ck}": r_val,
            f"R@{ck}_n": r_n,
            f"HitRate@{ck}": hr_val,
            f"HitRate@{ck}_n": hr_n,
            f"JudgmentCoverage@{ck}": cov_val,
            f"JudgmentCoverage@{ck}_n": cov_n,
        }
    return summary


def evaluate_ranking_set(
    rankings_by_query: Mapping[str, Sequence[str]],
    qrels_by_query: Mapping[str, Mapping[str, int | None]],
    *,
    ks: Sequence[int] = DEFAULT_EVAL_KS,
    recall_coverage_ks: Sequence[int] = DEFAULT_COVERAGE_KS,
    threshold: int = PRIMARY_RELEVANCE_THRESHOLD,
    query_metadata: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate a model's ranked results against TREC-style graded qrels.

    Computes overall macro-averaged metrics plus optional stratified breakdowns
    when ``query_metadata`` provides ``query_category``, ``query_type``, or
    ``contextually_ambiguous`` fields.
    """
    all_ks = sorted(set(int(k) for k in ks))
    cov_ks = sorted(set(int(k) for k in recall_coverage_ks))
    eval_ks = sorted(set(all_ks) | set(cov_ks))
    query_ids = sorted(rankings_by_query.keys())

    per_query: dict[str, dict[str, Any]] = {}
    for qid in query_ids:
        ranked = _dedupe_preserve_order(rankings_by_query[qid])
        qrels_raw = qrels_by_query.get(qid, {})
        judged = _judged_grades_only(qrels_raw)
        num_rel = sum(1 for g in judged.values() if g >= threshold)
        num_pos = sum(1 for g in judged.values() if g > 0)

        entry: dict[str, Any] = {
            "query_id": qid,
            "num_retrieved": len(ranked),
            "num_judged_in_qrels": len(judged),
            "num_known_relevant": num_rel,
            "num_known_positive": num_pos,
            "precision": {},
            "condensed_precision": {},
            "recall": {},
            "hit_rate": {},
            "mrr": {},
            "ndcg": {},
            "judgment_coverage": {},
        }
        for k in eval_ks:
            entry["precision"][str(k)] = precision_at_k(ranked, judged, k, threshold=threshold)
            entry["condensed_precision"][str(k)] = condensed_precision_at_k(
                ranked, judged, k, threshold=threshold
            )
            entry["recall"][str(k)] = recall_at_k(ranked, judged, k, threshold=threshold)
            entry["hit_rate"][str(k)] = hit_rate_at_k(ranked, judged, k, threshold=threshold)
            entry["mrr"][str(k)] = mrr_at_k(ranked, judged, k, threshold=threshold)
            entry["ndcg"][str(k)] = ndcg_at_k(ranked, judged, k)
            entry["judgment_coverage"][str(k)] = judgment_coverage_at_k(ranked, judged, k)
        per_query[qid] = entry

    overall = _aggregate_subset(query_ids, per_query, all_ks, cov_ks)
    breakdowns: dict[str, dict[str, Any]] = {}

    if query_metadata:
        for field_name, bucket_name in (
            ("query_category", "by_category"),
            ("query_type", "by_query_type"),
            ("technical_domain", "by_domain"),
        ):
            groups: dict[str, list[str]] = {}
            for qid in query_ids:
                meta = query_metadata.get(qid) or {}
                val = meta.get(field_name)
                if val is not None and str(val).strip():
                    groups.setdefault(str(val).strip(), []).append(qid)
            if groups:
                breakdowns[bucket_name] = {
                    gname: _aggregate_subset(gids, per_query, all_ks, cov_ks)
                    for gname, gids in sorted(groups.items())
                }

        ambig_groups: dict[str, list[str]] = {}
        for qid in query_ids:
            meta = query_metadata.get(qid) or {}
            if "contextually_ambiguous" in meta:
                label = "ambiguous" if meta.get("contextually_ambiguous") else "non_ambiguous"
                ambig_groups.setdefault(label, []).append(qid)
        if ambig_groups:
            breakdowns["ambiguous_vs_non_ambiguous"] = {
                gname: _aggregate_subset(gids, per_query, all_ks, cov_ks)
                for gname, gids in sorted(ambig_groups.items())
            }

        rep_groups: dict[str, list[str]] = {}
        for qid in query_ids:
            meta = query_metadata.get(qid) or {}
            if "has_research_report_refs" in meta:
                label = "with_research_report_refs" if meta.get("has_research_report_refs") else "without_research_report_refs"
                rep_groups.setdefault(label, []).append(qid)
        if rep_groups:
            breakdowns["by_research_report_availability"] = {
                gname: _aggregate_subset(gids, per_query, all_ks, cov_ks)
                for gname, gids in sorted(rep_groups.items())
            }

    return {
        "threshold": threshold,
        "recall_type": "pooled_recall",
        "unjudged_policy": dict(DEFAULT_UNJUDGED_POLICY),
        "overall": overall,
        "breakdowns": breakdowns,
        "per_query": per_query,
    }


def _percentile_linear(values: Sequence[float], pct: float) -> float | None:
    """Linear-interpolated percentile (returns None when sample size < 2)."""
    if len(values) < 2:
        return None
    ordered = sorted(float(v) for v in values)
    pos = (len(ordered) - 1) * (pct / 100.0)
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    if low == high:
        return ordered[low]
    weight = pos - low
    return ordered[low] + (ordered[high] - ordered[low]) * weight


def _summarize_numeric(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p95": None,
            "min": None,
            "max": None,
        }
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    mid = n // 2
    median = ordered[mid] if n % 2 == 1 else (ordered[mid - 1] + ordered[mid]) / 2.0
    p95 = _percentile_linear(ordered, 95.0)
    return {
        "count": n,
        "mean": round(sum(ordered) / float(n), 6),
        "median": round(median, 6),
        "p95": round(p95, 6) if p95 is not None else None,
        "min": round(ordered[0], 6),
        "max": round(ordered[-1], 6),
    }


def summarize_latencies(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize remote embedding, DB retrieval, and end-to-end latency records.

    Expected keys per record (optional numeric fields may be None on error):
      ``remote_embedding_seconds``, ``db_retrieval_seconds``, ``end_to_end_seconds``,
      ``cache_hit`` (bool, optional), ``error`` (str|None), ``is_timeout`` (bool).
    """
    total = len(records)
    error_count = sum(1 for r in records if bool(r.get("error")))
    timeout_count = sum(1 for r in records if bool(r.get("is_timeout")))
    cold_records = [r for r in records if not bool(r.get("cache_hit", False))]
    warm_records = [r for r in records if bool(r.get("cache_hit", False))]

    def _vals(subset: Sequence[Mapping[str, Any]], key: str) -> list[float]:
        out: list[float] = []
        for item in subset:
            val = item.get(key)
            if val is not None and not isinstance(val, bool):
                out.append(float(val))
        return out

    return {
        "total_requests": total,
        "error_count": error_count,
        "timeout_count": timeout_count,
        "error_rate": round(error_count / float(total), 6) if total else 0.0,
        "timeout_rate": round(timeout_count / float(total), 6) if total else 0.0,
        "p95_method": "linear_interpolation (None when n < 2)",
        "remote_embedding_seconds": _summarize_numeric(_vals(records, "remote_embedding_seconds")),
        "db_retrieval_seconds": _summarize_numeric(_vals(records, "db_retrieval_seconds")),
        "end_to_end_seconds": _summarize_numeric(_vals(records, "end_to_end_seconds")),
        "cold_remote_embedding_seconds": _summarize_numeric(
            _vals(cold_records, "remote_embedding_seconds")
        ),
        "warm_remote_embedding_seconds": _summarize_numeric(
            _vals(warm_records, "remote_embedding_seconds")
        ),
        "cold_count": len(cold_records),
        "warm_count": len(warm_records),
    }
