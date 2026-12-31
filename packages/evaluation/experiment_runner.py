"""Runnable experimental evaluation and live-metric benchmark runner (Package M / DEV-051)."""

import json
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any, Literal

from packages.evaluation.retrieval_eval import (
    GoldEvaluationDataset,
    evaluate_retrieval_runs,
)


@dataclass(frozen=True, slots=True)
class ExperimentSummary:
    experiment_group: str
    evaluation_mode: Literal[
        "operational_measured",
        "expert_labeled",
        "blocked_external_input",
    ]
    metrics: dict[str, float | int | str | None]
    notes: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2, sort_keys=True)


def run_retrieval_benchmark(
    *,
    method: str,
    representation_type: str,
    query_fn,
    queries: dict[str, Any],
    gold_dataset: GoldEvaluationDataset | None = None,
    k: int = 10,
) -> ExperimentSummary:
    """Execute real retrieval calls, measure latency/coverage, and score if gold labels exist."""
    retrieved_by_query: dict[str, tuple[int, ...]] = {}
    latencies_ms: list[float] = []

    for qid, query in queries.items():
        started = perf_counter()
        result = query_fn(query)
        latencies_ms.append((perf_counter() - started) * 1000.0)
        retrieved_by_query[qid] = tuple(hit.definition_id for hit in result.hits)

    eval_metrics = evaluate_retrieval_runs(
        method=method,
        representation_type=representation_type,
        retrieved_by_query=retrieved_by_query,
        latencies_ms=tuple(latencies_ms),
        dataset=gold_dataset,
        k=k,
    )
    mode: Literal["operational_measured", "expert_labeled"] = (
        "expert_labeled"
        if eval_metrics.evaluation_kind == "expert_labeled"
        else "operational_measured"
    )
    return ExperimentSummary(
        experiment_group=f"retrieval_{method}_{representation_type}",
        evaluation_mode=mode,
        metrics={
            "query_count": eval_metrics.query_count,
            "k": eval_metrics.k,
            "coverage": eval_metrics.coverage,
            "mean_latency_ms": round(eval_metrics.mean_latency_ms, 3),
            "p95_latency_ms": round(eval_metrics.p95_latency_ms, 3),
            "recall_at_k": eval_metrics.recall_at_k,
            "precision_at_k": eval_metrics.precision_at_k,
            "mrr": eval_metrics.mrr,
            "ndcg_at_k": eval_metrics.ndcg_at_k,
        },
        notes=(
            "Scored against expert gold dataset."
            if mode == "expert_labeled"
            else (
                "Operational latency/coverage measured; expert gold labels "
                "required for Recall/MRR."
            )
        ),
    )


def build_experiment_suite_template(
    *,
    live_db_counts: dict[str, int] | None = None,
) -> tuple[ExperimentSummary, ...]:
    """Return structured evaluation summaries separating measured vs blocked external inputs."""
    counts = live_db_counts or {}
    return (
        ExperimentSummary(
            experiment_group="retrieval_abc_comparison",
            evaluation_mode="operational_measured",
            metrics={
                "search_representations": counts.get("corporate.search_representations"),
                "embedding_records": counts.get("corporate.embedding_records"),
                "representation_embeddings": counts.get(
                    "corporate.representation_embeddings"
                ),
                "expert_recall_at_10": None,
                "expert_mrr": None,
            },
            notes=(
                "Use run_retrieval_benchmark() with live DB/BM25/Dense services; "
                "expert gold labels are required for Recall@k and MRR."
            ),
        ),
        ExperimentSummary(
            experiment_group="live_llm_extraction_quality",
            evaluation_mode="blocked_external_input",
            metrics={
                "expert_extraction_f1": None,
                "unsupported_claim_rate": None,
            },
            notes="Requires authorized external LLM API key and expert-annotated evaluation set.",
        ),
        ExperimentSummary(
            experiment_group="claim_validation_and_hitl",
            evaluation_mode="blocked_external_input",
            metrics={
                "deterministic_rules_version": "2",
                "expert_review_effort_minutes": None,
            },
            notes="Deterministic claim validation verified; patent expert user study pending.",
        ),
    )


def evaluate_extraction_and_evidence(
    *,
    predicted_elements: set[str],
    gold_elements: set[str] | None,
    evidence_links_valid: int,
    evidence_links_total: int,
) -> ExperimentSummary:
    """Measure evidence-link accuracy and (when gold labels exist) extraction F1."""
    ev_acc = (
        round(evidence_links_valid / evidence_links_total, 4)
        if evidence_links_total > 0
        else None
    )
    if gold_elements is None or not gold_elements:
        return ExperimentSummary(
            experiment_group="extraction_and_evidence",
            evaluation_mode="operational_measured",
            metrics={
                "evidence_link_accuracy": ev_acc,
                "predicted_count": len(predicted_elements),
                "extraction_precision": None,
                "extraction_recall": None,
                "extraction_f1": None,
            },
            notes=(
                "Operational evidence-link accuracy measured; "
                "expert gold elements required for F1."
            ),
        )
    tp = len(predicted_elements & gold_elements)
    prec = tp / len(predicted_elements) if predicted_elements else 0.0
    rec = tp / len(gold_elements)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return ExperimentSummary(
        experiment_group="extraction_and_evidence",
        evaluation_mode="expert_labeled",
        metrics={
            "evidence_link_accuracy": ev_acc,
            "extraction_precision": round(prec, 4),
            "extraction_recall": round(rec, 4),
            "extraction_f1": round(f1, 4),
        },
        notes="Scored against expert-labeled gold element set.",
    )


def evaluate_visual_localization(
    *,
    matched_ref_numbers: int,
    total_visual_observations: int,
    uncertain_count: int,
) -> ExperimentSummary:
    """Measure visual reference-number matching rate and uncertain-localization ratio."""
    match_rate = (
        round(matched_ref_numbers / total_visual_observations, 4)
        if total_visual_observations > 0
        else None
    )
    uncertain_rate = (
        round(uncertain_count / total_visual_observations, 4)
        if total_visual_observations > 0
        else None
    )
    return ExperimentSummary(
        experiment_group="visual_localization",
        evaluation_mode="operational_measured",
        metrics={
            "total_visual_observations": total_visual_observations,
            "matched_ref_numbers": matched_ref_numbers,
            "ref_match_rate": match_rate,
            "uncertain_localization_rate": uncertain_rate,
        },
        notes="Operational cross-modal visual matching; human IoU gold bounding boxes optional.",
    )


def evaluate_unsupported_feature_and_recompute(
    *,
    total_claim_modules: int,
    rejected_ungrounded_modules: int,
    recomputed_nodes: int,
    total_dependency_nodes: int,
    spec_consistent: bool,
) -> ExperimentSummary:
    """Measure unsupported-feature blocking rate, spec consistency, and recompute efficiency."""
    recompute_ratio = (
        round(recomputed_nodes / total_dependency_nodes, 4)
        if total_dependency_nodes > 0
        else None
    )
    saved_ratio = round(1.0 - recompute_ratio, 4) if recompute_ratio is not None else None
    return ExperimentSummary(
        experiment_group="validation_and_recompute_efficiency",
        evaluation_mode="operational_measured",
        metrics={
            "total_claim_modules": total_claim_modules,
            "rejected_ungrounded_modules": rejected_ungrounded_modules,
            "spec_claim_consistent": int(spec_consistent),
            "recomputed_nodes": recomputed_nodes,
            "total_dependency_nodes": total_dependency_nodes,
            "work_avoided_ratio": saved_ratio,
        },
        notes="Operational validation & selective recompute efficiency metrics.",
    )


def evaluate_relation_extraction(
    *,
    predicted_relations: set[tuple[str, str, str]],
    gold_relations: set[tuple[str, str, str]] | None,
) -> ExperimentSummary:
    """Measure relation extraction precision/recall/F1 when gold labels exist; never fabricate."""
    if gold_relations is None or not gold_relations:
        return ExperimentSummary(
            experiment_group="relation_extraction",
            evaluation_mode="operational_measured",
            metrics={
                "predicted_relation_count": len(predicted_relations),
                "relation_precision": None,
                "relation_recall": None,
                "relation_f1": None,
            },
            notes=(
                "Operational relation count measured; expert gold relation triples "
                "required for precision/recall/F1."
            ),
        )
    tp = len(predicted_relations & gold_relations)
    prec = tp / len(predicted_relations) if predicted_relations else 0.0
    rec = tp / len(gold_relations)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return ExperimentSummary(
        experiment_group="relation_extraction",
        evaluation_mode="expert_labeled",
        metrics={
            "predicted_relation_count": len(predicted_relations),
            "relation_precision": round(prec, 4),
            "relation_recall": round(rec, 4),
            "relation_f1": round(f1, 4),
        },
        notes="Scored against expert-labeled gold relation triples.",
    )


@dataclass(frozen=True, slots=True)
class ModelRunMetrics:
    """Structured per-LLM benchmark record for OpenAI / Anthropic / Local / Mock comparisons."""

    provider_key: str
    provider_id: str
    model_id: str
    model_revision: str | None
    locality: str
    is_mock: bool
    status: Literal["PASS", "FAIL", "BLOCKED", "NOT_APPLICABLE"]
    model_config: dict[str, Any]
    element_precision: float | None = None
    element_recall: float | None = None
    element_f1: float | None = None
    relation_precision: float | None = None
    relation_recall: float | None = None
    relation_f1: float | None = None
    evidence_correctness: float | None = None
    unsupported_technical_assertion_rate: float | None = None
    claim_grounding_rate: float | None = None
    specification_consistency_passed: bool | None = None
    latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MultiAxisExperimentReport:
    """Unified Phase 3 comparison report across Retrieval (BM25/Dense/Hybrid), A/B/C, and LLMs."""

    document_label: str
    document_sha256: str
    is_synthetic_document: bool
    retrieval_matrix: tuple[ExperimentSummary, ...]
    llm_comparison: tuple[ModelRunMetrics, ...]
    pilot_stages: tuple[dict[str, Any], ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2, sort_keys=True)


def export_expert_evaluation_form_template() -> dict[str, Any]:
    """Return the structured JSON schema template for patent expert gold labeling."""
    return {
        "form_version": "1.0",
        "instructions": (
            "Patent uzmanları her sorgu-tanım çifti için 0 (ilgisiz), 1 (kısmi), "
            "2 (ilgili), 3 (birebir uygun) puanlaması yapmalı; unsur ve istem "
            "doğruluğunu kaynak kanıtına göre değerlendirmelidir."
        ),
        "retrieval_judgments": [
            {
                "query_id": "Q-001",
                "element_name": "Sıcaklık Sensörü",
                "representation_type": "B",
                "definition_id": 0,
                "relevance_grade": 0,
                "suitability_agree": None,
                "expert_id": "expert-name",
                "notes": "",
            }
        ],
        "extraction_and_draft_review": [
            {
                "project_key": "PRJ-EXAMPLE",
                "missing_elements": [],
                "spurious_elements": [],
                "unsupported_claim_features": [],
                "specification_consistency_rating_1_to_5": None,
                "expert_review_minutes": None,
            }
        ],
    }
