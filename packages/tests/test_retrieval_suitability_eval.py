"""Unit tests for DEV-016 suitability and DEV-017 retrieval evaluation."""

import pytest

from packages.domain.enums import RetrievalMethod
from packages.evaluation.retrieval_eval import (
    GoldEvaluationDataset,
    GoldRelevanceJudgment,
    evaluate_retrieval_runs,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from packages.rag.suitability import (
    CandidateDefinitionContext,
    DeterministicSuitabilityEvaluator,
    SuitabilityRerankingService,
    TargetElementContext,
)


def test_suitability_flags_extra_limitations_and_separates_from_retrieval_rank():
    target = TargetElementContext(
        element_name="Sensör",
        category="measurement_component",
        technical_function="sıcaklığı ölçen birim",
        properties=("yüksek hassasiyet",),
        related_elements=("Gövde",),
        invention_context="ölçüm sistemi",
    )
    restrictive_candidate = CandidateDefinitionContext(
        representation_id=1,
        definition_id=10,
        source_file_name="P0001.xlsx",
        element_name="Sensör",
        definition_text="Yalnızca sabit basınç altında sıcaklığı ölçen birim.",
        context_terms=("Gövde",),
        retrieval_rank=1,
        retrieval_method=RetrievalMethod.HYBRID,
    )
    aligned_candidate = CandidateDefinitionContext(
        representation_id=2,
        definition_id=20,
        source_file_name="P0002.xlsx",
        element_name="Sensör",
        definition_text="Gövde üzerinde sıcaklığı ölçen yüksek hassasiyet ölçüm sistemi birim.",
        context_terms=("Gövde",),
        retrieval_rank=2,
        retrieval_method=RetrievalMethod.HYBRID,
    )
    unrelated_candidate = CandidateDefinitionContext(
        representation_id=3,
        definition_id=30,
        source_file_name="P0003.xlsx",
        element_name="Sensör",
        definition_text="Akustik titreşim analiz modülü.",
        context_terms=("Hoparlör",),
        retrieval_rank=3,
        retrieval_method=RetrievalMethod.HYBRID,
    )

    service = SuitabilityRerankingService(DeterministicSuitabilityEvaluator())
    ranked = service.rerank(
        target,
        (restrictive_candidate, aligned_candidate, unrelated_candidate),
    )

    # The label never moves a record; the search has decided the order.
    assert [r.candidate.retrieval_rank for r in ranked] == sorted(
        r.candidate.retrieval_rank for r in ranked
    )
    assert next(r for r in ranked if r.candidate.definition_id == 20).verdict == "suitable"
    assert ranked[0].requires_expert_review is True
    assert ranked[0].expert_validated is False

    restrictive_res = next(r for r in ranked if r.candidate.definition_id == 10)
    assert restrictive_res.unmatched_limitations
    assert restrictive_res.verdict in ("partially_suitable", "unsuitable")

    unrelated_res = next(r for r in ranked if r.candidate.definition_id == 30)
    # The name is the same, so the expert looks at it although no word of the function matches.
    assert unrelated_res.verdict == "needs_expert_review"


def test_retrieval_eval_metrics_and_unlabeled_honesty(tmp_path):
    assert recall_at_k((10, 20, 30), {10, 40}, 2) == pytest.approx(0.5)
    assert precision_at_k((10, 20, 30), {10, 40}, 2) == pytest.approx(0.5)
    assert reciprocal_rank((5, 10, 20), {10}) == pytest.approx(0.5)
    assert ndcg_at_k((10, 20), {10: 3, 20: 1}, 2) == pytest.approx(1.0)

    # Without gold labels, relevance metrics MUST be None (never fabricated)
    unlabeled = evaluate_retrieval_runs(
        method="hybrid",
        representation_type="B",
        retrieved_by_query={"q1": (10, 20), "q2": ()},
        latencies_ms=(12.0, 24.0),
        dataset=None,
        k=5,
    )
    assert unlabeled.evaluation_kind == "synthetic_only"
    assert unlabeled.recall_at_k is None
    assert unlabeled.precision_at_k is None
    assert unlabeled.mrr is None
    assert unlabeled.ndcg_at_k is None
    assert unlabeled.coverage == pytest.approx(0.5)

    # With gold labels, dataset round-trips JSON and computes real metrics
    ds = GoldEvaluationDataset(
        dataset_version="1",
        judgments=(
            GoldRelevanceJudgment(
                query_id="q1",
                definition_id=10,
                relevance_grade=3,
                expert_id="expert-1",
            ),
        ),
    )
    ds_path = tmp_path / "gold.json"
    ds.save(ds_path)
    loaded = GoldEvaluationDataset.load(ds_path)

    labeled = evaluate_retrieval_runs(
        method="hybrid",
        representation_type="B",
        retrieved_by_query={"q1": (10, 20)},
        latencies_ms=(10.0,),
        dataset=loaded,
        k=2,
    )
    assert labeled.evaluation_kind == "expert_labeled"
    assert labeled.recall_at_k == pytest.approx(1.0)
    assert labeled.mrr == pytest.approx(1.0)
    assert labeled.ndcg_at_k == pytest.approx(1.0)
