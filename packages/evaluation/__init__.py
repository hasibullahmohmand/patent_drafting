"""Evaluation utilities for the ARIES MVP (Phase 2.2 Unsur extraction)."""

from packages.evaluation.unsur_cases import (
    SUPPORTED_PATENT_IDS,
    ExpertElement,
    ExpertReference,
    PatentEvaluationCase,
    assert_allowed_model_input_path,
    extract_bbf_text,
    extract_docx_paragraphs,
    load_expert_reference,
    load_patent_evaluation_case,
)
from packages.evaluation.unsur_comparison import (
    AggregateMetrics,
    ComparisonRow,
    ElementEvidenceReport,
    EvidenceValidationSummary,
    HierarchyEvaluation,
    MetricCounts,
    PatentComparisonResult,
    compare_elements,
    compute_aggregate_metrics,
    normalize_for_match,
    validate_source_evidence,
)

__all__ = [
    "SUPPORTED_PATENT_IDS",
    "AggregateMetrics",
    "ComparisonRow",
    "ElementEvidenceReport",
    "EvidenceValidationSummary",
    "ExpertElement",
    "ExpertReference",
    "HierarchyEvaluation",
    "MetricCounts",
    "PatentComparisonResult",
    "PatentEvaluationCase",
    "assert_allowed_model_input_path",
    "compare_elements",
    "compute_aggregate_metrics",
    "extract_bbf_text",
    "extract_docx_paragraphs",
    "load_expert_reference",
    "load_patent_evaluation_case",
    "normalize_for_match",
    "validate_source_evidence",
]
