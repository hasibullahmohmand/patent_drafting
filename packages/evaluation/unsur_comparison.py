"""Deterministic comparison, evidence validation, and metrics for Unsur evaluation."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
import re
from typing import Any, Literal, Mapping, Sequence

from packages.domain.unsur import (
    ExtractedElement,
    SourceDocument,
    UnsurExtractionResult,
)
from packages.evaluation.unsur_cases import ExpertElement, ExpertReference
from packages.rag.ingestion.validators import collapse_whitespace, normalize_turkish

MatchStatus = Literal[
    "EXACT_MATCH",
    "SEMANTIC_MATCH_CANDIDATE",
    "CONFIRMED_SEMANTIC_MATCH",
    "GRANULARITY_DIFFERENCE",
    "MISSING_FROM_AI",
    "ADDITIONAL_AI_ELEMENT",
]

EvidenceStatus = Literal[
    "VERIFIED_QUOTE",
    "VERIFIED_QUOTE_REVIEW_SUPPORT",
    "VERIFIED_VISUAL_REF_REVIEW_SUPPORT",
    "UNVERIFIED_QUOTE",
    "INVALID_IMAGE_REF",
    "INVALID_DOCUMENT_REF",
    "MISSING_EVIDENCE",
]

_NON_SEMANTIC_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_MEANINGFUL_TOKEN_RE = re.compile(r"[\w]{3,}", flags=re.UNICODE)
_GENERIC_LOCATION_VALUES = frozenset({"n/a", "na", "none", "unknown", "-", "belirsiz"})


def normalize_for_match(text: str) -> str:
    """Apply Turkish-aware normalization and strip non-semantic punctuation."""
    norm = normalize_turkish(text)
    stripped = _NON_SEMANTIC_PUNCT_RE.sub(" ", norm)
    return collapse_whitespace(stripped)


def _token_set(text: str) -> set[str]:
    return set(_MEANINGFUL_TOKEN_RE.findall(normalize_for_match(text)))


def _stem_prefix(token: str) -> str:
    return token[:5] if len(token) >= 5 else token


def _shared_stem_ratio(a: str, b: str) -> float:
    ta = _token_set(a)
    tb = _token_set(b)
    if not ta or not tb:
        return 0.0
    sa = {_stem_prefix(t) for t in ta}
    sb = {_stem_prefix(t) for t in tb}
    return len(sa & sb) / len(sa | sb)


def _safe_div(numerator: int, denominator: int) -> float:
    """Return 0.0 when denominator is 0 (documented zero-denominator convention)."""
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _compute_metrics(tp: int, fp: int, fn: int) -> MetricCounts:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = (
        0.0
        if (precision + recall) == 0.0
        else (2.0 * precision * recall) / (precision + recall)
    )
    return MetricCounts(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
    )


@dataclass(frozen=True)
class MetricCounts:
    """Precision, Recall, and F1 computed from TP, FP, FN."""

    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


@dataclass(frozen=True)
class ElementEvidenceReport:
    """Evidence validation result for a single AI-generated element."""

    element_id: str
    canonical_name: str
    evidence_status: EvidenceStatus
    total_items: int
    verified_quotes: int
    unverified_quotes: int
    invalid_document_refs: int
    meaningful_location_count: int
    semantic_review_needed: bool
    notes: list[str] = field(default_factory=list)
    visual_items: int = 0
    combined_items: int = 0
    verified_visual_refs: int = 0
    invalid_image_refs: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvidenceValidationSummary:
    """Mechanical quote/image-ref verification + hierarchy check across all AI elements."""

    total_elements: int
    total_evidence_items: int
    verified_quotes: int
    unverified_quotes: int
    invalid_document_refs: int
    missing_evidence_elements: int
    potentially_unsupported_elements: int
    quote_verification_rate: float
    hierarchy_valid: bool
    hierarchy_errors: list[str]
    per_element: list[ElementEvidenceReport]
    visual_evidence_items: int = 0
    combined_evidence_items: int = 0
    verified_visual_refs: int = 0
    invalid_image_refs: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_elements": self.total_elements,
            "total_evidence_items": self.total_evidence_items,
            "verified_quotes": self.verified_quotes,
            "unverified_quotes": self.unverified_quotes,
            "invalid_document_refs": self.invalid_document_refs,
            "visual_evidence_items": self.visual_evidence_items,
            "combined_evidence_items": self.combined_evidence_items,
            "verified_visual_refs": self.verified_visual_refs,
            "invalid_image_refs": self.invalid_image_refs,
            "missing_evidence_elements": self.missing_evidence_elements,
            "potentially_unsupported_elements": self.potentially_unsupported_elements,
            "quote_verification_rate": round(self.quote_verification_rate, 4),
            "hierarchy_valid": self.hierarchy_valid,
            "hierarchy_errors": list(self.hierarchy_errors),
            "per_element": [item.to_dict() for item in self.per_element],
        }


@dataclass(frozen=True)
class HierarchyEvaluation:
    """Comparison of parent-child edges when expert hierarchy is explicitly available."""

    evaluable: bool
    expert_edges: int = 0
    evaluated_edges: int = 0
    correct_edges: int = 0
    accuracy: float | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluable": self.evaluable,
            "expert_edges": self.expert_edges,
            "evaluated_edges": self.evaluated_edges,
            "correct_edges": self.correct_edges,
            "accuracy": None if self.accuracy is None else round(self.accuracy, 4),
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ComparisonRow:
    """Single row for detailed Markdown/CSV review tables."""

    patent_id: str
    expert_ref_number: str | None
    expert_name: str | None
    ai_element_id: str | None
    ai_name: str | None
    match_status: MatchStatus
    ai_element_type: str | None
    evidence_status: str
    additional_category: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PatentComparisonResult:
    """Complete deterministic evaluation output for one patent."""

    patent_id: str
    expert_count: int
    ai_count: int
    exact_metrics: MetricCounts
    adjusted_metrics: MetricCounts | None
    rows: list[ComparisonRow]
    semantic_candidates: list[dict[str, Any]]
    granularity_differences: list[dict[str, Any]]
    duplicate_ai_elements: list[str]
    evidence_summary: EvidenceValidationSummary
    hierarchy_evaluation: HierarchyEvaluation
    zero_denominator_convention: str = "0.0 when denominator is 0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "patent_id": self.patent_id,
            "expert_count": self.expert_count,
            "ai_count": self.ai_count,
            "zero_denominator_convention": self.zero_denominator_convention,
            "exact_metrics": self.exact_metrics.to_dict(),
            "adjusted_metrics": (
                None if self.adjusted_metrics is None else self.adjusted_metrics.to_dict()
            ),
            "semantic_candidate_count": len(self.semantic_candidates),
            "granularity_difference_count": len(self.granularity_differences),
            "duplicate_ai_count": len(self.duplicate_ai_elements),
            "duplicate_ai_elements": list(self.duplicate_ai_elements),
            "semantic_candidates": list(self.semantic_candidates),
            "granularity_differences": list(self.granularity_differences),
            "evidence_summary": self.evidence_summary.to_dict(),
            "hierarchy_evaluation": self.hierarchy_evaluation.to_dict(),
            "rows": [row.to_dict() for row in self.rows],
        }


@dataclass(frozen=True)
class AggregateMetrics:
    """Macro- and micro-averaged exact-match metrics across evaluated patents."""

    patent_count: int
    macro_precision: float
    macro_recall: float
    macro_f1: float
    micro: MetricCounts
    adjusted_macro_f1: float | None = None
    adjusted_micro: MetricCounts | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "patent_count": self.patent_count,
            "macro_precision": round(self.macro_precision, 4),
            "macro_recall": round(self.macro_recall, 4),
            "macro_f1": round(self.macro_f1, 4),
            "micro": self.micro.to_dict(),
            "adjusted_macro_f1": (
                None if self.adjusted_macro_f1 is None else round(self.adjusted_macro_f1, 4)
            ),
            "adjusted_micro": (
                None if self.adjusted_micro is None else self.adjusted_micro.to_dict()
            ),
        }


def _check_hierarchy_integrity(elements: Sequence[ExtractedElement]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    seen: dict[str, ExtractedElement] = {}
    for elem in elements:
        if elem.element_id in seen:
            errors.append(f"Duplicate element_id: {elem.element_id}")
        else:
            seen[elem.element_id] = elem

    for elem in elements:
        parent_id = elem.parent_element_id
        if parent_id is None:
            continue
        if parent_id == elem.element_id:
            errors.append(f"Self-referential parent_element_id on {elem.element_id}")
        elif parent_id not in seen:
            errors.append(f"Missing parent_element_id {parent_id} referenced by {elem.element_id}")

    for elem_id in seen:
        visited: set[str] = set()
        current: str | None = elem_id
        while current is not None and current in seen:
            if current in visited:
                errors.append(f"Cycle detected involving {current}")
                break
            visited.add(current)
            current = seen[current].parent_element_id

    return (len(errors) == 0), errors


def validate_source_evidence(
    extraction: UnsurExtractionResult,
    documents: Sequence[SourceDocument],
) -> EvidenceValidationSummary:
    """Mechanically verify text quotes, visual image refs, locations, and hierarchy."""
    docs_by_id = {doc.document_id: doc for doc in documents}
    norm_doc_texts = {doc.document_id: normalize_for_match(doc.text) for doc in documents}
    doc_image_ids = {
        doc.document_id: {img.image_id for img in doc.images} for doc in documents
    }

    total_items = 0
    total_text_checked = 0
    total_verified_quotes = 0
    total_unverified_quotes = 0
    total_invalid_refs = 0
    total_visual_items = 0
    total_combined_items = 0
    total_verified_visual_refs = 0
    total_invalid_image_refs = 0
    missing_evidence = 0
    potentially_unsupported = 0
    per_element: list[ElementEvidenceReport] = []

    for elem in extraction.elements:
        if not elem.evidence:
            missing_evidence += 1
            potentially_unsupported += 1
            per_element.append(
                ElementEvidenceReport(
                    element_id=elem.element_id,
                    canonical_name=elem.canonical_name,
                    evidence_status="MISSING_EVIDENCE",
                    total_items=0,
                    verified_quotes=0,
                    unverified_quotes=0,
                    invalid_document_refs=0,
                    meaningful_location_count=0,
                    semantic_review_needed=True,
                    notes=["No evidence attached."],
                )
            )
            continue

        elem_verified_quotes = 0
        elem_unverified_quotes = 0
        elem_invalid_ref = 0
        elem_meaningful_loc = 0
        elem_visual_items = 0
        elem_combined_items = 0
        elem_verified_visual = 0
        elem_invalid_img = 0
        elem_notes: list[str] = []
        combined_quote_tokens: set[str] = set()

        for ev in elem.evidence:
            total_items += 1
            loc_norm = normalize_turkish(ev.source_location)
            if loc_norm and loc_norm not in _GENERIC_LOCATION_VALUES:
                elem_meaningful_loc += 1
            else:
                elem_notes.append(f"Uninformative source_location: {ev.source_location!r}")

            doc = docs_by_id.get(ev.document_id)
            if doc is None:
                elem_invalid_ref += 1
                total_invalid_refs += 1
                elem_notes.append(f"Unknown document_id: {ev.document_id!r}")
                continue
            if normalize_turkish(ev.document_type) != normalize_turkish(doc.document_type):
                elem_invalid_ref += 1
                total_invalid_refs += 1
                elem_notes.append(
                    f"Mismatched document_type for {ev.document_id}: "
                    f"got {ev.document_type!r}, expected {doc.document_type!r}"
                )
                continue

            modality = getattr(ev, "evidence_modality", "text")
            if modality == "visual":
                elem_visual_items += 1
                total_visual_items += 1
                if ev.image_id and ev.image_id in doc_image_ids[ev.document_id]:
                    elem_verified_visual += 1
                    total_verified_visual_refs += 1
                else:
                    elem_invalid_img += 1
                    total_invalid_image_refs += 1
                    elem_notes.append(
                        f"Unknown image_id {ev.image_id!r} for document {ev.document_id!r}"
                    )
                continue

            if modality == "combined":
                elem_combined_items += 1
                total_combined_items += 1
                if ev.image_id and ev.image_id in doc_image_ids[ev.document_id]:
                    elem_verified_visual += 1
                    total_verified_visual_refs += 1
                else:
                    elem_invalid_img += 1
                    total_invalid_image_refs += 1
                    elem_notes.append(
                        f"Unknown image_id {ev.image_id!r} for document {ev.document_id!r}"
                    )

            total_text_checked += 1
            quote_norm = normalize_for_match(ev.quote or "")
            if quote_norm and quote_norm in norm_doc_texts[ev.document_id]:
                elem_verified_quotes += 1
                total_verified_quotes += 1
                combined_quote_tokens.update(_token_set(ev.quote or ""))
            else:
                elem_unverified_quotes += 1
                total_unverified_quotes += 1
                elem_notes.append(
                    f"Quote not found mechanically in {ev.document_id}: {(ev.quote or '')[:80]!r}"
                )

        elem_stems = {_stem_prefix(t) for t in _token_set(elem.canonical_name)}
        quote_stems = {_stem_prefix(t) for t in combined_quote_tokens}
        has_stem_overlap = bool(elem_stems & quote_stems)

        semantic_review_needed = False
        if elem_invalid_ref > 0 and elem_verified_quotes == 0 and elem_verified_visual == 0:
            status: EvidenceStatus = "INVALID_DOCUMENT_REF"
            semantic_review_needed = True
            potentially_unsupported += 1
        elif elem_invalid_img > 0 and elem_verified_quotes == 0 and elem_verified_visual == 0:
            status = "INVALID_IMAGE_REF"
            semantic_review_needed = True
            potentially_unsupported += 1
        elif elem_verified_quotes == 0 and elem_verified_visual == 0:
            status = "UNVERIFIED_QUOTE"
            semantic_review_needed = True
            potentially_unsupported += 1
        elif elem_verified_quotes == 0 and elem_verified_visual > 0:
            status = "VERIFIED_VISUAL_REF_REVIEW_SUPPORT"
            semantic_review_needed = True
            elem_notes.append(
                "Image reference exists; semantic visual support requires human review."
            )
        elif (
            not has_stem_overlap
            or elem_unverified_quotes > 0
            or elem_invalid_ref > 0
            or elem_invalid_img > 0
        ):
            status = "VERIFIED_QUOTE_REVIEW_SUPPORT"
            semantic_review_needed = True
            if not has_stem_overlap:
                elem_notes.append(
                    "Quote exists in source, but canonical name terms lack stem overlap; human semantic review required."
                )
        else:
            status = "VERIFIED_QUOTE"

        per_element.append(
            ElementEvidenceReport(
                element_id=elem.element_id,
                canonical_name=elem.canonical_name,
                evidence_status=status,
                total_items=len(elem.evidence),
                verified_quotes=elem_verified_quotes,
                unverified_quotes=elem_unverified_quotes,
                invalid_document_refs=elem_invalid_ref,
                meaningful_location_count=elem_meaningful_loc,
                semantic_review_needed=semantic_review_needed,
                notes=elem_notes,
                visual_items=elem_visual_items,
                combined_items=elem_combined_items,
                verified_visual_refs=elem_verified_visual,
                invalid_image_refs=elem_invalid_img,
            )
        )

    hierarchy_valid, hierarchy_errors = _check_hierarchy_integrity(extraction.elements)
    verification_rate = _safe_div(total_verified_quotes, total_text_checked)

    return EvidenceValidationSummary(
        total_elements=len(extraction.elements),
        total_evidence_items=total_items,
        verified_quotes=total_verified_quotes,
        unverified_quotes=total_unverified_quotes,
        invalid_document_refs=total_invalid_refs,
        missing_evidence_elements=missing_evidence,
        potentially_unsupported_elements=potentially_unsupported,
        quote_verification_rate=verification_rate,
        hierarchy_valid=hierarchy_valid,
        hierarchy_errors=hierarchy_errors,
        per_element=per_element,
        visual_evidence_items=total_visual_items,
        combined_evidence_items=total_combined_items,
        verified_visual_refs=total_verified_visual_refs,
        invalid_image_refs=total_invalid_image_refs,
    )


def _is_granularity_pair(expert_name: str, ai_name: str) -> bool:
    en = normalize_for_match(expert_name)
    an = normalize_for_match(ai_name)
    if not en or not an or en == an:
        return False
    et = en.split()
    at = an.split()
    if len(et) < len(at) and all(tok in at for tok in et):
        return True
    if len(at) < len(et) and all(tok in et for tok in at):
        return True
    return False


def _is_semantic_candidate(expert_name: str, ai_elem: ExtractedElement) -> tuple[bool, str]:
    en = normalize_for_match(expert_name)
    an = normalize_for_match(ai_elem.canonical_name)
    if not en or not an:
        return False, ""

    for term in ai_elem.merged_terms:
        if normalize_for_match(term) == en:
            return True, f"AI merged_terms contains {term!r}"
    for term in ai_elem.alternatives:
        if normalize_for_match(term) == en:
            return True, f"AI alternatives contains {term!r}"

    stem_ratio = _shared_stem_ratio(en, an)
    seq_ratio = SequenceMatcher(None, en, an).ratio()
    if stem_ratio >= 0.5 and seq_ratio >= 0.62:
        return True, f"stem_overlap={stem_ratio:.2f}, char_sim={seq_ratio:.2f}"
    if seq_ratio >= 0.78:
        return True, f"char_sim={seq_ratio:.2f}"
    return False, ""


def _evaluate_hierarchy(
    expert_ref: ExpertReference,
    extraction: UnsurExtractionResult,
    matched_expert_to_ai: Mapping[int, int],
) -> HierarchyEvaluation:
    if not expert_ref.has_explicit_hierarchy:
        return HierarchyEvaluation(
            evaluable=False,
            notes="Expert reference does not contain explicit parent-child hierarchy annotations.",
        )

    exp_ref_to_idx = {
        elem.reference_number: idx
        for idx, elem in enumerate(expert_ref.elements)
        if elem.reference_number
    }
    ai_id_to_idx = {elem.element_id: idx for idx, elem in enumerate(extraction.elements)}
    ai_idx_to_exp_idx = {ai_idx: exp_idx for exp_idx, ai_idx in matched_expert_to_ai.items()}

    expert_edges = 0
    evaluated_edges = 0
    correct_edges = 0

    for exp_idx, exp_elem in enumerate(expert_ref.elements):
        parent_ref = exp_elem.parent_reference_number
        if not parent_ref or parent_ref not in exp_ref_to_idx:
            continue
        expert_edges += 1
        parent_exp_idx = exp_ref_to_idx[parent_ref]
        if exp_idx not in matched_expert_to_ai or parent_exp_idx not in matched_expert_to_ai:
            continue
        evaluated_edges += 1
        ai_idx = matched_expert_to_ai[exp_idx]
        ai_parent_id = extraction.elements[ai_idx].parent_element_id
        if ai_parent_id and ai_parent_id in ai_id_to_idx:
            ai_parent_idx = ai_id_to_idx[ai_parent_id]
            if ai_idx_to_exp_idx.get(ai_parent_idx) == parent_exp_idx:
                correct_edges += 1

    accuracy = _safe_div(correct_edges, evaluated_edges) if evaluated_edges > 0 else None
    return HierarchyEvaluation(
        evaluable=True,
        expert_edges=expert_edges,
        evaluated_edges=evaluated_edges,
        correct_edges=correct_edges,
        accuracy=accuracy,
        notes=(
            f"Evaluated {evaluated_edges}/{expert_edges} explicit expert parent-child edges "
            "whose endpoints were both matched."
        ),
    )


def compare_elements(
    expert_ref: ExpertReference,
    extraction: UnsurExtractionResult,
    documents: Sequence[SourceDocument],
    *,
    confirmed_semantic_pairs: Mapping[str, str] | None = None,
) -> PatentComparisonResult:
    """Compare AI-generated elements against an independent expert reference."""
    evidence_summary = validate_source_evidence(extraction, documents)
    ev_by_id = {report.element_id: report for report in evidence_summary.per_element}

    ai_name_counts: Counter[str] = Counter(
        normalize_for_match(elem.canonical_name) for elem in extraction.elements
    )
    duplicate_ai_ids: list[str] = []
    seen_ai_norms: set[str] = set()
    for elem in extraction.elements:
        norm = normalize_for_match(elem.canonical_name)
        if norm in seen_ai_norms:
            duplicate_ai_ids.append(elem.element_id)
        else:
            seen_ai_norms.add(norm)
    dup_ai_set = set(duplicate_ai_ids)

    matched_exp: set[int] = set()
    matched_ai: set[int] = set()
    exact_exp_to_ai: dict[int, int] = {}
    rows: list[ComparisonRow] = []

    ai_indices_by_norm: dict[str, list[int]] = {}
    for ai_idx, ai_elem in enumerate(extraction.elements):
        norm = normalize_for_match(ai_elem.canonical_name)
        ai_indices_by_norm.setdefault(norm, []).append(ai_idx)

    for exp_idx, exp_elem in enumerate(expert_ref.elements):
        enorm = normalize_for_match(exp_elem.name)
        candidates = [idx for idx in ai_indices_by_norm.get(enorm, []) if idx not in matched_ai]
        if candidates:
            ai_idx = candidates[0]
            ai_elem = extraction.elements[ai_idx]
            matched_exp.add(exp_idx)
            matched_ai.add(ai_idx)
            exact_exp_to_ai[exp_idx] = ai_idx
            ev_report = ev_by_id[ai_elem.element_id]
            notes = "Normalized exact match."
            if ai_name_counts[enorm] > 1:
                notes += " Duplicate AI element(s) with same normalized name exist."
            rows.append(
                ComparisonRow(
                    patent_id=expert_ref.patent_id,
                    expert_ref_number=exp_elem.reference_number,
                    expert_name=exp_elem.name,
                    ai_element_id=ai_elem.element_id,
                    ai_name=ai_elem.canonical_name,
                    match_status="EXACT_MATCH",
                    ai_element_type=ai_elem.element_type,
                    evidence_status=ev_report.evidence_status,
                    notes=notes,
                )
            )

    exact_tp = len(exact_exp_to_ai)
    exact_fp = len(extraction.elements) - exact_tp
    exact_fn = len(expert_ref.elements) - exact_tp
    exact_metrics = _compute_metrics(exact_tp, exact_fp, exact_fn)

    confirmed_exp_to_ai: dict[int, int] = dict(exact_exp_to_ai)
    if confirmed_semantic_pairs:
        norm_confirmed = {
            normalize_for_match(exp_name): normalize_for_match(ai_name)
            for exp_name, ai_name in confirmed_semantic_pairs.items()
        }
        for exp_idx, exp_elem in enumerate(expert_ref.elements):
            if exp_idx in matched_exp:
                continue
            target_ai_norm = norm_confirmed.get(normalize_for_match(exp_elem.name))
            if not target_ai_norm:
                continue
            candidates = [
                idx for idx in ai_indices_by_norm.get(target_ai_norm, []) if idx not in matched_ai
            ]
            if not candidates:
                continue
            ai_idx = candidates[0]
            ai_elem = extraction.elements[ai_idx]
            matched_exp.add(exp_idx)
            matched_ai.add(ai_idx)
            confirmed_exp_to_ai[exp_idx] = ai_idx
            ev_report = ev_by_id[ai_elem.element_id]
            rows.append(
                ComparisonRow(
                    patent_id=expert_ref.patent_id,
                    expert_ref_number=exp_elem.reference_number,
                    expert_name=exp_elem.name,
                    ai_element_id=ai_elem.element_id,
                    ai_name=ai_elem.canonical_name,
                    match_status="CONFIRMED_SEMANTIC_MATCH",
                    ai_element_type=ai_elem.element_type,
                    evidence_status=ev_report.evidence_status,
                    notes="Explicitly human-confirmed semantic match (counted only in adjusted metrics).",
                )
            )

    adjusted_metrics: MetricCounts | None = None
    if confirmed_semantic_pairs:
        adj_tp = len(confirmed_exp_to_ai)
        adj_fp = len(extraction.elements) - adj_tp
        adj_fn = len(expert_ref.elements) - adj_tp
        adjusted_metrics = _compute_metrics(adj_tp, adj_fp, adj_fn)

    granularity_differences: list[dict[str, Any]] = []
    gran_exp: set[int] = set()
    gran_ai: set[int] = set()
    for exp_idx, exp_elem in enumerate(expert_ref.elements):
        if exp_idx in matched_exp:
            continue
        for ai_idx, ai_elem in enumerate(extraction.elements):
            if ai_idx in matched_ai or ai_idx in gran_ai:
                continue
            if _is_granularity_pair(exp_elem.name, ai_elem.canonical_name):
                granularity_differences.append(
                    {
                        "expert_reference_number": exp_elem.reference_number,
                        "expert_name": exp_elem.name,
                        "ai_element_id": ai_elem.element_id,
                        "ai_name": ai_elem.canonical_name,
                        "ai_parent_element_id": ai_elem.parent_element_id,
                    }
                )
                gran_exp.add(exp_idx)
                gran_ai.add(ai_idx)
                ev_report = ev_by_id[ai_elem.element_id]
                rows.append(
                    ComparisonRow(
                        patent_id=expert_ref.patent_id,
                        expert_ref_number=exp_elem.reference_number,
                        expert_name=exp_elem.name,
                        ai_element_id=ai_elem.element_id,
                        ai_name=ai_elem.canonical_name,
                        match_status="GRANULARITY_DIFFERENCE",
                        ai_element_type=ai_elem.element_type,
                        evidence_status=ev_report.evidence_status,
                        additional_category="granularity_difference",
                        notes="Different decomposition granularity; requires human review (not counted as exact TP).",
                    )
                )
                break

    semantic_candidates: list[dict[str, Any]] = []
    cand_exp: set[int] = set()
    cand_ai: set[int] = set()
    for exp_idx, exp_elem in enumerate(expert_ref.elements):
        if exp_idx in matched_exp or exp_idx in gran_exp:
            continue
        for ai_idx, ai_elem in enumerate(extraction.elements):
            if ai_idx in matched_ai or ai_idx in gran_ai or ai_idx in cand_ai:
                continue
            is_cand, reason = _is_semantic_candidate(exp_elem.name, ai_elem)
            if is_cand:
                semantic_candidates.append(
                    {
                        "expert_reference_number": exp_elem.reference_number,
                        "expert_name": exp_elem.name,
                        "ai_element_id": ai_elem.element_id,
                        "ai_name": ai_elem.canonical_name,
                        "reason": reason,
                    }
                )
                cand_exp.add(exp_idx)
                cand_ai.add(ai_idx)
                ev_report = ev_by_id[ai_elem.element_id]
                rows.append(
                    ComparisonRow(
                        patent_id=expert_ref.patent_id,
                        expert_ref_number=exp_elem.reference_number,
                        expert_name=exp_elem.name,
                        ai_element_id=ai_elem.element_id,
                        ai_name=ai_elem.canonical_name,
                        match_status="SEMANTIC_MATCH_CANDIDATE",
                        ai_element_type=ai_elem.element_type,
                        evidence_status=ev_report.evidence_status,
                        notes=f"Candidate for human confirmation ({reason}); NOT counted as exact TP.",
                    )
                )
                break

    for exp_idx, exp_elem in enumerate(expert_ref.elements):
        if exp_idx in matched_exp or exp_idx in gran_exp or exp_idx in cand_exp:
            continue
        rows.append(
            ComparisonRow(
                patent_id=expert_ref.patent_id,
                expert_ref_number=exp_elem.reference_number,
                expert_name=exp_elem.name,
                ai_element_id=None,
                ai_name=None,
                match_status="MISSING_FROM_AI",
                ai_element_type=None,
                evidence_status="N/A",
                notes="Expert element not matched by AI output; review whether supported in input documents.",
            )
        )

    for ai_idx, ai_elem in enumerate(extraction.elements):
        if ai_idx in matched_ai or ai_idx in gran_ai or ai_idx in cand_ai:
            continue
        ev_report = ev_by_id[ai_elem.element_id]
        if ai_elem.element_id in dup_ai_set:
            add_category = "duplicate"
            note = "Duplicate normalized canonical name within AI output."
        elif ev_report.evidence_status in {
            "UNVERIFIED_QUOTE",
            "INVALID_IMAGE_REF",
            "INVALID_DOCUMENT_REF",
            "MISSING_EVIDENCE",
        }:
            add_category = "potentially_unsupported"
            note = "No verified source quote or image reference found; review for hallucination or paraphrase."
        else:
            add_category = "source_supported"
            note = "Present in source documents/images but absent from expert reference; review necessity/granularity."
        if ev_report.semantic_review_needed and add_category == "source_supported":
            note += " Flagged for semantic support review."
        rows.append(
            ComparisonRow(
                patent_id=expert_ref.patent_id,
                expert_ref_number=None,
                expert_name=None,
                ai_element_id=ai_elem.element_id,
                ai_name=ai_elem.canonical_name,
                match_status="ADDITIONAL_AI_ELEMENT",
                ai_element_type=ai_elem.element_type,
                evidence_status=ev_report.evidence_status,
                additional_category=add_category,
                notes=note,
            )
        )

    hierarchy_eval = _evaluate_hierarchy(expert_ref, extraction, exact_exp_to_ai)

    return PatentComparisonResult(
        patent_id=expert_ref.patent_id,
        expert_count=len(expert_ref.elements),
        ai_count=len(extraction.elements),
        exact_metrics=exact_metrics,
        adjusted_metrics=adjusted_metrics,
        rows=rows,
        semantic_candidates=semantic_candidates,
        granularity_differences=granularity_differences,
        duplicate_ai_elements=duplicate_ai_ids,
        evidence_summary=evidence_summary,
        hierarchy_evaluation=hierarchy_eval,
    )


def compute_aggregate_metrics(results: Sequence[PatentComparisonResult]) -> AggregateMetrics:
    """Compute macro- and micro-averaged exact-match (and optional adjusted) metrics."""
    if not results:
        empty = MetricCounts(tp=0, fp=0, fn=0, precision=0.0, recall=0.0, f1=0.0)
        return AggregateMetrics(
            patent_count=0,
            macro_precision=0.0,
            macro_recall=0.0,
            macro_f1=0.0,
            micro=empty,
        )

    n = len(results)
    macro_p = sum(r.exact_metrics.precision for r in results) / n
    macro_r = sum(r.exact_metrics.recall for r in results) / n
    macro_f1 = sum(r.exact_metrics.f1 for r in results) / n
    micro = _compute_metrics(
        sum(r.exact_metrics.tp for r in results),
        sum(r.exact_metrics.fp for r in results),
        sum(r.exact_metrics.fn for r in results),
    )

    adjusted_macro_f1: float | None = None
    adjusted_micro: MetricCounts | None = None
    if any(r.adjusted_metrics is not None for r in results):
        adj_list = [r.adjusted_metrics or r.exact_metrics for r in results]
        adjusted_macro_f1 = sum(m.f1 for m in adj_list) / n
        adjusted_micro = _compute_metrics(
            sum(m.tp for m in adj_list),
            sum(m.fp for m in adj_list),
            sum(m.fn for m in adj_list),
        )

    return AggregateMetrics(
        patent_count=n,
        macro_precision=macro_p,
        macro_recall=macro_r,
        macro_f1=macro_f1,
        micro=micro,
        adjusted_macro_f1=adjusted_macro_f1,
        adjusted_micro=adjusted_micro,
    )
