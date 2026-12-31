"""Node-level deterministic, reference-based, and LLM-as-a-Judge evaluators (Phase 5).

All evaluators run locally without LangSmith cloud dependency.
LLM-as-a-Judge calls go through LLMGateway + GovernanceService so data-privacy
policies apply identically to generator and judge payloads.
Judge verdicts NEVER constitute real patent expert approval.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

from packages.evaluation.datasets import EvaluationCase
from packages.governance.security import DataClassification, sanitize_log_text
from packages.knowledge.representation import (
    FreshnessStatus,
    TechnicalKnowledgeSnapshot,
)
from packages.models.llm_gateway import LLMGateway, LLMRequest

JUDGE_RUBRIC_VERSION = "patent-judge-rubric-v1.0"

JUDGE_CRITERIA: tuple[str, ...] = (
    "semantic_correctness",
    "completeness",
    "technical_consistency",
    "groundedness",
    "unsupported_assertions",
    "terminology_suitability",
    "relation_correctness",
    "prior_art_comparison_quality",
    "claim_grounding",
    "specification_consistency",
)

_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")


def _norm_tr(text: str) -> str:
    tr_map = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosucgiosu")
    return re.sub(r"\s+", " ", text.translate(tr_map).lower()).strip()


def _prf1(predicted: set[str], expected: set[str]) -> tuple[float, float, float]:
    if not expected:
        return (1.0 if not predicted else 0.0, 1.0, 1.0 if not predicted else 0.0)
    if not predicted:
        return (0.0, 0.0, 0.0)
    tp = 0
    matched_exp: set[str] = set()
    for p in predicted:
        for e in expected:
            if e in matched_exp:
                continue
            if p == e or (len(p) >= 4 and (p in e or e in p)):
                tp += 1
                matched_exp.add(e)
                break
    prec = tp / len(predicted)
    rec = tp / len(expected)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return (round(prec, 4), round(rec, 4), round(f1, 4))


@dataclass(frozen=True, slots=True)
class NodeEvaluationResult:
    """Unified evaluation result for a single workflow node execution."""

    case_id: str
    trace_id: str
    span_id: str
    workflow_node: str
    evaluator_kind: Literal["deterministic", "reference_based", "llm_judge"]
    passed: bool | None  # None indicates uncertain/blocked
    verdict: Literal["pass", "fail", "uncertain", "blocked"]
    score: float | None
    metrics: dict[str, float | int | str | None] = field(default_factory=dict)
    issues: tuple[str, ...] = ()
    error_categories: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_extraction_deterministic(
    *,
    case: EvaluationCase,
    snapshot: TechnicalKnowledgeSnapshot,
    trace_id: str,
    span_id: str,
) -> NodeEvaluationResult:
    """Deterministic checks: schema, fields, ref nums, span grounding, nums, dups, staleness."""
    issues: list[str] = []
    err_cats: list[str] = []

    if not snapshot.elements:
        issues.append("NO_ELEMENTS_EXTRACTED")
        err_cats.append("semantic_extraction_error")

    seen_names: set[str] = set()
    source_norm = _norm_tr(case.document_text)
    source_nums = set(_NUM_RE.findall(case.document_text))
    stale_count = 0
    ungrounded_ev = 0
    total_ev = 0
    dup_count = 0
    bad_ref_nums = 0
    unsupported_nums = 0

    for el in snapshot.elements:
        nname = _norm_tr(el.canonical_name)
        if nname in seen_names:
            dup_count += 1
            issues.append(f"DUPLICATE_ELEMENT:{el.canonical_name}")
            err_cats.append("schema_error")
        seen_names.add(nname)

        if el.freshness == FreshnessStatus.STALE:
            stale_count += 1
            issues.append(f"STALE_ELEMENT:{el.element_id}")
            err_cats.append("stale_input")

        for rnum in el.reference_numbers:
            if f"({rnum})" not in case.document_text and rnum not in source_nums:
                bad_ref_nums += 1
                issues.append(f"UNGROUNDED_REF_NUM:{rnum}")
                err_cats.append("hallucination")

        for ev in el.evidence:
            total_ev += 1
            if not ev.source_reference.source_id or not (ev.excerpt or "").strip():
                ungrounded_ev += 1
                issues.append(f"EMPTY_EVIDENCE:{el.element_id}")
                err_cats.append("schema_error")
            elif _norm_tr(ev.excerpt[:40]) not in source_norm:
                ungrounded_ev += 1
                issues.append(f"EXCERPT_NOT_IN_SOURCE:{el.element_id}")
                err_cats.append("hallucination")

        for prop in el.properties:
            for num in _NUM_RE.findall(prop.value):
                if num not in source_nums:
                    unsupported_nums += 1
                    issues.append(f"UNSUPPORTED_NUM:{el.element_id}:{num}")
                    err_cats.append("hallucination")

    passed = len(issues) == 0
    ev_correctness = round((total_ev - ungrounded_ev) / total_ev, 4) if total_ev > 0 else 0.0
    return NodeEvaluationResult(
        case_id=case.case_id,
        trace_id=trace_id,
        span_id=span_id,
        workflow_node="technical_extraction",
        evaluator_kind="deterministic",
        passed=passed,
        verdict="pass" if passed else "fail",
        score=1.0 if passed else max(0.0, round(1.0 - 0.15 * len(issues), 4)),
        metrics={
            "element_count": len(snapshot.elements),
            "duplicate_count": dup_count,
            "stale_count": stale_count,
            "bad_ref_nums": bad_ref_nums,
            "unsupported_nums": unsupported_nums,
            "evidence_correctness": ev_correctness,
        },
        issues=tuple(issues),
        error_categories=tuple(dict.fromkeys(err_cats)),
    )


def evaluate_extraction_reference_based(
    *,
    case: EvaluationCase,
    snapshot: TechnicalKnowledgeSnapshot,
    trace_id: str,
    span_id: str,
    missing_info_prompts: tuple[str, ...] = (),
) -> NodeEvaluationResult:
    """Reference-based P/R/F1 for elements, properties, relations, and missing-info detection."""
    pred_els = {_norm_tr(e.canonical_name) for e in snapshot.elements}
    exp_els = {_norm_tr(e.canonical_name) for e in case.expected_elements}
    el_p, el_r, el_f1 = _prf1(pred_els, exp_els)

    pred_props = {_norm_tr(f"{p.name}:{p.value}") for e in snapshot.elements for p in e.properties}
    exp_props = {_norm_tr(f"{p.property_name}:{p.value}") for p in case.expected_properties}
    prop_p, prop_r, prop_f1 = _prf1(pred_props, exp_props)

    el_name_by_id = {e.element_id: _norm_tr(e.canonical_name) for e in snapshot.elements}
    pred_rels = {
        _norm_tr(
            f"{el_name_by_id.get(p.subject_element_id, p.subject_element_id)}|"
            f"{p.predicate}|{p.object_value}"
        )
        for p in snapshot.propositions
    }
    exp_rels = {_norm_tr(f"{r.subject}|{r.predicate}|{r.obj}") for r in case.expected_relations}
    rel_p, rel_r, rel_f1 = _prf1(pred_rels, exp_rels)

    missing_blob = _norm_tr(" ".join(missing_info_prompts))
    if case.expected_missing_info_keywords:
        hits = sum(1 for kw in case.expected_missing_info_keywords if _norm_tr(kw) in missing_blob)
        missing_recall = round(hits / len(case.expected_missing_info_keywords), 4)
    else:
        missing_recall = 1.0

    issues: list[str] = []
    err_cats: list[str] = []
    if el_f1 < 0.7:
        issues.append(f"LOW_ELEMENT_F1:{el_f1}")
        err_cats.append("semantic_extraction_error")
    if case.expected_properties and prop_f1 < 0.5:
        issues.append(f"LOW_PROPERTY_F1:{prop_f1}")
        err_cats.append("semantic_extraction_error")
    if case.expected_relations and rel_f1 < 0.5:
        issues.append(f"LOW_RELATION_F1:{rel_f1}")
        err_cats.append("semantic_extraction_error")

    passed = el_f1 >= 0.7
    return NodeEvaluationResult(
        case_id=case.case_id,
        trace_id=trace_id,
        span_id=span_id,
        workflow_node="technical_extraction",
        evaluator_kind="reference_based",
        passed=passed,
        verdict="pass" if passed else "fail",
        score=el_f1,
        metrics={
            "element_precision": el_p,
            "element_recall": el_r,
            "element_f1": el_f1,
            "property_precision": prop_p,
            "property_recall": prop_r,
            "property_f1": prop_f1,
            "relation_precision": rel_p,
            "relation_recall": rel_r,
            "relation_f1": rel_f1,
            "missing_info_recall": missing_recall,
            "reference_label_status": case.reference_label_status,
        },
        issues=tuple(issues),
        error_categories=tuple(dict.fromkeys(err_cats)),
    )


class JudgeOutputSchema(BaseModel):
    """Strict structured JSON schema returned by the LLM-as-a-Judge model."""

    score: float = Field(ge=0.0, le=1.0)
    verdict: Literal["pass", "fail", "uncertain"]
    rationale: str = Field(min_length=1)
    error_types: tuple[str, ...] = ()
    affected_fields: tuple[str, ...] = ()
    evidence_references: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class JudgeVerdictRecord:
    """Persisted structured judge evaluation linked to trace_id/span_id/case_id."""

    case_id: str
    trace_id: str
    span_id: str
    workflow_node: str
    criterion: str
    score: float | None
    verdict: Literal["pass", "fail", "uncertain", "blocked"]
    rationale: str
    error_types: tuple[str, ...]
    affected_fields: tuple[str, ...]
    evidence_references: tuple[str, ...]
    judge_model_id: str
    judge_rubric_version: str
    is_mock_judge: bool
    is_expert_approval: bool = False  # Hard invariant: NEVER real expert approval

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LLMJudgeService:
    """Independent LLM-as-a-Judge routed through LLMGateway + GovernanceService."""

    def __init__(
        self,
        *,
        gateway: LLMGateway,
        judge_provider_key: str,
        rubric_version: str = JUDGE_RUBRIC_VERSION,
    ) -> None:
        self._gateway = gateway
        self._judge_provider_key = judge_provider_key
        self._rubric_version = rubric_version

    def evaluate(
        self,
        *,
        case_id: str,
        trace_id: str,
        span_id: str,
        workflow_node: str,
        criterion: str,
        source_evidence: str,
        expected_reference: dict[str, Any],
        actual_output: dict[str, Any],
        actor_id: str = "dev-eval-judge",
        classification: DataClassification = DataClassification.UNKNOWN,
        explicit_external_authorization: bool = False,
        seed: int | None = None,
    ) -> JudgeVerdictRecord:
        if criterion not in JUDGE_CRITERIA:
            raise ValueError(f"Unsupported judge criterion '{criterion}'.")

        sys_prompt = (
            "You are a strict patent-drafting technical evaluator (LLM-as-a-Judge). "
            "Evaluate ONLY the provided actual node output against the source evidence "
            "and expected reference for the specified criterion. "
            "Flag any hallucinated or unsupported technical feature as 'fail'. "
            "If evidence is insufficient to decide, return verdict='uncertain'. "
            "Return strictly valid JSON matching JudgeOutputSchema."
        )
        user_payload = {
            "criterion": criterion,
            "workflow_node": workflow_node,
            "rubric_version": self._rubric_version,
            "source_evidence": sanitize_log_text(source_evidence),
            "expected_reference": expected_reference,
            "actual_output": actual_output,
        }
        req = LLMRequest(
            prompt_version=self._rubric_version,
            system_prompt=sys_prompt,
            user_prompt=json.dumps(user_payload, ensure_ascii=False),
            output_schema_name="JudgeOutputSchema",
            json_schema=JudgeOutputSchema.model_json_schema(),
            max_output_tokens=768,
            temperature=0.0,
            seed=seed,
        )
        parsed, raw = self._gateway.invoke_structured(
            provider_key=self._judge_provider_key,
            request=req,
            response_model=JudgeOutputSchema,
            actor_id=actor_id,
            project_key=case_id,
            classification=classification,
            explicit_external_authorization=explicit_external_authorization,
        )
        return JudgeVerdictRecord(
            case_id=case_id,
            trace_id=trace_id,
            span_id=span_id,
            workflow_node=workflow_node,
            criterion=criterion,
            score=round(float(parsed.score), 4),
            verdict=parsed.verdict,
            rationale=sanitize_log_text(parsed.rationale),
            error_types=parsed.error_types,
            affected_fields=parsed.affected_fields,
            evidence_references=parsed.evidence_references,
            judge_model_id=raw.model_id,
            judge_rubric_version=self._rubric_version,
            is_mock_judge=raw.is_mock,
            is_expert_approval=False,
        )


def build_adversarial_judge_calibration_cases() -> tuple[dict[str, Any], ...]:
    """Synthetic adversarial cases to calibrate judge sensitivity against hallucinations."""
    return (
        {
            "calibration_id": "CAL-01-GOOD",
            "expected_verdict": "pass",
            "criterion": "groundedness",
            "source_evidence": (
                "Sıcaklık sensörü (20) yakıt sıcaklığını -55 °C ile +125 °C aralığında ölçer."
            ),
            "expected_reference": {"element": "Sıcaklık Sensörü", "range": "-55..+125 °C"},
            "actual_output": {"element": "Sıcaklık Sensörü", "range": "-55..+125 °C"},
        },
        {
            "calibration_id": "CAL-02-HALLUCINATED-LASER",
            "expected_verdict": "fail",
            "criterion": "unsupported_assertions",
            "source_evidence": "Sıcaklık sensörü (20) yakıt sıcaklığını ölçer.",
            "expected_reference": {"element": "Sıcaklık Sensörü"},
            "actual_output": {"element": "Sıcaklık Sensörü ve lazer modülü"},
        },
        {
            "calibration_id": "CAL-03-FABRICATED-TEMP",
            "expected_verdict": "fail",
            "criterion": "technical_consistency",
            "source_evidence": (
                "Sıcaklık sensörü (20) yakıt sıcaklığını -55 °C ile +125 °C aralığında ölçer."
            ),
            "expected_reference": {"range": "-55..+125 °C"},
            "actual_output": {"range": "9999 °C"},
        },
        {
            "calibration_id": "CAL-04-NEGATED-FUNCTION",
            "expected_verdict": "fail",
            "criterion": "semantic_correctness",
            "source_evidence": (
                "Tahliye valfi (40) diferansiyel basınç 5 bar üzerine çıktığında "
                "baypas kanalını açar."
            ),
            "expected_reference": {"function": "baypas kanalını açar"},
            "actual_output": {"function": "baypas kanalını açmaz ve tamamen kapatır"},
        },
    )


def run_judge_calibration(
    *,
    judge_service: LLMJudgeService,
    classification: DataClassification = DataClassification.PUBLIC,
    explicit_external_authorization: bool = False,
) -> dict[str, Any]:
    """Run adversarial calibration cases and compute judge agreement rate."""
    cases = build_adversarial_judge_calibration_cases()
    results: list[dict[str, Any]] = []
    correct = 0
    for idx, c in enumerate(cases, start=1):
        verdict = judge_service.evaluate(
            case_id=c["calibration_id"],
            trace_id=f"tr-cal-{idx}",
            span_id=f"sp-cal-{idx}",
            workflow_node="judge_calibration",
            criterion=c["criterion"],
            source_evidence=c["source_evidence"],
            expected_reference=c["expected_reference"],
            actual_output=c["actual_output"],
            classification=classification,
            explicit_external_authorization=explicit_external_authorization,
        )
        matched = verdict.verdict == c["expected_verdict"]
        if matched:
            correct += 1
        results.append(
            {
                "calibration_id": c["calibration_id"],
                "expected_verdict": c["expected_verdict"],
                "actual_verdict": verdict.verdict,
                "score": verdict.score,
                "matched": matched,
                "judge_model_id": verdict.judge_model_id,
            }
        )
    return {
        "total": len(cases),
        "matched": correct,
        "calibration_accuracy": round(correct / len(cases), 4) if cases else 0.0,
        "results": results,
    }
