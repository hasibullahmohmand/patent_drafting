"""Error propagation analysis (E2E vs Isolated) and Repeated EDD Engine (Phases 6–7)."""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass
from typing import Any, Literal

ERROR_CLASSES: tuple[str, ...] = (
    "root_cause_error",
    "propagated_upstream_error",
    "independent_downstream_error",
    "schema_error",
    "retrieval_error",
    "semantic_extraction_error",
    "unsupported_claim",
    "hallucination",
    "infrastructure_error",
    "judge_uncertainty",
)

ErrorClass = Literal[
    "root_cause_error",
    "propagated_upstream_error",
    "independent_downstream_error",
    "schema_error",
    "retrieval_error",
    "semantic_extraction_error",
    "unsupported_claim",
    "hallucination",
    "infrastructure_error",
    "judge_uncertainty",
]


@dataclass(frozen=True, slots=True)
class QuotaEstimate:
    """Pre-execution API call budget calculation (generator + judge + retries + repairs)."""

    case_count: int
    generator_model_count: int
    repetitions: int
    generator_calls_per_run: int
    judge_calls_per_run: int
    max_retries_per_call: int
    max_repair_calls_per_run: int
    nominal_calls: int
    worst_case_calls_with_retries: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_experiment_api_calls(
    *,
    case_count: int,
    generator_model_count: int,
    repetitions: int,
    generator_calls_per_run: int = 2,
    judge_calls_per_run: int = 2,
    max_retries_per_call: int = 1,
    max_repair_calls_per_run: int = 1,
) -> QuotaEstimate:
    """Calculate nominal and worst-case API calls before launching an experiment."""
    runs = case_count * generator_model_count * repetitions
    nominal_per_run = generator_calls_per_run + judge_calls_per_run
    worst_per_run = nominal_per_run * (1 + max_retries_per_call) + max_repair_calls_per_run
    return QuotaEstimate(
        case_count=case_count,
        generator_model_count=generator_model_count,
        repetitions=repetitions,
        generator_calls_per_run=generator_calls_per_run,
        judge_calls_per_run=judge_calls_per_run,
        max_retries_per_call=max_retries_per_call,
        max_repair_calls_per_run=max_repair_calls_per_run,
        nominal_calls=runs * nominal_per_run,
        worst_case_calls_with_retries=runs * worst_per_run,
    )


@dataclass(frozen=True, slots=True)
class ErrorPropagationRecord:
    """Distinguishes root-cause errors from propagated upstream errors per case & node."""

    case_id: str
    trace_id: str
    span_id: str
    workflow_node: str
    e2e_verdict: Literal["pass", "fail", "uncertain", "blocked"]
    isolated_verdict: Literal["pass", "fail", "uncertain", "blocked", "not_run"]
    error_class: str | None
    upstream_root_cause_node: str | None
    downstream_impacted_nodes: tuple[str, ...] = ()
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_error_propagation(
    *,
    case_id: str,
    trace_id: str,
    ordered_nodes: tuple[str, ...],
    e2e_results: dict[
        str, tuple[str, Literal["pass", "fail", "uncertain", "blocked"], tuple[str, ...]]
    ],
    isolated_results: dict[str, Literal["pass", "fail", "uncertain", "blocked"]] | None = None,
) -> tuple[ErrorPropagationRecord, ...]:
    """Compare E2E vs Isolated node verdicts to separate root-cause vs propagated errors.

    e2e_results maps node -> (span_id, verdict, specific_error_categories).
    isolated_results maps node -> verdict when fed gold/ideal upstream input.
    """
    iso = isolated_results or {}
    first_root_cause: str | None = None
    records: list[ErrorPropagationRecord] = []

    for node in ordered_nodes:
        if node not in e2e_results:
            continue
        span_id, e2e_v, cats = e2e_results[node]
        iso_v = iso.get(node, "not_run")

        err_class: str | None = None
        upstream_cause: str | None = None
        notes = ""

        if e2e_v == "uncertain":
            err_class = "judge_uncertainty"
            notes = "Judge returned uncertain verdict; requires human review."
        elif e2e_v == "blocked":
            err_class = "infrastructure_error"
            notes = "Node execution blocked by external dependency or quota."
        elif e2e_v == "fail":
            if first_root_cause is None:
                first_root_cause = node
                err_class = "root_cause_error"
                notes = f"First failing node in pipeline ({', '.join(cats) or 'failure'})."
            elif iso_v == "pass":
                err_class = "propagated_upstream_error"
                upstream_cause = first_root_cause
                notes = (
                    f"Passed in isolated mode with ideal input; E2E failure propagated "
                    f"from upstream '{first_root_cause}'."
                )
            elif iso_v == "fail":
                err_class = "independent_downstream_error"
                upstream_cause = first_root_cause
                notes = (
                    f"Failed even in isolated mode with ideal input "
                    f"({', '.join(cats) or 'independent failure'})."
                )
            else:
                err_class = "propagated_upstream_error"
                upstream_cause = first_root_cause
                notes = f"Upstream '{first_root_cause}' failed; isolated re-run not executed."

        records.append(
            ErrorPropagationRecord(
                case_id=case_id,
                trace_id=trace_id,
                span_id=span_id,
                workflow_node=node,
                e2e_verdict=e2e_v,
                isolated_verdict=iso_v,
                error_class=err_class,
                upstream_root_cause_node=upstream_cause,
                notes=notes,
            )
        )

    # Populate downstream impact list on root-cause nodes
    impacted_by_root: dict[str, list[str]] = {}
    for rec in records:
        if rec.upstream_root_cause_node and rec.error_class == "propagated_upstream_error":
            impacted_by_root.setdefault(rec.upstream_root_cause_node, []).append(rec.workflow_node)

    final_records: list[ErrorPropagationRecord] = []
    for rec in records:
        impacted = tuple(impacted_by_root.get(rec.workflow_node, ()))
        if impacted:
            final_records.append(
                ErrorPropagationRecord(
                    case_id=rec.case_id,
                    trace_id=rec.trace_id,
                    span_id=rec.span_id,
                    workflow_node=rec.workflow_node,
                    e2e_verdict=rec.e2e_verdict,
                    isolated_verdict=rec.isolated_verdict,
                    error_class=rec.error_class,
                    upstream_root_cause_node=rec.upstream_root_cause_node,
                    downstream_impacted_nodes=impacted,
                    notes=rec.notes,
                )
            )
        else:
            final_records.append(rec)
    return tuple(final_records)


@dataclass(frozen=True, slots=True)
class NodeMetricsSummary:
    """Aggregated per-node metrics across repeated runs with explicit numerators/denominators."""

    workflow_node: str
    model_id: str
    execution_count: int
    evaluated_count: int
    correct_count: int
    incorrect_count: int
    uncertain_count: int
    skipped_or_blocked_count: int
    pass_rate: float | None
    pass_rate_fraction: str
    error_rate: float | None
    error_rate_fraction: str
    root_cause_error_count: int
    propagated_error_count: int
    independent_error_count: int
    downstream_impact_rate: float | None
    mean_latency_ms: float
    p95_latency_ms: float
    total_tokens: int
    repetition_variance: float | None
    estimated_cost_usd: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def aggregate_node_metrics(
    *,
    workflow_node: str,
    model_id: str,
    verdicts: list[Literal["pass", "fail", "uncertain", "blocked"]],
    latencies_ms: list[float],
    tokens: list[int],
    costs_usd: list[float],
    scores_by_repetition: list[float],
    propagation_records: list[ErrorPropagationRecord],
) -> NodeMetricsSummary:
    """Compute transparent per-node metrics without hiding uncertain/blocked outcomes."""
    exec_cnt = len(verdicts)
    correct_cnt = sum(1 for v in verdicts if v == "pass")
    incorrect_cnt = sum(1 for v in verdicts if v == "fail")
    uncertain_cnt = sum(1 for v in verdicts if v == "uncertain")
    blocked_cnt = sum(1 for v in verdicts if v == "blocked")
    eval_cnt = correct_cnt + incorrect_cnt + uncertain_cnt

    pass_rate = round(correct_cnt / eval_cnt, 4) if eval_cnt > 0 else None
    err_rate = round(incorrect_cnt / eval_cnt, 4) if eval_cnt > 0 else None

    root_cnt = sum(1 for r in propagation_records if r.error_class == "root_cause_error")
    prop_cnt = sum(1 for r in propagation_records if r.error_class == "propagated_upstream_error")
    indep_cnt = sum(
        1 for r in propagation_records if r.error_class == "independent_downstream_error"
    )
    impacted_total = sum(len(r.downstream_impacted_nodes) for r in propagation_records)
    downstream_impact_rate = round(impacted_total / root_cnt, 4) if root_cnt > 0 else 0.0

    mean_lat = round(statistics.mean(latencies_ms), 3) if latencies_ms else 0.0
    if latencies_ms:
        sl = sorted(latencies_ms)
        idx = min(len(sl) - 1, max(0, math.ceil(0.95 * len(sl)) - 1))
        p95_lat = round(sl[idx], 3)
    else:
        p95_lat = 0.0

    rep_var = (
        round(statistics.pvariance(scores_by_repetition), 6)
        if len(scores_by_repetition) >= 2
        else 0.0
        if len(scores_by_repetition) == 1
        else None
    )

    return NodeMetricsSummary(
        workflow_node=workflow_node,
        model_id=model_id,
        execution_count=exec_cnt,
        evaluated_count=eval_cnt,
        correct_count=correct_cnt,
        incorrect_count=incorrect_cnt,
        uncertain_count=uncertain_cnt,
        skipped_or_blocked_count=blocked_cnt,
        pass_rate=pass_rate,
        pass_rate_fraction=f"{correct_cnt}/{eval_cnt}",
        error_rate=err_rate,
        error_rate_fraction=f"{incorrect_cnt}/{eval_cnt}",
        root_cause_error_count=root_cnt,
        propagated_error_count=prop_cnt,
        independent_error_count=indep_cnt,
        downstream_impact_rate=downstream_impact_rate,
        mean_latency_ms=mean_lat,
        p95_latency_ms=p95_lat,
        total_tokens=sum(tokens),
        repetition_variance=rep_var,
        estimated_cost_usd=round(sum(costs_usd), 8),
    )


def compare_before_after(
    *,
    before_metrics: tuple[NodeMetricsSummary, ...],
    after_metrics: tuple[NodeMetricsSummary, ...],
) -> tuple[dict[str, Any], ...]:
    """Produce structured EDD RED -> GREEN before/after comparison rows."""
    before_map = {(m.workflow_node, m.model_id): m for m in before_metrics}
    after_map = {(m.workflow_node, m.model_id): m for m in after_metrics}
    keys = sorted(set(before_map) | set(after_map))
    rows: list[dict[str, Any]] = []
    for node, model_id in keys:
        b = before_map.get((node, model_id))
        a = after_map.get((node, model_id))
        b_pass = b.pass_rate if b is not None else None
        a_pass = a.pass_rate if a is not None else None
        delta_pass = (
            round(a_pass - b_pass, 4) if (b_pass is not None and a_pass is not None) else None
        )
        rows.append(
            {
                "workflow_node": node,
                "model_id": model_id,
                "before_pass_rate": b_pass,
                "before_fraction": b.pass_rate_fraction if b else "0/0",
                "after_pass_rate": a_pass,
                "after_fraction": a.pass_rate_fraction if a else "0/0",
                "delta_pass_rate": delta_pass,
                "before_error_count": b.incorrect_count if b else 0,
                "after_error_count": a.incorrect_count if a else 0,
                "before_mean_latency_ms": b.mean_latency_ms if b else None,
                "after_mean_latency_ms": a.mean_latency_ms if a else None,
            }
        )
    return tuple(rows)
