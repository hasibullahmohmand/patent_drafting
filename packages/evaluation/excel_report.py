"""Automated 10-worksheet Excel (.xlsx) experiment reporter with native charts (Phase 9).

Reuses existing openpyxl dependency. Sanitizes all string cells so secrets never leak.
Maintains trace_id / span_id / case_id linkage back to raw local JSONL traces.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Font, PatternFill

from packages.governance.security import sanitize_log_text

REQUIRED_WORKSHEETS: tuple[str, ...] = (
    "Experiment Summary",
    "Traces",
    "Spans",
    "Node Metrics",
    "Error Analysis",
    "Judge Results",
    "Retrieval Results",
    "Ablation Results",
    "Model Comparison",
    "Before After Comparison",
)

_HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
_HEADER_FONT = Font(color="FFFFFF", bold=True)


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _neutralize_formula(text: str) -> str:
    """Prevent spreadsheet formula injection when writing untrusted strings."""
    if text and text[0] in _FORMULA_PREFIXES:
        return "'" + text
    return text


def _safe_cell(val: Any) -> Any:
    if val is None or isinstance(val, (int, float, bool)):
        return val
    if isinstance(val, (list, tuple, dict)):
        import json

        return _neutralize_formula(
            sanitize_log_text(json.dumps(val, ensure_ascii=False))[:32000]
        )
    return _neutralize_formula(sanitize_log_text(str(val))[:32000])


def _write_table(ws, headers: list[str], rows: list[list[Any]]) -> None:
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = _HEADER_FILL
        cell.font = _HEADER_FONT
    for r in rows:
        ws.append([_safe_cell(v) for v in r])
    ws.freeze_panes = "A2"


def generate_experiment_excel_report(
    *,
    output_path: Path,
    experiment_summary: dict[str, Any],
    traces: list[dict[str, Any]],
    spans: list[dict[str, Any]],
    node_metrics: list[dict[str, Any]],
    error_analysis: list[dict[str, Any]],
    judge_results: list[dict[str, Any]],
    retrieval_results: list[dict[str, Any]],
    ablation_results: list[dict[str, Any]],
    model_comparison: list[dict[str, Any]],
    before_after: list[dict[str, Any]],
) -> Path:
    """Create the 10-worksheet XLSX report with charts and trace_id/span_id/case_id links."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()

    # 1. Experiment Summary
    ws_sum = wb.active
    assert ws_sum is not None
    ws_sum.title = "Experiment Summary"
    _write_table(
        ws_sum,
        ["Field", "Value"],
        [[k, v] for k, v in experiment_summary.items()],
    )

    # 2. Traces
    ws_tr = wb.create_sheet("Traces")
    tr_cols = [
        "trace_id",
        "experiment_id",
        "case_id",
        "repetition",
        "evaluation_mode",
        "configuration_fingerprint",
        "start_time",
        "end_time",
        "duration_ms",
        "status",
        "span_count",
        "total_tokens",
        "estimated_cost_usd",
    ]
    _write_table(ws_tr, tr_cols, [[t.get(c) for c in tr_cols] for t in traces])

    # 3. Spans
    ws_sp = wb.create_sheet("Spans")
    sp_cols = [
        "trace_id",
        "span_id",
        "parent_span_id",
        "case_id",
        "experiment_id",
        "repetition",
        "attempt_number",
        "workflow_node",
        "operation",
        "duration_ms",
        "model_id",
        "actual_provider",
        "prompt_version",
        "configuration_fingerprint",
        "input_hash",
        "output_hash",
        "token_usage",
        "status",
        "error_type",
        "sanitized_error_message",
    ]
    _write_table(ws_sp, sp_cols, [[s.get(c) for c in sp_cols] for s in spans])

    # 4. Node Metrics + Chart (Node Error Rates)
    ws_nm = wb.create_sheet("Node Metrics")
    nm_cols = [
        "workflow_node",
        "model_id",
        "execution_count",
        "evaluated_count",
        "correct_count",
        "incorrect_count",
        "uncertain_count",
        "skipped_or_blocked_count",
        "pass_rate",
        "pass_rate_fraction",
        "error_rate",
        "error_rate_fraction",
        "root_cause_error_count",
        "propagated_error_count",
        "independent_error_count",
        "downstream_impact_rate",
        "mean_latency_ms",
        "p95_latency_ms",
        "total_tokens",
        "repetition_variance",
        "estimated_cost_usd",
    ]
    _write_table(ws_nm, nm_cols, [[m.get(c) for c in nm_cols] for m in node_metrics])
    if len(node_metrics) >= 1:
        chart_err = BarChart()
        chart_err.title = "Node Error Rates"
        chart_err.y_axis.title = "Error Rate"
        chart_err.x_axis.title = "Workflow Node"
        data_ref = Reference(ws_nm, min_col=11, min_row=1, max_row=len(node_metrics) + 1)
        cats_ref = Reference(ws_nm, min_col=1, min_row=2, max_row=len(node_metrics) + 1)
        chart_err.add_data(data_ref, titles_from_data=True)
        chart_err.set_categories(cats_ref)
        ws_nm.add_chart(chart_err, "A" + str(len(node_metrics) + 4))

    # 5. Error Analysis
    ws_ea = wb.create_sheet("Error Analysis")
    ea_cols = [
        "case_id",
        "trace_id",
        "span_id",
        "workflow_node",
        "e2e_verdict",
        "isolated_verdict",
        "error_class",
        "upstream_root_cause_node",
        "downstream_impacted_nodes",
        "notes",
    ]
    _write_table(ws_ea, ea_cols, [[e.get(c) for c in ea_cols] for e in error_analysis])

    # 6. Judge Results
    ws_jr = wb.create_sheet("Judge Results")
    jr_cols = [
        "case_id",
        "trace_id",
        "span_id",
        "workflow_node",
        "criterion",
        "score",
        "verdict",
        "rationale",
        "error_types",
        "affected_fields",
        "evidence_references",
        "judge_model_id",
        "judge_rubric_version",
        "is_mock_judge",
        "is_expert_approval",
    ]
    _write_table(ws_jr, jr_cols, [[j.get(c) for c in jr_cols] for j in judge_results])

    # 7. Retrieval Results
    ws_rr = wb.create_sheet("Retrieval Results")
    rr_cols = [
        "experiment_group",
        "evaluation_mode",
        "query_count",
        "k",
        "coverage",
        "mean_latency_ms",
        "p95_latency_ms",
        "recall_at_k",
        "precision_at_k",
        "mrr",
        "ndcg_at_k",
        "notes",
    ]
    _write_table(ws_rr, rr_cols, [[r.get(c) for c in rr_cols] for r in retrieval_results])

    # 8. Ablation Results + Chart
    ws_ab = wb.create_sheet("Ablation Results")
    ab_cols = [
        "experiment_id",
        "ablation_axis",
        "retrieval_method",
        "corpus_representation",
        "corpus_representation_label",
        "query_variation",
        "corpus_source",
        "query_count",
        "coverage",
        "mean_latency_ms",
        "recall_at_5",
        "mrr",
        "ndcg_at_5",
        "top_hit_sample",
        "notes",
    ]
    _write_table(ws_ab, ab_cols, [[a.get(c) for c in ab_cols] for a in ablation_results])
    if len(ablation_results) >= 1:
        chart_ab = BarChart()
        chart_ab.title = "Ablation Recall@5 & MRR"
        chart_ab.y_axis.title = "Score"
        data_ref = Reference(
            ws_ab, min_col=11, max_col=12, min_row=1, max_row=len(ablation_results) + 1
        )
        cats_ref = Reference(ws_ab, min_col=6, min_row=2, max_row=len(ablation_results) + 1)
        chart_ab.add_data(data_ref, titles_from_data=True)
        chart_ab.set_categories(cats_ref)
        ws_ab.add_chart(chart_ab, "A" + str(len(ablation_results) + 4))

    # 9. Model Comparison + Chart
    ws_mc = wb.create_sheet("Model Comparison")
    mc_cols = [
        "provider_key",
        "model_id",
        "locality",
        "is_mock",
        "status",
        "element_f1",
        "relation_f1",
        "evidence_correctness",
        "claim_grounding_rate",
        "specification_consistency_passed",
        "latency_ms",
        "total_tokens",
        "notes",
    ]
    _write_table(ws_mc, mc_cols, [[m.get(c) for c in mc_cols] for m in model_comparison])
    if len(model_comparison) >= 1:
        chart_mc = BarChart()
        chart_mc.title = "Model Comparison — Evidence Correctness"
        chart_mc.y_axis.title = "Score"
        data_ref = Reference(ws_mc, min_col=8, min_row=1, max_row=len(model_comparison) + 1)
        cats_ref = Reference(ws_mc, min_col=2, min_row=2, max_row=len(model_comparison) + 1)
        chart_mc.add_data(data_ref, titles_from_data=True)
        chart_mc.set_categories(cats_ref)
        ws_mc.add_chart(chart_mc, "A" + str(len(model_comparison) + 4))

    # 10. Before After Comparison
    ws_ba = wb.create_sheet("Before After Comparison")
    ba_cols = [
        "workflow_node",
        "model_id",
        "before_pass_rate",
        "before_fraction",
        "after_pass_rate",
        "after_fraction",
        "delta_pass_rate",
        "before_error_count",
        "after_error_count",
        "before_mean_latency_ms",
        "after_mean_latency_ms",
    ]
    _write_table(ws_ba, ba_cols, [[b.get(c) for c in ba_cols] for b in before_after])

    wb.save(output_path)
    return output_path
