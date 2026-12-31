"""Reusable CLI runner and artifact writer for Phase 2.2/2.3 Unsur evaluation.

Usage (requires explicit external-data authorization and OPENAI_API_KEY):
    python -m packages.evaluation.unsur_runner --all --authorize-external-api
    python -m packages.evaluation.unsur_runner --all --multimodal --authorize-external-api
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence
import uuid

from langgraph.checkpoint.memory import InMemorySaver

from packages.domain.unsur import UnsurExtractionResult
from packages.evaluation.unsur_cases import (
    ALL_EVALUATION_PATENT_IDS,
    SUPPORTED_PATENT_IDS,
    PatentEvaluationCase,
    load_dataset_manifest,
    load_patent_evaluation_case,
)
from packages.evaluation.unsur_comparison import (
    AggregateMetrics,
    PatentComparisonResult,
    compare_elements,
    compute_aggregate_metrics,
)
from packages.graphs.unsur_workflow import build_unsur_workflow
from packages.models.llms.base import (
    LLMCallRecord,
    LLMConfig,
    StructuredChatModel,
    create_chat_model,
    load_llm_config,
)
from packages.models.llms.openai_adapter import (
    DEFAULT_OPENAI_MODEL,
    DEFAULT_REASONING_EFFORT,
)
from packages.models.llms.openrouter_adapter import DEFAULT_OPENROUTER_MODEL
from packages.prompts.unsur_extraction import (
    DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION,
    load_unsur_extraction_prompt,
)

EXPECTED_PROMPT_V1_SHA256 = "42f1184dec46e38bba49e94e84619604fa373bc696577d3c510847c6fd0a7c33"
EXPECTED_PROMPT_V2_SHA256 = "213129b7a319e8de7868d63cb3ba8774a3dc169b27283e792be3af2eb424bd10"


@dataclass(frozen=True)
class PatentRunOutcome:
    """Captured baseline/multimodal output and evaluation result for a single patent."""

    patent_id: str
    thread_id: str
    prompt_version: str
    prompt_sha256: str
    invention_analysis: dict[str, Any]
    ai_elements: dict[str, Any]
    expert_elements: dict[str, Any]
    comparison: PatentComparisonResult
    call_records: list[LLMCallRecord]
    input_warnings: list[str]
    image_inventory: list[dict[str, Any]] = field(default_factory=list)
    source_text_hashes: dict[str, str] = field(default_factory=dict)


def compute_prompt_sha256(prompt_version: str) -> str:
    """Compute SHA-256 hash of the loaded Turkish runtime prompt content."""
    spec = load_unsur_extraction_prompt(prompt_version)
    return hashlib.sha256(spec.system_prompt.encode("utf-8")).hexdigest()


def evaluate_patent_case(
    case: PatentEvaluationCase,
    llm: StructuredChatModel,
    *,
    prompt_version: str = DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION,
) -> PatentRunOutcome:
    """Run the LangGraph workflow on one patent and stop at the HITL interrupt."""
    prompt_hash = compute_prompt_sha256(prompt_version)
    records_before = len(getattr(llm, "call_records", []))

    graph = build_unsur_workflow(
        llm,
        prompt_version=prompt_version,
        checkpointer=InMemorySaver(),
    )
    thread_id = f"eval-{case.patent_id}-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    paused_state = graph.invoke(
        {
            "project_id": case.patent_id,
            "source_documents": [doc.model_dump() for doc in case.source_documents],
        },
        config=config,
    )
    if "__interrupt__" not in paused_state:
        raise RuntimeError(
            f"Expected workflow for {case.patent_id} to pause at review_elements interrupt."
        )

    all_records = getattr(llm, "call_records", [])
    patent_records = list(all_records[records_before:])

    raw_analysis = paused_state.get("invention_analysis") or {}
    raw_suggested = paused_state.get("suggested_elements") or {}
    extraction = UnsurExtractionResult.model_validate(raw_suggested)

    comparison = compare_elements(
        case.expert_reference,
        extraction,
        case.source_documents,
    )

    return PatentRunOutcome(
        patent_id=case.patent_id,
        thread_id=thread_id,
        prompt_version=prompt_version,
        prompt_sha256=prompt_hash,
        invention_analysis=raw_analysis,
        ai_elements=extraction.model_dump(),
        expert_elements=case.expert_reference.to_dict(),
        comparison=comparison,
        call_records=patent_records,
        input_warnings=list(case.input_warnings),
        image_inventory=list(case.image_inventory),
        source_text_hashes={
            doc.document_id: hashlib.sha256(doc.text.encode("utf-8")).hexdigest()
            for doc in case.source_documents
        },
    )


def _resolve_unique_run_dir(output_dir: Path, run_name: str) -> Path:
    candidate = output_dir / run_name
    if not candidate.exists():
        return candidate
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return output_dir / f"{run_name}_{stamp}"


def _sum_optional_ints(values: Sequence[int | None]) -> int | None:
    present = [v for v in values if v is not None]
    return sum(present) if present else None


def _sum_optional_floats(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) if present else None


def _render_markdown_report(
    outcomes: Sequence[PatentRunOutcome],
    aggregate: AggregateMetrics,
    *,
    requested_model: str,
    reasoning_effort: str | None,
    prompt_version: str,
    prompt_sha256: str,
    modality: str,
    evaluation_type: str = "baseline_on_known_development_examples",
    include_search_report: bool = False,
    failed_patents: Sequence[dict[str, str]] = (),
) -> str:
    if evaluation_type == "heldout_independent_evaluation":
        scope_note = (
            "> **Evaluation Scope Note:** Independent **held-out evaluation** on previously "
            "unseen patents using frozen Prompt "
            f"`{prompt_version}` (no prompt modifications between cases)."
        )
    else:
        scope_note = (
            "> **Evaluation Scope Note:** These three patents (`P0257`, `P0485`, `P0271`) "
            "were examined during Prompt v1 development. Treat this as a **baseline evaluation "
            "on known development examples**, not an independent held-out test."
        )
    lines: list[str] = [
        f"# Unsur Extraction Evaluation Report ({modality})",
        "",
        scope_note,
        "",
        "## Run Configuration",
        "",
        f"- **Modality:** `{modality}`",
        f"- **Include Search Report (`Araştırma Raporu`):** `{include_search_report}`",
        f"- **Requested Model:** `{requested_model}`",
        f"- **Reasoning Effort:** `{reasoning_effort or 'default'}`",
        f"- **Prompt Version:** `{prompt_version}` (SHA-256: `{prompt_sha256}`)",
        "- **Zero-Denominator Convention:** `0.0` when denominator is `0`",
        "",
        "## Summary Table (Normalized Exact Match)",
        "",
        "| Patent ID | Expert Count | AI Count | TP | FP | FN | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for outcome in outcomes:
        c = outcome.comparison
        m = c.exact_metrics
        lines.append(
            f"| {c.patent_id} | {c.expert_count} | {c.ai_count} | {m.tp} | {m.fp} | {m.fn} | "
            f"{m.precision:.4f} | {m.recall:.4f} | {m.f1:.4f} |"
        )
    lines.extend(
        [
            "",
            f"- **Macro Average:** Precision `{aggregate.macro_precision:.4f}`, "
            f"Recall `{aggregate.macro_recall:.4f}`, F1 `{aggregate.macro_f1:.4f}`",
            f"- **Micro Average:** TP `{aggregate.micro.tp}`, FP `{aggregate.micro.fp}`, "
            f"FN `{aggregate.micro.fn}`, Precision `{aggregate.micro.precision:.4f}`, "
            f"Recall `{aggregate.micro.recall:.4f}`, F1 `{aggregate.micro.f1:.4f}`",
            "",
        ]
    )

    all_records = [rec for out in outcomes for rec in out.call_records]
    total_in = _sum_optional_ints([r.input_tokens for r in all_records])
    total_out = _sum_optional_ints([r.output_tokens for r in all_records])
    total_cached = _sum_optional_ints([r.cached_input_tokens for r in all_records])
    total_reasoning = _sum_optional_ints([r.reasoning_tokens for r in all_records])
    total_cost = _sum_optional_floats([r.estimated_cost_usd for r in all_records])
    total_latency = sum(r.latency_seconds for r in all_records)

    lines.extend(
        [
            "## Model Performance & Estimated Cost",
            "",
            f"- **Total API Calls:** `{len(all_records)}`",
            f"- **Failed Patents:** `{len(failed_patents)}`",
            f"- **Total Latency:** `{total_latency:.2f}s`",
            f"- **Input Tokens:** `{total_in if total_in is not None else 'unavailable'}`",
            f"- **Cached Input Tokens:** `{total_cached if total_cached is not None else 'unavailable'}`",
            f"- **Output Tokens (includes reasoning tokens):** `{total_out if total_out is not None else 'unavailable'}`",
            f"- **Reasoning Tokens:** `{total_reasoning if total_reasoning is not None else 'unavailable'}`",
            f"- **Estimated Cost (USD):** `{f'${total_cost:.6f}' if total_cost is not None else 'unavailable'}`",
            "",
        ]
    )

    for outcome in outcomes:
        c = outcome.comparison
        ev = c.evidence_summary
        he = c.hierarchy_evaluation
        lines.extend(
            [
                f"## {c.patent_id}",
                "",
                f"- **Images Submitted:** {len(outcome.image_inventory)}",
                f"- **Expert Elements:** {c.expert_count} | **AI Elements:** {c.ai_count}",
                f"- **Semantic Match Candidates (unreviewed):** {len(c.semantic_candidates)}",
                f"- **Granularity Differences:** {len(c.granularity_differences)}",
                f"- **Duplicate AI Elements:** {len(c.duplicate_ai_elements)}",
                f"- **Quote Verification Rate:** {ev.quote_verification_rate:.4f} "
                f"({ev.verified_quotes} verified quotes, "
                f"{ev.verified_visual_refs} verified visual refs, "
                f"{ev.invalid_image_refs} invalid image refs, "
                f"{ev.invalid_document_refs} invalid doc refs, "
                f"{ev.potentially_unsupported_elements} potentially unsupported)",
                f"- **AI Hierarchy Valid:** {ev.hierarchy_valid}",
                f"- **Expert Hierarchy Evaluable:** {he.evaluable}"
                + (
                    f" ({he.correct_edges}/{he.evaluated_edges} correct)"
                    if he.evaluable
                    else f" ({he.notes})"
                ),
                "",
                "| Expert Unsur | AI Unsur | Match Status | AI Element Type | Source Evidence Status | Notes |",
                "|---|---|---|---|---|---|",
            ]
        )
        for row in c.rows:
            exp_label = (
                f"({row.expert_ref_number}) {row.expert_name}"
                if row.expert_name and row.expert_ref_number
                else (row.expert_name or "—")
            )
            ai_label = (
                f"({row.ai_element_id}) {row.ai_name}"
                if row.ai_name and row.ai_element_id
                else (row.ai_name or "—")
            )
            safe_notes = row.notes.replace("|", "/")
            lines.append(
                f"| {exp_label} | {ai_label} | {row.match_status} | "
                f"{row.ai_element_type or '—'} | {row.evidence_status} | {safe_notes} |"
            )
        lines.append("")

    return "\n".join(lines)


def write_evaluation_artifacts(
    output_dir: Path | str,
    run_name: str,
    outcomes: Sequence[PatentRunOutcome],
    *,
    requested_model: str,
    reasoning_effort: str | None,
    prompt_version: str,
    multimodal: bool = False,
    include_search_report: bool = False,
    evaluation_type: str = "baseline_on_known_development_examples",
    failed_patents: Sequence[dict[str, str]] = (),
) -> Path:
    """Persist JSON, Markdown, and Excel-friendly UTF-8-SIG CSV artifacts."""
    if not outcomes and not failed_patents:
        raise ValueError("Cannot write evaluation artifacts with zero outcomes.")

    run_dir = _resolve_unique_run_dir(Path(output_dir), run_name)
    run_dir.mkdir(parents=True, exist_ok=False)

    modality = "multimodal" if multimodal else "text_only"
    aggregate = compute_aggregate_metrics([o.comparison for o in outcomes])
    prompt_sha256 = (
        outcomes[0].prompt_sha256 if outcomes else compute_prompt_sha256(prompt_version)
    )
    all_records = [rec for out in outcomes for rec in out.call_records]
    all_images = [img for out in outcomes for img in out.image_inventory]

    if multimodal:
        (run_dir / "image_inventory.json").write_text(
            json.dumps(
                {
                    "total_images": len(all_images),
                    "per_patent_counts": {o.patent_id: len(o.image_inventory) for o in outcomes},
                    "images": all_images,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": run_dir.name,
        "modality": modality,
        "include_search_report": bool(include_search_report),
        "evaluation_type": evaluation_type,
        "requested_model": requested_model,
        "reasoning_effort": reasoning_effort,
        "prompt_version": prompt_version,
        "prompt_sha256": prompt_sha256,
        "patents": [o.patent_id for o in outcomes],
        "failed_patents": list(failed_patents),
        "source_text_hashes": {
            o.patent_id: dict(o.source_text_hashes) for o in outcomes
        },
        "image_counts_per_patent": {o.patent_id: len(o.image_inventory) for o in outcomes},
        "total_images": len(all_images),
        "total_api_calls": len(all_records),
        "multimodal_formatting_note": (
            f"Frozen Prompt {prompt_version} system instructions preserved verbatim. "
            "Added a short schema-formatting note for evidence_modality/image_id/visual_observation "
            "and attached verified pre-drafting images with detail='high'."
            if multimodal
            else None
        ),
        "input_warnings": {o.patent_id: o.input_warnings for o in outcomes},
        "call_records": [
            {"patent_id": o.patent_id, **rec.to_dict()}
            for o in outcomes
            for rec in o.call_records
        ],
    }
    (run_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        "modality": modality,
        "include_search_report": bool(include_search_report),
        "evaluation_type": evaluation_type,
        "failed_patents": list(failed_patents),
        "aggregate": aggregate.to_dict(),
        "per_patent": [o.comparison.to_dict() for o in outcomes],
        "usage_totals": {
            "total_api_calls": len(all_records),
            "total_images": len(all_images),
            "input_tokens": _sum_optional_ints([r.input_tokens for r in all_records]),
            "cached_input_tokens": _sum_optional_ints(
                [r.cached_input_tokens for r in all_records]
            ),
            "output_tokens": _sum_optional_ints([r.output_tokens for r in all_records]),
            "reasoning_tokens": _sum_optional_ints(
                [r.reasoning_tokens for r in all_records]
            ),
            "estimated_cost_usd": _sum_optional_floats(
                [r.estimated_cost_usd for r in all_records]
            ),
            "total_latency_seconds": round(
                sum(r.latency_seconds for r in all_records), 4
            ),
        },
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report_md = _render_markdown_report(
        outcomes,
        aggregate,
        requested_model=requested_model,
        reasoning_effort=reasoning_effort,
        prompt_version=prompt_version,
        prompt_sha256=prompt_sha256,
        modality=modality,
        evaluation_type=evaluation_type,
        include_search_report=include_search_report,
        failed_patents=failed_patents,
    )
    (run_dir / "evaluation_report.md").write_text(report_md, encoding="utf-8")

    csv_path = run_dir / "comparison_review.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "Patent ID",
                "Expert Ref",
                "Expert Unsur",
                "AI Element ID",
                "AI Unsur",
                "Match Status",
                "AI Element Type",
                "Source Evidence Status",
                "Additional Category",
                "Notes",
            ]
        )
        for outcome in outcomes:
            for row in outcome.comparison.rows:
                writer.writerow(
                    [
                        row.patent_id,
                        row.expert_ref_number or "",
                        row.expert_name or "",
                        row.ai_element_id or "",
                        row.ai_name or "",
                        row.match_status,
                        row.ai_element_type or "",
                        row.evidence_status,
                        row.additional_category or "",
                        row.notes,
                    ]
                )

    for outcome in outcomes:
        patent_dir = run_dir / outcome.patent_id
        patent_dir.mkdir(parents=True, exist_ok=True)
        (patent_dir / "invention_analysis.json").write_text(
            json.dumps(outcome.invention_analysis, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (patent_dir / "ai_elements.json").write_text(
            json.dumps(outcome.ai_elements, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (patent_dir / "expert_elements.json").write_text(
            json.dumps(outcome.expert_elements, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (patent_dir / "comparison.json").write_text(
            json.dumps(outcome.comparison.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return run_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 2.2/2.3 Unsur extraction evaluation."
    )
    parser.add_argument(
        "--patent",
        action="append",
        choices=list(ALL_EVALUATION_PATENT_IDS),
        help="Select one or more patent IDs to evaluate.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional frozen held-out dataset manifest JSON defining 'heldout_patents'.",
    )
    parser.add_argument(
        "--evaluation-type",
        default="baseline_on_known_development_examples",
        help="Evaluation label recorded in run_metadata.json and evaluation_report.md.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Evaluate all three baseline development patents (P0257, P0485, P0271).",
    )
    parser.add_argument(
        "--multimodal",
        action="store_true",
        help="Attach verified pre-drafting technical images from BBF and inventor notes.",
    )
    parser.add_argument(
        "--include-search-report",
        action="store_true",
        help="Attach pre-drafting Araştırma Raporu (and P0262 Enes search notes) with cover PII stripped.",
    )
    parser.add_argument("--provider", default=None, help="Override LLM_PROVIDER.")
    parser.add_argument("--model", default=None, help="Override LLM_MODEL.")
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        help="Override LLM_REASONING_EFFORT (default: medium for gpt-6.1-terra).",
    )
    parser.add_argument(
        "--prompt-version",
        default=DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION,
        help="Prompt version to evaluate (default: v1).",
    )
    parser.add_argument(
        "--eval-root",
        type=Path,
        default=Path("data/evaluation"),
        help="Root directory containing local evaluation patent folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluations/unsur_extraction/phase_2_2"),
        help="Parent directory for evaluation artifact runs.",
    )
    parser.add_argument(
        "--run-name",
        default="baseline_v1",
        help="Run subdirectory name (timestamped automatically if it already exists).",
    )
    parser.add_argument(
        "--authorize-external-api",
        action="store_true",
        help=(
            "Explicitly confirm authorization to transmit local TUSAŞ patent "
            "input documents (and images when --multimodal) to the external LLM API."
        ),
    )
    args = parser.parse_args(argv)

    if not args.all and not args.patent and not args.manifest:
        parser.error("Specify --all, --manifest <PATH>, or at least one --patent <ID>.")

    if not args.authorize_external_api:
        print(
            "ABORTED: External API transmission is not authorized.\n"
            "Real TUSAŞ patent documents/images were NOT sent to the configured LLM API.\n"
            "Re-run with --authorize-external-api once the project owner authorizes "
            "external processing and OPENAI_API_KEY (or OPENROUTER_API_KEY) is configured in .env."
        )
        return 2

    if args.prompt_version == "v1":
        actual_sha = compute_prompt_sha256("v1")
        if actual_sha != EXPECTED_PROMPT_V1_SHA256:
            raise RuntimeError(
                f"Prompt v1 SHA-256 mismatch: expected {EXPECTED_PROMPT_V1_SHA256}, got {actual_sha}."
            )
    elif args.prompt_version == "v2":
        actual_sha = compute_prompt_sha256("v2")
        if actual_sha != EXPECTED_PROMPT_V2_SHA256:
            raise RuntimeError(
                f"Prompt v2 SHA-256 mismatch: expected {EXPECTED_PROMPT_V2_SHA256}, got {actual_sha}."
            )

    if args.manifest is not None:
        manifest = load_dataset_manifest(args.manifest)
        selected_ids = [
            str(item["patent_id"] if isinstance(item, dict) else item).strip().upper()
            for item in manifest["heldout_patents"]
        ]
    elif args.all:
        selected_ids = list(SUPPORTED_PATENT_IDS)
    else:
        selected_ids = list(dict.fromkeys(args.patent))
    base_cfg = load_llm_config()
    provider = (args.provider or base_cfg.provider or "openai").strip().lower()
    default_model = (
        DEFAULT_OPENAI_MODEL
        if provider == "openai"
        else (DEFAULT_OPENROUTER_MODEL if provider == "openrouter" else "")
    )
    model = (args.model or base_cfg.model or default_model).strip()
    effort = args.reasoning_effort or base_cfg.reasoning_effort or (
        DEFAULT_REASONING_EFFORT if provider == "openai" and model.startswith(DEFAULT_OPENAI_MODEL) else None
    )

    cfg = LLMConfig(
        provider=provider,
        model=model,
        reasoning_effort=effort,
        base_url=base_cfg.base_url,
        temperature=base_cfg.temperature,
        max_tokens=base_cfg.max_tokens,
        timeout_seconds=base_cfg.timeout_seconds,
        max_retries=base_cfg.max_retries,
        store=base_cfg.store,
        use_responses_api=(False if provider == "openrouter" else base_cfg.use_responses_api),
    )
    llm = create_chat_model(cfg)

    outcomes: list[PatentRunOutcome] = []
    failed_patents: list[dict[str, str]] = []
    for patent_id in selected_ids:
        try:
            case = load_patent_evaluation_case(
                patent_id,
                eval_root=args.eval_root,
                include_images=args.multimodal,
                include_search_report=args.include_search_report,
            )
            outcome = evaluate_patent_case(
                case,
                llm,
                prompt_version=args.prompt_version,
            )
            outcomes.append(outcome)
        except Exception as exc:  # noqa: BLE001 — record failed case explicitly without dropping it
            failed_patents.append(
                {
                    "patent_id": patent_id,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
            )

    run_dir = write_evaluation_artifacts(
        args.output_dir,
        args.run_name,
        outcomes,
        requested_model=cfg.model,
        reasoning_effort=cfg.reasoning_effort,
        prompt_version=args.prompt_version,
        multimodal=args.multimodal,
        include_search_report=args.include_search_report,
        evaluation_type=args.evaluation_type,
        failed_patents=failed_patents,
    )
    print(f"Evaluation artifacts saved to: {run_dir}")
    if failed_patents:
        print(f"WARNING: {len(failed_patents)} patent(s) failed: {[f['patent_id'] for f in failed_patents]}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
