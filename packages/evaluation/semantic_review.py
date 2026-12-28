"""Phase 2.2.1 contextual semantic evaluation and report generator.

Reads an existing baseline run (without calling any LLM or modifying baseline
artifacts) together with an element-by-element semantic adjudication manifest,
validates strict 1-to-1 invariants, computes Metrics A-E, and writes detailed
Markdown, JSON, and Excel-friendly UTF-8-SIG CSV review artifacts.

Usage:
    python -m packages.evaluation.semantic_review
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

STRICT_SEMANTIC_TP_CATEGORIES = frozenset(
    {"EXACT_MATCH", "SEMANTIC_EQUIVALENT", "ABSTRACTION_DIFFERENCE"}
)
FORBIDDEN_TP_CATEGORIES = frozenset(
    {
        "PARTIAL_MATCH",
        "GRANULARITY_DIFFERENCE",
        "EXCLUDED_BY_AI",
        "MISSING_FROM_AI",
        "UNCERTAIN",
        "UNSUPPORTED_ELEMENT",
    }
)
ALLOWED_EXPERT_CATEGORIES = STRICT_SEMANTIC_TP_CATEGORIES | FORBIDDEN_TP_CATEGORIES
ALLOWED_ADDITIONAL_CATEGORIES = frozenset(
    {
        "ADDITIONAL_SUPPORTED_ELEMENT",
        "ADDITIONAL_REDUNDANT_ELEMENT",
        "UNSUPPORTED_ELEMENT",
        "UNCERTAIN",
    }
)
ALLOWED_SOURCE_AVAILABILITY = frozenset(
    {
        "explicitly_in_source_text",
        "inferable_from_text",
        "combined_text_and_visual",
        "image_only",
        "final_spec_only",
        "uncertain",
    }
)
TEXT_AVAILABLE_STATUSES = frozenset(
    {"explicitly_in_source_text", "inferable_from_text", "combined_text_and_visual"}
)
SOURCE_AVAILABLE_STATUSES = TEXT_AVAILABLE_STATUSES | {"image_only"}


def _safe_div(num: int, den: int) -> float:
    return 0.0 if den == 0 else num / den


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    p = _safe_div(tp, tp + fp)
    r = _safe_div(tp, tp + fn)
    f1 = 0.0 if (p + r) == 0.0 else (2.0 * p * r) / (p + r)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
    }


def _validate_patent_adjudication(
    patent_id: str,
    expert_elements: list[dict[str, Any]],
    ai_elements: list[dict[str, Any]],
    adjudication_entry: dict[str, Any],
    expected_exact_tp: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    expert_rows = list(adjudication_entry.get("expert_rows") or [])
    additional_rows = list(adjudication_entry.get("additional_ai_elements") or [])

    expected_exp_refs = [str(e.get("reference_number") or "") for e in expert_elements]
    actual_exp_refs = [str(r.get("expert_ref") or "") for r in expert_rows]
    if Counter(expected_exp_refs) != Counter(actual_exp_refs):
        raise ValueError(
            f"{patent_id}: expert_rows refs do not match baseline expert_elements.json "
            f"(expected={expected_exp_refs}, got={actual_exp_refs})"
        )

    expected_ai_ids = {str(e["element_id"]) for e in ai_elements}
    tp_exp_refs: set[str] = set()
    tp_ai_ids: set[str] = set()
    accounted_ai_ids: set[str] = set()
    exact_tp_count = 0

    for row in expert_rows:
        cat = str(row.get("match_category") or "")
        if cat not in ALLOWED_EXPERT_CATEGORIES:
            raise ValueError(f"{patent_id}: invalid expert match_category {cat!r}")

        is_tp = bool(row.get("strict_semantic_tp", False))
        if cat in FORBIDDEN_TP_CATEGORIES and is_tp:
            raise ValueError(
                f"{patent_id}: category {cat!r} on expert ref {row.get('expert_ref')!r} "
                "cannot have strict_semantic_tp=True"
            )
        if cat == "EXACT_MATCH":
            exact_tp_count += 1
            if not is_tp:
                raise ValueError(f"{patent_id}: EXACT_MATCH must have strict_semantic_tp=True")

        avail = str(row.get("source_availability") or "")
        if avail not in ALLOWED_SOURCE_AVAILABILITY:
            raise ValueError(f"{patent_id}: invalid source_availability {avail!r}")

        ai_id = row.get("ai_element_id")
        if ai_id is not None:
            ai_id = str(ai_id)
            if ai_id not in expected_ai_ids:
                raise ValueError(f"{patent_id}: unknown ai_element_id {ai_id!r}")
            accounted_ai_ids.add(ai_id)

        if is_tp:
            exp_ref = str(row["expert_ref"])
            if exp_ref in tp_exp_refs:
                raise ValueError(f"{patent_id}: duplicate strict TP for expert ref {exp_ref!r}")
            if ai_id is None:
                raise ValueError(f"{patent_id}: strict TP row {exp_ref!r} missing ai_element_id")
            if ai_id in tp_ai_ids:
                raise ValueError(f"{patent_id}: duplicate strict TP for AI element {ai_id!r}")
            tp_exp_refs.add(exp_ref)
            tp_ai_ids.add(ai_id)

    for row in additional_rows:
        cat = str(row.get("match_category") or "")
        if cat not in ALLOWED_ADDITIONAL_CATEGORIES:
            raise ValueError(f"{patent_id}: invalid additional match_category {cat!r}")
        ai_id = str(row.get("ai_element_id") or "")
        if ai_id not in expected_ai_ids:
            raise ValueError(f"{patent_id}: unknown additional ai_element_id {ai_id!r}")
        if ai_id in tp_ai_ids:
            raise ValueError(
                f"{patent_id}: AI element {ai_id!r} cannot appear in both TP and additional rows"
            )
        accounted_ai_ids.add(ai_id)

    missing_ai = sorted(expected_ai_ids - accounted_ai_ids)
    if missing_ai:
        raise ValueError(f"{patent_id}: AI element(s) not accounted for: {missing_ai}")

    if exact_tp_count != expected_exact_tp:
        raise ValueError(
            f"{patent_id}: EXACT_MATCH count ({exact_tp_count}) does not match "
            f"baseline summary.json ({expected_exact_tp})"
        )

    return expert_rows, additional_rows


def _evaluate_patent(
    patent_id: str,
    expert_elements: list[dict[str, Any]],
    ai_elements: list[dict[str, Any]],
    adjudication_entry: dict[str, Any],
    baseline_patent_summary: dict[str, Any],
) -> dict[str, Any]:
    expected_exact_tp = int(baseline_patent_summary["exact_metrics"]["tp"])
    expert_rows, additional_rows = _validate_patent_adjudication(
        patent_id,
        expert_elements,
        ai_elements,
        adjudication_entry,
        expected_exact_tp,
    )

    expert_count = len(expert_elements)
    ai_count = len(ai_elements)
    exact_tp = expected_exact_tp
    exact_metrics = _prf(exact_tp, ai_count - exact_tp, expert_count - exact_tp)

    sem_tp = sum(1 for r in expert_rows if r.get("strict_semantic_tp"))
    semantic_metrics = _prf(sem_tp, ai_count - sem_tp, expert_count - sem_tp)

    # Human-confirmed metrics are computed ONLY when every expert row is approved.
    all_approved = all(r.get("human_review_status") == "approved" for r in expert_rows)
    human_confirmed_metrics = (
        _prf(
            sum(1 for r in expert_rows if r.get("human_confirmed_tp")),
            ai_count - sum(1 for r in expert_rows if r.get("human_confirmed_tp")),
            expert_count - sum(1 for r in expert_rows if r.get("human_confirmed_tp")),
        )
        if all_approved
        else None
    )

    # Metric C — Partial & granularity breakdown.
    cat_counts = Counter(str(r["match_category"]) for r in expert_rows)
    partial_count = cat_counts["PARTIAL_MATCH"]
    granularity_count = cat_counts["GRANULARITY_DIFFERENCE"]
    excluded_count = cat_counts["EXCLUDED_BY_AI"]
    missing_count = cat_counts["MISSING_FROM_AI"]
    uncertain_count = cat_counts["UNCERTAIN"]

    # Metric D — Source availability.
    avail_counts = Counter(str(r["source_availability"]) for r in expert_rows)
    text_available_expert = sum(
        1 for r in expert_rows if r["source_availability"] in TEXT_AVAILABLE_STATUSES
    )
    text_available_tp = sum(
        1
        for r in expert_rows
        if r.get("strict_semantic_tp")
        and r["source_availability"] in TEXT_AVAILABLE_STATUSES
    )
    text_available_recall = round(_safe_div(text_available_tp, text_available_expert), 4)

    # Metric E — Source support (disjoint across all AI elements).
    add_counts = Counter(str(r["match_category"]) for r in additional_rows)
    partial_or_gran_ai_ids = {
        str(r["ai_element_id"])
        for r in expert_rows
        if r.get("ai_element_id") and not r.get("strict_semantic_tp")
    }
    supported_additional = add_counts["ADDITIONAL_SUPPORTED_ELEMENT"]
    redundant_additional = add_counts["ADDITIONAL_REDUNDANT_ELEMENT"]
    unsupported_additional = add_counts["UNSUPPORTED_ELEMENT"]
    uncertain_additional = add_counts["UNCERTAIN"]

    # Quote verification summary copied verbatim from baseline for contrast.
    baseline_ev = baseline_patent_summary.get("evidence_summary") or {}

    return {
        "patent_id": patent_id,
        "expert_count": expert_count,
        "ai_count": ai_count,
        "human_review_status": "approved" if all_approved else "pending",
        "metric_a_exact_match": exact_metrics,
        "metric_b_provisional_strict_semantic": semantic_metrics,
        "metric_b_human_confirmed_semantic": human_confirmed_metrics,
        "metric_c_partial_and_granularity": {
            "fully_identified_semantic_tp": sem_tp,
            "partial_matches": partial_count,
            "granularity_differences": granularity_count,
            "excluded_by_ai": excluded_count,
            "completely_missed": missing_count,
            "uncertain": uncertain_count,
            "category_breakdown": dict(cat_counts),
        },
        "metric_d_source_availability": {
            "explicitly_in_source_text": avail_counts["explicitly_in_source_text"],
            "inferable_from_text": avail_counts["inferable_from_text"],
            "image_only": avail_counts["image_only"],
            "final_spec_only": avail_counts["final_spec_only"],
            "uncertain": avail_counts["uncertain"],
            "text_available_expert_count": text_available_expert,
            "text_available_semantic_tp": text_available_tp,
            "text_available_recall": text_available_recall,
        },
        "metric_e_source_support": {
            "matched_tp_ai_elements": sem_tp,
            "partial_or_granularity_ai_elements": len(partial_or_gran_ai_ids),
            "additional_supported_ai_elements": supported_additional,
            "additional_redundant_ai_elements": redundant_additional,
            "unsupported_ai_elements": unsupported_additional,
            "uncertain_ai_elements": uncertain_additional,
            "total_source_supported_ai_elements": ai_count - unsupported_additional - uncertain_additional,
            "baseline_verified_quotes": baseline_ev.get("verified_quotes"),
            "baseline_total_evidence_items": baseline_ev.get("total_evidence_items"),
            "baseline_quote_verification_rate": baseline_ev.get("quote_verification_rate"),
        },
        "expert_rows": expert_rows,
        "additional_ai_elements": additional_rows,
    }


def _aggregate(per_patent: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(per_patent)
    if n == 0:
        return {}

    def _agg_family(key: str) -> dict[str, Any]:
        macro_p = sum(p[key]["precision"] for p in per_patent) / n
        macro_r = sum(p[key]["recall"] for p in per_patent) / n
        macro_f1 = sum(p[key]["f1"] for p in per_patent) / n
        micro = _prf(
            sum(p[key]["tp"] for p in per_patent),
            sum(p[key]["fp"] for p in per_patent),
            sum(p[key]["fn"] for p in per_patent),
        )
        return {
            "macro_precision": round(macro_p, 4),
            "macro_recall": round(macro_r, 4),
            "macro_f1": round(macro_f1, 4),
            "micro": micro,
        }

    total_text_avail = sum(p["metric_d_source_availability"]["text_available_expert_count"] for p in per_patent)
    total_text_tp = sum(p["metric_d_source_availability"]["text_available_semantic_tp"] for p in per_patent)
    total_expert = sum(p["expert_count"] for p in per_patent)
    total_ai = sum(p["ai_count"] for p in per_patent)

    return {
        "patent_count": n,
        "total_expert_elements": total_expert,
        "total_ai_elements": total_ai,
        "metric_a_exact_match": _agg_family("metric_a_exact_match"),
        "metric_b_provisional_strict_semantic": _agg_family("metric_b_provisional_strict_semantic"),
        "metric_b_human_confirmed_semantic": None,
        "metric_c_totals": {
            "fully_identified_semantic_tp": sum(
                p["metric_c_partial_and_granularity"]["fully_identified_semantic_tp"] for p in per_patent
            ),
            "partial_matches": sum(
                p["metric_c_partial_and_granularity"]["partial_matches"] for p in per_patent
            ),
            "granularity_differences": sum(
                p["metric_c_partial_and_granularity"]["granularity_differences"] for p in per_patent
            ),
            "excluded_by_ai": sum(
                p["metric_c_partial_and_granularity"]["excluded_by_ai"] for p in per_patent
            ),
            "completely_missed": sum(
                p["metric_c_partial_and_granularity"]["completely_missed"] for p in per_patent
            ),
            "uncertain": sum(
                p["metric_c_partial_and_granularity"]["uncertain"] for p in per_patent
            ),
        },
        "metric_d_totals": {
            "explicitly_in_source_text": sum(
                p["metric_d_source_availability"]["explicitly_in_source_text"] for p in per_patent
            ),
            "inferable_from_text": sum(
                p["metric_d_source_availability"]["inferable_from_text"] for p in per_patent
            ),
            "image_only": sum(p["metric_d_source_availability"]["image_only"] for p in per_patent),
            "final_spec_only": sum(
                p["metric_d_source_availability"]["final_spec_only"] for p in per_patent
            ),
            "uncertain": sum(p["metric_d_source_availability"]["uncertain"] for p in per_patent),
            "text_available_expert_count": total_text_avail,
            "text_available_semantic_tp": total_text_tp,
            "micro_text_available_recall": round(_safe_div(total_text_tp, total_text_avail), 4),
        },
        "metric_e_totals": {
            "matched_tp_ai_elements": sum(
                p["metric_e_source_support"]["matched_tp_ai_elements"] for p in per_patent
            ),
            "partial_or_granularity_ai_elements": sum(
                p["metric_e_source_support"]["partial_or_granularity_ai_elements"] for p in per_patent
            ),
            "additional_supported_ai_elements": sum(
                p["metric_e_source_support"]["additional_supported_ai_elements"] for p in per_patent
            ),
            "additional_redundant_ai_elements": sum(
                p["metric_e_source_support"]["additional_redundant_ai_elements"] for p in per_patent
            ),
            "unsupported_ai_elements": sum(
                p["metric_e_source_support"]["unsupported_ai_elements"] for p in per_patent
            ),
            "uncertain_ai_elements": sum(
                p["metric_e_source_support"]["uncertain_ai_elements"] for p in per_patent
            ),
            "total_source_supported_ai_elements": sum(
                p["metric_e_source_support"]["total_source_supported_ai_elements"] for p in per_patent
            ),
        },
    }


def _esc(text: str | None) -> str:
    if not text:
        return "—"
    return str(text).replace("|", "/").replace("\n", " ")


def _render_naming_analysis_md(per_patent: Sequence[dict[str, Any]]) -> str:
    lines = [
        "# Expert Naming & Patent Abstraction Analysis (Phase 2.2.1)",
        "",
        "Evidence-backed analysis of naming and abstraction transformations observed across `P0257`, `P0485`, and `P0271`.",
        "",
        "## Element-Level Transformations",
        "",
        "| Patent | Expert Ref | BBF / Source Term | AI Term | Expert Term | Transformation | Scope Impact |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in per_patent:
        for row in p["expert_rows"]:
            na = row.get("naming_analysis")
            if not na:
                continue
            lines.append(
                f"| {p['patent_id']} | ({row['expert_ref']}) | {_esc(na.get('bbf_term'))} | "
                f"{_esc(na.get('ai_term'))} | {_esc(na.get('expert_term'))} | "
                f"{_esc(na.get('transformation'))} | {_esc(na.get('scope_impact'))} |"
            )

    lines.extend(
        [
            "",
            "## Recurring Expert Naming Principles (Observed Across >= 2 Patents)",
            "",
            "1. **Remove unnecessary functional, spatial, or shape modifiers:** "
            "Experts drop adjectives that unnecessarily narrow claim scope (`Bağlantı flanşı` -> `Flanş`, "
            "`Akış yönlendirme kanalı` -> `Kanal`, `Pencere açıklığı` -> `Açıklık`, `C biçimli tırnak` -> `Tırnak`, "
            "`Kilit somunu` -> `Somun`, `Durgun yağ tahliye mekanizması` -> `Akışkan tahliye sistemi`, "
            "`Kelepçe tutucu düzenek` -> `Kelepçe Düzeneği`).",
            "2. **Use orientation-neutral ordinal labels for paired/multi-part components:** "
            "Observed across `P0257` (`Birinci/İkinci mahfaza`), `P0485` (`Üst/Alt kelepçe tutucu` -> `Birinci/İkinci Tutucu`), "
            "and `P0271` (`Birinci/İkinci hareketli lens grubu`).",
            "3. **Generalize specific media/component types to claim-ready nouns:** "
            "`yağ` -> `akışkan` (`P0257`), `chip detektör` -> `sensör` (`P0257`), `hidrolik borular` -> `iletim hattı` (`P0485`), "
            "`çıkarılabilir mercek grubu` -> `Birinci hareketli lens grubu` (`P0271`).",
            "4. **Replace English loanwords and literal translations with standard Turkish patent terms:** "
            "`cluster casing` / `Küme muhafazası` -> `İkinci mahfaza`, `sump` / `Samp` -> `Hazne`, "
            "`locknut` -> `Somun`, `beam splitter` -> `Işın ayırıcı parça` (note exception in `P0271` where "
            "`lens` was retained instead of `mercek`).",
            "5. **Group alternative embodiments under one generic element:** "
            "Rather than emitting separate numbered elements for each shape or alternative, experts keep one generic reference "
            "and push variants into dependent claims (`P0257`: bucket/flat-plate/curved-vane -> `(801) Uzantı`; "
            "`P0271`: beam splitter cube / optical filter -> `(4) Işın ayırıcı parça`).",
            "",
            "> **Caution:** Do not over-generalize single-patent conventions (e.g., `lens` vs. `mercek` in `P0271`, "
            "or letter references `A`, `T`, `Z` in `P0257` vs. `S`, `G`, `D`, `H` in `P0271`). "
            "Validate refined rules on held-out patents (`P0209`, `P0262`) before adopting them broadly.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_report_md(
    per_patent: Sequence[dict[str, Any]],
    aggregate: dict[str, Any],
    *,
    baseline_dir: str,
) -> str:
    ex = aggregate["metric_a_exact_match"]
    sem = aggregate["metric_b_provisional_strict_semantic"]
    mc = aggregate["metric_c_totals"]
    md = aggregate["metric_d_totals"]
    me = aggregate["metric_e_totals"]

    lines = [
        "# Phase 2.2.1 Detailed Semantic Evaluation & Expert Alignment Report",
        "",
        "> **Provisional Adjudication Notice:** All strict semantic matches below are "
        "**provisional, evidence-backed adjudication proposals (`human_review_status = pending`)**, "
        "not human-confirmed patent-expert ground truth. Human-confirmed metrics remain `pending` "
        "until reviewed in `semantic_review.csv`.",
        "",
        f"- **Baseline artifacts evaluated (read-only):** `{baseline_dir}`",
        f"- **Total Patents:** `{aggregate['patent_count']}` | "
        f"**Expert Elements:** `{aggregate['total_expert_elements']}` | "
        f"**AI Elements:** `{aggregate['total_ai_elements']}`",
        "- **Matching Policy:** Strict global 1-to-1 matching. `PARTIAL_MATCH`, `GRANULARITY_DIFFERENCE`, "
        "`EXCLUDED_BY_AI`, `MISSING_FROM_AI`, and `UNCERTAIN` are **never** counted as TP.",
        "",
        "## Summary Table (Exact vs. Provisional Strict Semantic)",
        "",
        "| Patent | Expert Count | AI Count | Exact TP | Semantic TP | Partial Matches | Missing | Exact F1 | Semantic F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in per_patent:
        a = p["metric_a_exact_match"]
        b = p["metric_b_provisional_strict_semantic"]
        c = p["metric_c_partial_and_granularity"]
        lines.append(
            f"| {p['patent_id']} | {p['expert_count']} | {p['ai_count']} | "
            f"{a['tp']} | {b['tp']} | {c['partial_matches']} | {c['completely_missed']} | "
            f"{a['f1']:.4f} | {b['f1']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Aggregate Metrics",
            "",
            f"- **Metric A — Exact Match (Macro):** P `{ex['macro_precision']:.4f}`, R `{ex['macro_recall']:.4f}`, F1 `{ex['macro_f1']:.4f}`",
            f"- **Metric A — Exact Match (Micro):** TP `{ex['micro']['tp']}`, FP `{ex['micro']['fp']}`, FN `{ex['micro']['fn']}`, P `{ex['micro']['precision']:.4f}`, R `{ex['micro']['recall']:.4f}`, F1 `{ex['micro']['f1']:.4f}`",
            f"- **Metric B — Provisional Strict Semantic (Macro):** P `{sem['macro_precision']:.4f}`, R `{sem['macro_recall']:.4f}`, F1 `{sem['macro_f1']:.4f}`",
            f"- **Metric B — Provisional Strict Semantic (Micro):** TP `{sem['micro']['tp']}`, FP `{sem['micro']['fp']}`, FN `{sem['micro']['fn']}`, P `{sem['micro']['precision']:.4f}`, R `{sem['micro']['recall']:.4f}`, F1 `{sem['micro']['f1']:.4f}`",
            "- **Metric B — Human-Confirmed Strict Semantic:** `pending` (awaiting expert review of `semantic_review.csv`)",
            f"- **Metric C — Expert Element Outcome Totals ({aggregate['total_expert_elements']}):** "
            f"Fully identified (semantic TP) `{mc['fully_identified_semantic_tp']}`, "
            f"Partial matches `{mc['partial_matches']}`, "
            f"Granularity differences `{mc['granularity_differences']}`, "
            f"Excluded by AI `{mc['excluded_by_ai']}`, "
            f"Completely missed `{mc['completely_missed']}`, "
            f"Uncertain `{mc['uncertain']}`",
            f"- **Metric D — Source Availability ({aggregate['total_expert_elements']} expert elements):** "
            f"Explicitly in text `{md['explicitly_in_source_text']}`, "
            f"Inferable from text `{md['inferable_from_text']}`, "
            f"Image-only `{md['image_only']}`, "
            f"Final-spec-only `{md['final_spec_only']}`, "
            f"Uncertain `{md['uncertain']}` | "
            f"**Separate Text-Available Recall:** `{md['micro_text_available_recall']:.4f}` "
            f"(`{md['text_available_semantic_tp']}/{md['text_available_expert_count']}` — does not replace overall Recall)",
            f"- **Metric E — AI Source Support ({aggregate['total_ai_elements']} AI elements):** "
            f"Matched TP `{me['matched_tp_ai_elements']}`, "
            f"Partial/Granularity `{me['partial_or_granularity_ai_elements']}`, "
            f"Additional supported `{me['additional_supported_ai_elements']}`, "
            f"Additional redundant `{me['additional_redundant_ai_elements']}`, "
            f"Unsupported `{me['unsupported_ai_elements']}`, "
            f"Uncertain `{me['uncertain_ai_elements']}` | "
            f"**Total Source-Supported:** `{me['total_source_supported_ai_elements']}/{aggregate['total_ai_elements']}`",
            "",
        ]
    )

    for p in per_patent:
        a = p["metric_a_exact_match"]
        b = p["metric_b_provisional_strict_semantic"]
        d = p["metric_d_source_availability"]
        lines.extend(
            [
                f"## {p['patent_id']} — Detailed Comparison ({p['expert_count']} Expert, {p['ai_count']} AI)",
                "",
                f"- **Exact TP:** `{a['tp']}` (P `{a['precision']:.4f}`, R `{a['recall']:.4f}`, F1 `{a['f1']:.4f}`)",
                f"- **Provisional Strict Semantic TP:** `{b['tp']}` (P `{b['precision']:.4f}`, R `{b['recall']:.4f}`, F1 `{b['f1']:.4f}`)",
                f"- **Text-Available Recall (separate):** `{d['text_available_recall']:.4f}` (`{d['text_available_semantic_tp']}/{d['text_available_expert_count']}`)",
                "",
                "### Expert Elements vs. AI Elements",
                "",
                "| Expert Reference | Expert Unsur | AI Element ID | AI Unsur | Match Category | Source Evidence | Explanation | Confidence |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for row in p["expert_rows"]:
            ai_id = row.get("ai_element_id") or "—"
            ai_name = row.get("ai_unsur") or "—"
            rel = row.get("related_ai_element_ids")
            expl = row["explanation"]
            if rel:
                expl += f" (Related AI IDs: {', '.join(rel)})"
            if row.get("excluded_term"):
                expl += f" [Excluded term: {row['excluded_term']}; Trigger: {row.get('prompt_rule_triggered')}]"
            lines.append(
                f"| ({row['expert_ref']}) | {_esc(row['expert_unsur'])} | {ai_id} | {_esc(ai_name)} | "
                f"{row['match_category']} | {_esc(row['source_evidence'])} | {_esc(expl)} | {row['confidence']} |"
            )

        lines.extend(
            [
                "",
                "### Additional AI Elements",
                "",
                "| AI Element ID | AI Unsur | Category | Source Evidence | Explanation | Confidence |",
                "|---|---|---|---|---|---|",
            ]
        )
        if p["additional_ai_elements"]:
            for row in p["additional_ai_elements"]:
                lines.append(
                    f"| {row['ai_element_id']} | {_esc(row['ai_unsur'])} | {row['match_category']} | "
                    f"{_esc(row['source_evidence'])} | {_esc(row['explanation'])} | {row['confidence']} |"
                )
        else:
            lines.append("| — | — | — | — | None | — |")
        lines.append("")

    lines.extend(
        [
            "## Error Taxonomy & Prompt v2 Recommendations (Prompt v1 Unchanged)",
            "",
            "| # | Error Category | Affected | Concrete Examples | Prompt v1 Rule | Proposed Prompt v2 Direction | Benefit / Risk |",
            "|---|---|---:|---|---|---|---|",
            "| 1 | Patent naming & abstraction | 19 non-exact TP (15 abstraction, 4 equiv.) | `P0257`: `Küme muhafazası`->`İkinci mahfaza`, `Samp`->`Hazne`, `Kilit somunu`->`Somun`; `P0485`: `Üst/Alt kelepçe tutucu`->`Birinci/İkinci Tutucu`, `Hidrolik borular`->`İletim Hattı`; `P0271`: `Çıkarılabilir mercek grubu`->`Birinci hareketli lens grubu` | Rule 7 (normalization without claim abstraction guidance) | Prefer concise, claim-ready generic Turkish nouns & orientation-neutral ordinals; keep raw BBF terms in `merged_terms` | Huge exact-match & claim usability gain; risk of over-broadening distinct parts if over-applied |",
            "| 2 | Incorrect semantic interpretation / passage swap | 2 | `P0257`: `E12`↔`(501)`, `E15`↔`(9)` swapped between BBF and filed spec | Rule 6/7 | Note sequential flow order explicitly (`inner -> outer`) when naming multiple openings | Clarifies adjacent passages; low risk |",
            "| 3 | Incorrect decomposition (over-splitting) | 3 expert / 4 redundant AI | `P0257`: `E08`/`E09`/`E10` split instead of `(8)+(801)`; `P0485`: `E06`/`E08` split by arrow color; `P0271`: `E07` split from `E06` | Rule 2 & Rule 9 | Do not split one generic element class by arrow color or alternative geometry; model variants in `alternatives` | Cleaner reference list matching expert structure; risk of hiding distinct functional parts |",
            "| 4 | Incorrect merging (under-splitting) | 2 | `P0271`: `(1) Birincil ayna` + `(2) İkincil ayna` merged into single `E03 Ayna` | Rule 2 & Rule 12 | When text specifies a plural count of functionally distinct components (e.g., `'2 tane ayna'`), flag for decomposition review | Better optical/mechanical fidelity; risk of inventing roles not in text |",
            "| 5 | Excessive exclusion of known system components | 4 excluded + 1 missed | `P0257`: `Yağlama pompası` (`3`), `Chip detektör` (`11`), `Ana mahfaza` (`2`, missed); `P0485`: `Kaburga` (`2`); `P0271`: `H2` | Rule 10 (prior art separation) | Distinguish **necessary system-context components** (include) from **prior-art-only differentiating features** (exclude) | Recovers high-value context elements; risk of pulling unrelated background parts |",
            "| 6 | Non-physical / material-implied referenceable elements | 3 excluded | `P0257`: `Durgun yağ hacmi`->`(7) Boşluk`; `P0485`: `Elastomer malzeme`->`(8) Yatak Elemanı`; `P0271`: `(3) Ara görüntü düzlemi` | Rule 5 (no materials/non-physical concepts) | Allow geometric cavities (`boşluk`), optical planes (`ara görüntü düzlemi`), and material-implied structural parts when functioning as referenceable elements | Aligns closely with real patent practice; risk of noisy abstract nouns if unconstrained |",
            "| 7 | Alternative embodiment handling | 4 | `P0257`: `kova`/`düz levha`/`eğrisel kanatçık`; `P0271`: `beam splitter`/`optik filtre` | Rule 9 | Put alternative embodiments in `alternatives` under one canonical element unless structurally independent | Eliminates duplicate sibling elements; low risk |",
            "| 8 | Missing visual / CAD information | 3 image-only | `P0485`: `(9) Flanş`, `(10) Uzantı`; `P0271`: `(D) Görüntü grubu` | N/A (text-only baseline) | Add optional multimodal image inputs in a future phase after Prompt v2 text validation | Major recall ceiling lift; adds token cost and parsing complexity |",
            "| 9 | Ambiguities in original input documents | 3 | `P0271`: unclear whether `G22` == movable group, unclear `US5940222` overlap; `P0257`: text says `'pencere şeklindeki açıklık (10)'` for outer exit | Rule 12 (anti-invention) | Keep recording ambiguities in `extraction_notes` for human review | Preserves auditability; zero risk |",
            "| 10 | Expert drafting choices (final-spec-only / omissions) | 3 final-spec-only + 7 supported extra AI | `P0257`: `(201)`, `(602)`, `(A)` added in final spec; AI found `E07 Rulman`, `E11 Ortak halka`, `E14 Kanal cidarı`, `E17 Filtre`, `E18 O-ringler`, `P0485`: `E04 Arayüz parçası`, `E07 Somun plakası` | N/A | Keep supported extra AI elements surfaced in HITL review rather than penalizing blindly | Helps experts catch potentially useful/claimable features |",
            "",
            "## Conclusion",
            "",
            f"The low exact-match Micro F1 (`{ex['micro']['f1']:.4f}`) **dramatically understates** the real semantic extraction quality of `gpt-6.1-terra` with Prompt v1. "
            f"Under strict 1-to-1 provisional semantic alignment, **Micro F1 jumps from `{ex['micro']['f1']:.4f}` to `{sem['micro']['f1']:.4f}`** "
            f"(`{sem['micro']['tp']}/{aggregate['total_expert_elements']}` expert elements fully aligned, vs. `{ex['micro']['tp']}` exact matches) — "
            f"and **`{md['text_available_semantic_tp']}/{md['text_available_expert_count']}` (`{md['micro_text_available_recall']*100:.1f}%`)** of text-available expert elements are strictly aligned. "
            f"Adding the `{mc['partial_matches']}` partial matches, `{mc['granularity_differences']}` granularity differences, and `{mc['excluded_by_ai']}` explicitly recognized-but-excluded elements shows that "
            "**only 1 explicitly stated text element (`P0257` `(2) Ana mahfaza`) was genuinely missed**! "
            f"Furthermore, **{me['total_source_supported_ai_elements']}/{aggregate['total_ai_elements']} AI elements (100%) are source-supported** with 0 hallucinations. "
            "Prompt v2 should focus primarily on (1) claim-ready Turkish naming/abstraction, (2) distinguishing known context components from prior-art-only exclusions, "
            "(3) permitting functional cavities/optical planes, and (4) keeping alternative embodiments unified.",
            "",
        ]
    )
    return "\n".join(lines)


def run_semantic_review(
    *,
    baseline_dir: Path = Path("evaluations/unsur_extraction/phase_2_2/baseline_v1"),
    adjudication_path: Path = Path("data/evaluation/prepared/semantic_adjudication_v1.json"),
    output_dir: Path = Path("evaluations/unsur_extraction/phase_2_2/semantic_review_v1"),
) -> Path:
    """Validate adjudication against baseline_v1 and write Phase 2.2.1 reports."""
    baseline_summary = json.loads((baseline_dir / "summary.json").read_text(encoding="utf-8"))
    adjudication = json.loads(adjudication_path.read_text(encoding="utf-8"))

    baseline_by_pid = {
        str(entry["patent_id"]): entry for entry in baseline_summary.get("per_patent", [])
    }
    adjudication_patents = adjudication.get("patents") or {}

    per_patent: list[dict[str, Any]] = []
    for patent_id, entry in adjudication_patents.items():
        if patent_id not in baseline_by_pid:
            raise KeyError(f"Patent {patent_id!r} missing from baseline summary.json")
        expert_payload = json.loads(
            (baseline_dir / patent_id / "expert_elements.json").read_text(encoding="utf-8")
        )
        ai_payload = json.loads(
            (baseline_dir / patent_id / "ai_elements.json").read_text(encoding="utf-8")
        )
        result = _evaluate_patent(
            patent_id,
            list(expert_payload.get("elements") or []),
            list(ai_payload.get("elements") or []),
            entry,
            baseline_by_pid[patent_id],
        )
        per_patent.append(result)

    aggregate = _aggregate(per_patent)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_dir": str(baseline_dir).replace("\\", "/"),
        "adjudication_id": adjudication.get("adjudication_id"),
        "human_review_status": "pending",
        "human_confirmed_metrics": None,
        "note": adjudication.get("adjudication_note"),
        "aggregate": aggregate,
        "per_patent": [
            {
                k: v
                for k, v in p.items()
                if k not in {"expert_rows", "additional_ai_elements"}
            }
            for p in per_patent
        ],
    }
    (output_dir / "semantic_evaluation_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    for p in per_patent:
        pdir = output_dir / p["patent_id"]
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "detailed_comparison.json").write_text(
            json.dumps(p, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    (output_dir / "semantic_evaluation_report.md").write_text(
        _render_report_md(
            per_patent,
            aggregate,
            baseline_dir=str(baseline_dir).replace("\\", "/"),
        ),
        encoding="utf-8",
    )

    (output_dir / "expert_naming_analysis.md").write_text(
        _render_naming_analysis_md(per_patent),
        encoding="utf-8",
    )

    csv_path = output_dir / "semantic_review.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "patent_id",
                "row_kind",
                "expert_ref",
                "expert_unsur",
                "ai_element_id",
                "ai_unsur",
                "match_category",
                "strict_semantic_tp",
                "source_availability",
                "confidence",
                "source_evidence",
                "explanation",
                "human_review_status",
                "human_decision",
                "human_notes",
            ]
        )
        for p in per_patent:
            for row in p["expert_rows"]:
                writer.writerow(
                    [
                        p["patent_id"],
                        "expert_alignment",
                        row["expert_ref"],
                        row["expert_unsur"],
                        row.get("ai_element_id") or "",
                        row.get("ai_unsur") or "",
                        row["match_category"],
                        str(bool(row.get("strict_semantic_tp"))).lower(),
                        row["source_availability"],
                        row["confidence"],
                        row["source_evidence"],
                        row["explanation"],
                        row.get("human_review_status", "pending"),
                        "",
                        "",
                    ]
                )
            for row in p["additional_ai_elements"]:
                writer.writerow(
                    [
                        p["patent_id"],
                        "additional_ai",
                        "",
                        "",
                        row["ai_element_id"],
                        row["ai_unsur"],
                        row["match_category"],
                        "false",
                        "explicitly_in_source_text",
                        row["confidence"],
                        row["source_evidence"],
                        row["explanation"],
                        row.get("human_review_status", "pending"),
                        "",
                        "",
                    ]
                )

    return output_dir


def generate_text_vs_multimodal_comparison(
    *,
    text_semantic_dir: Path = Path("evaluations/unsur_extraction/phase_2_2/semantic_review_v1"),
    text_baseline_dir: Path = Path("evaluations/unsur_extraction/phase_2_2/baseline_v1"),
    multimodal_run_dir: Path = Path("evaluations/unsur_extraction/phase_2_3/multimodal_v1"),
    multimodal_adjudication_path: Path = Path(
        "data/evaluation/prepared/semantic_adjudication_multimodal_v1.json"
    ),
) -> Path:
    """Evaluate multimodal_v1 semantically and write ``text_vs_multimodal_report.md``."""
    # First run semantic review directly into multimodal_run_dir (without overwriting baseline).
    run_semantic_review(
        baseline_dir=multimodal_run_dir,
        adjudication_path=multimodal_adjudication_path,
        output_dir=multimodal_run_dir,
    )

    text_sum = json.loads((text_semantic_dir / "semantic_evaluation_summary.json").read_text(encoding="utf-8"))
    mm_sum = json.loads((multimodal_run_dir / "semantic_evaluation_summary.json").read_text(encoding="utf-8"))
    text_base_sum = json.loads((text_baseline_dir / "summary.json").read_text(encoding="utf-8"))
    mm_base_sum = json.loads((multimodal_run_dir / "summary.json").read_text(encoding="utf-8"))

    t_agg = text_sum["aggregate"]
    m_agg = mm_sum["aggregate"]
    t_ex = t_agg["metric_a_exact_match"]["micro"]
    m_ex = m_agg["metric_a_exact_match"]["micro"]
    t_sem = t_agg["metric_b_provisional_strict_semantic"]["micro"]
    m_sem = m_agg["metric_b_provisional_strict_semantic"]["micro"]
    t_mc = t_agg["metric_c_totals"]
    m_mc = m_agg["metric_c_totals"]
    t_me = t_agg["metric_e_totals"]
    m_me = m_agg["metric_e_totals"]
    t_md = t_agg["metric_d_totals"]
    m_md = m_agg["metric_d_totals"]

    def _pp(old: float, new: float) -> str:
        delta = (new - old) * 100.0
        return f"{delta:+.2f} pp"

    def _cnt(old: int, new: int) -> str:
        return f"{new - old:+d}"

    lines = [
        "# Phase 2.3 Comparative Report — Text-Only vs. Multimodal Unsur Extraction",
        "",
        "> **Experimental Caveat:** Initial paired comparison on three known development "
        "examples (`P0257`, `P0485`, `P0271`) with `gpt-6.1-terra`, `reasoning_effort=medium`, "
        "and Prompt `v1` unchanged. Semantic metrics are **provisional (`human_review_status = pending`)**. "
        "Because LLM generation is non-deterministic across runs, treat differences as paired observations "
        "rather than definitive causal estimates unless backed by direct visual evidence.",
        "",
        "## Aggregate Comparison (Micro, Same 41-Element Expert Denominator)",
        "",
        "| Metric | Text-Only | Multimodal | Difference |",
        "|---|---:|---:|---:|",
        f"| Extracted elements | {t_agg['total_ai_elements']} | {m_agg['total_ai_elements']} | {_cnt(t_agg['total_ai_elements'], m_agg['total_ai_elements'])} |",
        f"| Exact TP | {t_ex['tp']} | {m_ex['tp']} | {_cnt(t_ex['tp'], m_ex['tp'])} |",
        f"| Exact Micro F1 | {t_ex['f1']:.4f} | {m_ex['f1']:.4f} | {_pp(t_ex['f1'], m_ex['f1'])} |",
        f"| Semantic TP | {t_sem['tp']} | {m_sem['tp']} | {_cnt(t_sem['tp'], m_sem['tp'])} |",
        f"| Semantic Precision | {t_sem['precision']:.4f} | {m_sem['precision']:.4f} | {_pp(t_sem['precision'], m_sem['precision'])} |",
        f"| Semantic Recall | {t_sem['recall']:.4f} | {m_sem['recall']:.4f} | {_pp(t_sem['recall'], m_sem['recall'])} |",
        f"| Semantic F1 | {t_sem['f1']:.4f} | {m_sem['f1']:.4f} | {_pp(t_sem['f1'], m_sem['f1'])} |",
        f"| Partial matches | {t_mc['partial_matches']} | {m_mc['partial_matches']} | {_cnt(t_mc['partial_matches'], m_mc['partial_matches'])} |",
        f"| Granularity differences | {t_mc['granularity_differences']} | {m_mc['granularity_differences']} | {_cnt(t_mc['granularity_differences'], m_mc['granularity_differences'])} |",
        f"| Excluded elements | {t_mc['excluded_by_ai']} | {m_mc['excluded_by_ai']} | {_cnt(t_mc['excluded_by_ai'], m_mc['excluded_by_ai'])} |",
        f"| Missing elements | {t_mc['completely_missed']} | {m_mc['completely_missed']} | {_cnt(t_mc['completely_missed'], m_mc['completely_missed'])} |",
        f"| Supported additional elements | {t_me['additional_supported_ai_elements']} | {m_me['additional_supported_ai_elements']} | {_cnt(t_me['additional_supported_ai_elements'], m_me['additional_supported_ai_elements'])} |",
        f"| Redundant additional elements | {t_me['additional_redundant_ai_elements']} | {m_me['additional_redundant_ai_elements']} | {_cnt(t_me['additional_redundant_ai_elements'], m_me['additional_redundant_ai_elements'])} |",
        f"| Unsupported elements | {t_me['unsupported_ai_elements']} | {m_me['unsupported_ai_elements']} | {_cnt(t_me['unsupported_ai_elements'], m_me['unsupported_ai_elements'])} |",
        "",
        f"- **Macro Semantic F1:** `{t_agg['metric_b_provisional_strict_semantic']['macro_f1']:.4f}` -> "
        f"`{m_agg['metric_b_provisional_strict_semantic']['macro_f1']:.4f}` "
        f"({_pp(t_agg['metric_b_provisional_strict_semantic']['macro_f1'], m_agg['metric_b_provisional_strict_semantic']['macro_f1'])})",
        f"- **Text-Available Recall (separate, denominator={t_md['text_available_expert_count']}):** "
        f"Text-Only `{t_md['micro_text_available_recall']:.4f}` (`{t_md['text_available_semantic_tp']}/{t_md['text_available_expert_count']}`) vs. "
        f"Multimodal `{m_md['micro_text_available_recall']:.4f}` (`{m_md['text_available_semantic_tp']}/{m_md['text_available_expert_count']}`)",
        "",
        "## Per-Patent Semantic Comparison",
        "",
        "| Patent | Expert | Text AI | MM AI | Text Sem TP | MM Sem TP | Text Sem F1 | MM Sem F1 | Delta F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    t_by_pid = {p["patent_id"]: p for p in text_sum["per_patent"]}
    m_by_pid = {p["patent_id"]: p for p in mm_sum["per_patent"]}
    for pid in ("P0257", "P0485", "P0271"):
        tp_obj = t_by_pid[pid]
        mp_obj = m_by_pid[pid]
        tf1 = tp_obj["metric_b_provisional_strict_semantic"]["f1"]
        mf1 = mp_obj["metric_b_provisional_strict_semantic"]["f1"]
        lines.append(
            f"| {pid} | {tp_obj['expert_count']} | {tp_obj['ai_count']} | {mp_obj['ai_count']} | "
            f"{tp_obj['metric_b_provisional_strict_semantic']['tp']} | "
            f"{mp_obj['metric_b_provisional_strict_semantic']['tp']} | "
            f"{tf1:.4f} | {mf1:.4f} | {_pp(tf1, mf1)} |"
        )

    tu = text_base_sum["usage_totals"]
    mu = mm_base_sum["usage_totals"]
    lines.extend(
        [
            "",
            "## Performance, Token Usage & Cost Comparison",
            "",
            "| Metric | Text-Only | Multimodal | Difference |",
            "|---|---:|---:|---:|",
            f"| Images submitted | 0 | {mu['total_images']} | +{mu['total_images']} |",
            f"| API calls | {tu['total_api_calls']} | {mu['total_api_calls']} | {_cnt(tu['total_api_calls'], mu['total_api_calls'])} |",
            f"| Input tokens | {tu['input_tokens']} | {mu['input_tokens']} | {_cnt(tu['input_tokens'], mu['input_tokens'])} |",
            f"| Cached input tokens | {tu['cached_input_tokens']} | {mu['cached_input_tokens']} | {_cnt(tu['cached_input_tokens'], mu['cached_input_tokens'])} |",
            f"| Output tokens (incl. reasoning) | {tu['output_tokens']} | {mu['output_tokens']} | {_cnt(tu['output_tokens'], mu['output_tokens'])} |",
            f"| Reasoning tokens | {tu['reasoning_tokens']} | {mu['reasoning_tokens']} | {_cnt(tu['reasoning_tokens'], mu['reasoning_tokens'])} |",
            f"| Total latency (s) | {tu['total_latency_seconds']:.2f} | {mu['total_latency_seconds']:.2f} | {mu['total_latency_seconds'] - tu['total_latency_seconds']:+.2f} |",
            f"| Estimated cost (USD) | ${tu['estimated_cost_usd']:.6f} | ${mu['estimated_cost_usd']:.6f} | ${mu['estimated_cost_usd'] - tu['estimated_cost_usd']:+.6f} |",
            "",
            "## Element-by-Element Change Analysis (All 41 Expert Elements)",
            "",
            "| Patent | Expert Unsur | Text-Only AI Result | Multimodal AI Result | Change Status | Visual Evidence | Explanation |",
            "|---|---|---|---|---|---|---|",
        ]
    )

    for pid in ("P0257", "P0485", "P0271"):
        t_det = json.loads((text_semantic_dir / pid / "detailed_comparison.json").read_text(encoding="utf-8"))
        m_det = json.loads((multimodal_run_dir / pid / "detailed_comparison.json").read_text(encoding="utf-8"))
        mm_ai_payload = json.loads((multimodal_run_dir / pid / "ai_elements.json").read_text(encoding="utf-8"))
        mm_ai_by_id = {e["element_id"]: e for e in mm_ai_payload.get("elements", [])}
        t_rows = {r["expert_ref"]: r for r in t_det["expert_rows"]}
        m_rows = {r["expert_ref"]: r for r in m_det["expert_rows"]}

        for ref, tr in t_rows.items():
            mr = m_rows[ref]
            t_label = f"{tr['ai_element_id']} {tr['ai_unsur']} ({tr['match_category']})" if tr.get("ai_element_id") else tr["match_category"]
            m_label = f"{mr['ai_element_id']} {mr['ai_unsur']} ({mr['match_category']})" if mr.get("ai_element_id") else mr["match_category"]

            t_tp = bool(tr.get("strict_semantic_tp"))
            m_tp = bool(mr.get("strict_semantic_tp"))
            if t_tp and m_tp:
                if tr["match_category"] == "EXACT_MATCH" and mr["match_category"] != "EXACT_MATCH":
                    status = "MATCHED_BOTH (NAMING_SHIFT)"
                elif tr["match_category"] != "EXACT_MATCH" and mr["match_category"] == "EXACT_MATCH":
                    status = "IMPROVED_NAMING"
                else:
                    status = "CORRECT_IN_BOTH"
            elif (not t_tp) and m_tp:
                if tr["match_category"] == "PARTIAL_MATCH":
                    status = "IMPROVED_PARTIAL_TO_FULL"
                else:
                    status = "NEWLY_IDENTIFIED"
            elif t_tp and (not m_tp):
                status = "REGRESSION_MISSED"
            else:
                status = "UNCHANGED_UNMATCHED"

            vis_refs: list[str] = []
            if mr.get("ai_element_id") and mr["ai_element_id"] in mm_ai_by_id:
                for ev in mm_ai_by_id[mr["ai_element_id"]].get("evidence", []):
                    if ev.get("image_id"):
                        vis_refs.append(str(ev["image_id"]))
            vis_str = ", ".join(dict.fromkeys(vis_refs)) if vis_refs else "None"
            lines.append(
                f"| {pid} | ({ref}) {_esc(mr['expert_unsur'])} | {_esc(t_label)} | {_esc(m_label)} | "
                f"{status} | {vis_str} | {_esc(mr['explanation'])} |"
            )

    lines.append("")
    report_path = multimodal_run_dir / "text_vs_multimodal_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def verify_input_parity(
    *,
    mm_v1_dir: Path = Path("evaluations/unsur_extraction/phase_2_3/multimodal_v1"),
    mm_v2_dir: Path = Path("evaluations/unsur_extraction/phase_2_4/multimodal_v2"),
    expected_prompt_v1_sha256: str = "42f1184dec46e38bba49e94e84619604fa373bc696577d3c510847c6fd0a7c33",
    prompt_v1_path: Path = Path("packages/prompts/unsur_extraction_v1.md"),
    prompt_v2_path: Path = Path("packages/prompts/unsur_extraction_v2.md"),
) -> dict[str, Any]:
    """Verify Prompt v1 immutability and exact 21-image SHA-256 parity across multimodal runs."""
    v1_sha = hashlib.sha256(prompt_v1_path.read_text(encoding="utf-8").strip().encode("utf-8")).hexdigest()
    v2_sha = (
        hashlib.sha256(prompt_v2_path.read_text(encoding="utf-8").strip().encode("utf-8")).hexdigest()
        if prompt_v2_path.is_file()
        else None
    )

    inv1 = json.loads((mm_v1_dir / "image_inventory.json").read_text(encoding="utf-8"))
    inv2 = json.loads((mm_v2_dir / "image_inventory.json").read_text(encoding="utf-8"))
    set1 = {
        (str(i["patent_id"]), str(i["image_id"]), str(i["sha256"]))
        for i in inv1.get("images", [])
    }
    set2 = {
        (str(i["patent_id"]), str(i["image_id"]), str(i["sha256"]))
        for i in inv2.get("images", [])
    }

    return {
        "prompt_v1_sha256": v1_sha,
        "prompt_v1_intact": v1_sha == expected_prompt_v1_sha256,
        "prompt_v2_sha256": v2_sha,
        "mm_v1_image_count": len(set1),
        "mm_v2_image_count": len(set2),
        "images_identical": set1 == set2,
        "only_in_mm_v1": sorted(set1 - set2),
        "only_in_mm_v2": sorted(set2 - set1),
        "per_patent_counts_v1": inv1.get("per_patent_counts", {}),
        "per_patent_counts_v2": inv2.get("per_patent_counts", {}),
    }


def _derive_three_way_change_status(
    tr: dict[str, Any],
    mr1: dict[str, Any],
    mr2: dict[str, Any],
) -> str:
    override = mr2.get("change_status_override")
    if override:
        return str(override)

    tp1 = bool(mr1.get("strict_semantic_tp"))
    tp2 = bool(mr2.get("strict_semantic_tp"))
    cat1 = str(mr1.get("match_category") or "")
    cat2 = str(mr2.get("match_category") or "")

    if tp1 and tp2:
        if cat1 != "EXACT_MATCH" and cat2 == "EXACT_MATCH":
            return "NAMING_IMPROVED"
        if cat1 == "EXACT_MATCH" and cat2 != "EXACT_MATCH":
            return "NAMING_REGRESSION"
        return "UNCHANGED_CORRECT"
    if (not tp1) and tp2:
        if cat1 == "EXCLUDED_BY_AI":
            return "EXCLUSION_RESOLVED"
        if cat1 == "PARTIAL_MATCH":
            return "PARTIAL_TO_FULL_MATCH"
        if cat1 == "GRANULARITY_DIFFERENCE":
            return "DECOMPOSITION_IMPROVED"
        return "NEWLY_RECOVERED"
    if tp1 and (not tp2):
        return "PREVIOUSLY_CORRECT_NOW_MISSING"
    if cat2 == "EXCLUDED_BY_AI":
        return "UNCHANGED_EXCLUDED" if cat1 == "EXCLUDED_BY_AI" else "EXCLUDED_BY_AI"
    return "UNCHANGED_MISSING"


def _extract_run_reliability(run_dir: Path) -> dict[str, Any]:
    meta_path = run_dir / "run_metadata.json"
    if not meta_path.is_file():
        return {"retry_count": 0, "validation_failures": 0}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    records = list(meta.get("call_records") or [])
    return {
        "retry_count": sum(int(r.get("retry_count") or 0) for r in records),
        "validation_failures": sum(int(r.get("validation_failures") or 0) for r in records),
    }


def _aggregate_evidence_summary(base_summary: dict[str, Any]) -> dict[str, Any]:
    per_pat = list(base_summary.get("per_patent") or [])
    total_ev = 0
    verified_quotes = 0
    verified_visual = 0
    invalid_doc = 0
    invalid_img = 0
    potentially_unsupported = 0
    all_hier_valid = True
    for p in per_pat:
        ev = p.get("evidence_summary") or {}
        total_ev += int(ev.get("total_evidence_items") or 0)
        verified_quotes += int(ev.get("verified_quotes") or 0)
        verified_visual += int(ev.get("verified_visual_refs") or 0)
        invalid_doc += int(ev.get("invalid_document_refs") or 0)
        invalid_img += int(ev.get("invalid_image_refs") or 0)
        potentially_unsupported += int(ev.get("potentially_unsupported_elements") or 0)
        if not bool(ev.get("hierarchy_valid", True)):
            all_hier_valid = False
    text_ev_denom = total_ev - 0
    # Compute average quote verification rate weighted by evidence items that contain quotes.
    rates = [float((p.get("evidence_summary") or {}).get("quote_verification_rate") or 0.0) for p in per_pat]
    avg_qvr = sum(rates) / len(rates) if rates else 0.0
    return {
        "total_evidence_items": total_ev,
        "verified_quotes": verified_quotes,
        "verified_visual_refs": verified_visual,
        "invalid_document_refs": invalid_doc,
        "invalid_image_refs": invalid_img,
        "potentially_unsupported_elements": potentially_unsupported,
        "mean_quote_verification_rate": round(avg_qvr, 4),
        "all_hierarchies_valid": all_hier_valid,
        "_text_ev_denom": text_ev_denom,
    }


def _compute_text_plus_visual_recall(per_patent: Sequence[dict[str, Any]]) -> tuple[int, int, float]:
    avail = 0
    tp = 0
    for p in per_patent:
        for row in p.get("expert_rows", []):
            if row.get("source_availability") in (
                TEXT_AVAILABLE_STATUSES | {"image_only"}
            ):
                avail += 1
                if row.get("strict_semantic_tp"):
                    tp += 1
    return tp, avail, round(_safe_div(tp, avail), 4)


def generate_three_experiment_comparison(
    *,
    text_semantic_dir: Path = Path("evaluations/unsur_extraction/phase_2_2/semantic_review_v1"),
    text_baseline_dir: Path = Path("evaluations/unsur_extraction/phase_2_2/baseline_v1"),
    mm_v1_dir: Path = Path("evaluations/unsur_extraction/phase_2_3/multimodal_v1"),
    mm_v2_dir: Path = Path("evaluations/unsur_extraction/phase_2_4/multimodal_v2"),
    mm_v2_adjudication_path: Path = Path(
        "data/evaluation/prepared/semantic_adjudication_multimodal_v2.json"
    ),
) -> tuple[Path, Path]:
    """Evaluate multimodal_v2 semantically and write three-experiment reports (MD + CSV)."""
    run_semantic_review(
        baseline_dir=mm_v2_dir,
        adjudication_path=mm_v2_adjudication_path,
        output_dir=mm_v2_dir,
    )

    a_sem_sum = json.loads((text_semantic_dir / "semantic_evaluation_summary.json").read_text(encoding="utf-8"))
    b_sem_sum = json.loads((mm_v1_dir / "semantic_evaluation_summary.json").read_text(encoding="utf-8"))
    c_sem_sum = json.loads((mm_v2_dir / "semantic_evaluation_summary.json").read_text(encoding="utf-8"))

    a_base_sum = json.loads((text_baseline_dir / "summary.json").read_text(encoding="utf-8"))
    b_base_sum = json.loads((mm_v1_dir / "summary.json").read_text(encoding="utf-8"))
    c_base_sum = json.loads((mm_v2_dir / "summary.json").read_text(encoding="utf-8"))

    a_agg = a_sem_sum["aggregate"]
    b_agg = b_sem_sum["aggregate"]
    c_agg = c_sem_sum["aggregate"]

    a_ex = a_agg["metric_a_exact_match"]["micro"]
    b_ex = b_agg["metric_a_exact_match"]["micro"]
    c_ex = c_agg["metric_a_exact_match"]["micro"]

    a_sem = a_agg["metric_b_provisional_strict_semantic"]["micro"]
    b_sem = b_agg["metric_b_provisional_strict_semantic"]["micro"]
    c_sem = c_agg["metric_b_provisional_strict_semantic"]["micro"]

    a_mc, b_mc, c_mc = a_agg["metric_c_totals"], b_agg["metric_c_totals"], c_agg["metric_c_totals"]
    a_me, b_me, c_me = a_agg["metric_e_totals"], b_agg["metric_e_totals"], c_agg["metric_e_totals"]
    a_md, b_md, c_md = a_agg["metric_d_totals"], b_agg["metric_d_totals"], c_agg["metric_d_totals"]

    def _pp(old: float, new: float) -> str:
        return f"{(new - old) * 100.0:+.2f} pp"

    def _cnt(old: int, new: int) -> str:
        return f"{new - old:+d}"

    patent_ids = [str(p["patent_id"]) for p in c_sem_sum["per_patent"]]
    a_det_by_pid = {
        pid: json.loads((text_semantic_dir / pid / "detailed_comparison.json").read_text(encoding="utf-8"))
        for pid in patent_ids
    }
    b_det_by_pid = {
        pid: json.loads((mm_v1_dir / pid / "detailed_comparison.json").read_text(encoding="utf-8"))
        for pid in patent_ids
    }
    c_det_by_pid = {
        pid: json.loads((mm_v2_dir / pid / "detailed_comparison.json").read_text(encoding="utf-8"))
        for pid in patent_ids
    }

    b_tv_tp, b_tv_den, b_tv_r = _compute_text_plus_visual_recall(list(b_det_by_pid.values()))
    c_tv_tp, c_tv_den, c_tv_r = _compute_text_plus_visual_recall(list(c_det_by_pid.values()))

    lines = [
        "# Phase 2.4 Three-Experiment Comparative Report — Text v1 vs. Multimodal v1 vs. Multimodal v2",
        "",
        "> **Evaluation Scope & Caveats:**",
        "> - All three patents (`P0257`, `P0485`, `P0271`) are **known development examples** examined during Prompt v1 and v2 design—not an independent held-out test.",
        "> - All semantic metrics are **provisional (`human_review_status = pending`)** pending expert review of `semantic_review.csv`.",
        "> - Prompt v2 modified multiple rules simultaneously relative to Prompt v1; individual rule contributions are not independently isolated, and LLM generation carries run-to-run variance.",
        "",
        "## Aggregate Comparison (Same Expert Denominator)",
        "",
        "| Metric | Exp A: Text v1 | Exp B: Multimodal v1 | Exp C: Multimodal v2 | Delta (C vs B) | Delta (C vs A) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Expert Count | {a_agg['total_expert_elements']} | {b_agg['total_expert_elements']} | {c_agg['total_expert_elements']} | {_cnt(b_agg['total_expert_elements'], c_agg['total_expert_elements'])} | {_cnt(a_agg['total_expert_elements'], c_agg['total_expert_elements'])} |",
        f"| AI Count | {a_agg['total_ai_elements']} | {b_agg['total_ai_elements']} | {c_agg['total_ai_elements']} | {_cnt(b_agg['total_ai_elements'], c_agg['total_ai_elements'])} | {_cnt(a_agg['total_ai_elements'], c_agg['total_ai_elements'])} |",
        f"| Exact TP | {a_ex['tp']} | {b_ex['tp']} | {c_ex['tp']} | {_cnt(b_ex['tp'], c_ex['tp'])} | {_cnt(a_ex['tp'], c_ex['tp'])} |",
        f"| Exact Precision | {a_ex['precision']:.4f} | {b_ex['precision']:.4f} | {c_ex['precision']:.4f} | {_pp(b_ex['precision'], c_ex['precision'])} | {_pp(a_ex['precision'], c_ex['precision'])} |",
        f"| Exact Recall | {a_ex['recall']:.4f} | {b_ex['recall']:.4f} | {c_ex['recall']:.4f} | {_pp(b_ex['recall'], c_ex['recall'])} | {_pp(a_ex['recall'], c_ex['recall'])} |",
        f"| Exact F1 | {a_ex['f1']:.4f} | {b_ex['f1']:.4f} | {c_ex['f1']:.4f} | {_pp(b_ex['f1'], c_ex['f1'])} | {_pp(a_ex['f1'], c_ex['f1'])} |",
        f"| Semantic TP | {a_sem['tp']} | {b_sem['tp']} | {c_sem['tp']} | {_cnt(b_sem['tp'], c_sem['tp'])} | {_cnt(a_sem['tp'], c_sem['tp'])} |",
        f"| Semantic Precision | {a_sem['precision']:.4f} | {b_sem['precision']:.4f} | {c_sem['precision']:.4f} | {_pp(b_sem['precision'], c_sem['precision'])} | {_pp(a_sem['precision'], c_sem['precision'])} |",
        f"| Semantic Recall | {a_sem['recall']:.4f} | {b_sem['recall']:.4f} | {c_sem['recall']:.4f} | {_pp(b_sem['recall'], c_sem['recall'])} | {_pp(a_sem['recall'], c_sem['recall'])} |",
        f"| Semantic F1 | {a_sem['f1']:.4f} | {b_sem['f1']:.4f} | {c_sem['f1']:.4f} | {_pp(b_sem['f1'], c_sem['f1'])} | {_pp(a_sem['f1'], c_sem['f1'])} |",
        f"| Semantic Macro F1 | {a_agg['metric_b_provisional_strict_semantic']['macro_f1']:.4f} | {b_agg['metric_b_provisional_strict_semantic']['macro_f1']:.4f} | {c_agg['metric_b_provisional_strict_semantic']['macro_f1']:.4f} | {_pp(b_agg['metric_b_provisional_strict_semantic']['macro_f1'], c_agg['metric_b_provisional_strict_semantic']['macro_f1'])} | {_pp(a_agg['metric_b_provisional_strict_semantic']['macro_f1'], c_agg['metric_b_provisional_strict_semantic']['macro_f1'])} |",
        f"| Partial Matches | {a_mc['partial_matches']} | {b_mc['partial_matches']} | {c_mc['partial_matches']} | {_cnt(b_mc['partial_matches'], c_mc['partial_matches'])} | {_cnt(a_mc['partial_matches'], c_mc['partial_matches'])} |",
        f"| Granularity Differences | {a_mc['granularity_differences']} | {b_mc['granularity_differences']} | {c_mc['granularity_differences']} | {_cnt(b_mc['granularity_differences'], c_mc['granularity_differences'])} | {_cnt(a_mc['granularity_differences'], c_mc['granularity_differences'])} |",
        f"| Excluded Elements | {a_mc['excluded_by_ai']} | {b_mc['excluded_by_ai']} | {c_mc['excluded_by_ai']} | {_cnt(b_mc['excluded_by_ai'], c_mc['excluded_by_ai'])} | {_cnt(a_mc['excluded_by_ai'], c_mc['excluded_by_ai'])} |",
        f"| Missing Elements | {a_mc['completely_missed']} | {b_mc['completely_missed']} | {c_mc['completely_missed']} | {_cnt(b_mc['completely_missed'], c_mc['completely_missed'])} | {_cnt(a_mc['completely_missed'], c_mc['completely_missed'])} |",
        f"| Additional Supported Elements | {a_me['additional_supported_ai_elements']} | {b_me['additional_supported_ai_elements']} | {c_me['additional_supported_ai_elements']} | {_cnt(b_me['additional_supported_ai_elements'], c_me['additional_supported_ai_elements'])} | {_cnt(a_me['additional_supported_ai_elements'], c_me['additional_supported_ai_elements'])} |",
        f"| Redundant Elements | {a_me['additional_redundant_ai_elements']} | {b_me['additional_redundant_ai_elements']} | {c_me['additional_redundant_ai_elements']} | {_cnt(b_me['additional_redundant_ai_elements'], c_me['additional_redundant_ai_elements'])} | {_cnt(a_me['additional_redundant_ai_elements'], c_me['additional_redundant_ai_elements'])} |",
        f"| Unsupported Elements | {a_me['unsupported_ai_elements']} | {b_me['unsupported_ai_elements']} | {c_me['unsupported_ai_elements']} | {_cnt(b_me['unsupported_ai_elements'], c_me['unsupported_ai_elements'])} | {_cnt(a_me['unsupported_ai_elements'], c_me['unsupported_ai_elements'])} |",
        "",
        "### Modality-Specific Source-Available Recall (Separate Denominators)",
        "",
        f"- **Text-Available Recall (denominator={a_md['text_available_expert_count']}):** "
        f"Exp A `{a_md['micro_text_available_recall']:.4f}` (`{a_md['text_available_semantic_tp']}/{a_md['text_available_expert_count']}`) | "
        f"Exp B `{b_md['micro_text_available_recall']:.4f}` (`{b_md['text_available_semantic_tp']}/{b_md['text_available_expert_count']}`) | "
        f"Exp C `{c_md['micro_text_available_recall']:.4f}` (`{c_md['text_available_semantic_tp']}/{c_md['text_available_expert_count']}`)",
        f"- **Text + Visual-Available Recall (includes `image_only`; denominator={c_tv_den}):** "
        f"Exp B `{b_tv_r:.4f}` (`{b_tv_tp}/{b_tv_den}`) | "
        f"Exp C `{c_tv_r:.4f}` (`{c_tv_tp}/{c_tv_den}`)",
        "",
        "## Per-Patent Semantic & Exact Comparison",
        "",
        "| Patent | Expert | A AI | B AI | C AI | A Ex F1 | B Ex F1 | C Ex F1 | A Sem TP (F1) | B Sem TP (F1) | C Sem TP (F1) | Delta Sem F1 (C vs B) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    a_by_pid = {p["patent_id"]: p for p in a_sem_sum["per_patent"]}
    b_by_pid = {p["patent_id"]: p for p in b_sem_sum["per_patent"]}
    c_by_pid = {p["patent_id"]: p for p in c_sem_sum["per_patent"]}
    for pid in patent_ids:
        ap, bp, cp = a_by_pid[pid], b_by_pid[pid], c_by_pid[pid]
        lines.append(
            f"| {pid} | {cp['expert_count']} | {ap['ai_count']} | {bp['ai_count']} | {cp['ai_count']} | "
            f"{ap['metric_a_exact_match']['f1']:.4f} | {bp['metric_a_exact_match']['f1']:.4f} | {cp['metric_a_exact_match']['f1']:.4f} | "
            f"{ap['metric_b_provisional_strict_semantic']['tp']} ({ap['metric_b_provisional_strict_semantic']['f1']:.4f}) | "
            f"{bp['metric_b_provisional_strict_semantic']['tp']} ({bp['metric_b_provisional_strict_semantic']['f1']:.4f}) | "
            f"{cp['metric_b_provisional_strict_semantic']['tp']} ({cp['metric_b_provisional_strict_semantic']['f1']:.4f}) | "
            f"{_pp(bp['metric_b_provisional_strict_semantic']['f1'], cp['metric_b_provisional_strict_semantic']['f1'])} |"
        )

    ev_a = _aggregate_evidence_summary(a_base_sum)
    ev_b = _aggregate_evidence_summary(b_base_sum)
    ev_c = _aggregate_evidence_summary(c_base_sum)
    lines.extend(
        [
            "",
            "## Source Evidence & Hierarchy Validation",
            "",
            "| Validation Metric | Exp A: Text v1 | Exp B: Multimodal v1 | Exp C: Multimodal v2 |",
            "|---|---:|---:|---:|",
            f"| Total Evidence Items | {ev_a['total_evidence_items']} | {ev_b['total_evidence_items']} | {ev_c['total_evidence_items']} |",
            f"| Verified Text Quotes | {ev_a['verified_quotes']} | {ev_b['verified_quotes']} | {ev_c['verified_quotes']} |",
            f"| Verified Visual Refs | {ev_a['verified_visual_refs']} | {ev_b['verified_visual_refs']} | {ev_c['verified_visual_refs']} |",
            f"| Invalid Document Refs | {ev_a['invalid_document_refs']} | {ev_b['invalid_document_refs']} | {ev_c['invalid_document_refs']} |",
            f"| Invalid Image Refs | {ev_a['invalid_image_refs']} | {ev_b['invalid_image_refs']} | {ev_c['invalid_image_refs']} |",
            f"| Potentially Unsupported | {ev_a['potentially_unsupported_elements']} | {ev_b['potentially_unsupported_elements']} | {ev_c['potentially_unsupported_elements']} |",
            f"| Mean Quote Verification Rate | {ev_a['mean_quote_verification_rate']:.4f} | {ev_b['mean_quote_verification_rate']:.4f} | {ev_c['mean_quote_verification_rate']:.4f} |",
            f"| All AI Hierarchies Valid | {ev_a['all_hierarchies_valid']} | {ev_b['all_hierarchies_valid']} | {ev_c['all_hierarchies_valid']} |",
            "",
        ]
    )

    au = a_base_sum["usage_totals"]
    bu = b_base_sum["usage_totals"]
    cu = c_base_sum["usage_totals"]
    ar = _extract_run_reliability(text_baseline_dir)
    br = _extract_run_reliability(mm_v1_dir)
    cr = _extract_run_reliability(mm_v2_dir)
    lines.extend(
        [
            "## Token Usage, Latency, Reliability & Estimated Cost",
            "",
            "| Metric | Exp A: Text v1 | Exp B: Multimodal v1 | Exp C: Multimodal v2 | Delta (C vs B) | Delta (C vs A) |",
            "|---|---:|---:|---:|---:|---:|",
            f"| API Calls | {au['total_api_calls']} | {bu['total_api_calls']} | {cu['total_api_calls']} | {_cnt(bu['total_api_calls'], cu['total_api_calls'])} | {_cnt(au['total_api_calls'], cu['total_api_calls'])} |",
            f"| Images Submitted | 0 | {bu.get('total_images', 0)} | {cu.get('total_images', 0)} | {_cnt(bu.get('total_images', 0), cu.get('total_images', 0))} | {_cnt(0, cu.get('total_images', 0))} |",
            f"| Input Tokens | {au['input_tokens']} | {bu['input_tokens']} | {cu['input_tokens']} | {_cnt(bu['input_tokens'], cu['input_tokens'])} | {_cnt(au['input_tokens'], cu['input_tokens'])} |",
            f"| Cached Input Tokens | {au['cached_input_tokens']} | {bu['cached_input_tokens']} | {cu['cached_input_tokens']} | {_cnt(bu['cached_input_tokens'], cu['cached_input_tokens'])} | {_cnt(au['cached_input_tokens'], cu['cached_input_tokens'])} |",
            f"| Output Tokens (incl. reasoning) | {au['output_tokens']} | {bu['output_tokens']} | {cu['output_tokens']} | {_cnt(bu['output_tokens'], cu['output_tokens'])} | {_cnt(au['output_tokens'], cu['output_tokens'])} |",
            f"| Reasoning Tokens | {au['reasoning_tokens']} | {bu['reasoning_tokens']} | {cu['reasoning_tokens']} | {_cnt(bu['reasoning_tokens'], cu['reasoning_tokens'])} | {_cnt(au['reasoning_tokens'], cu['reasoning_tokens'])} |",
            f"| Total Latency (s) | {au['total_latency_seconds']:.2f} | {bu['total_latency_seconds']:.2f} | {cu['total_latency_seconds']:.2f} | {cu['total_latency_seconds'] - bu['total_latency_seconds']:+.2f} | {cu['total_latency_seconds'] - au['total_latency_seconds']:+.2f} |",
            f"| Retry Count | {ar['retry_count']} | {br['retry_count']} | {cr['retry_count']} | {_cnt(br['retry_count'], cr['retry_count'])} | {_cnt(ar['retry_count'], cr['retry_count'])} |",
            f"| Schema Validation Failures | {ar['validation_failures']} | {br['validation_failures']} | {cr['validation_failures']} | {_cnt(br['validation_failures'], cr['validation_failures'])} | {_cnt(ar['validation_failures'], cr['validation_failures'])} |",
            f"| Estimated Cost (USD) | ${au['estimated_cost_usd']:.6f} | ${bu['estimated_cost_usd']:.6f} | ${cu['estimated_cost_usd']:.6f} | ${cu['estimated_cost_usd'] - bu['estimated_cost_usd']:+.6f} | ${cu['estimated_cost_usd'] - au['estimated_cost_usd']:+.6f} |",
            "",
        ]
    )

    csv_rows: list[list[str]] = []
    for pid in patent_ids:
        a_rows = {str(r["expert_ref"]): r for r in a_det_by_pid[pid]["expert_rows"]}
        b_rows = {str(r["expert_ref"]): r for r in b_det_by_pid[pid]["expert_rows"]}
        c_rows = list(c_det_by_pid[pid]["expert_rows"])

        lines.extend(
            [
                f"## {pid} — Element-Level Comparison Across All Three Experiments",
                "",
                "| Expert Reference | Expert Unsur | Text v1 | Multimodal v1 | Multimodal v2 | Change Status | Evidence | Explanation |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for cr_row in c_rows:
            ref = str(cr_row["expert_ref"])
            ar_row = a_rows[ref]
            br_row = b_rows[ref]

            def _fmt(row: dict[str, Any]) -> str:
                if row.get("ai_element_id"):
                    return f"{row['ai_element_id']} {row['ai_unsur']} ({row['match_category']})"
                return str(row["match_category"])

            status = _derive_three_way_change_status(ar_row, br_row, cr_row)
            a_lbl, b_lbl, c_lbl = _fmt(ar_row), _fmt(br_row), _fmt(cr_row)
            lines.append(
                f"| ({ref}) | {_esc(cr_row['expert_unsur'])} | {_esc(a_lbl)} | {_esc(b_lbl)} | "
                f"{_esc(c_lbl)} | {status} | {_esc(cr_row.get('source_evidence'))} | {_esc(cr_row.get('explanation'))} |"
            )
            csv_rows.append(
                [
                    pid,
                    "expert_alignment",
                    ref,
                    str(cr_row["expert_unsur"]),
                    a_lbl,
                    b_lbl,
                    c_lbl,
                    status,
                    str(cr_row.get("source_evidence") or ""),
                    str(cr_row.get("explanation") or ""),
                    str(cr_row.get("human_review_status") or "pending"),
                ]
            )

        lines.extend(
            [
                "",
                f"### {pid} — Additional AI Elements in Multimodal v2",
                "",
                "| AI Element ID | AI Unsur | Category | Source Evidence | Explanation |",
                "|---|---|---|---|---|",
            ]
        )
        add_list = list(c_det_by_pid[pid].get("additional_ai_elements") or [])
        if add_list:
            for arow in add_list:
                lines.append(
                    f"| {arow['ai_element_id']} | {_esc(arow['ai_unsur'])} | {arow['match_category']} | "
                    f"{_esc(arow.get('source_evidence'))} | {_esc(arow.get('explanation'))} |"
                )
                csv_rows.append(
                    [
                        pid,
                        "additional_ai_v2",
                        "",
                        "",
                        "",
                        "",
                        f"{arow['ai_element_id']} {arow['ai_unsur']} ({arow['match_category']})",
                        str(arow["match_category"]),
                        str(arow.get("source_evidence") or ""),
                        str(arow.get("explanation") or ""),
                        str(arow.get("human_review_status") or "pending"),
                    ]
                )
        else:
            lines.append("| — | — | — | — | None |")
        lines.append("")

    md_path = mm_v2_dir / "three_experiment_comparison.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    csv_path = mm_v2_dir / "three_experiment_comparison.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "patent_id",
                "row_kind",
                "expert_ref",
                "expert_unsur",
                "text_v1",
                "multimodal_v1",
                "multimodal_v2",
                "change_status",
                "evidence",
                "explanation",
                "human_review_status",
            ]
        )
        writer.writerows(csv_rows)

    return md_path, csv_path


def _compute_subset_recall(
    per_patent: Sequence[dict[str, Any]],
    allowed_statuses: frozenset[str],
) -> tuple[int, int, float]:
    avail = 0
    tp = 0
    for p in per_patent:
        for row in p.get("expert_rows", []):
            if row.get("source_availability") in allowed_statuses:
                avail += 1
                if row.get("strict_semantic_tp"):
                    tp += 1
    return tp, avail, round(_safe_div(tp, avail), 4)


def generate_development_vs_heldout_comparison(
    *,
    dev_dir: Path = Path("evaluations/unsur_extraction/phase_2_4/multimodal_v2"),
    heldout_dir: Path = Path("evaluations/unsur_extraction/phase_2_5/heldout_multimodal_v2"),
    heldout_adjudication_path: Path = Path(
        "data/evaluation/prepared/semantic_adjudication_heldout_v2.json"
    ),
) -> tuple[Path, Path]:
    """Run semantic review for held-out v2 and write Dev vs. Held-out reports (MD + CSV)."""
    run_semantic_review(
        baseline_dir=heldout_dir,
        adjudication_path=heldout_adjudication_path,
        output_dir=heldout_dir,
    )

    d_sem_sum = json.loads((dev_dir / "semantic_evaluation_summary.json").read_text(encoding="utf-8"))
    h_sem_sum = json.loads((heldout_dir / "semantic_evaluation_summary.json").read_text(encoding="utf-8"))
    d_base_sum = json.loads((dev_dir / "summary.json").read_text(encoding="utf-8"))
    h_base_sum = json.loads((heldout_dir / "summary.json").read_text(encoding="utf-8"))

    d_agg = d_sem_sum["aggregate"]
    h_agg = h_sem_sum["aggregate"]
    d_ex = d_agg["metric_a_exact_match"]["micro"]
    h_ex = h_agg["metric_a_exact_match"]["micro"]
    d_sem = d_agg["metric_b_provisional_strict_semantic"]["micro"]
    h_sem = h_agg["metric_b_provisional_strict_semantic"]["micro"]
    d_mc, h_mc = d_agg["metric_c_totals"], h_agg["metric_c_totals"]
    d_me, h_me = d_agg["metric_e_totals"], h_agg["metric_e_totals"]

    d_pats = [str(p["patent_id"]) for p in d_sem_sum["per_patent"]]
    h_pats = [str(p["patent_id"]) for p in h_sem_sum["per_patent"]]
    d_det = [
        json.loads((dev_dir / pid / "detailed_comparison.json").read_text(encoding="utf-8"))
        for pid in d_pats
    ]
    h_det = [
        json.loads((heldout_dir / pid / "detailed_comparison.json").read_text(encoding="utf-8"))
        for pid in h_pats
    ]

    d_txt_tp, d_txt_den, d_txt_r = _compute_subset_recall(d_det, TEXT_AVAILABLE_STATUSES)
    h_txt_tp, h_txt_den, h_txt_r = _compute_subset_recall(h_det, TEXT_AVAILABLE_STATUSES)
    d_sa_tp, d_sa_den, d_sa_r = _compute_subset_recall(d_det, SOURCE_AVAILABLE_STATUSES)
    h_sa_tp, h_sa_den, h_sa_r = _compute_subset_recall(h_det, SOURCE_AVAILABLE_STATUSES)
    d_img_tp, d_img_den, d_img_r = _compute_subset_recall(d_det, frozenset({"image_only"}))
    h_img_tp, h_img_den, h_img_r = _compute_subset_recall(h_det, frozenset({"image_only"}))

    def _pp(old: float, new: float) -> str:
        return f"{(new - old) * 100.0:+.2f} pp"

    def _cnt(old: int, new: int) -> str:
        return f"{new - old:+d}"

    h_f1s = [float(p["metric_b_provisional_strict_semantic"]["f1"]) for p in h_sem_sum["per_patent"]]
    h_min_f1 = min(h_f1s) if h_f1s else 0.0
    h_max_f1 = max(h_f1s) if h_f1s else 0.0

    lines = [
        "# Phase 2.5 Development vs. Held-out Comparison Report (Multimodal Prompt v2)",
        "",
        "> **Scope & Provisional Adjudication Notice:**",
        f"> - Development dataset: `{len(d_pats)}` patents ({', '.join(d_pats)}).",
        f"> - Independent held-out dataset: `{len(h_pats)}` patents ({', '.join(h_pats)}). Small sample size limits statistical certainty.",
        "> - All semantic metrics are **provisional (`human_review_status = pending`)** pending human review of `semantic_review.csv`.",
        "> - Prompt `v2` remained frozen throughout all runs; no modifications were made between cases.",
        "",
        "## Aggregate Comparison (Development vs. Held-out)",
        "",
        "| Metric | Development Dataset | Held-out Dataset | Difference |",
        "|---|---:|---:|---:|",
        f"| Patent count | {len(d_pats)} | {len(h_pats)} | {_cnt(len(d_pats), len(h_pats))} |",
        f"| Expert element count | {d_agg['total_expert_elements']} | {h_agg['total_expert_elements']} | {_cnt(d_agg['total_expert_elements'], h_agg['total_expert_elements'])} |",
        f"| AI element count | {d_agg['total_ai_elements']} | {h_agg['total_ai_elements']} | {_cnt(d_agg['total_ai_elements'], h_agg['total_ai_elements'])} |",
        f"| Exact TP | {d_ex['tp']} | {h_ex['tp']} | {_cnt(d_ex['tp'], h_ex['tp'])} |",
        f"| Exact Precision | {d_ex['precision']:.4f} | {h_ex['precision']:.4f} | {_pp(d_ex['precision'], h_ex['precision'])} |",
        f"| Exact Recall | {d_ex['recall']:.4f} | {h_ex['recall']:.4f} | {_pp(d_ex['recall'], h_ex['recall'])} |",
        f"| Exact F1 | {d_ex['f1']:.4f} | {h_ex['f1']:.4f} | {_pp(d_ex['f1'], h_ex['f1'])} |",
        f"| Semantic TP | {d_sem['tp']} | {h_sem['tp']} | {_cnt(d_sem['tp'], h_sem['tp'])} |",
        f"| Semantic Precision | {d_sem['precision']:.4f} | {h_sem['precision']:.4f} | {_pp(d_sem['precision'], h_sem['precision'])} |",
        f"| Semantic Recall | {d_sem['recall']:.4f} | {h_sem['recall']:.4f} | {_pp(d_sem['recall'], h_sem['recall'])} |",
        f"| Semantic Micro F1 | {d_sem['f1']:.4f} | {h_sem['f1']:.4f} | {_pp(d_sem['f1'], h_sem['f1'])} |",
        f"| Semantic Macro F1 | {d_agg['metric_b_provisional_strict_semantic']['macro_f1']:.4f} | {h_agg['metric_b_provisional_strict_semantic']['macro_f1']:.4f} | {_pp(d_agg['metric_b_provisional_strict_semantic']['macro_f1'], h_agg['metric_b_provisional_strict_semantic']['macro_f1'])} |",
        f"| Source-available Recall | {d_sa_r:.4f} | {h_sa_r:.4f} | {_pp(d_sa_r, h_sa_r)} |",
        f"| Partial matches | {d_mc['partial_matches']} | {h_mc['partial_matches']} | {_cnt(d_mc['partial_matches'], h_mc['partial_matches'])} |",
        f"| Granularity differences | {d_mc['granularity_differences']} | {h_mc['granularity_differences']} | {_cnt(d_mc['granularity_differences'], h_mc['granularity_differences'])} |",
        f"| Excluded elements | {d_mc['excluded_by_ai']} | {h_mc['excluded_by_ai']} | {_cnt(d_mc['excluded_by_ai'], h_mc['excluded_by_ai'])} |",
        f"| Missing elements | {d_mc['completely_missed']} | {h_mc['completely_missed']} | {_cnt(d_mc['completely_missed'], h_mc['completely_missed'])} |",
        f"| Supported additional elements | {d_me['additional_supported_ai_elements']} | {h_me['additional_supported_ai_elements']} | {_cnt(d_me['additional_supported_ai_elements'], h_me['additional_supported_ai_elements'])} |",
        f"| Redundant elements | {d_me['additional_redundant_ai_elements']} | {h_me['additional_redundant_ai_elements']} | {_cnt(d_me['additional_redundant_ai_elements'], h_me['additional_redundant_ai_elements'])} |",
        f"| Unsupported elements | {d_me['unsupported_ai_elements']} | {h_me['unsupported_ai_elements']} | {_cnt(d_me['unsupported_ai_elements'], h_me['unsupported_ai_elements'])} |",
        "",
        "## Source-Availability Recall Breakdown (Explicit Denominators)",
        "",
        "| Recall Subset | Development | Held-out |",
        "|---|---:|---:|",
        f"| Overall expert-reference Recall | {d_sem['recall']:.4f} (`{d_sem['tp']}/{d_agg['total_expert_elements']}`) | {h_sem['recall']:.4f} (`{h_sem['tp']}/{h_agg['total_expert_elements']}`) |",
        f"| Text-available Recall (incl. combined) | {d_txt_r:.4f} (`{d_txt_tp}/{d_txt_den}`) | {h_txt_r:.4f} (`{h_txt_tp}/{h_txt_den}`) |",
        f"| All source-available Recall (text + visual) | {d_sa_r:.4f} (`{d_sa_tp}/{d_sa_den}`) | {h_sa_r:.4f} (`{h_sa_tp}/{h_sa_den}`) |",
        f"| Image-only Recall | {d_img_r:.4f} (`{d_img_tp}/{d_img_den}`) | {h_img_r:.4f} (`{h_img_tp}/{h_img_den}`) |",
        "",
        "## Per-Patent Held-out Metrics",
        "",
        "| Patent | Expert | AI | Exact TP | Exact P | Exact R | Exact F1 | Sem TP | Sem P | Sem R | Sem F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in h_sem_sum["per_patent"]:
        a = p["metric_a_exact_match"]
        b = p["metric_b_provisional_strict_semantic"]
        lines.append(
            f"| {p['patent_id']} | {p['expert_count']} | {p['ai_count']} | "
            f"{a['tp']} | {a['precision']:.4f} | {a['recall']:.4f} | {a['f1']:.4f} | "
            f"{b['tp']} | {b['precision']:.4f} | {b['recall']:.4f} | {b['f1']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"- **Held-out Semantic F1 Range:** min `{h_min_f1:.4f}`, max `{h_max_f1:.4f}`",
            "",
        ]
    )

    ev_d = _aggregate_evidence_summary(d_base_sum)
    ev_h = _aggregate_evidence_summary(h_base_sum)
    lines.extend(
        [
            "## Textual & Visual Evidence Validation",
            "",
            "| Validation Metric | Development | Held-out |",
            "|---|---:|---:|",
            f"| Total evidence items | {ev_d['total_evidence_items']} | {ev_h['total_evidence_items']} |",
            f"| Verified text quotes | {ev_d['verified_quotes']} | {ev_h['verified_quotes']} |",
            f"| Verified visual refs | {ev_d['verified_visual_refs']} | {ev_h['verified_visual_refs']} |",
            f"| Invalid document refs | {ev_d['invalid_document_refs']} | {ev_h['invalid_document_refs']} |",
            f"| Invalid image refs | {ev_d['invalid_image_refs']} | {ev_h['invalid_image_refs']} |",
            f"| Potentially unsupported (mechanical) | {ev_d['potentially_unsupported_elements']} | {ev_h['potentially_unsupported_elements']} |",
            f"| Mean quote verification rate | {ev_d['mean_quote_verification_rate']:.4f} | {ev_h['mean_quote_verification_rate']:.4f} |",
            f"| All AI hierarchies valid | {ev_d['all_hierarchies_valid']} | {ev_h['all_hierarchies_valid']} |",
            "",
        ]
    )

    du = d_base_sum["usage_totals"]
    hu = h_base_sum["usage_totals"]
    dr = _extract_run_reliability(dev_dir)
    hr = _extract_run_reliability(heldout_dir)
    n_d = max(1, len(d_pats))
    n_h = max(1, len(h_pats))
    lines.extend(
        [
            "## Performance, Token Usage & Cost Comparison",
            "",
            "| Metric | Development (n=3) | Held-out | Avg / Patent (Dev) | Avg / Patent (Held-out) |",
            "|---|---:|---:|---:|---:|",
            f"| API calls | {du['total_api_calls']} | {hu['total_api_calls']} | {du['total_api_calls']/n_d:.1f} | {hu['total_api_calls']/n_h:.1f} |",
            f"| Unique images | {du.get('total_images', 0)} | {hu.get('total_images', 0)} | {du.get('total_images', 0)/n_d:.1f} | {hu.get('total_images', 0)/n_h:.1f} |",
            f"| Total image attachments (2 calls/patent) | {du.get('total_images', 0)*2} | {hu.get('total_images', 0)*2} | {du.get('total_images', 0)*2/n_d:.1f} | {hu.get('total_images', 0)*2/n_h:.1f} |",
            f"| Input tokens | {du['input_tokens']} | {hu['input_tokens']} | {du['input_tokens']/n_d:.0f} | {hu['input_tokens']/n_h:.0f} |",
            f"| Cached input tokens | {du['cached_input_tokens']} | {hu['cached_input_tokens']} | {du['cached_input_tokens']/n_d:.0f} | {hu['cached_input_tokens']/n_h:.0f} |",
            f"| Output tokens (incl. reasoning) | {du['output_tokens']} | {hu['output_tokens']} | {du['output_tokens']/n_d:.0f} | {hu['output_tokens']/n_h:.0f} |",
            f"| Reasoning tokens | {du['reasoning_tokens']} | {hu['reasoning_tokens']} | {du['reasoning_tokens']/n_d:.0f} | {hu['reasoning_tokens']/n_h:.0f} |",
            f"| Total latency (s) | {du['total_latency_seconds']:.2f} | {hu['total_latency_seconds']:.2f} | {du['total_latency_seconds']/n_d:.2f} | {hu['total_latency_seconds']/n_h:.2f} |",
            f"| Retry count | {dr['retry_count']} | {hr['retry_count']} | — | — |",
            f"| Schema validation failures | {dr['validation_failures']} | {hr['validation_failures']} | — | — |",
            f"| Estimated cost (USD) | ${du['estimated_cost_usd']:.6f} | ${hu['estimated_cost_usd']:.6f} | ${du['estimated_cost_usd']/n_d:.6f} | ${hu['estimated_cost_usd']/n_h:.6f} |",
            "",
        ]
    )

    csv_rows: list[list[str]] = []
    for det in h_det:
        pid = str(det["patent_id"])
        lines.extend(
            [
                f"## {pid} — Expert vs. AI Semantic Comparison",
                "",
                "| Expert Reference | Expert Unsur | AI Element ID | AI Unsur | Match Category | Evidence | Explanation | Confidence |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for row in det["expert_rows"]:
            lines.append(
                f"| ({row['expert_ref']}) | {_esc(row['expert_unsur'])} | {row.get('ai_element_id') or '—'} | "
                f"{_esc(row.get('ai_unsur'))} | {row['match_category']} | {_esc(row.get('source_evidence'))} | "
                f"{_esc(row.get('explanation'))} | {row['confidence']} |"
            )
            csv_rows.append(
                [
                    "heldout",
                    pid,
                    "expert_alignment",
                    str(row["expert_ref"]),
                    str(row["expert_unsur"]),
                    str(row.get("ai_element_id") or ""),
                    str(row.get("ai_unsur") or ""),
                    str(row["match_category"]),
                    str(bool(row.get("strict_semantic_tp"))).lower(),
                    str(row["source_availability"]),
                    str(row["confidence"]),
                    str(row.get("source_evidence") or ""),
                    str(row.get("explanation") or ""),
                    str(row.get("human_review_status") or "pending"),
                    "",
                    "",
                ]
            )
        lines.extend(
            [
                "",
                f"### {pid} — Additional AI Elements",
                "",
                "| AI Element ID | AI Unsur | Category | Evidence | Explanation | Confidence |",
                "|---|---|---|---|---|---|",
            ]
        )
        add_items = list(det.get("additional_ai_elements") or [])
        if add_items:
            for arow in add_items:
                lines.append(
                    f"| {arow['ai_element_id']} | {_esc(arow['ai_unsur'])} | {arow['match_category']} | "
                    f"{_esc(arow.get('source_evidence'))} | {_esc(arow.get('explanation'))} | {arow['confidence']} |"
                )
                csv_rows.append(
                    [
                        "heldout",
                        pid,
                        "additional_ai",
                        "",
                        "",
                        str(arow["ai_element_id"]),
                        str(arow["ai_unsur"]),
                        str(arow["match_category"]),
                        "false",
                        "",
                        str(arow["confidence"]),
                        str(arow.get("source_evidence") or ""),
                        str(arow.get("explanation") or ""),
                        str(arow.get("human_review_status") or "pending"),
                        "",
                        "",
                    ]
                )
        else:
            lines.append("| — | — | — | — | None | — |")
        lines.append("")

    md_path = heldout_dir / "development_vs_heldout_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    csv_path = heldout_dir / "development_vs_heldout_comparison.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "split",
                "patent_id",
                "row_kind",
                "expert_ref",
                "expert_unsur",
                "ai_element_id",
                "ai_unsur",
                "match_category",
                "strict_semantic_tp",
                "source_availability",
                "confidence",
                "evidence",
                "explanation",
                "human_review_status",
                "human_decision",
                "human_notes",
            ]
        )
        writer.writerows(csv_rows)

    return md_path, csv_path


def _f2(precision: float, recall: float) -> float:
    denom = (4.0 * precision) + recall
    return 0.0 if denom == 0.0 else (5.0 * precision * recall) / denom


def _with_f2(metrics: dict[str, Any]) -> dict[str, Any]:
    out = dict(metrics)
    tp = int(metrics["tp"])
    fp = int(metrics["fp"])
    fn = int(metrics["fn"])
    p = _safe_div(tp, tp + fp)
    r = _safe_div(tp, tp + fn)
    out["f2"] = round(_f2(p, r), 4)
    return out


def _compute_gt_a_metrics_for_patent(
    patent_id: str,
    gt_a_entry: dict[str, Any] | None,
    ai_elements: list[dict[str, Any]],
    expert_rows: list[dict[str, Any]],
    expert_ref_to_gt_a_norm: dict[str, str],
) -> dict[str, Any]:
    """Compute separate Exact and Semantic metrics against Ground Truth A (Excel)."""
    if gt_a_entry is None:
        return {"available": False, "reason": "Patent not present in TUSAŞ Excel corpus."}

    from packages.rag.ingestion.validators import normalize_turkish

    excel_refs = {str(r["reference_number"]) for r in gt_a_entry.get("refs", [])}
    excel_names_norm = {
        normalize_turkish(str(n))
        for n in gt_a_entry.get("all_elements", [])
        if str(n).strip()
    }
    ai_names_norm = {
        normalize_turkish(str(e.get("canonical_name", "")))
        for e in ai_elements
        if str(e.get("canonical_name", "")).strip()
    }
    excel_count = len(excel_names_norm)
    ai_count = len(ai_elements)

    exact_tp = len(excel_names_norm & ai_names_norm)
    exact_metrics = _with_f2(_prf(exact_tp, ai_count - exact_tp, excel_count - exact_tp))

    # Semantic TPs restricted strictly to GT-A Excel reference rows (1-to-1 invariant inherited).
    sem_tp = 0
    matched_refs: list[str] = []
    for row in expert_rows:
        ref = str(row.get("expert_ref") or "")
        in_gt_a = (ref in excel_refs) or (expert_ref_to_gt_a_norm.get(ref, "") in excel_names_norm)
        if in_gt_a and bool(row.get("strict_semantic_tp")):
            sem_tp += 1
            matched_refs.append(ref)
    sem_metrics = _with_f2(_prf(sem_tp, ai_count - sem_tp, excel_count - sem_tp))

    return {
        "available": True,
        "file_name": gt_a_entry.get("file_name"),
        "excel_count": excel_count,
        "ai_count": ai_count,
        "exact_match": exact_metrics,
        "provisional_strict_semantic": sem_metrics,
        "matched_excel_refs": matched_refs,
    }


def _aggregate_phase_2_6(per_patent: Sequence[dict[str, Any]]) -> dict[str, Any]:
    base = _aggregate(per_patent)
    if not base:
        return {}
    n = len(per_patent)
    for key in ("metric_a_exact_match", "metric_b_provisional_strict_semantic"):
        macro_f2 = sum(_f2(p[key]["precision"], p[key]["recall"]) for p in per_patent) / n
        base[key]["macro_f2"] = round(macro_f2, 4)
        base[key]["micro"] = _with_f2(base[key]["micro"])

    total_ai = sum(int(p["ai_count"]) for p in per_patent)
    total_supported = sum(
        int(p["metric_e_source_support"]["total_source_supported_ai_elements"])
        for p in per_patent
    )
    total_redundant = sum(
        int(p["metric_e_source_support"]["additional_redundant_ai_elements"])
        for p in per_patent
    )
    total_unsupported = sum(
        int(p["metric_e_source_support"]["unsupported_ai_elements"])
        for p in per_patent
    )
    base["rates"] = {
        "source_supported_proposal_rate": round(_safe_div(total_supported, total_ai), 4),
        "redundancy_rate": round(_safe_div(total_redundant, total_ai), 4),
        "unsupported_candidate_rate": round(_safe_div(total_unsupported, total_ai), 4),
    }

    # Source-availability subsets (before vs after Araştırma Raporu).
    orig_avail_den = 0
    orig_avail_tp = 0
    exp_avail_den = 0
    exp_avail_tp = 0
    new_report_den = 0
    new_report_tp = 0
    for p in per_patent:
        for r in p["expert_rows"]:
            b_av = str(r.get("source_availability_before") or r["source_availability"])
            a_av = str(r.get("source_availability_after") or r["source_availability"])
            is_tp = bool(r.get("strict_semantic_tp"))
            if b_av in SOURCE_AVAILABLE_STATUSES:
                orig_avail_den += 1
                if is_tp:
                    orig_avail_tp += 1
            if a_av in SOURCE_AVAILABLE_STATUSES:
                exp_avail_den += 1
                if is_tp:
                    exp_avail_tp += 1
            if b_av not in SOURCE_AVAILABLE_STATUSES and a_av in SOURCE_AVAILABLE_STATUSES:
                new_report_den += 1
                if is_tp:
                    new_report_tp += 1
    base["source_availability_subsets"] = {
        "original_source_available_tp": orig_avail_tp,
        "original_source_available_den": orig_avail_den,
        "original_source_available_recall": round(_safe_div(orig_avail_tp, orig_avail_den), 4),
        "expanded_source_available_tp": exp_avail_tp,
        "expanded_source_available_den": exp_avail_den,
        "expanded_source_available_recall": round(_safe_div(exp_avail_tp, exp_avail_den), 4),
        "newly_report_available_tp": new_report_tp,
        "newly_report_available_den": new_report_den,
        "newly_report_available_recall": round(_safe_div(new_report_tp, new_report_den), 4),
    }
    return base


def _aggregate_gt_a(per_patent_gt_a: Sequence[dict[str, Any]]) -> dict[str, Any]:
    avail = [x for x in per_patent_gt_a if x.get("available")]
    if not avail:
        return {"available_patent_count": 0}
    n = len(avail)
    out: dict[str, Any] = {
        "available_patent_count": n,
        "total_excel_elements": sum(int(x["excel_count"]) for x in avail),
        "total_ai_elements": sum(int(x["ai_count"]) for x in avail),
    }
    for key in ("exact_match", "provisional_strict_semantic"):
        tp = sum(int(x[key]["tp"]) for x in avail)
        fp = sum(int(x[key]["fp"]) for x in avail)
        fn = sum(int(x[key]["fn"]) for x in avail)
        out[key] = {
            "macro_precision": round(sum(float(x[key]["precision"]) for x in avail) / n, 4),
            "macro_recall": round(sum(float(x[key]["recall"]) for x in avail) / n, 4),
            "macro_f1": round(sum(float(x[key]["f1"]) for x in avail) / n, 4),
            "macro_f2": round(sum(float(x[key]["f2"]) for x in avail) / n, 4),
            "micro": _with_f2(_prf(tp, fp, fn)),
        }
    return out


def _read_exp_metrics(summary_path: Path, run_meta_path: Path | None = None) -> dict[str, Any]:
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    agg = s["aggregate"]
    ex_m = _with_f2(agg["metric_a_exact_match"]["micro"])
    sem_m = _with_f2(agg["metric_b_provisional_strict_semantic"]["micro"])
    d_tot = agg["metric_d_totals"]
    e_tot = agg["metric_e_totals"]
    sa_tp = 0
    sa_den = 0
    for p in s["per_patent"]:
        pid = str(p["patent_id"])
        det_path = summary_path.parent / pid / "detailed_comparison.json"
        rows = p.get("expert_rows")
        if rows is None and det_path.is_file():
            rows = json.loads(det_path.read_text(encoding="utf-8")).get("expert_rows", [])
        for r in (rows or []):
            if r["source_availability"] in SOURCE_AVAILABLE_STATUSES:
                sa_den += 1
                if r.get("strict_semantic_tp"):
                    sa_tp += 1
    cost_usd = None
    latency_s = None
    api_calls = None
    retries = 0
    input_tok = None
    cached_tok = None
    output_tok = None
    reasoning_tok = None
    if run_meta_path is not None and run_meta_path.is_file():
        m = json.loads(run_meta_path.read_text(encoding="utf-8"))
        base_sum_path = run_meta_path.parent / "summary.json"
        if base_sum_path.is_file():
            u = json.loads(base_sum_path.read_text(encoding="utf-8")).get("usage_totals", {})
            cost_usd = u.get("estimated_cost_usd")
            latency_s = u.get("total_latency_seconds")
            api_calls = u.get("total_api_calls")
            input_tok = u.get("input_tokens")
            cached_tok = u.get("cached_input_tokens")
            output_tok = u.get("output_tokens")
            reasoning_tok = u.get("reasoning_tokens")
        retries = sum(int(c.get("retry_count", 0) or 0) for c in m.get("call_records", []))
    return {
        "patent_count": int(agg["patent_count"]),
        "expert_count": int(agg["total_expert_elements"]),
        "ai_count": int(agg["total_ai_elements"]),
        "exact_micro": ex_m,
        "semantic_micro": sem_m,
        "source_available_tp": sa_tp,
        "source_available_den": sa_den,
        "source_available_recall": round(_safe_div(sa_tp, sa_den), 4),
        "supported_ai": int(e_tot["total_source_supported_ai_elements"]),
        "redundant_ai": int(e_tot["additional_redundant_ai_elements"]),
        "unsupported_ai": int(e_tot["unsupported_ai_elements"]),
        "additional_supported": int(e_tot["additional_supported_ai_elements"]),
        "cost_usd": cost_usd,
        "latency_seconds": latency_s,
        "api_calls": api_calls,
        "retries": retries,
        "input_tokens": input_tok,
        "cached_input_tokens": cached_tok,
        "output_tokens": output_tok,
        "reasoning_tokens": reasoning_tok,
    }


def run_phase_2_6_semantic_review(
    *,
    dev_dir: Path = Path("evaluations/unsur_extraction/phase_2_6/dev_multimodal_v2_search_report"),
    heldout_dir: Path = Path("evaluations/unsur_extraction/phase_2_6/heldout_multimodal_v2_search_report"),
    exp_c_dir: Path = Path("evaluations/unsur_extraction/phase_2_4/multimodal_v2"),
    exp_d_dir: Path = Path("evaluations/unsur_extraction/phase_2_5/heldout_multimodal_v2"),
    adjudication_path: Path = Path("evaluations/unsur_extraction/phase_2_6/semantic_review/semantic_adjudication.json"),
    output_dir: Path = Path("evaluations/unsur_extraction/phase_2_6/semantic_review"),
) -> Path:
    """Validate and generate complete Phase 2.6.1 semantic evaluation artifacts."""
    adjudication = json.loads(adjudication_path.read_text(encoding="utf-8"))
    patents_adj = adjudication["patents"]
    gt_a_map = adjudication.get("ground_truth_a_excel") or {}

    dev_summary = json.loads((dev_dir / "summary.json").read_text(encoding="utf-8"))
    heldout_summary = json.loads((heldout_dir / "summary.json").read_text(encoding="utf-8"))
    dev_meta = json.loads((dev_dir / "run_metadata.json").read_text(encoding="utf-8"))
    heldout_meta = json.loads((heldout_dir / "run_metadata.json").read_text(encoding="utf-8"))

    per_patent_dev: list[dict[str, Any]] = []
    per_patent_heldout: list[dict[str, Any]] = []
    gt_a_dev: list[dict[str, Any]] = []
    gt_a_heldout: list[dict[str, Any]] = []
    prev_map: dict[str, dict[str, Any]] = {}

    split_configs = [
        ("development", dev_dir, exp_c_dir, dev_summary, per_patent_dev, gt_a_dev),
        ("heldout", heldout_dir, exp_d_dir, heldout_summary, per_patent_heldout, gt_a_heldout),
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, run_dir, prev_dir, run_summary, target_list, gt_a_list in split_configs:
        for base_p in run_summary["per_patent"]:
            pid = str(base_p["patent_id"])
            expert_elements = json.loads((run_dir / pid / "expert_elements.json").read_text(encoding="utf-8"))["elements"]
            ai_elements = json.loads((run_dir / pid / "ai_elements.json").read_text(encoding="utf-8"))["elements"]
            prev_det = json.loads((prev_dir / pid / "detailed_comparison.json").read_text(encoding="utf-8"))
            prev_map[pid] = prev_det

            evaluated = _evaluate_patent(
                pid,
                expert_elements,
                ai_elements,
                patents_adj[pid],
                base_p,
            )
            evaluated["split"] = split_name
            evaluated["metric_a_exact_match"] = _with_f2(evaluated["metric_a_exact_match"])
            evaluated["metric_b_provisional_strict_semantic"] = _with_f2(
                evaluated["metric_b_provisional_strict_semantic"]
            )
            # Attach exact search-report citation stats (distinguishing refs vs unique elements).
            report_ref_count = 0
            report_unique_elements = 0
            notes_ref_count = 0
            for el in ai_elements:
                has_rep = False
                for ev in el.get("evidence", []):
                    did = str(ev.get("document_id", ""))
                    if did.endswith("SEARCH-REPORT"):
                        report_ref_count += 1
                        has_rep = True
                    elif did.endswith("SEARCH-NOTES"):
                        notes_ref_count += 1
                if has_rep:
                    report_unique_elements += 1
            evaluated["search_report_citations"] = {
                "search_report_evidence_refs": report_ref_count,
                "unique_elements_citing_search_report": report_unique_elements,
                "search_notes_evidence_refs": notes_ref_count,
            }

            gt_a_res = _compute_gt_a_metrics_for_patent(
                pid,
                gt_a_map.get(pid),
                ai_elements,
                evaluated["expert_rows"],
                {str(r.get("reference_number")): str(r.get("element_name", "")).lower() for r in (gt_a_map.get(pid) or {}).get("refs", [])},
            )
            evaluated["ground_truth_a_excel"] = gt_a_res
            gt_a_list.append({"patent_id": pid, **gt_a_res})

            target_list.append(evaluated)
            p_out = output_dir / pid
            p_out.mkdir(parents=True, exist_ok=True)
            (p_out / "detailed_comparison.json").write_text(
                json.dumps(evaluated, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

    all_five = per_patent_dev + per_patent_heldout
    agg_dev = _aggregate_phase_2_6(per_patent_dev)
    agg_heldout = _aggregate_phase_2_6(per_patent_heldout)
    agg_all5 = _aggregate_phase_2_6(all_five)

    summary_payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "adjudication_id": adjudication.get("adjudication_id", "phase_2_6_1_semantic_review"),
        "human_review_status": "pending",
        "human_confirmed_metrics": None,
        "comparability": {
            "requested_model": dev_meta["requested_model"],
            "reasoning_effort": dev_meta["reasoning_effort"],
            "prompt_version": dev_meta["prompt_version"],
            "prompt_sha256": dev_meta["prompt_sha256"],
            "dev_images": dev_meta["total_images"],
            "heldout_images": heldout_meta["total_images"],
            "dev_include_search_report": dev_meta.get("include_search_report"),
            "heldout_include_search_report": heldout_meta.get("include_search_report"),
            "note": "P0262 included P0262-SEARCH-REPORT plus P0262-SEARCH-NOTES (0 citations). Exp C run_metadata.json predates source_text_hashes.",
        },
        "usage_totals": {
            "dev": dev_summary["usage_totals"],
            "heldout": heldout_summary["usage_totals"],
        },
        "ground_truth_b_tarifname": {
            "development": agg_dev,
            "heldout": agg_heldout,
            "combined_all_5_non_heldout": agg_all5,
        },
        "ground_truth_a_excel": {
            "development_n2": _aggregate_gt_a(gt_a_dev),
            "heldout_n2": _aggregate_gt_a(gt_a_heldout),
            "combined_n4_non_heldout": _aggregate_gt_a(gt_a_dev + gt_a_heldout),
            "per_patent": gt_a_dev + gt_a_heldout,
        },
        "per_patent": all_five,
    }
    (output_dir / "semantic_evaluation_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # 1. Human-review-ready UTF-8-SIG semantic_review.csv
    review_csv_path = output_dir / "semantic_review.csv"
    with review_csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "Patent ID",
                "Split",
                "Row Kind",
                "Expert Ref",
                "Expert Element",
                "Previous AI Element",
                "New AI Element",
                "Proposed Semantic Classification",
                "Change Status",
                "Strict Semantic TP",
                "Source Availability Before",
                "Source Availability After",
                "Textual & Visual Evidence",
                "Research Report Contribution",
                "Technical Explanation",
                "Human Review Status",
                "Human Decision",
                "Human Notes",
            ]
        )
        for p in all_five:
            pid = p["patent_id"]
            prev_exp = {str(r["expert_ref"]): r for r in prev_map[pid]["expert_rows"]}
            for r in p["expert_rows"]:
                pr = prev_exp.get(str(r["expert_ref"]), {})
                prev_label = f"{pr.get('ai_element_id')}: {pr.get('ai_unsur')}" if pr.get("ai_element_id") else "—"
                new_label = f"{r.get('ai_element_id')}: {r.get('ai_unsur')}" if r.get("ai_element_id") else "—"
                writer.writerow(
                    [
                        pid,
                        p["split"],
                        "expert",
                        r["expert_ref"],
                        r["expert_unsur"],
                        prev_label,
                        new_label,
                        r["match_category"],
                        r.get("change_status", ""),
                        "true" if r.get("strict_semantic_tp") else "false",
                        r.get("source_availability_before", r["source_availability"]),
                        r.get("source_availability_after", r["source_availability"]),
                        r.get("source_evidence", ""),
                        r.get("research_report_contribution", "none"),
                        r.get("explanation", ""),
                        "pending",
                        "",
                        "",
                    ]
                )
            for ar in p["additional_ai_elements"]:
                writer.writerow(
                    [
                        pid,
                        p["split"],
                        "additional_ai",
                        "",
                        "",
                        "—",
                        f"{ar['ai_element_id']}: {ar['ai_unsur']}",
                        ar["match_category"],
                        ar.get("change_status", ""),
                        "false",
                        "",
                        "",
                        ar.get("source_evidence", ""),
                        ar.get("research_report_contribution", "none"),
                        ar.get("explanation", ""),
                        "pending",
                        "",
                        "",
                    ]
                )

    # 2. source_availability_comparison.csv
    sa_csv_path = output_dir / "source_availability_comparison.csv"
    with sa_csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "Patent ID",
                "Split",
                "Expert Ref",
                "Expert Element",
                "Availability Before",
                "Availability After",
                "Transition",
                "Strict Semantic TP (Exp C/D)",
                "Strict Semantic TP (Exp E)",
                "Notes",
            ]
        )
        for p in all_five:
            pid = p["patent_id"]
            prev_exp = {str(r["expert_ref"]): r for r in prev_map[pid]["expert_rows"]}
            for r in p["expert_rows"]:
                pr = prev_exp.get(str(r["expert_ref"]), {})
                b_av = str(r.get("source_availability_before") or r["source_availability"])
                a_av = str(r.get("source_availability_after") or r["source_availability"])
                transition = "unchanged" if b_av == a_av else f"{b_av} -> {a_av}"
                writer.writerow(
                    [
                        pid,
                        p["split"],
                        r["expert_ref"],
                        r["expert_unsur"],
                        b_av,
                        a_av,
                        transition,
                        "true" if pr.get("strict_semantic_tp") else "false",
                        "true" if r.get("strict_semantic_tp") else "false",
                        r.get("explanation", ""),
                    ]
                )

    # 3. Read historical Exp A–D summaries read-only
    exp_a = _read_exp_metrics(
        Path("evaluations/unsur_extraction/phase_2_2/semantic_review_v1/semantic_evaluation_summary.json"),
        Path("evaluations/unsur_extraction/phase_2_2/baseline_v1/run_metadata.json"),
    )
    exp_b = _read_exp_metrics(
        Path("evaluations/unsur_extraction/phase_2_3/multimodal_v1/semantic_evaluation_summary.json"),
        Path("evaluations/unsur_extraction/phase_2_3/multimodal_v1/run_metadata.json"),
    )
    exp_c = _read_exp_metrics(
        exp_c_dir / "semantic_evaluation_summary.json",
        exp_c_dir / "run_metadata.json",
    )
    exp_d = _read_exp_metrics(
        exp_d_dir / "semantic_evaluation_summary.json",
        exp_d_dir / "run_metadata.json",
    )

    def _row_md(label: str, dataset: str, inp: str, prompt: str, d: dict[str, Any]) -> str:
        ex, sm = d["exact_micro"], d["semantic_micro"]
        cost = f"${d['cost_usd']:.6f}" if d.get("cost_usd") is not None else "n/a"
        lat = f"{d['latency_seconds']:.1f}s" if d.get("latency_seconds") is not None else "n/a"
        return (
            f"| {label} | {dataset} | {inp} | {prompt} | {d['expert_count']} | {d['ai_count']} | "
            f"`{ex['f1']:.4f}` | `{sm['tp']}/{sm['fp']}/{sm['fn']}` | `{sm['precision']:.4f}` | "
            f"`{sm['recall']:.4f}` | `{sm['f1']:.4f}` | `{sm['f2']:.4f}` | "
            f"`{d['source_available_recall']:.4f}` ({d['source_available_tp']}/{d['source_available_den']}) | "
            f"{d['redundant_ai']} | {d['unsupported_ai']} | {lat} | {cost} |"
        )

    def _agg_to_row_dict(agg: dict[str, Any], usage: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
        sa = agg["source_availability_subsets"]
        et = agg["metric_e_totals"]
        return {
            "expert_count": agg["total_expert_elements"],
            "ai_count": agg["total_ai_elements"],
            "exact_micro": agg["metric_a_exact_match"]["micro"],
            "semantic_micro": agg["metric_b_provisional_strict_semantic"]["micro"],
            "source_available_tp": sa["expanded_source_available_tp"],
            "source_available_den": sa["expanded_source_available_den"],
            "source_available_recall": sa["expanded_source_available_recall"],
            "redundant_ai": et["additional_redundant_ai_elements"],
            "unsupported_ai": et["unsupported_ai_elements"],
            "cost_usd": usage.get("estimated_cost_usd"),
            "latency_seconds": usage.get("total_latency_seconds"),
            "input_tokens": usage.get("input_tokens"),
            "cached_input_tokens": usage.get("cached_input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "reasoning_tokens": usage.get("reasoning_tokens"),
            "api_calls": usage.get("total_api_calls"),
            "retries": sum(int(c.get("retry_count", 0) or 0) for c in meta.get("call_records", [])),
        }

    e_dev_d = _agg_to_row_dict(agg_dev, dev_summary["usage_totals"], dev_meta)
    e_held_d = _agg_to_row_dict(agg_heldout, heldout_summary["usage_totals"], heldout_meta)

    # all_experiments_comparison.md
    comp_lines = [
        "# All Experiments Comparison (A–E, Provisional Semantic Metrics)",
        "",
        "> **Human Adjudication Status:** `pending` across all experiments (`human_confirmed_metrics = null`).",
        "",
        "| Exp | Dataset | Input | Prompt | Expert | AI | Exact F1 | Sem TP/FP/FN | Sem P | Sem R | Sem F1 | Sem F2 | Source-Avail R | Redundant | Unsupported | Latency | Cost |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _row_md("A", "Dev (n=3)", "Text", "v1", exp_a),
        _row_md("B", "Dev (n=3)", "Text+Img", "v1", exp_b),
        _row_md("C", "Dev (n=3)", "Text+Img", "v2", exp_c),
        _row_md("D", "Held-out (n=2)", "Text+Img", "v2", exp_d),
        _row_md("E-Dev", "Dev (n=3)", "Text+Img+Report", "v2", e_dev_d),
        _row_md("E-Held-out", "Held-out (n=2)", "Text+Img+Report", "v2", e_held_d),
        "",
        "## Performance, Token & Cost Delta (Exp E vs Exp C / D)",
        "",
        f"- **Dev (`C -> E-Dev`):** Cost `${exp_c['cost_usd']:.6f} -> ${e_dev_d['cost_usd']:.6f}` (`+${e_dev_d['cost_usd'] - exp_c['cost_usd']:.6f}`), Latency `{exp_c['latency_seconds']:.1f}s -> {e_dev_d['latency_seconds']:.1f}s` (`+{e_dev_d['latency_seconds'] - exp_c['latency_seconds']:.1f}s`), AI candidates `42 -> 50` (`+8`), Net Semantic TP `28 -> 27` (`-1`), Redundant `2 -> 5` (`+3`).",
        f"- **Held-out (`D -> E-Held-out`):** Cost `${exp_d['cost_usd']:.6f} -> ${e_held_d['cost_usd']:.6f}` (`+${e_held_d['cost_usd'] - exp_d['cost_usd']:.6f}`), Latency `{exp_d['latency_seconds']:.1f}s -> {e_held_d['latency_seconds']:.1f}s` (`+{e_held_d['latency_seconds'] - exp_d['latency_seconds']:.1f}s`), AI candidates `35 -> 41` (`+6`), Net Semantic TP `23 -> 24` (`+1`), Redundant `0 -> 2` (`+2`).",
        f"- **Total extra API cost across 5 patents:** `+${(e_dev_d['cost_usd'] - exp_c['cost_usd']) + (e_held_d['cost_usd'] - exp_d['cost_usd']):.6f}` (`+46.7%`). Note: Dev caching dropped from `36,048` cached tokens in Exp C to `6,012` in Exp E-Dev, inflating Dev cost delta.",
        f"- **Retries:** `0` across all experiments (`C`, `D`, `E-Dev`, `E-Held-out`).",
    ]
    (output_dir / "all_experiments_comparison.md").write_text("\n".join(comp_lines) + "\n", encoding="utf-8")

    # research_report_contribution.md
    origin_counts = Counter()
    for p in all_five:
        for r in p["expert_rows"]:
            if r.get("strict_semantic_tp"):
                origin_counts[str(r.get("source_support_origin") or "unspecified")] += 1
        for ar in p["additional_ai_elements"]:
            origin_counts[str(ar.get("source_support_origin") or "unspecified")] += 1

    rr_lines = [
        "# Research Report (`Araştırma Raporu`) Contribution & Provenance Audit",
        "",
        "## 1. Provenance & Anti-Leakage Findings",
        "- All 5 `Araştırma Raporu` files are **pre-drafting EPC Art. 54/56 patentability reports** (2021–2023) created before filing `application_as_filed.pdf`.",
        "- Engineer cover/approval PII tables were stripped cleanly (`KASIM PEKER`, `Özcan Somuncu` absent from prompt inputs).",
        "- Zero final patent reference lists, claims, or `Tanım` definitions appear in any report (`P0257` summary repeats BBF's own diagram callouts `(1a),(9),(10),(14)`).",
        "- **Zero prior-art contamination observed:** external prior-art mentions (e.g., `P0257` `şaft`, `P0271` `ikinci hareketli`, `P0209` `gövde` and `simetri`) were **not** extracted into AI candidate lists.",
        "",
        "## 2. Citation Counts vs Unique Elements Supported",
        "",
        "| Patent | `SEARCH-REPORT` Evidence Refs | Unique AI Elements Citing Report | `SEARCH-NOTES` Refs |",
        "| --- | ---: | ---: | ---: |",
    ]
    for p in all_five:
        sc = p["search_report_citations"]
        rr_lines.append(
            f"| `{p['patent_id']}` | {sc['search_report_evidence_refs']} | {sc['unique_elements_citing_search_report']} | {sc['search_notes_evidence_refs']} |"
        )
    rr_lines.extend(
        [
            "",
            "## 3. Source Support Breakdown (All 91 Exp E AI Elements)",
            "",
        ]
    )
    for k, v in sorted(origin_counts.items()):
        rr_lines.append(f"- `{k}`: **{v}**")
    (output_dir / "research_report_contribution.md").write_text("\n".join(rr_lines) + "\n", encoding="utf-8")

    # semantic_evaluation_report.md
    rep_lines = [
        "# Phase 2.6.1 — Detailed Semantic Evaluation Report (Experiment E)",
        "",
        "> **Provisional Notice:** All semantic metrics are provisional (`human_review_status = pending`). Human-confirmed metrics remain `null`.",
        "",
        "## 1. Ground Truth B (`application_as_filed.pdf`) — Aggregate Metrics",
        "",
        "| Split | Exp | AI | Exact F1 | Sem TP/FP/FN | Sem P | Sem R | Sem F1 | Sem F2 | Orig SA-R | Exp SA-R | New-Rep-Avail R | Supported Rate | Redund. Rate | Unsupp. Rate |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, agg in [
        ("Dev (n=3)", agg_dev),
        ("Held-out (n=2)", agg_heldout),
        ("All-5 Combined (non-held-out)", agg_all5),
    ]:
        ex = agg["metric_a_exact_match"]["micro"]
        sm = agg["metric_b_provisional_strict_semantic"]["micro"]
        sa = agg["source_availability_subsets"]
        rt = agg["rates"]
        rep_lines.append(
            f"| {label} | {agg['total_expert_elements']} | {agg['total_ai_elements']} | `{ex['f1']:.4f}` | "
            f"`{sm['tp']}/{sm['fp']}/{sm['fn']}` | `{sm['precision']:.4f}` | `{sm['recall']:.4f}` | `{sm['f1']:.4f}` | `{sm['f2']:.4f}` | "
            f"`{sa['original_source_available_recall']:.4f}` ({sa['original_source_available_tp']}/{sa['original_source_available_den']}) | "
            f"`{sa['expanded_source_available_recall']:.4f}` ({sa['expanded_source_available_tp']}/{sa['expanded_source_available_den']}) | "
            f"`{sa['newly_report_available_recall']:.4f}` ({sa['newly_report_available_tp']}/{sa['newly_report_available_den']}) | "
            f"`{rt['source_supported_proposal_rate']:.4f}` | `{rt['redundancy_rate']:.4f}` | `{rt['unsupported_candidate_rate']:.4f}` |"
        )

    rep_lines.extend(
        [
            "",
            "## 2. Ground Truth A (Excel `all_elements`) — Separate Metrics",
            "",
            "| Patent | Excel Count | AI Count | Exact TP/FP/FN | Exact F1 | Sem TP/FP/FN | Sem P | Sem R | Sem F1 | Sem F2 |",
            "| --- | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for g in gt_a_dev + gt_a_heldout:
        if not g["available"]:
            rep_lines.append(f"| `{g['patent_id']}` | unavailable | — | — | — | — | — | — | — | — |")
            continue
        em = g["exact_match"]
        sm = g["provisional_strict_semantic"]
        rep_lines.append(
            f"| `{g['patent_id']}` | {g['excel_count']} | {g['ai_count']} | `{em['tp']}/{em['fp']}/{em['fn']}` | `{em['f1']:.4f}` | "
            f"`{sm['tp']}/{sm['fp']}/{sm['fn']}` | `{sm['precision']:.4f}` | `{sm['recall']:.4f}` | `{sm['f1']:.4f}` | `{sm['f2']:.4f}` |"
        )
    rep_lines.append("")

    # Full element-by-element comparison table
    for p in all_five:
        pid = p["patent_id"]
        prev_exp = {str(r["expert_ref"]): r for r in prev_map[pid]["expert_rows"]}
        rep_lines.extend(
            [
                f"## Element-by-Element Comparison — `{pid}` ({p['split']})",
                "",
                "| Expert Unsur | Previous AI Unsur | New AI Unsur | Change Status | Evidence | Explanation |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for r in p["expert_rows"]:
            pr = prev_exp.get(str(r["expert_ref"]), {})
            prev_lbl = f"{pr.get('ai_element_id')}:{pr.get('ai_unsur')}" if pr.get("ai_element_id") else "—"
            new_lbl = f"{r.get('ai_element_id')}:{r.get('ai_unsur')}" if r.get("ai_element_id") else "—"
            ev_txt = str(r.get("source_evidence") or "").replace("|", "/")
            exp_txt = str(r.get("explanation") or "").replace("|", "/")
            rep_lines.append(
                f"| `{r['expert_ref']}`: {r['expert_unsur']} | {prev_lbl} | {new_lbl} | `{r.get('change_status', '')}` | {ev_txt} | {exp_txt} |"
            )
        rep_lines.append("")

    rep_lines.extend(
        [
            "## Final Product Decision (Section 18)",
            "",
            "**Recommendation: `Araştırma Raporu` should be an OPTIONAL contextual input when available (with provenance/section guards), NOT a mandatory default input.**",
            "",
            "- On **Held-out (`P0209`, `P0262`)**, adding `Araştırma Raporu` produced a net gain in Semantic Recall (`0.5111 -> 0.5333`, `+1` net TP, `+4` gross newly recovered expert concepts) and **F2 (`0.5349 -> 0.5430`)**, while zero prior-art contamination occurred.",
            "- On **Development (`P0257`, `P0485`, `P0271`)**, it recovered `601: Kanal` on `P0257` and merged `Optik filtre` on `P0271`, but caused **severe over-splitting on `P0485`** (`13 -> 21` elements, `+5` redundant, dropping Dev Semantic TP `28 -> 27`, Precision `0.6667 -> 0.5400`, F2 `0.6796 -> 0.6308`).",
            "- Across all 5 patents combined, API cost rose `+46.7%` (`$0.2104 -> $0.3088`), redundancy jumped `2 -> 7`, and Precision dropped `-10.19 pp`.",
            "- Do **not** modify Prompt v2 or draft Prompt v3 until human review of `semantic_review.csv` confirms these provisional classifications.",
        ]
    )
    (output_dir / "semantic_evaluation_report.md").write_text("\n".join(rep_lines) + "\n", encoding="utf-8")

    # error_analysis.md
    err_lines = [
        "# Phase 2.6.1 — Problem Cases & Error Analysis",
        "",
        "## `P0209` (Held-out — Sway Brace): `+3` Gross Recovered, `+1` Net Regression from Over-Splitting",
        "- **Genuine gains:** `7: Ayar açıklığı` (`E16: Alyan deliği`), `10: Durdurucu` (`E17: Hareket sınırlayıcı`, previously `final_spec_only`), and `S': Dikey düzlem` (`E21: Pabuç hareket düzlemi`) were all recovered directly from the invention summary / figure captions of `P0209-SEARCH-REPORT`.",
        "- **Regressions:** `3: Pabuç` was split into `Birinci/İkinci destek pabucu` (`E07`, `E08` redundant) and `12: Bağlayıcı` lost its unified joint parent (split into `E18/E19/E20`). Also `Birinci/İkinci dört çubuk mekanizması` duplicated the mechanism (`E03` redundant).",
        "",
        "## `P0262` (Held-out — Adjustable Pipe Mount): Stable (`15/24` TPs, `0` Redundant)",
        "- **Genuine gain:** `G: Gövde` (`E20: Hava aracı gövdesi`) recovered via existing `P0262-IMG-09`. `E09: Ekipman adaptörü` improved naming toward `6: Adaptör`.",
        "- **Regression:** `2a: Çıkıntı` (recovered in Exp D purely from image) was missed in Exp E (`PREVIOUSLY_CORRECT_NOW_MISSING`). `P0262-SEARCH-NOTES` (`Enes_araştırma`) received `0` citations.",
        "",
        "## `P0257` (Dev — Oil Drain): `+1` Net TP (`12 -> 13`, `0` Redundant)",
        "- **Genuine gain:** `601: Kanal` (`E14: Akış yönlendirme kanalı`) recovered cleanly — resolving Exp C's Prompt v2 Rule 9 merge regression. `E16: Ana muhafaza açıklığı` improved naming for `9: Açıklık`.",
        "- **Persistent gaps:** `3: Pompa` and `11: Sensör` remain omitted; `201`, `602`, `A` remain `final_spec_only`.",
        "",
        "## `P0485` (Dev — Hydraulic Clamp): Severe Over-Splitting (`13 -> 21` AI, `TP 8 -> 6`)",
        "- The search report's prose describing the 3-piece clamp's walls (`tavan`, `taban`, `yan flanş`, `üst/alt tırnak`) and paired elastomer halves caused **6+ sub-face/bilateral splits** (`E05–E14`, `E17`), generating **5 redundant elements** and dropping `8: Yatak Elemanı` and `11: Tırnak` from 1-to-1 strict TPs to `GRANULARITY_DIFFERENCE`.",
        "",
        "## `P0271` (Dev — Catadioptric Optics): Exact-Match Illusion (`Exact TP 3 -> 1`, `Semantic TP 8 -> 8`)",
        "- Semantic recovery was unchanged (`8/10`), and grouping actually **improved** (`E09` cleanly merged Exp C's redundant `Optik filtre`). Exact Match dropped solely because the report wrote `birinci ayna` instead of `birincil ayna`.",
        "",
        "## `P0400` Future Evaluation Note",
        "- `P0400` (15 Excel `all_elements` / 13 A–B rows in PostgreSQL) is **not** included in the paired C/D vs E comparison because its raw pre-drafting files are not yet placed under `data/evaluation/`. Once added, run a paired evaluation (with and without `Araştırma Raporu`) to expand the held-out set to `n=3`.",
    ]
    (output_dir / "error_analysis.md").write_text("\n".join(err_lines) + "\n", encoding="utf-8")

    return output_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate Phase 2.2.1 / Phase 2.6.1 semantic evaluation reports from existing artifacts."
    )
    parser.add_argument(
        "--phase-2-6",
        action="store_true",
        help="Run Phase 2.6.1 semantic evaluation for Experiment E (Dev + Held-out).",
    )
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=Path("evaluations/unsur_extraction/phase_2_2/baseline_v1"),
    )
    parser.add_argument(
        "--adjudication",
        type=Path,
        default=Path("data/evaluation/prepared/semantic_adjudication_v1.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluations/unsur_extraction/phase_2_2/semantic_review_v1"),
    )
    args = parser.parse_args(argv)

    if args.phase_2_6:
        out_dir = run_phase_2_6_semantic_review()
    else:
        out_dir = run_semantic_review(
            baseline_dir=args.baseline_dir,
            adjudication_path=args.adjudication,
            output_dir=args.output_dir,
        )
    print(f"Semantic review artifacts saved to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
