"""Phase 4.2.1 human semantic evaluation rubric and CSV/JSON review sheet exporters.

This module strictly separates:
1. Automated deterministic provenance checks (citation ID membership, quote substring match)
   from `ElementKnowledgePacket.validation_report`.
2. Non-authoritative automated triage hints.
3. Human semantic review decisions (`pending` until explicitly reviewed by a developer or domain expert).

Precision, Recall, and F1 are intentionally NOT computed here because no independently
prepared ground truth exists for per-Unsur historical knowledge extraction.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from packages.domain.knowledge import ElementKnowledgePacket

RUBRIC_SCHEMA_VERSION = "ka_semantic_review_rubric_v1"

EVALUATION_DISCLAIMER = (
    "Automated deterministic checks verify schema validity, reference ID membership, and quote matching ONLY — "
    "they are NOT semantic correctness assessments or expert-confirmed judgments. "
    "Do NOT compute Precision, Recall, or F1 without an independently prepared and reviewed ground truth."
)

# 8 required semantic review dimensions (Phase 4.2.1 Section 5)
RUBRIC_DIMENSIONS: dict[str, dict[str, Any]] = {
    "source_groundedness": {
        "label": "Source Groundedness",
        "options": ("grounded", "partially_grounded", "ungrounded", "not_applicable"),
        "description": "Is the assertion supported by the cited permitted invention document or historical Tanım?",
    },
    "technical_relevance": {
        "label": "Technical Relevance",
        "options": ("high", "medium", "low", "irrelevant"),
        "description": "Is the item technically relevant to the target Unsur in the context of the invention?",
    },
    "technical_correctness": {
        "label": "Technical Correctness",
        "options": ("correct", "partially_correct", "incorrect", "unverifiable"),
        "description": "Is the technical statement accurate (requires human/expert judgment, not just citation checks)?",
    },
    "applicability_judgment": {
        "label": "Applicability Judgment",
        "options": ("appropriate", "overclaimed", "underclaimed", "inapplicable"),
        "description": "Is the claimed applicability status calibrated to the invention evidence?",
    },
    "source_attribution_quality": {
        "label": "Source Attribution",
        "options": ("accurate", "incomplete", "misattributed", "missing"),
        "description": "Do ref IDs, document IDs, historical definition IDs, and quotes accurately attribute the claim?",
    },
    "redundancy_flag": {
        "label": "Redundancy",
        "options": ("unique", "minor_overlap", "redundant_duplicate"),
        "description": "Does the item add distinct value or repeat another item within the same packet?",
    },
    "unsupported_historical_transfer": {
        "label": "Unsupported Historical Detail Transfer",
        "options": ("none", "subtle_transfer", "clear_unsupported_transfer"),
        "description": "Does a historical dimension, material, component, or mechanism leak in as an invention fact?",
    },
    "tanim_generation_usefulness": {
        "label": "Usefulness for Future Tanım Generation",
        "options": ("high", "medium", "low", "harmful_or_misleading"),
        "description": "How useful (or risky) is this item as input to the future per-Unsur Tanım Generation stage?",
    },
}

CATEGORY_NAMES: tuple[str, ...] = (
    "invention_facts",
    "historical_technical_knowledge",
    "technical_terminology",
    "functional_patterns",
    "structural_patterns",
    "definition_writing_patterns",
    "applicability_assessments",
    "non_transferable_details",
    "uncertainties",
)

SourceGroundedness = Literal["grounded", "partially_grounded", "ungrounded", "not_applicable", ""]
TechnicalRelevance = Literal["high", "medium", "low", "irrelevant", ""]
TechnicalCorrectness = Literal["correct", "partially_correct", "incorrect", "unverifiable", ""]
ApplicabilityJudgment = Literal["appropriate", "overclaimed", "underclaimed", "inapplicable", ""]
SourceAttributionQuality = Literal["accurate", "incomplete", "misattributed", "missing", ""]
RedundancyFlag = Literal["unique", "minor_overlap", "redundant_duplicate", ""]
UnsupportedTransfer = Literal["none", "subtle_transfer", "clear_unsupported_transfer", ""]
TanimUsefulness = Literal["high", "medium", "low", "harmful_or_misleading", ""]
HumanItemDecision = Literal["pending", "accept", "revise", "reject"]
ReviewerRole = Literal["pending", "developer", "domain_expert"]

CSV_COLUMNS: tuple[str, ...] = (
    "rubric_version",
    "case_id",
    "invention_scope_id",
    "target_element_id",
    "target_element_name",
    "packet_run_id",
    "category",
    "item_id",
    "item_text",
    "item_status_or_type",
    "evidence_ref_ids",
    "historical_definition_ids",
    "source_evidence_summary",
    "automated_deterministic_check",
    "proposed_automated_assessment",
    "source_groundedness",
    "technical_relevance",
    "technical_correctness",
    "applicability_judgment",
    "source_attribution_quality",
    "redundancy_flag",
    "unsupported_historical_transfer",
    "tanim_generation_usefulness",
    "human_decision",
    "reviewer_role",
    "reviewer_notes",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_text_atomic(path: Path, text: str, *, encoding: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding=encoding)
    tmp.replace(path)
    return path


class KnowledgeItemReviewRow(BaseModel):
    """Single item-level row for human semantic review of an `ElementKnowledgePacket`."""

    model_config = ConfigDict(extra="forbid")

    rubric_version: str = Field(default=RUBRIC_SCHEMA_VERSION)
    case_id: str | None = None
    invention_scope_id: str
    target_element_id: str
    target_element_name: str
    packet_run_id: str
    category: str
    item_id: str
    item_text: str
    item_status_or_type: str = ""
    evidence_ref_ids: list[str] = Field(default_factory=list)
    historical_definition_ids: list[int] = Field(default_factory=list)
    source_evidence_summary: str = ""

    # Strictly separated automated deterministic check vs non-authoritative hint vs human decision
    automated_deterministic_check: str = "unverified"
    proposed_automated_assessment: str = "requires_human_review"

    # 8-dimension human semantic rubric scores (blank until a human evaluates the item)
    source_groundedness: SourceGroundedness = ""
    technical_relevance: TechnicalRelevance = ""
    technical_correctness: TechnicalCorrectness = ""
    applicability_judgment: ApplicabilityJudgment = ""
    source_attribution_quality: SourceAttributionQuality = ""
    redundancy_flag: RedundancyFlag = ""
    unsupported_historical_transfer: UnsupportedTransfer = ""
    tanim_generation_usefulness: TanimUsefulness = ""

    # Always initialized to pending — never fabricated as expert-approved
    human_decision: HumanItemDecision = "pending"
    reviewer_role: ReviewerRole = "pending"
    reviewer_notes: str = ""

    def to_csv_row(self) -> dict[str, str]:
        data = self.model_dump()
        data["case_id"] = self.case_id or ""
        data["evidence_ref_ids"] = ";".join(self.evidence_ref_ids)
        data["historical_definition_ids"] = ";".join(str(x) for x in self.historical_definition_ids)
        return {col: str(data.get(col, "")) for col in CSV_COLUMNS}


class KnowledgePacketReviewSheet(BaseModel):
    """Complete item-level review sheet for one `ElementKnowledgePacket`."""

    model_config = ConfigDict(extra="forbid")

    rubric_version: str = Field(default=RUBRIC_SCHEMA_VERSION)
    created_at: str = Field(default_factory=_utc_now_iso)
    evaluation_disclaimer: str = Field(default=EVALUATION_DISCLAIMER)
    case_id: str | None = None
    invention_scope_id: str
    target_element_id: str
    target_element_name: str
    packet_run_id: str
    packet_execution_status: str
    packet_readiness_state: str
    deterministic_validation_is_valid: bool | None = None
    deterministic_validation_issues_count: int = 0
    rubric_dimensions: dict[str, dict[str, Any]] = Field(default_factory=lambda: dict(RUBRIC_DIMENSIONS))
    rows: list[KnowledgeItemReviewRow] = Field(default_factory=list)


def _format_ref_summary(ref_ids: Sequence[str], ref_map: Mapping[str, Mapping[str, Any]]) -> str:
    parts: list[str] = []
    for rid in ref_ids:
        ref = ref_map.get(rid)
        if not ref:
            parts.append(f"{rid}: [MISSING_REF]")
            continue
        kind = str(ref.get("kind") or "")
        if kind == "historical_definition":
            did = ref.get("historical_definition_id")
            pcode = ref.get("historical_patent_code") or "?"
            quote = str(ref.get("quote") or "").strip()
            snippet = f' "{quote[:120]}"' if quote else ""
            parts.append(f"{rid}: hist_def={did} ({pcode}){snippet}")
        elif kind == "invention_visual":
            doc_id = ref.get("document_id") or "?"
            img_id = ref.get("image_id") or "?"
            obs = str(ref.get("visual_observation") or "").strip()
            snippet = f' "{obs[:120]}"' if obs else ""
            parts.append(f"{rid}: visual={doc_id}/{img_id}{snippet}")
        else:
            doc_id = ref.get("document_id") or "?"
            loc = ref.get("source_location") or ""
            quote = str(ref.get("quote") or "").strip()
            loc_str = f" [{loc}]" if loc else ""
            snippet = f' "{quote[:120]}"' if quote else ""
            parts.append(f"{rid}: doc={doc_id}{loc_str}{snippet}")
    return " | ".join(parts)


def _deterministic_check_label(
    *,
    packet_valid: bool | None,
    ref_ids: Sequence[str],
    ref_map: Mapping[str, Mapping[str, Any]],
    hist_def_ids: Sequence[int],
    requires_ref: bool,
) -> tuple[str, str]:
    if packet_valid is None:
        return "not_validated", "requires_human_review"
    missing_refs = [rid for rid in ref_ids if rid not in ref_map]
    if missing_refs:
        return f"invalid_ref:{','.join(missing_refs)}", "flagged_check_attribution"
    if requires_ref and not ref_ids and not hist_def_ids:
        return "missing_evidence_ref", "flagged_check_groundedness"
    if not packet_valid:
        return "packet_has_validation_issues", "flagged_inspect_validation_report"
    return "deterministic_checks_passed", "requires_human_review"


def build_packet_review_sheet(
    packet: ElementKnowledgePacket | Mapping[str, Any],
    *,
    case_id: str | None = None,
) -> KnowledgePacketReviewSheet:
    """Flatten all 9 knowledge categories of a packet into a human review sheet (all decisions pending)."""
    pkt = packet if isinstance(packet, ElementKnowledgePacket) else ElementKnowledgePacket.model_validate(packet)
    pkt_dict = pkt.model_dump()
    vr = pkt.validation_report
    packet_valid = vr.is_valid if vr is not None else None
    issues_count = len(vr.errors) + len(vr.warnings) if vr is not None else 0

    ref_map: dict[str, dict[str, Any]] = {
        str(r.get("ref_id")): dict(r)
        for r in (pkt_dict.get("source_references") or [])
        if r.get("ref_id")
    }

    rows: list[KnowledgeItemReviewRow] = []

    def _append_row(
        *,
        category: str,
        item_id: str,
        item_text: str,
        item_status_or_type: str,
        evidence_ref_ids: Sequence[str] = (),
        historical_definition_ids: Sequence[int] = (),
        requires_ref: bool = True,
    ) -> None:
        refs = [str(r) for r in evidence_ref_ids]
        hdefs = [int(h) for h in historical_definition_ids]
        if not hdefs and refs:
            inferred: list[int] = []
            for rid in refs:
                ref_obj = ref_map.get(rid) or {}
                if ref_obj.get("kind") == "historical_definition" and ref_obj.get("historical_definition_id") is not None:
                    val = int(ref_obj["historical_definition_id"])
                    if val not in inferred:
                        inferred.append(val)
            hdefs = inferred
        det_label, hint = _deterministic_check_label(
            packet_valid=packet_valid,
            ref_ids=refs,
            ref_map=ref_map,
            hist_def_ids=hdefs,
            requires_ref=requires_ref,
        )
        rows.append(
            KnowledgeItemReviewRow(
                case_id=case_id,
                invention_scope_id=pkt.invention_scope_id,
                target_element_id=pkt.target_element_id,
                target_element_name=pkt.target_element_name,
                packet_run_id=pkt.packet_run_id,
                category=category,
                item_id=item_id,
                item_text=item_text,
                item_status_or_type=item_status_or_type,
                evidence_ref_ids=refs,
                historical_definition_ids=hdefs,
                source_evidence_summary=_format_ref_summary(refs, ref_map),
                automated_deterministic_check=det_label,
                proposed_automated_assessment=hint,
            )
        )

    for item in pkt_dict.get("invention_facts") or []:
        _append_row(
            category="invention_facts",
            item_id=str(item.get("fact_id") or ""),
            item_text=str(item.get("statement") or ""),
            item_status_or_type=f"model_assessment={item.get('model_assessment', '')}",
            evidence_ref_ids=item.get("evidence_ref_ids") or [],
            requires_ref=True,
        )

    for item in pkt_dict.get("historical_technical_knowledge") or []:
        _append_row(
            category="historical_technical_knowledge",
            item_id=str(item.get("item_id") or ""),
            item_text=str(item.get("statement") or ""),
            item_status_or_type=str(item.get("epistemic_status") or ""),
            evidence_ref_ids=item.get("evidence_ref_ids") or [],
            historical_definition_ids=item.get("supporting_definition_ids") or [],
            requires_ref=True,
        )

    for idx, item in enumerate(pkt_dict.get("technical_terminology") or [], start=1):
        alts = ", ".join(item.get("alternative_terms") or [])
        note = str(item.get("note") or "").strip()
        text = str(item.get("preferred_term") or "")
        if alts:
            text += f" (alts: {alts})"
        if note:
            text += f" — {note}"
        _append_row(
            category="technical_terminology",
            item_id=f"TERM-{idx}",
            item_text=text,
            item_status_or_type=str(item.get("term_category") or ""),
            evidence_ref_ids=item.get("evidence_ref_ids") or [],
            requires_ref=False,
        )

    for item in pkt_dict.get("functional_patterns") or []:
        _append_row(
            category="functional_patterns",
            item_id=str(item.get("pattern_id") or ""),
            item_text=str(item.get("function_description") or ""),
            item_status_or_type=str(item.get("confirmation_status") or ""),
            evidence_ref_ids=item.get("evidence_ref_ids") or [],
            requires_ref=True,
        )

    for item in pkt_dict.get("structural_patterns") or []:
        _append_row(
            category="structural_patterns",
            item_id=str(item.get("pattern_id") or ""),
            item_text=str(item.get("structural_description") or ""),
            item_status_or_type=f"{item.get('pattern_type', '')} | {item.get('confirmation_status', '')}",
            evidence_ref_ids=item.get("evidence_ref_ids") or [],
            requires_ref=True,
        )

    for item in pkt_dict.get("definition_writing_patterns") or []:
        _append_row(
            category="definition_writing_patterns",
            item_id=str(item.get("pattern_id") or ""),
            item_text=str(item.get("observation") or ""),
            item_status_or_type=str(item.get("pattern_aspect") or ""),
            historical_definition_ids=item.get("supporting_definition_ids") or [],
            requires_ref=False,
        )

    for item in pkt_dict.get("applicability_assessments") or []:
        text = f"[{item.get('historical_item_id', '')}] {item.get('rationale', '')}"
        _append_row(
            category="applicability_assessments",
            item_id=str(item.get("historical_item_id") or ""),
            item_text=text,
            item_status_or_type=f"{item.get('applicability_status', '')} | model_assessment={item.get('model_assessment', '')}",
            evidence_ref_ids=item.get("evidence_ref_ids") or [],
            requires_ref=False,
        )

    for item in pkt_dict.get("non_transferable_details") or []:
        text = f"{item.get('detail_description', '')} | Why not: {item.get('reason_not_transferable', '')}"
        _append_row(
            category="non_transferable_details",
            item_id=str(item.get("detail_id") or ""),
            item_text=text,
            item_status_or_type=str(item.get("detail_type") or ""),
            historical_definition_ids=item.get("historical_definition_ids") or [],
            requires_ref=False,
        )

    for item in pkt_dict.get("uncertainties") or []:
        _append_row(
            category="uncertainties",
            item_id=str(item.get("uncertainty_id") or ""),
            item_text=str(item.get("description") or ""),
            item_status_or_type=(
                f"{item.get('uncertainty_type', '')} | needs_human={item.get('needs_human_confirmation', True)}"
            ),
            evidence_ref_ids=item.get("related_ref_ids") or [],
            requires_ref=False,
        )

    return KnowledgePacketReviewSheet(
        case_id=case_id,
        invention_scope_id=pkt.invention_scope_id,
        target_element_id=pkt.target_element_id,
        target_element_name=pkt.target_element_name,
        packet_run_id=pkt.packet_run_id,
        packet_execution_status=pkt.execution_status,
        packet_readiness_state=pkt.readiness_state,
        deterministic_validation_is_valid=packet_valid,
        deterministic_validation_issues_count=issues_count,
        rows=rows,
    )


def render_review_sheet_csv_text(sheet: KnowledgePacketReviewSheet) -> str:
    """Render an Excel-compatible UTF-8-SIG CSV string preserving Turkish characters."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(CSV_COLUMNS), lineterminator="\n")
    writer.writeheader()
    for row in sheet.rows:
        writer.writerow(row.to_csv_row())
    return "\ufeff" + buf.getvalue()


def export_review_sheet_csv(sheet: KnowledgePacketReviewSheet, path: Path | str) -> Path:
    """Write an Excel-compatible UTF-8-SIG CSV review sheet atomically."""
    raw_without_bom = render_review_sheet_csv_text(sheet).lstrip("\ufeff")
    return _write_text_atomic(Path(path), raw_without_bom, encoding="utf-8-sig")


def export_review_sheet_json(sheet: KnowledgePacketReviewSheet, path: Path | str) -> Path:
    """Write a UTF-8 JSON review sheet atomically."""
    text = json.dumps(sheet.model_dump(), ensure_ascii=False, indent=2) + "\n"
    return _write_text_atomic(Path(path), text, encoding="utf-8")


def load_review_sheet_json(path: Path | str) -> KnowledgePacketReviewSheet:
    """Load and validate a persisted JSON review sheet."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return KnowledgePacketReviewSheet.model_validate(data)


def summarize_human_review_sheet(sheet: KnowledgePacketReviewSheet) -> dict[str, Any]:
    """Summarize human review completion and decisions (explicitly omits Precision/Recall/F1)."""
    decision_counts: dict[str, int] = {"pending": 0, "accept": 0, "revise": 0, "reject": 0}
    by_category: dict[str, int] = {}
    flagged_unsupported_transfer = 0
    flagged_ungrounded = 0
    flagged_incorrect = 0

    for row in sheet.rows:
        decision_counts[row.human_decision] = decision_counts.get(row.human_decision, 0) + 1
        by_category[row.category] = by_category.get(row.category, 0) + 1
        if row.unsupported_historical_transfer in {"subtle_transfer", "clear_unsupported_transfer"}:
            flagged_unsupported_transfer += 1
        if row.source_groundedness == "ungrounded":
            flagged_ungrounded += 1
        if row.technical_correctness == "incorrect":
            flagged_incorrect += 1

    total = len(sheet.rows)
    reviewed = total - decision_counts.get("pending", 0)
    return {
        "rubric_version": sheet.rubric_version,
        "target_element_id": sheet.target_element_id,
        "total_items": total,
        "reviewed_items": reviewed,
        "pending_items": decision_counts.get("pending", 0),
        "decision_counts": decision_counts,
        "items_by_category": by_category,
        "flagged_unsupported_transfer_count": flagged_unsupported_transfer,
        "flagged_ungrounded_count": flagged_ungrounded,
        "flagged_incorrect_count": flagged_incorrect,
        "disclaimer": EVALUATION_DISCLAIMER,
    }


def build_blank_rubric_template() -> KnowledgePacketReviewSheet:
    """Create a blank non-confidential review template (zero fabricated patent outputs or scores)."""
    return KnowledgePacketReviewSheet(
        case_id="TEMPLATE",
        invention_scope_id="TEMPLATE_SESSION",
        target_element_id="E00",
        target_element_name="(replace with target canonical name)",
        packet_run_id="TEMPLATE_RUN",
        packet_execution_status="pending_live_pilot",
        packet_readiness_state="missing_input",
        deterministic_validation_is_valid=None,
        deterministic_validation_issues_count=0,
        rows=[],
    )
