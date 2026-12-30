"""Phase 4.3 Case-Specific Adaptation Agent & Final Two-Branch Tanım Generation Agent."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable, Sequence
import uuid

from packages.agents.knowledge_aggregation import (
    StructuredOutputIncompatibleError,
    _aggregate_call_telemetry,
    _collect_call_records_owner,
    check_structured_output_compatibility,
)
from packages.domain.tanim import (
    CASE_SPECIFIC_ADAPTATION_SCHEMA_VERSION,
    TANIM_GENERATION_SCHEMA_VERSION,
    CaseSpecificAdaptationInput,
    CaseSpecificAdaptationLLMOutput,
    CaseSpecificAdaptationOutput,
    ExtractionModalityMode,
    GeneratedTanimRecord,
    TanimGenerationInput,
    TanimGenerationLLMOutput,
    TanimValidationCheck,
    TanimValidationReport,
    TanimValidationStatus,
    UnsurReferenceMapping,
    build_initial_reference_mappings,
    render_tanim_with_references,
    validate_case_specific_adaptation_output,
    validate_generated_tanim_record,
)
from packages.domain.unsur import ExtractedElement
from packages.models.llms.base import StructuredChatModel
from packages.prompts.case_specific_adaptation import (
    DEFAULT_CASE_SPECIFIC_PROMPT_VERSION,
    build_case_specific_adaptation_messages,
    compute_case_specific_adaptation_prompt_sha256,
)
from packages.prompts.tanim_generation import (
    DEFAULT_TANIM_GENERATION_PROMPT_VERSION,
    build_tanim_generation_messages,
    compute_tanim_generation_prompt_sha256,
)

CASE_SPECIFIC_ADAPTATION_AGENT_NAME = "Case-Specific Adaptation Agent"
TANIM_GENERATION_AGENT_NAME = "Tanım Generation Agent"

AgentEventCallback = Callable[[dict[str, Any]], None]


class MultimodalUnsupportedError(RuntimeError):
    """Raised explicitly when images are required but the selected LLM does not support image input."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _short_hash(payload: Any) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _emit_agent_event(
    callback: AgentEventCallback | None,
    *,
    status: str,
    agent_name: str,
    node_name: str,
    latency_seconds: float | None = None,
    error: str | None = None,
) -> None:
    if callback is None:
        return
    payload: dict[str, Any] = {
        "status": status,
        "agent_name": agent_name,
        "node_name": node_name,
    }
    if latency_seconds is not None:
        payload["latency_seconds"] = round(float(latency_seconds), 4)
    if error is not None:
        payload["error"] = error
    callback(payload)


def check_multimodal_compatibility(
    llm: Any,
    *,
    provider: str = "",
    model: str = "",
) -> None:
    """Verify the configured LLM supports image inputs without silently switching modality/model."""
    for cand in (llm, getattr(llm, "inner", None), getattr(llm, "_inner", None)):
        if cand is None:
            continue
        if getattr(cand, "supports_multimodal", True) is False or getattr(cand, "supports_vision", True) is False:
            raise MultimodalUnsupportedError(
                f"Configured model {model!r} (provider={provider!r}) does not support multimodal image input. "
                "Explicitly select 'text_only' mode or configure a multimodal-capable model."
            )


def _image_fingerprint(local_path: str) -> str:
    p = Path(local_path)
    if p.is_file():
        try:
            return hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        except Exception:
            pass
    return f"path:{local_path}"


# ---------------------------------------------------------------------------
# Branch B — Multimodal Case-Specific Adaptation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CaseSpecificAdaptationConfig:
    """Configuration for Branch B (strictly no historical Tanım records)."""

    provider: str = ""
    model: str = ""
    prompt_version: str = DEFAULT_CASE_SPECIFIC_PROMPT_VERSION
    custom_prompt_text: str | None = None
    max_tokens: int | None = 4096
    timeout_seconds: float = 120.0
    max_retries: int = 2
    reasoning_effort: str | None = None
    temperature: float | None = None
    max_structured_repair_retries: int = 2
    image_detail: str = "high"

    def __post_init__(self) -> None:
        if self.max_structured_repair_retries < 0:
            raise ValueError("max_structured_repair_retries must be non-negative.")

    def resolved_custom_prompts(self) -> dict[str, str] | None:
        if self.custom_prompt_text and self.custom_prompt_text.strip():
            ver = self.prompt_version.strip() or "custom_exp"
            if ver == "v1":
                raise ValueError(
                    "Frozen case-specific prompt version 'v1' cannot be overwritten. Use a custom version name."
                )
            return {ver: self.custom_prompt_text.strip()}
        return None

    def to_safe_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "prompt_version": self.prompt_version,
            "max_tokens": self.max_tokens,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "reasoning_effort": self.reasoning_effort,
            "temperature": self.temperature,
            "max_structured_repair_retries": self.max_structured_repair_retries,
            "image_detail": self.image_detail,
        }


def build_case_specific_dependency_snapshot(
    csa_input: CaseSpecificAdaptationInput,
    config: CaseSpecificAdaptationConfig,
    *,
    prompt_sha256: str,
) -> dict[str, Any]:
    """Dependency snapshot for Branch B ONLY (independent of historical selections & ref numbers)."""
    doc_fingerprints = [
        (
            d.document_id,
            d.document_type,
            _short_hash(d.text),
            [(img.image_id, _image_fingerprint(img.local_path)) for img in d.images],
        )
        for d in csa_input.source_documents
    ]
    return {
        "invention_scope_id": csa_input.invention_scope_id,
        "target_element_id": csa_input.target_element.element_id,
        "target_element_name": csa_input.target_element.canonical_name,
        "target_element_hash": _short_hash(csa_input.target_element.model_dump()),
        "all_approved_elements_hash": _short_hash(
            [(e.element_id, e.canonical_name, e.parent_element_id, e.element_type) for e in csa_input.all_approved_elements]
        ),
        "invention_analysis_hash": _short_hash(csa_input.invention_analysis.model_dump()),
        "source_documents_and_images_hash": _short_hash(doc_fingerprints),
        "human_confirmed_notes_hash": _short_hash(csa_input.human_confirmed_notes),
        "extraction_modality_mode": csa_input.extraction_modality_mode,
        "include_search_report": csa_input.include_search_report,
        "prompt_version": config.prompt_version,
        "prompt_sha256": prompt_sha256,
        "output_schema_version": CASE_SPECIFIC_ADAPTATION_SCHEMA_VERSION,
    }


def run_case_specific_adaptation(
    csa_input: CaseSpecificAdaptationInput,
    llm: StructuredChatModel,
    *,
    config: CaseSpecificAdaptationConfig,
    on_agent_event: AgentEventCallback | None = None,
    forbidden_historical_snippets: Sequence[str] = (),
) -> CaseSpecificAdaptationOutput:
    """Execute Branch B (multimodal Case-Specific Adaptation) strictly without historical Tanımlar."""
    validated_input = (
        csa_input
        if isinstance(csa_input, CaseSpecificAdaptationInput)
        else CaseSpecificAdaptationInput.model_validate(csa_input)
    )
    custom_prompts = config.resolved_custom_prompts()
    prompt_sha = compute_case_specific_adaptation_prompt_sha256(
        config.prompt_version,
        custom_prompts=custom_prompts,
    )
    dep_snapshot = build_case_specific_dependency_snapshot(
        validated_input,
        config,
        prompt_sha256=prompt_sha,
    )
    run_id = f"csa-{uuid.uuid4().hex[:10]}"

    mode: ExtractionModalityMode = validated_input.extraction_modality_mode
    available_image_ids = [
        img.image_id for doc in validated_input.source_documents for img in doc.images
    ]

    if mode == "image_only" and not available_image_ids:
        return CaseSpecificAdaptationOutput(
            branch_run_id=run_id,
            invention_scope_id=validated_input.invention_scope_id,
            target_element_id=validated_input.target_element.element_id,
            target_element_name=validated_input.target_element.canonical_name,
            execution_status="insufficient_evidence",
            evidence_sufficiency="insufficient",
            error_message="image_only mode requested, but no source images are attached to permitted documents.",
            requested_modality_mode=mode,
            actual_modality_executed="image_only",
            images_sent_to_llm=[],
            multimodal_limitation_note="No images available for image_only extraction.",
            validation_report=TanimValidationReport(
                validation_scope="case_specific_adaptation",
                is_valid=True,
                checks=[
                    TanimValidationCheck(
                        check_name="modality_availability",
                        passed=True,
                        severity="warning",
                        message="No images available; returned insufficient_evidence without LLM call.",
                    )
                ],
                warnings=["No source images available for image_only mode."],
            ),
            execution_metadata={
                "provider": config.provider,
                "model": config.model,
                "prompt_version": config.prompt_version,
                "prompt_sha256": prompt_sha,
                "output_schema_version": CASE_SPECIFIC_ADAPTATION_SCHEMA_VERSION,
                "call_count": 0,
                "latency_seconds": 0.0,
            },
            dependency_snapshot=dep_snapshot,
            created_at=_utc_now_iso(),
        )

    # Check multimodal capability BEFORE invoking if images will be sent.
    will_send_images = mode in {"combined_text_and_image", "image_only"} and bool(available_image_ids)
    if will_send_images:
        check_multimodal_compatibility(
            llm,
            provider=config.provider,
            model=config.model,
        )

    check_structured_output_compatibility(
        llm,
        schema=CaseSpecificAdaptationLLMOutput,
        provider=config.provider,
        model=config.model,
    )

    records_owner = _collect_call_records_owner(llm)
    recs_before = len(records_owner) if records_owner is not None else 0

    _emit_agent_event(
        on_agent_event,
        status="started",
        agent_name=CASE_SPECIFIC_ADAPTATION_AGENT_NAME,
        node_name="resolve_case_specific_adaptation",
    )
    t0 = time.perf_counter()
    attempts = 0
    max_attempts = 1 + config.max_structured_repair_retries
    repair_feedback: list[str] | None = None
    last_error: str | None = None
    last_output: CaseSpecificAdaptationLLMOutput | None = None
    last_report: TanimValidationReport | None = None
    execution_failed = False
    images_sent: list[str] = []
    actual_modality = "text_only" if mode == "text_only" else "text_only_no_images_available"

    structured_llm = llm.with_structured_output(CaseSpecificAdaptationLLMOutput)

    try:
        while attempts < max_attempts:
            attempts += 1
            messages, images_sent, actual_modality = build_case_specific_adaptation_messages(
                validated_input,
                version=config.prompt_version,
                custom_prompts=custom_prompts,
                repair_feedback=repair_feedback,
                image_detail=config.image_detail,
            )
            try:
                raw_out = structured_llm.invoke(messages)
                parsed = (
                    raw_out
                    if isinstance(raw_out, CaseSpecificAdaptationLLMOutput)
                    else CaseSpecificAdaptationLLMOutput.model_validate(raw_out)
                )
            except (StructuredOutputIncompatibleError, MultimodalUnsupportedError):
                raise
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                repair_feedback = [f"Structured output error: {last_error}"]
                if attempts >= max_attempts:
                    execution_failed = True
                continue

            cleaned, report = validate_case_specific_adaptation_output(
                parsed,
                validated_input,
                formatted_messages=messages,
                forbidden_historical_snippets=forbidden_historical_snippets,
            )
            last_output = cleaned
            last_report = report
            if report.is_valid:
                last_error = None
                break
            last_error = "; ".join(report.errors[:5])
            repair_feedback = list(report.errors)
    except (StructuredOutputIncompatibleError, MultimodalUnsupportedError) as exc:
        _emit_agent_event(
            on_agent_event,
            status="failed",
            agent_name=CASE_SPECIFIC_ADAPTATION_AGENT_NAME,
            node_name="resolve_case_specific_adaptation",
            latency_seconds=time.perf_counter() - t0,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise

    elapsed = round(time.perf_counter() - t0, 4)
    raw_call_records: list[dict[str, Any]] = []
    if records_owner is not None:
        for r in records_owner[recs_before:]:
            raw_call_records.append(r.to_dict() if hasattr(r, "to_dict") else dict(r))
    telemetry = _aggregate_call_telemetry(raw_call_records)
    limitation_note: str | None = None
    if mode == "combined_text_and_image" and not images_sent:
        limitation_note = "No source images attached; executed text-only."
    elif mode == "text_only":
        limitation_note = "Explicit text_only mode selected; image analysis was NOT performed."

    exec_meta = {
        "provider": config.provider,
        "model": config.model,
        "prompt_version": config.prompt_version,
        "prompt_sha256": prompt_sha,
        "output_schema_version": CASE_SPECIFIC_ADAPTATION_SCHEMA_VERSION,
        "requested_modality_mode": mode,
        "actual_modality_executed": actual_modality,
        "images_sent_to_llm": list(images_sent),
        "attempts": attempts,
        "retry_count": max(0, attempts - 1),
        "latency_seconds": elapsed,
        "generation_config": config.to_safe_dict(),
        **telemetry,
    }

    if execution_failed or last_output is None or last_report is None:
        _emit_agent_event(
            on_agent_event,
            status="failed",
            agent_name=CASE_SPECIFIC_ADAPTATION_AGENT_NAME,
            node_name="resolve_case_specific_adaptation",
            latency_seconds=elapsed,
            error=last_error or "Unknown failure",
        )
        return CaseSpecificAdaptationOutput(
            branch_run_id=run_id,
            invention_scope_id=validated_input.invention_scope_id,
            target_element_id=validated_input.target_element.element_id,
            target_element_name=validated_input.target_element.canonical_name,
            execution_status="failed",
            evidence_sufficiency="insufficient",
            error_message=last_error or "Case-Specific Adaptation failed.",
            requested_modality_mode=mode,
            actual_modality_executed=actual_modality,  # type: ignore[arg-type]
            images_sent_to_llm=list(images_sent),
            multimodal_limitation_note=limitation_note,
            execution_metadata=exec_meta,
            dependency_snapshot=dep_snapshot,
            created_at=_utc_now_iso(),
        )

    exec_status = (
        "insufficient_evidence"
        if last_output.evidence_sufficiency == "insufficient"
        else ("completed" if last_report.is_valid else "failed")
    )
    _emit_agent_event(
        on_agent_event,
        status="completed" if exec_status != "failed" else "failed",
        agent_name=CASE_SPECIFIC_ADAPTATION_AGENT_NAME,
        node_name="resolve_case_specific_adaptation",
        latency_seconds=elapsed,
        error=None if last_report.is_valid else last_error,
    )
    return CaseSpecificAdaptationOutput(
        branch_run_id=run_id,
        invention_scope_id=validated_input.invention_scope_id,
        target_element_id=validated_input.target_element.element_id,
        target_element_name=validated_input.target_element.canonical_name,
        execution_status=exec_status,  # type: ignore[arg-type]
        evidence_sufficiency=last_output.evidence_sufficiency,
        error_message=None if last_report.is_valid else last_error,
        requested_modality_mode=mode,
        actual_modality_executed=actual_modality,  # type: ignore[arg-type]
        images_sent_to_llm=list(images_sent),
        multimodal_limitation_note=limitation_note,
        case_specific_adaptation_phrase=last_output.case_specific_adaptation_phrase,
        characteristics=last_output.characteristics,
        relationships=last_output.relationships,
        source_evidence_refs=last_output.source_evidence_refs,
        detected_drawing_labels=last_output.detected_drawing_labels,
        limitations_and_uncertainties=last_output.limitations_and_uncertainties,
        validation_report=last_report,
        execution_metadata=exec_meta,
        dependency_snapshot=dep_snapshot,
        created_at=_utc_now_iso(),
    )


# ---------------------------------------------------------------------------
# Final Synthesis — Two-Branch Tanım Generation Agent
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TanimGenerationConfig:
    """Configuration for final Tanım synthesis combining Branch A + Branch B."""

    provider: str = ""
    model: str = ""
    prompt_version: str = DEFAULT_TANIM_GENERATION_PROMPT_VERSION
    custom_prompt_text: str | None = None
    max_tokens: int | None = 2048
    timeout_seconds: float = 120.0
    max_retries: int = 2
    reasoning_effort: str | None = None
    temperature: float | None = None
    max_structured_repair_retries: int = 2

    def __post_init__(self) -> None:
        if self.max_structured_repair_retries < 0:
            raise ValueError("max_structured_repair_retries must be non-negative.")

    def resolved_custom_prompts(self) -> dict[str, str] | None:
        if self.custom_prompt_text and self.custom_prompt_text.strip():
            ver = self.prompt_version.strip() or "custom_exp"
            if ver == "v1":
                raise ValueError(
                    "Frozen tanim generation prompt version 'v1' cannot be overwritten. Use a custom version name."
                )
            return {ver: self.custom_prompt_text.strip()}
        return None

    def to_safe_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "prompt_version": self.prompt_version,
            "max_tokens": self.max_tokens,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "reasoning_effort": self.reasoning_effort,
            "temperature": self.temperature,
            "max_structured_repair_retries": self.max_structured_repair_retries,
        }


def build_tanim_synthesis_dependency_snapshot(
    tanim_input: TanimGenerationInput,
    config: TanimGenerationConfig,
    *,
    prompt_sha256: str,
) -> dict[str, Any]:
    """Dependency snapshot for synthesis (independent of ref numbers so numbering changes re-render without LLM)."""
    gd = tanim_input.general_definition
    csa = tanim_input.case_specific_adaptation
    return {
        "invention_scope_id": tanim_input.invention_scope_id,
        "target_element_id": tanim_input.target_element_id,
        "target_element_name": tanim_input.target_element_name,
        "general_definition_branch_run_id": gd.branch_run_id,
        "general_definition_content_hash": _short_hash(
            {
                "phrase": gd.candidate_general_definition_phrase,
                "identity": gd.general_technical_identity,
                "functions": [x.model_dump() for x in gd.general_functions],
                "structs": [x.model_dump() for x in gd.general_structural_patterns],
                "sufficiency": gd.evidence_sufficiency,
            }
        ),
        "case_specific_branch_run_id": csa.branch_run_id,
        "case_specific_content_hash": _short_hash(
            {
                "phrase": csa.case_specific_adaptation_phrase,
                "chars": [x.model_dump() for x in csa.characteristics],
                "rels": [x.model_dump() for x in csa.relationships],
                "sufficiency": csa.evidence_sufficiency,
            }
        ),
        "terminology_notes_hash": _short_hash(tanim_input.terminology_notes),
        "revision_feedback_hash": _short_hash(tanim_input.revision_feedback or ""),
        "prompt_version": config.prompt_version,
        "prompt_sha256": prompt_sha256,
        "output_schema_version": TANIM_GENERATION_SCHEMA_VERSION,
    }


def _status_from_report(report: TanimValidationReport, exec_status: str, gen_status: str) -> TanimValidationStatus:
    if exec_status == "failed":
        return "failed"
    if exec_status == "insufficient_evidence" or gen_status == "insufficient_evidence":
        return "insufficient_evidence"
    if not report.is_valid:
        return "invalid"
    if report.warnings:
        return "valid_with_warnings"
    return "valid"


def run_tanim_generation(
    tanim_input: TanimGenerationInput,
    llm: StructuredChatModel,
    *,
    config: TanimGenerationConfig,
    historical_reference_numbers: Sequence[str] | set[str] | None = None,
    on_agent_event: AgentEventCallback | None = None,
) -> GeneratedTanimRecord:
    """Synthesize final Turkish Tanım from structured Branch A + Branch B outputs and render references."""
    validated_input = (
        tanim_input
        if isinstance(tanim_input, TanimGenerationInput)
        else TanimGenerationInput.model_validate(tanim_input)
    )
    custom_prompts = config.resolved_custom_prompts()
    prompt_sha = compute_tanim_generation_prompt_sha256(
        config.prompt_version,
        custom_prompts=custom_prompts,
    )
    dep_snapshot = build_tanim_synthesis_dependency_snapshot(
        validated_input,
        config,
        prompt_sha256=prompt_sha,
    )
    run_id = f"tanim-{uuid.uuid4().hex[:10]}"
    synced_mappings = build_initial_reference_mappings(
        validated_input.all_approved_elements,
        validated_input.reference_mappings,
    )

    gd = validated_input.general_definition
    csa = validated_input.case_specific_adaptation

    # Never fabricate a final Tanım if either branch failed.
    if gd.execution_status == "failed" or csa.execution_status == "failed":
        reasons = []
        if gd.execution_status == "failed":
            reasons.append(f"Branch A failed: {gd.error_message or 'unknown'}")
        if csa.execution_status == "failed":
            reasons.append(f"Branch B failed: {csa.error_message or 'unknown'}")
        return GeneratedTanimRecord(
            tanim_run_id=run_id,
            invention_scope_id=validated_input.invention_scope_id,
            target_element_id=validated_input.target_element_id,
            target_element_name=validated_input.target_element_name,
            execution_status="failed",
            generation_status="insufficient_evidence",
            error_message="; ".join(reasons),
            general_definition=gd,
            case_specific_adaptation=csa,
            reference_mapping=synced_mappings,
            validation_status="failed",
            execution_metadata={
                "provider": config.provider,
                "model": config.model,
                "prompt_version": config.prompt_version,
                "prompt_sha256": prompt_sha,
                "output_schema_version": TANIM_GENERATION_SCHEMA_VERSION,
                "call_count": 0,
                "latency_seconds": 0.0,
            },
            dependency_snapshot=dep_snapshot,
            created_at=_utc_now_iso(),
        )

    # Clean insufficient_evidence exit when neither branch has usable content.
    if (
        gd.evidence_sufficiency == "insufficient"
        and csa.evidence_sufficiency == "insufficient"
    ):
        rec = GeneratedTanimRecord(
            tanim_run_id=run_id,
            invention_scope_id=validated_input.invention_scope_id,
            target_element_id=validated_input.target_element_id,
            target_element_name=validated_input.target_element_name,
            execution_status="insufficient_evidence",
            generation_status="insufficient_evidence",
            error_message="Both Branch A and Branch B reported insufficient evidence.",
            general_definition=gd,
            case_specific_adaptation=csa,
            reference_mapping=synced_mappings,
            uncertainties=["Hem tarihsel hem buluşa özgü kanıt yetersiz olduğu için Tanım üretilmedi."],
            validation_status="insufficient_evidence",
            execution_metadata={
                "provider": config.provider,
                "model": config.model,
                "prompt_version": config.prompt_version,
                "prompt_sha256": prompt_sha,
                "output_schema_version": TANIM_GENERATION_SCHEMA_VERSION,
                "call_count": 0,
                "latency_seconds": 0.0,
            },
            dependency_snapshot=dep_snapshot,
            created_at=_utc_now_iso(),
        )
        rep = validate_generated_tanim_record(
            rec,
            validated_input,
            historical_reference_numbers=historical_reference_numbers,
        )
        return rec.model_copy(update={"validation_report": rep})

    check_structured_output_compatibility(
        llm,
        schema=TanimGenerationLLMOutput,
        provider=config.provider,
        model=config.model,
    )

    records_owner = _collect_call_records_owner(llm)
    recs_before = len(records_owner) if records_owner is not None else 0

    _emit_agent_event(
        on_agent_event,
        status="started",
        agent_name=TANIM_GENERATION_AGENT_NAME,
        node_name="synthesize_tanim",
    )
    t0 = time.perf_counter()
    attempts = 0
    max_attempts = 1 + config.max_structured_repair_retries
    repair_feedback: list[str] | None = None
    last_error: str | None = None
    last_llm_out: TanimGenerationLLMOutput | None = None
    last_record: GeneratedTanimRecord | None = None
    last_report: TanimValidationReport | None = None
    execution_failed = False

    structured_llm = llm.with_structured_output(TanimGenerationLLMOutput)

    try:
        while attempts < max_attempts:
            attempts += 1
            messages = build_tanim_generation_messages(
                validated_input,
                version=config.prompt_version,
                custom_prompts=custom_prompts,
                repair_feedback=repair_feedback,
            )
            try:
                raw_out = structured_llm.invoke(messages)
                parsed = (
                    raw_out
                    if isinstance(raw_out, TanimGenerationLLMOutput)
                    else TanimGenerationLLMOutput.model_validate(raw_out)
                )
            except StructuredOutputIncompatibleError:
                raise
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                repair_feedback = [f"Structured output error: {last_error}"]
                if attempts >= max_attempts:
                    execution_failed = True
                continue

            render_res = render_tanim_with_references(
                parsed.synthesized_tanim_with_element_ids,
                validated_input.all_approved_elements,
                synced_mappings,
            )
            exec_status = (
                "insufficient_evidence"
                if parsed.generation_status == "insufficient_evidence"
                else "completed"
            )
            candidate_rec = GeneratedTanimRecord(
                tanim_run_id=run_id,
                invention_scope_id=validated_input.invention_scope_id,
                target_element_id=parsed.target_element_id,
                target_element_name=parsed.target_element_name,
                execution_status=exec_status,  # type: ignore[arg-type]
                generation_status=parsed.generation_status,
                general_definition=gd,
                case_specific_adaptation=csa,
                reference_mapping=synced_mappings,
                synthesized_tanim_with_element_ids=parsed.synthesized_tanim_with_element_ids,
                generated_tanim=render_res.rendered_text,
                has_unresolved_references=render_res.has_unresolved_references,
                unresolved_element_ids=render_res.unresolved_element_ids,
                unapproved_element_ids=render_res.unapproved_element_ids,
                used_general_definition_points=parsed.used_general_definition_points,
                omitted_or_qualified_general_points=parsed.omitted_or_qualified_general_points,
                used_case_specific_points=parsed.used_case_specific_points,
                used_relationship_ids=parsed.used_relationship_ids,
                referenced_element_ids=render_res.referenced_element_ids or parsed.referenced_element_ids,
                synthesis_notes=parsed.synthesis_notes,
                uncertainties=parsed.uncertainties,
                dependency_snapshot=dep_snapshot,
                created_at=_utc_now_iso(),
            )
            report = validate_generated_tanim_record(
                candidate_rec,
                validated_input,
                historical_reference_numbers=historical_reference_numbers,
            )
            last_llm_out = parsed
            last_record = candidate_rec
            last_report = report
            if report.is_valid:
                last_error = None
                break
            last_error = "; ".join(report.errors[:5])
            repair_feedback = list(report.errors)
    except StructuredOutputIncompatibleError as exc:
        _emit_agent_event(
            on_agent_event,
            status="failed",
            agent_name=TANIM_GENERATION_AGENT_NAME,
            node_name="synthesize_tanim",
            latency_seconds=time.perf_counter() - t0,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise

    elapsed = round(time.perf_counter() - t0, 4)
    raw_call_records: list[dict[str, Any]] = []
    if records_owner is not None:
        for r in records_owner[recs_before:]:
            raw_call_records.append(r.to_dict() if hasattr(r, "to_dict") else dict(r))
    telemetry = _aggregate_call_telemetry(raw_call_records)
    exec_meta = {
        "provider": config.provider,
        "model": config.model,
        "prompt_version": config.prompt_version,
        "prompt_sha256": prompt_sha,
        "output_schema_version": TANIM_GENERATION_SCHEMA_VERSION,
        "attempts": attempts,
        "retry_count": max(0, attempts - 1),
        "latency_seconds": elapsed,
        "generation_config": config.to_safe_dict(),
        **telemetry,
    }

    if execution_failed or last_record is None or last_report is None or last_llm_out is None:
        _emit_agent_event(
            on_agent_event,
            status="failed",
            agent_name=TANIM_GENERATION_AGENT_NAME,
            node_name="synthesize_tanim",
            latency_seconds=elapsed,
            error=last_error or "Unknown failure",
        )
        return GeneratedTanimRecord(
            tanim_run_id=run_id,
            invention_scope_id=validated_input.invention_scope_id,
            target_element_id=validated_input.target_element_id,
            target_element_name=validated_input.target_element_name,
            execution_status="failed",
            generation_status="insufficient_evidence",
            error_message=last_error or "Final Tanım synthesis failed.",
            general_definition=gd,
            case_specific_adaptation=csa,
            reference_mapping=synced_mappings,
            validation_status="failed",
            execution_metadata=exec_meta,
            dependency_snapshot=dep_snapshot,
            created_at=_utc_now_iso(),
        )

    final_val_status = _status_from_report(last_report, last_record.execution_status, last_record.generation_status)
    _emit_agent_event(
        on_agent_event,
        status="completed" if last_report.is_valid else "failed",
        agent_name=TANIM_GENERATION_AGENT_NAME,
        node_name="synthesize_tanim",
        latency_seconds=elapsed,
        error=None if last_report.is_valid else last_error,
    )
    return last_record.model_copy(
        update={
            "error_message": None if last_report.is_valid else last_error,
            "validation_report": last_report,
            "validation_status": final_val_status,
            "execution_metadata": exec_meta,
        }
    )


def rerender_tanim_with_updated_references(
    record: GeneratedTanimRecord,
    approved_elements: Sequence[ExtractedElement],
    updated_mappings: Sequence[UnsurReferenceMapping],
    *,
    historical_reference_numbers: Sequence[str] | set[str] | None = None,
) -> GeneratedTanimRecord:
    """Deterministically re-render a generated Tanım with updated reference numbers (zero LLM calls)."""
    synced = build_initial_reference_mappings(approved_elements, updated_mappings)
    render_res = render_tanim_with_references(
        record.synthesized_tanim_with_element_ids,
        approved_elements,
        synced,
    )
    updated_rec = record.model_copy(
        update={
            "reference_mapping": synced,
            "generated_tanim": render_res.rendered_text,
            "has_unresolved_references": render_res.has_unresolved_references,
            "unresolved_element_ids": render_res.unresolved_element_ids,
            "unapproved_element_ids": render_res.unapproved_element_ids,
            "referenced_element_ids": render_res.referenced_element_ids or record.referenced_element_ids,
        }
    )
    tanim_input = TanimGenerationInput(
        invention_scope_id=updated_rec.invention_scope_id,
        target_element_id=updated_rec.target_element_id,
        target_element_name=updated_rec.target_element_name,
        general_definition=updated_rec.general_definition,
        case_specific_adaptation=updated_rec.case_specific_adaptation,
        all_approved_elements=list(approved_elements),
        reference_mappings=synced,
    )
    report = validate_generated_tanim_record(
        updated_rec,
        tanim_input,
        historical_reference_numbers=historical_reference_numbers,
    )
    return updated_rec.model_copy(
        update={
            "validation_report": report,
            "validation_status": _status_from_report(report, updated_rec.execution_status, updated_rec.generation_status),
        }
    )
