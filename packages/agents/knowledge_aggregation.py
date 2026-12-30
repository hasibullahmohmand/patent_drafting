"""Provider-independent LLM-based per-Unsur Knowledge Aggregation Agent (Phase 4.1)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import time
from typing import Any, Callable, Mapping
import uuid

from packages.domain.knowledge import (
    KNOWLEDGE_PACKET_SCHEMA_VERSION,
    ElementKnowledgeLLMOutput,
    ElementKnowledgePacket,
    validate_knowledge_packet_output,
)
from packages.domain.retrieval import TargetKnowledgeAggregationInput
from packages.models.llms.base import StructuredChatModel

AgentEventCallback = Callable[[dict[str, Any]], None]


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
from packages.prompts.knowledge_aggregation import (
    DEFAULT_KNOWLEDGE_AGGREGATION_PROMPT_VERSION,
    ContextBudgetExceededError,
    build_knowledge_aggregation_messages,
    compute_knowledge_prompt_sha256,
    prepare_knowledge_aggregation_context,
)

KNOWLEDGE_AGGREGATION_AGENT_NAME = "Knowledge Aggregation Agent"


class StructuredOutputIncompatibleError(RuntimeError):
    """Raised when the configured provider/model cannot satisfy strict structured output."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _short_hash(payload: Any) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class KnowledgeAggregationConfig:
    """Provider-independent execution settings for one Knowledge Aggregation call."""

    provider: str = ""
    model: str = ""
    prompt_version: str = DEFAULT_KNOWLEDGE_AGGREGATION_PROMPT_VERSION
    custom_prompt_text: str | None = None
    max_tokens: int | None = 4096
    timeout_seconds: float = 120.0
    max_retries: int = 2
    reasoning_effort: str | None = None
    temperature: float | None = None
    max_structured_repair_retries: int = 2
    max_historical_references: int | None = None
    max_input_tokens: int = 24_000
    context_preparation_strategy: str = "standard_deduped"
    allow_invention_only_control: bool = False

    def __post_init__(self) -> None:
        if self.max_structured_repair_retries < 0:
            raise ValueError("max_structured_repair_retries must be non-negative.")
        if self.max_input_tokens <= 0:
            raise ValueError("max_input_tokens must be positive.")
        if self.max_historical_references is not None and self.max_historical_references < 0:
            raise ValueError("max_historical_references must be non-negative.")

    def resolved_custom_prompts(self) -> dict[str, str] | None:
        if self.custom_prompt_text and self.custom_prompt_text.strip():
            ver = self.prompt_version.strip() or "custom_exp"
            if ver == "v1":
                raise ValueError(
                    "Frozen prompt version 'v1' cannot be overwritten. Use a custom version name (e.g. 'exp_v2')."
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
            "max_historical_references": self.max_historical_references,
            "max_input_tokens": self.max_input_tokens,
            "context_preparation_strategy": self.context_preparation_strategy,
            "allow_invention_only_control": self.allow_invention_only_control,
        }


def check_structured_output_compatibility(
    llm: Any,
    *,
    schema: type[Any] = ElementKnowledgeLLMOutput,
    provider: str = "",
    model: str = "",
) -> None:
    """Verify the LLM wrapper and Pydantic output schema support strict structured output."""
    candidates = [llm, getattr(llm, "inner", None), getattr(llm, "_inner", None)]
    for cand in candidates:
        if cand is not None and getattr(cand, "supports_structured_output", True) is False:
            raise StructuredOutputIncompatibleError(
                f"Configured model {model!r} (provider={provider!r}) does not support required "
                f"strict structured outputs for {schema.__name__}. No silent fallback will occur."
            )
    if not hasattr(llm, "with_structured_output"):
        raise StructuredOutputIncompatibleError(
            f"LLM adapter {type(llm).__name__} does not implement 'with_structured_output'."
        )
    try:
        from openai.lib._pydantic import to_strict_json_schema

        to_strict_json_schema(schema)
    except ImportError:
        pass
    except Exception as exc:
        raise StructuredOutputIncompatibleError(
            f"{schema.__name__} is incompatible with strict JSON schema compilation: {exc}"
        ) from exc


def build_packet_dependency_snapshot(
    ka_input: TargetKnowledgeAggregationInput,
    config: KnowledgeAggregationConfig,
    *,
    prompt_sha256: str,
) -> dict[str, Any]:
    """Build deterministic dependency snapshot used for staleness tracking and cache keys."""
    return {
        "invention_scope_id": ka_input.invention_scope_id,
        "target_element_id": ka_input.target_element.element_id,
        "target_element_name": ka_input.target_element.canonical_name,
        "target_element_hash": _short_hash(ka_input.target_element.model_dump()),
        "shared_invention_analysis_hash": _short_hash(ka_input.invention_analysis.model_dump()),
        "all_approved_elements_hash": _short_hash(
            [
                (e.element_id, e.canonical_name, e.parent_element_id, e.element_type)
                for e in ka_input.all_approved_elements
            ]
        ),
        "source_documents_hash": _short_hash(
            [(d.document_id, d.document_type, d.text, [i.image_id for i in d.images]) for d in ka_input.source_documents]
        ),
        "selected_historical_definitions_hash": _short_hash(
            [
                (
                    s.historical_definition_id,
                    s.historical_patent_id,
                    s.definition_text,
                    s.retrieval_run_id,
                )
                for s in ka_input.selected_historical_definitions
            ]
        ),
        "prompt_version": config.prompt_version,
        "prompt_sha256": prompt_sha256,
        "output_schema_version": KNOWLEDGE_PACKET_SCHEMA_VERSION,
    }


def _aggregate_call_telemetry(call_records: list[dict[str, Any]]) -> dict[str, Any]:
    in_vals = [int(r["input_tokens"]) for r in call_records if r.get("input_tokens") is not None]
    out_vals = [int(r["output_tokens"]) for r in call_records if r.get("output_tokens") is not None]
    cost_vals = [float(r["estimated_cost_usd"]) for r in call_records if r.get("estimated_cost_usd") is not None]
    tiers = sorted({str(r["pricing_tier"]) for r in call_records if r.get("pricing_tier")})
    return {
        "call_count": len(call_records),
        "total_input_tokens": sum(in_vals) if in_vals else None,
        "total_output_tokens": sum(out_vals) if out_vals else None,
        "total_estimated_cost_usd": round(sum(cost_vals), 6) if cost_vals else None,
        "cost_basis": ",".join(tiers) if tiers else None,
        "call_records": call_records,
    }


def run_knowledge_aggregation(
    ka_input: TargetKnowledgeAggregationInput,
    llm: StructuredChatModel,
    *,
    config: KnowledgeAggregationConfig,
    on_agent_event: AgentEventCallback | None = None,
) -> ElementKnowledgePacket:
    """Execute independent per-Unsur Knowledge Aggregation with bounded repair and deterministic checks."""
    target_id = ka_input.target_element.element_id
    target_name = ka_input.target_element.canonical_name
    has_history = bool(ka_input.selected_historical_definitions)

    if not has_history and not config.allow_invention_only_control:
        raise ValueError(
            f"Target {target_id} ({target_name}) has no selected historical Tanım definitions. "
            "Select historical definitions in Stage 7 or explicitly enable allow_invention_only_control=True."
        )
    strategy = "historical_knowledge_aggregation" if has_history else "invention_only_control"

    custom_prompts = config.resolved_custom_prompts()
    prompt_sha = compute_knowledge_prompt_sha256(
        config.prompt_version,
        custom_prompts=custom_prompts,
    )
    dep_snapshot = build_packet_dependency_snapshot(ka_input, config, prompt_sha256=prompt_sha)
    run_id = f"ka-{uuid.uuid4().hex[:10]}"

    # Prepare context & verify token budget BEFORE calling any LLM.
    prepared = prepare_knowledge_aggregation_context(
        ka_input,
        max_historical_references=config.max_historical_references,
        max_input_tokens=config.max_input_tokens,
        configured_output_budget=int(config.max_tokens or 0),
        context_preparation_strategy=config.context_preparation_strategy,
    )
    included_def_ids = [int(d.historical_definition_id) for d in prepared.included_definitions]

    # Verify structured-output compatibility without silent fallback.
    check_structured_output_compatibility(
        llm,
        provider=config.provider,
        model=config.model,
    )

    records_owner = getattr(llm, "call_records", None)
    if records_owner is None and hasattr(llm, "_inner"):
        records_owner = getattr(llm._inner, "call_records", None)
    recs_before = len(records_owner) if isinstance(records_owner, list) else 0

    _emit_agent_event(
        on_agent_event,
        status="started",
        agent_name=KNOWLEDGE_AGGREGATION_AGENT_NAME,
        node_name="knowledge_aggregation",
    )
    t0 = time.perf_counter()
    attempts = 0
    max_attempts = 1 + config.max_structured_repair_retries
    repair_feedback: list[str] | None = None
    last_error: str | None = None
    last_output: ElementKnowledgeLLMOutput | None = None
    last_report = None
    execution_failed = False

    structured_llm = llm.with_structured_output(ElementKnowledgeLLMOutput)

    try:
        while attempts < max_attempts:
            attempts += 1
            messages = build_knowledge_aggregation_messages(
                ka_input,
                prepared_context=prepared,
                version=config.prompt_version,
                custom_prompts=custom_prompts,
                repair_feedback=repair_feedback,
            )
            try:
                raw_out = structured_llm.invoke(messages)
                parsed = (
                    raw_out
                    if isinstance(raw_out, ElementKnowledgeLLMOutput)
                    else ElementKnowledgeLLMOutput.model_validate(raw_out)
                )
            except StructuredOutputIncompatibleError:
                raise
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                repair_feedback = [f"Structured output parsing/validation error: {last_error}"]
                if attempts >= max_attempts:
                    execution_failed = True
                continue

            cleaned, report = validate_knowledge_packet_output(
                parsed,
                ka_input,
                included_definition_ids=included_def_ids,
            )
            last_output = cleaned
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
            agent_name=KNOWLEDGE_AGGREGATION_AGENT_NAME,
            node_name="knowledge_aggregation",
            latency_seconds=time.perf_counter() - t0,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise

    elapsed = round(time.perf_counter() - t0, 4)
    raw_call_records: list[dict[str, Any]] = []
    if isinstance(records_owner, list):
        for r in records_owner[recs_before:]:
            raw_call_records.append(r.to_dict() if hasattr(r, "to_dict") else dict(r))
    telemetry = _aggregate_call_telemetry(raw_call_records)

    exec_meta = {
        "provider": config.provider,
        "model": config.model,
        "prompt_version": config.prompt_version,
        "prompt_sha256": prompt_sha,
        "output_schema_version": KNOWLEDGE_PACKET_SCHEMA_VERSION,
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
            agent_name=KNOWLEDGE_AGGREGATION_AGENT_NAME,
            node_name="knowledge_aggregation",
            latency_seconds=elapsed,
            error=last_error or "Unknown execution failure",
        )
        return ElementKnowledgePacket(
            packet_run_id=run_id,
            invention_scope_id=ka_input.invention_scope_id,
            target_element_id=target_id,
            target_element_name=target_name,
            aggregation_strategy=strategy,  # type: ignore[arg-type]
            execution_status="failed",
            readiness_state="execution_failed",
            error_message=last_error or "Knowledge Aggregation failed.",
            input_preparation_summary=prepared.to_summary_dict(),
            execution_metadata=exec_meta,
            dependency_snapshot=dep_snapshot,
            created_at=_utc_now_iso(),
        )

    is_valid = bool(last_report.is_valid)
    _emit_agent_event(
        on_agent_event,
        status="completed" if is_valid else "failed",
        agent_name=KNOWLEDGE_AGGREGATION_AGENT_NAME,
        node_name="knowledge_aggregation",
        latency_seconds=elapsed,
        error=None if is_valid else (last_error or "Validation failed"),
    )

    return ElementKnowledgePacket(
        packet_run_id=run_id,
        invention_scope_id=ka_input.invention_scope_id,
        target_element_id=target_id,
        target_element_name=target_name,
        aggregation_strategy=strategy,  # type: ignore[arg-type]
        execution_status="completed",
        readiness_state="human_review_pending" if is_valid else "validation_failed",
        error_message=None if is_valid else last_error,
        source_references=last_output.source_references,
        invention_facts=last_output.invention_facts,
        historical_technical_knowledge=last_output.historical_technical_knowledge,
        technical_terminology=last_output.technical_terminology,
        functional_patterns=last_output.functional_patterns,
        structural_patterns=last_output.structural_patterns,
        definition_writing_patterns=last_output.definition_writing_patterns,
        applicability_assessments=last_output.applicability_assessments,
        non_transferable_details=last_output.non_transferable_details,
        uncertainties=last_output.uncertainties,
        validation_report=last_report,
        input_preparation_summary=prepared.to_summary_dict(),
        execution_metadata=exec_meta,
        dependency_snapshot=dep_snapshot,
        created_at=_utc_now_iso(),
    )


# ---------------------------------------------------------------------------
# Phase 4.3 Branch A — Historical-Only General Definition Strategy
# ---------------------------------------------------------------------------

HISTORICAL_GENERAL_DEF_AGENT_NAME = "Historical General Definition Agent"


@dataclass(frozen=True)
class HistoricalGeneralDefinitionConfig:
    """Configuration for Branch A (historical_only_general_definition; zero BBF content)."""

    provider: str = ""
    model: str = ""
    prompt_version: str = "v1"
    custom_prompt_text: str | None = None
    max_tokens: int | None = 4096
    timeout_seconds: float = 120.0
    max_retries: int = 2
    reasoning_effort: str | None = None
    temperature: float | None = None
    max_structured_repair_retries: int = 2
    max_historical_references: int | None = None
    max_input_tokens: int = 16_000

    def __post_init__(self) -> None:
        if self.max_structured_repair_retries < 0:
            raise ValueError("max_structured_repair_retries must be non-negative.")
        if self.max_input_tokens <= 0:
            raise ValueError("max_input_tokens must be positive.")
        if self.max_historical_references is not None and self.max_historical_references < 0:
            raise ValueError("max_historical_references must be non-negative.")

    def resolved_custom_prompts(self) -> dict[str, str] | None:
        if self.custom_prompt_text and self.custom_prompt_text.strip():
            ver = self.prompt_version.strip() or "custom_exp"
            if ver == "v1":
                raise ValueError(
                    "Frozen historical prompt version 'v1' cannot be overwritten. Use a custom version name."
                )
            return {ver: self.custom_prompt_text.strip()}
        return None

    def to_safe_dict(self) -> dict[str, Any]:
        return {
            "strategy": "historical_only_general_definition",
            "provider": self.provider,
            "model": self.model,
            "prompt_version": self.prompt_version,
            "max_tokens": self.max_tokens,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "reasoning_effort": self.reasoning_effort,
            "temperature": self.temperature,
            "max_structured_repair_retries": self.max_structured_repair_retries,
            "max_historical_references": self.max_historical_references,
            "max_input_tokens": self.max_input_tokens,
        }


def build_historical_general_def_dependency_snapshot(
    hg_input: Any,
    config: HistoricalGeneralDefinitionConfig,
    *,
    prompt_sha256: str,
) -> dict[str, Any]:
    """Dependency snapshot for Branch A ONLY (independent of BBF text, images, or ref numbers)."""
    from packages.domain.tanim import (
        HISTORICAL_GENERAL_DEF_SCHEMA_VERSION,
        HISTORICAL_ONLY_STRATEGY,
    )

    return {
        "strategy": HISTORICAL_ONLY_STRATEGY,
        "invention_scope_id": hg_input.invention_scope_id,
        "target_element_id": hg_input.target_element_id,
        "target_element_name": hg_input.target_element_name,
        "target_element_type": hg_input.target_element_type,
        "approved_terminology_hash": _short_hash(sorted(hg_input.approved_terminology_context)),
        "invention_title": hg_input.invention_title,
        "selected_historical_definitions_hash": _short_hash(
            [
                (
                    s.historical_definition_id,
                    s.historical_patent_id,
                    s.definition_text,
                    s.retrieval_run_id,
                )
                for s in hg_input.selected_historical_definitions
            ]
        ),
        "excluded_patent_ids": sorted(int(x) for x in hg_input.excluded_patent_ids),
        "prompt_version": config.prompt_version,
        "prompt_sha256": prompt_sha256,
        "output_schema_version": HISTORICAL_GENERAL_DEF_SCHEMA_VERSION,
    }


def _collect_call_records_owner(llm: Any) -> list[Any] | None:
    for cand in (getattr(llm, "inner", None), getattr(llm, "_inner", None), llm):
        recs = getattr(cand, "call_records", None) if cand is not None else None
        if isinstance(recs, list):
            return recs
    return None


def run_historical_general_definition(
    hg_input: Any,
    llm: StructuredChatModel,
    *,
    config: HistoricalGeneralDefinitionConfig,
    on_agent_event: AgentEventCallback | None = None,
    forbidden_bbf_snippets: list[str] | tuple[str, ...] = (),
) -> Any:
    """Execute Branch A (historical_only_general_definition) strictly without BBF content or images."""
    from packages.domain.tanim import (
        HISTORICAL_GENERAL_DEF_SCHEMA_VERSION,
        HISTORICAL_ONLY_STRATEGY,
        HistoricalGeneralDefinitionInput,
        HistoricalGeneralDefinitionLLMOutput,
        HistoricalGeneralDefinitionOutput,
        TanimValidationCheck,
        TanimValidationReport,
        validate_historical_general_definition_output,
    )
    from packages.prompts.historical_general_definition import (
        build_historical_general_definition_messages,
        compute_historical_general_def_prompt_sha256,
        prepare_historical_general_definition_context,
    )

    validated_input = (
        hg_input
        if isinstance(hg_input, HistoricalGeneralDefinitionInput)
        else HistoricalGeneralDefinitionInput.model_validate(hg_input)
    )
    custom_prompts = config.resolved_custom_prompts()
    prompt_sha = compute_historical_general_def_prompt_sha256(
        config.prompt_version,
        custom_prompts=custom_prompts,
    )
    dep_snapshot = build_historical_general_def_dependency_snapshot(
        validated_input,
        config,
        prompt_sha256=prompt_sha,
    )
    run_id = f"hgd-{uuid.uuid4().hex[:10]}"

    # Clean insufficient-evidence exit when zero historical definitions exist (0 LLM calls).
    if not validated_input.selected_historical_definitions:
        return HistoricalGeneralDefinitionOutput(
            branch_run_id=run_id,
            strategy=HISTORICAL_ONLY_STRATEGY,
            invention_scope_id=validated_input.invention_scope_id,
            target_element_id=validated_input.target_element_id,
            target_element_name=validated_input.target_element_name,
            execution_status="insufficient_evidence",
            evidence_sufficiency="insufficient",
            error_message="No selected historical Tanım definitions available for this target Unsur.",
            uncertainties=["Tarihsel Tanım seçimi yapılmadığı için genel geçer tanım çıkarılamadı."],
            validation_report=TanimValidationReport(
                validation_scope="historical_general_definition",
                is_valid=True,
                checks=[
                    TanimValidationCheck(
                        check_name="historical_source_isolation",
                        passed=True,
                        severity="info",
                        message="No LLM invocation occurred; zero BBF data used.",
                    )
                ],
                warnings=["No historical definitions selected for Branch A."],
            ),
            input_preparation_summary={"included_historical_definition_count": 0},
            execution_metadata={
                "provider": config.provider,
                "model": config.model,
                "prompt_version": config.prompt_version,
                "prompt_sha256": prompt_sha,
                "output_schema_version": HISTORICAL_GENERAL_DEF_SCHEMA_VERSION,
                "call_count": 0,
                "latency_seconds": 0.0,
            },
            dependency_snapshot=dep_snapshot,
            created_at=_utc_now_iso(),
        )

    prepared = prepare_historical_general_definition_context(
        validated_input,
        max_historical_references=config.max_historical_references,
        max_input_tokens=config.max_input_tokens,
        configured_output_budget=int(config.max_tokens or 0),
    )
    included_def_ids = [int(d.historical_definition_id) for d in prepared.included_definitions]

    check_structured_output_compatibility(
        llm,
        schema=HistoricalGeneralDefinitionLLMOutput,
        provider=config.provider,
        model=config.model,
    )

    records_owner = _collect_call_records_owner(llm)
    recs_before = len(records_owner) if records_owner is not None else 0

    _emit_agent_event(
        on_agent_event,
        status="started",
        agent_name=HISTORICAL_GENERAL_DEF_AGENT_NAME,
        node_name="resolve_historical_general_definition",
    )
    t0 = time.perf_counter()
    attempts = 0
    max_attempts = 1 + config.max_structured_repair_retries
    repair_feedback: list[str] | None = None
    last_error: str | None = None
    last_output: HistoricalGeneralDefinitionLLMOutput | None = None
    last_report: TanimValidationReport | None = None
    execution_failed = False

    structured_llm = llm.with_structured_output(HistoricalGeneralDefinitionLLMOutput)

    try:
        while attempts < max_attempts:
            attempts += 1
            messages = build_historical_general_definition_messages(
                validated_input,
                prepared_context=prepared,
                version=config.prompt_version,
                custom_prompts=custom_prompts,
                repair_feedback=repair_feedback,
            )
            try:
                raw_out = structured_llm.invoke(messages)
                parsed = (
                    raw_out
                    if isinstance(raw_out, HistoricalGeneralDefinitionLLMOutput)
                    else HistoricalGeneralDefinitionLLMOutput.model_validate(raw_out)
                )
            except StructuredOutputIncompatibleError:
                raise
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                repair_feedback = [f"Structured output error: {last_error}"]
                if attempts >= max_attempts:
                    execution_failed = True
                continue

            cleaned, report = validate_historical_general_definition_output(
                parsed,
                validated_input,
                included_definition_ids=included_def_ids,
                formatted_messages=messages,
                forbidden_bbf_snippets=forbidden_bbf_snippets,
            )
            last_output = cleaned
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
            agent_name=HISTORICAL_GENERAL_DEF_AGENT_NAME,
            node_name="resolve_historical_general_definition",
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
        "strategy": HISTORICAL_ONLY_STRATEGY,
        "provider": config.provider,
        "model": config.model,
        "prompt_version": config.prompt_version,
        "prompt_sha256": prompt_sha,
        "output_schema_version": HISTORICAL_GENERAL_DEF_SCHEMA_VERSION,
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
            agent_name=HISTORICAL_GENERAL_DEF_AGENT_NAME,
            node_name="resolve_historical_general_definition",
            latency_seconds=elapsed,
            error=last_error or "Unknown failure",
        )
        return HistoricalGeneralDefinitionOutput(
            branch_run_id=run_id,
            strategy=HISTORICAL_ONLY_STRATEGY,
            invention_scope_id=validated_input.invention_scope_id,
            target_element_id=validated_input.target_element_id,
            target_element_name=validated_input.target_element_name,
            execution_status="failed",
            evidence_sufficiency="insufficient",
            error_message=last_error or "Historical General Definition failed.",
            input_preparation_summary=prepared.to_summary_dict(),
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
        agent_name=HISTORICAL_GENERAL_DEF_AGENT_NAME,
        node_name="resolve_historical_general_definition",
        latency_seconds=elapsed,
        error=None if last_report.is_valid else last_error,
    )
    return HistoricalGeneralDefinitionOutput(
        branch_run_id=run_id,
        strategy=HISTORICAL_ONLY_STRATEGY,
        invention_scope_id=validated_input.invention_scope_id,
        target_element_id=validated_input.target_element_id,
        target_element_name=validated_input.target_element_name,
        execution_status=exec_status,  # type: ignore[arg-type]
        evidence_sufficiency=last_output.evidence_sufficiency,
        error_message=None if last_report.is_valid else last_error,
        general_technical_identity=last_output.general_technical_identity,
        general_functions=last_output.general_functions,
        general_structural_patterns=last_output.general_structural_patterns,
        technical_terminology=last_output.technical_terminology,
        patent_writing_patterns=last_output.patent_writing_patterns,
        candidate_general_definition_phrase=last_output.candidate_general_definition_phrase,
        historically_supported_alternatives=last_output.historically_supported_alternatives,
        applicability_conditions_and_limitations=last_output.applicability_conditions_and_limitations,
        non_generalizable_historical_details=last_output.non_generalizable_historical_details,
        historical_source_refs=last_output.historical_source_refs,
        uncertainties=last_output.uncertainties,
        validation_report=last_report,
        input_preparation_summary=prepared.to_summary_dict(),
        execution_metadata=exec_meta,
        dependency_snapshot=dep_snapshot,
        created_at=_utc_now_iso(),
    )
