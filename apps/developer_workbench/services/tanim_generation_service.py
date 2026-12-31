"""Orchestration, independent branch caching, persistence & HITL review for Phase 4.3 Two-Branch Tanım Generation."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
import uuid

from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.session_store import (
    DEFAULT_STATE_STORE_DIR,
    save_reference_mappings,
    save_tanim_reviews_and_approvals,
    save_target_case_specific_adaptation,
    save_target_generated_tanim,
    save_target_historical_general_def,
)
from apps.developer_workbench.services.trace_recorder import (
    ExecutionTraceRecorder,
    TracingChatModelWrapper,
)
from apps.developer_workbench.state.session_state import WorkbenchSession
from packages.agents.element_definitions import (
    CaseSpecificAdaptationConfig,
    MultimodalUnsupportedError,
    TanimGenerationConfig,
    build_case_specific_dependency_snapshot,
    build_tanim_synthesis_dependency_snapshot,
    rerender_tanim_with_updated_references,
    run_case_specific_adaptation,
    run_tanim_generation,
)
from packages.agents.knowledge_aggregation import (
    HistoricalGeneralDefinitionConfig,
    StructuredOutputIncompatibleError,
    build_historical_general_def_dependency_snapshot,
    run_historical_general_definition,
)
from packages.domain.tanim import (
    CASE_SPECIFIC_ADAPTATION_SCHEMA_VERSION,
    HISTORICAL_GENERAL_DEF_SCHEMA_VERSION,
    HISTORICAL_ONLY_STRATEGY,
    TANIM_GENERATION_SCHEMA_VERSION,
    ApprovedTanimRecord,
    CaseSpecificAdaptationInput,
    CaseSpecificAdaptationOutput,
    ExtractionModalityMode,
    GeneratedTanimRecord,
    HistoricalGeneralDefinitionInput,
    HistoricalGeneralDefinitionOutput,
    TanimGenerationInput,
    TanimReviewAction,
    TanimReviewDecision,
    UnsurReferenceMapping,
    assemble_case_specific_adaptation_input,
    assemble_historical_general_definition_input,
    extract_historical_reference_numbers,
    validate_human_edited_tanim,
)
from packages.domain.unsur import ExtractedElement
from packages.graphs.unsur_workflow import AgentEventCallback
from packages.models.llms.base import LLMConfig, create_chat_model, load_llm_config
from packages.prompts.case_specific_adaptation import (
    compute_case_specific_adaptation_prompt_sha256,
)
from packages.prompts.historical_general_definition import (
    compute_historical_general_def_prompt_sha256,
)
from packages.prompts.tanim_generation import compute_tanim_generation_prompt_sha256
from packages.rag.ingestion.excel_loader import read_xlsx_sheet
from packages.rag.ingestion.validators import normalize_turkish

HISTORICAL_GENERAL_DEF_CACHE_STAGE = "tanim_historical_general_def_v1"
CASE_SPECIFIC_ADAPTATION_CACHE_STAGE = "tanim_case_specific_adaptation_v1"
TANIM_SYNTHESIS_CACHE_STAGE = "tanim_final_synthesis_v1"

DEFAULT_CONSOLIDATED_XLSX = Path("data/processed/TUSAŞ_Tarifname_Consolidated.xlsx")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_tanim_llm(
    *,
    provider: str = "",
    model: str = "",
    reasoning_effort: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = 4096,
    timeout_seconds: float = 120.0,
    max_retries: int = 2,
    llm: Any | None = None,
    env_file: Path | str = ".env",
) -> tuple[Any, str, str]:
    """Instantiate provider-independent LLM lazily (zero API keys needed on pure cache hits)."""
    if llm is not None:
        cfg = getattr(llm, "config", None)
        prov = provider or (getattr(cfg, "provider", "") if cfg else "custom")
        mod = model or (getattr(cfg, "model", "") if cfg else "custom_llm")
        return llm, str(prov), str(mod)

    base_cfg = load_llm_config(env_file=env_file)
    eff_prov = (provider or base_cfg.provider or "").strip().lower()
    eff_mod = (model or base_cfg.model or "").strip()
    if not eff_prov:
        raise ValueError("LLM provider is not configured (set LLM_PROVIDER or select in UI).")
    if not eff_mod:
        raise ValueError("LLM model is not configured (set LLM_MODEL or enter in UI).")

    use_responses = False if eff_prov == "openrouter" else base_cfg.use_responses_api
    base_url = base_cfg.base_url if (base_cfg.provider or "").strip().lower() == eff_prov else None
    llm_cfg = LLMConfig(
        provider=eff_prov,
        model=eff_mod,
        reasoning_effort=reasoning_effort,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        store=False,
        use_responses_api=use_responses,
    )
    return create_chat_model(llm_cfg), eff_prov, eff_mod


def build_branch_a_input(
    session: WorkbenchSession,
    target_element_id: str,
) -> HistoricalGeneralDefinitionInput:
    """Assemble strict Branch A input (zero BBF text/images/evidence)."""
    excl = sorted(int(x) for x in ((session.leakage_resolution or {}).get("excluded_db_patent_ids") or []))
    ret_rec = session.element_retrieval_results_by_id.get(target_element_id)
    sels = session.selected_historical_definitions_by_id.get(target_element_id, [])
    return assemble_historical_general_definition_input(
        invention_scope_id=session.session_id,
        target_element_id=target_element_id,
        all_approved_elements=session.approved_elements,
        selected_historical_definitions=sels,
        target_retrieval_record=ret_rec,
        excluded_patent_ids=excl,
        invention_title=session.invention_title,
        source_patent_code=session.source_patent_code,
    )


def build_branch_b_input(
    session: WorkbenchSession,
    target_element_id: str,
    *,
    extraction_modality_mode: ExtractionModalityMode = "combined_text_and_image",
    include_search_report: bool = False,
    human_confirmed_notes: Sequence[str] = (),
) -> CaseSpecificAdaptationInput:
    """Assemble strict Branch B input (zero historical Tanım records)."""
    if not session.invention_analysis:
        raise ValueError("Invention Analysis (Stage 2) is required before Case-Specific Adaptation.")
    if not session.intake_bundle or not session.intake_bundle.get("source_documents"):
        raise ValueError("Permitted source documents (Stage 1) are required before Case-Specific Adaptation.")
    ref_maps = session.get_reference_mappings()
    return assemble_case_specific_adaptation_input(
        invention_scope_id=session.session_id,
        target_element_id=target_element_id,
        invention_analysis=session.invention_analysis,
        source_documents=session.intake_bundle["source_documents"],
        all_approved_elements=session.approved_elements,
        reference_mappings=ref_maps,
        human_confirmed_notes=human_confirmed_notes,
        extraction_modality_mode=extraction_modality_mode,
        include_search_report=include_search_report,
        source_patent_code=session.source_patent_code,
        invention_title=session.invention_title,
    )


def _historical_cache_payload(
    hg_input: HistoricalGeneralDefinitionInput,
    config: HistoricalGeneralDefinitionConfig,
    *,
    prompt_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": HISTORICAL_GENERAL_DEF_SCHEMA_VERSION,
        "strategy": HISTORICAL_ONLY_STRATEGY,
        "dependencies": build_historical_general_def_dependency_snapshot(hg_input, config, prompt_sha256=prompt_sha256),
        "provider": config.provider,
        "model": config.model,
        "max_tokens": config.max_tokens,
        "reasoning_effort": config.reasoning_effort,
        "temperature": config.temperature,
        "max_historical_references": config.max_historical_references,
        "max_input_tokens": config.max_input_tokens,
    }


def _case_specific_cache_payload(
    csa_input: CaseSpecificAdaptationInput,
    config: CaseSpecificAdaptationConfig,
    *,
    prompt_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": CASE_SPECIFIC_ADAPTATION_SCHEMA_VERSION,
        "dependencies": build_case_specific_dependency_snapshot(csa_input, config, prompt_sha256=prompt_sha256),
        "provider": config.provider,
        "model": config.model,
        "max_tokens": config.max_tokens,
        "reasoning_effort": config.reasoning_effort,
        "temperature": config.temperature,
        "image_detail": config.image_detail,
    }


def _synthesis_cache_payload(
    tanim_input: TanimGenerationInput,
    config: TanimGenerationConfig,
    *,
    prompt_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": TANIM_GENERATION_SCHEMA_VERSION,
        "dependencies": build_tanim_synthesis_dependency_snapshot(tanim_input, config, prompt_sha256=prompt_sha256),
        "provider": config.provider,
        "model": config.model,
        "max_tokens": config.max_tokens,
        "reasoning_effort": config.reasoning_effort,
        "temperature": config.temperature,
    }


def run_historical_general_definition_for_target(
    session: WorkbenchSession,
    target_element_id: str,
    *,
    config: HistoricalGeneralDefinitionConfig,
    cache: WorkbenchCacheStore,
    recorder: ExecutionTraceRecorder,
    llm: Any | None = None,
    force_recompute: bool = False,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
    on_agent_event: AgentEventCallback | None = None,
) -> dict[str, Any]:
    """Run Branch A independently with dependency-aware caching and atomic persistence."""
    hg_input = build_branch_a_input(session, target_element_id)
    prompt_sha = compute_historical_general_def_prompt_sha256(
        config.prompt_version,
        custom_prompts=config.resolved_custom_prompts(),
    )
    cache_payload = _historical_cache_payload(hg_input, config, prompt_sha256=prompt_sha)

    if not force_recompute:
        hit = cache.check_stage(HISTORICAL_GENERAL_DEF_CACHE_STAGE, cache_payload)
        if hit.status == "HIT" and isinstance(hit.payload, dict):
            try:
                cached_out = HistoricalGeneralDefinitionOutput.model_validate(hit.payload)
                if (
                    cached_out.target_element_id == target_element_id
                    and cached_out.execution_status in {"completed", "insufficient_evidence"}
                ):
                    replayed = cached_out.model_copy(
                        update={
                            "cache_hit": True,
                            "cache_key": hit.cache_key,
                            "cache_saved_at": hit.original_timestamp,
                            "is_stale": False,
                            "stale_reasons": [],
                        }
                    ).model_dump()
                    session.merge_historical_general_definition(target_element_id, replayed)
                    save_target_historical_general_def(session.session_id, target_element_id, replayed, state_dir=state_dir)
                    recorder.record(
                        stage_name="tanim_generation",
                        operation_status="cached",
                        service_or_agent="run_historical_general_definition",
                        langgraph_node="resolve_historical_general_definition",
                        symbol_obj=run_historical_general_definition,
                        model=cached_out.execution_metadata.get("model"),
                        cache_hit=True,
                        outputs_summary={"target_element_id": target_element_id, "cache_key": hit.cache_key},
                    )
                    return replayed
            except Exception:
                pass

    resolved_llm, eff_prov, eff_mod = resolve_tanim_llm(
        provider=config.provider,
        model=config.model,
        reasoning_effort=config.reasoning_effort,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        timeout_seconds=config.timeout_seconds,
        max_retries=config.max_retries,
        llm=llm,
    )
    eff_cfg = HistoricalGeneralDefinitionConfig(**{**config.__dict__, "provider": eff_prov, "model": eff_mod})
    wrapped = TracingChatModelWrapper(
        resolved_llm,
        recorder,
        active_stage="tanim_generation",
        model_label=eff_mod,
    )
    # Supply BBF snippets strictly to the post-hoc isolation audit (NEVER to prompt builder!)
    raw_docs = (session.intake_bundle or {}).get("source_documents") or []
    audit_snippets = [str(d.get("text") or "")[:120] for d in raw_docs if len(str(d.get("text") or "").strip()) >= 24]

    out = run_historical_general_definition(
        hg_input,
        wrapped,
        config=eff_cfg,
        on_agent_event=on_agent_event,
        forbidden_bbf_snippets=audit_snippets,
    )
    if out.execution_status == "completed" and out.validation_report and out.validation_report.is_valid:
        ckey = cache.save_stage(HISTORICAL_GENERAL_DEF_CACHE_STAGE, cache_payload, out.model_dump())
        out = out.model_copy(update={"cache_key": ckey, "cache_saved_at": _utc_now_iso()})
    out_dict = out.model_dump()
    session.merge_historical_general_definition(target_element_id, out_dict)
    save_target_historical_general_def(session.session_id, target_element_id, out_dict, state_dir=state_dir)
    return out_dict


def run_case_specific_adaptation_for_target(
    session: WorkbenchSession,
    target_element_id: str,
    *,
    config: CaseSpecificAdaptationConfig,
    cache: WorkbenchCacheStore,
    recorder: ExecutionTraceRecorder,
    extraction_modality_mode: ExtractionModalityMode = "combined_text_and_image",
    include_search_report: bool = False,
    human_confirmed_notes: Sequence[str] = (),
    llm: Any | None = None,
    force_recompute: bool = False,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
    on_agent_event: AgentEventCallback | None = None,
) -> dict[str, Any]:
    """Run Branch B independently with dependency-aware caching and atomic persistence."""
    csa_input = build_branch_b_input(
        session,
        target_element_id,
        extraction_modality_mode=extraction_modality_mode,
        include_search_report=include_search_report,
        human_confirmed_notes=human_confirmed_notes,
    )
    prompt_sha = compute_case_specific_adaptation_prompt_sha256(
        config.prompt_version,
        custom_prompts=config.resolved_custom_prompts(),
    )
    cache_payload = _case_specific_cache_payload(csa_input, config, prompt_sha256=prompt_sha)

    if not force_recompute:
        hit = cache.check_stage(CASE_SPECIFIC_ADAPTATION_CACHE_STAGE, cache_payload)
        if hit.status == "HIT" and isinstance(hit.payload, dict):
            try:
                cached_out = CaseSpecificAdaptationOutput.model_validate(hit.payload)
                if (
                    cached_out.target_element_id == target_element_id
                    and cached_out.execution_status in {"completed", "insufficient_evidence"}
                ):
                    replayed = cached_out.model_copy(
                        update={
                            "cache_hit": True,
                            "cache_key": hit.cache_key,
                            "cache_saved_at": hit.original_timestamp,
                            "is_stale": False,
                            "stale_reasons": [],
                        }
                    ).model_dump()
                    session.merge_case_specific_adaptation(target_element_id, replayed)
                    save_target_case_specific_adaptation(session.session_id, target_element_id, replayed, state_dir=state_dir)
                    recorder.record(
                        stage_name="tanim_generation",
                        operation_status="cached",
                        service_or_agent="run_case_specific_adaptation",
                        langgraph_node="resolve_case_specific_adaptation",
                        symbol_obj=run_case_specific_adaptation,
                        model=cached_out.execution_metadata.get("model"),
                        cache_hit=True,
                        outputs_summary={"target_element_id": target_element_id, "cache_key": hit.cache_key},
                    )
                    return replayed
            except Exception:
                pass

    resolved_llm, eff_prov, eff_mod = resolve_tanim_llm(
        provider=config.provider,
        model=config.model,
        reasoning_effort=config.reasoning_effort,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        timeout_seconds=config.timeout_seconds,
        max_retries=config.max_retries,
        llm=llm,
    )
    eff_cfg = CaseSpecificAdaptationConfig(**{**config.__dict__, "provider": eff_prov, "model": eff_mod})
    wrapped = TracingChatModelWrapper(
        resolved_llm,
        recorder,
        active_stage="tanim_generation",
        model_label=eff_mod,
    )
    # Supply historical snippets strictly to post-hoc isolation audit (NEVER to prompt builder!)
    sels = session.selected_historical_definitions_by_id.get(target_element_id, [])
    hist_audit_snippets = [
        str(s.get("definition_text") or s.get("definition") or "")[:120]
        for s in sels
        if len(str(s.get("definition_text") or s.get("definition") or "").strip()) >= 24
    ]

    out = run_case_specific_adaptation(
        csa_input,
        wrapped,
        config=eff_cfg,
        on_agent_event=on_agent_event,
        forbidden_historical_snippets=hist_audit_snippets,
    )
    if out.execution_status == "completed" and out.validation_report and out.validation_report.is_valid:
        ckey = cache.save_stage(CASE_SPECIFIC_ADAPTATION_CACHE_STAGE, cache_payload, out.model_dump())
        out = out.model_copy(update={"cache_key": ckey, "cache_saved_at": _utc_now_iso()})
    out_dict = out.model_dump()
    session.merge_case_specific_adaptation(target_element_id, out_dict)
    save_target_case_specific_adaptation(session.session_id, target_element_id, out_dict, state_dir=state_dir)
    return out_dict


def run_final_tanim_synthesis_for_target(
    session: WorkbenchSession,
    target_element_id: str,
    *,
    config: TanimGenerationConfig,
    cache: WorkbenchCacheStore,
    recorder: ExecutionTraceRecorder,
    terminology_notes: Sequence[str] = (),
    revision_feedback: str | None = None,
    llm: Any | None = None,
    force_recompute: bool = False,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
    on_agent_event: AgentEventCallback | None = None,
) -> dict[str, Any]:
    """Synthesize final Tanım from completed Branch A + Branch B outputs with deterministic rendering."""
    raw_gd = session.historical_general_definitions_by_id.get(target_element_id)
    raw_csa = session.case_specific_adaptations_by_id.get(target_element_id)
    if not raw_gd:
        raise ValueError(f"Branch A (General Definition) is missing for {target_element_id!r}.")
    if not raw_csa:
        raise ValueError(f"Branch B (Case-Specific Adaptation) is missing for {target_element_id!r}.")

    gd = HistoricalGeneralDefinitionOutput.model_validate(raw_gd)
    csa = CaseSpecificAdaptationOutput.model_validate(raw_csa)
    elems = [ExtractedElement.model_validate(e) for e in session.approved_elements]
    maps = [UnsurReferenceMapping.model_validate(m) for m in session.get_reference_mappings()]
    target_elem = next((e for e in elems if e.element_id == target_element_id), None)
    if target_elem is None:
        raise ValueError(f"target_element_id {target_element_id!r} not found in approved elements.")

    tanim_in = TanimGenerationInput(
        invention_scope_id=session.session_id,
        target_element_id=target_element_id,
        target_element_name=target_elem.canonical_name,
        general_definition=gd,
        case_specific_adaptation=csa,
        all_approved_elements=elems,
        reference_mappings=maps,
        terminology_notes=[str(n).strip() for n in terminology_notes if str(n).strip()],
        revision_feedback=revision_feedback,
    )
    hist_nums = extract_historical_reference_numbers(
        session.selected_historical_definitions_by_id.get(target_element_id, [])
    )
    prompt_sha = compute_tanim_generation_prompt_sha256(
        config.prompt_version,
        custom_prompts=config.resolved_custom_prompts(),
    )
    cache_payload = _synthesis_cache_payload(tanim_in, config, prompt_sha256=prompt_sha)

    if not force_recompute:
        hit = cache.check_stage(TANIM_SYNTHESIS_CACHE_STAGE, cache_payload)
        if hit.status == "HIT" and isinstance(hit.payload, dict):
            try:
                cached_rec = GeneratedTanimRecord.model_validate(hit.payload)
                if (
                    cached_rec.target_element_id == target_element_id
                    and cached_rec.execution_status in {"completed", "insufficient_evidence"}
                ):
                    # Always deterministically re-render against current approved reference mappings!
                    rerendered = rerender_tanim_with_updated_references(
                        cached_rec,
                        elems,
                        maps,
                        historical_reference_numbers=hist_nums,
                    )
                    replayed = rerendered.model_copy(
                        update={
                            "cache_hit": True,
                            "cache_key": hit.cache_key,
                            "cache_saved_at": hit.original_timestamp,
                            "is_stale": False,
                            "stale_reasons": [],
                        }
                    ).model_dump()
                    session.merge_generated_tanim(target_element_id, replayed, config=config.to_safe_dict())
                    save_target_generated_tanim(session.session_id, target_element_id, replayed, state_dir=state_dir)
                    recorder.record(
                        stage_name="tanim_generation",
                        operation_status="cached",
                        service_or_agent="run_tanim_generation",
                        langgraph_node="synthesize_tanim",
                        symbol_obj=run_tanim_generation,
                        model=cached_rec.execution_metadata.get("model"),
                        cache_hit=True,
                        outputs_summary={"target_element_id": target_element_id, "cache_key": hit.cache_key},
                    )
                    return replayed
            except Exception:
                pass

    resolved_llm, eff_prov, eff_mod = resolve_tanim_llm(
        provider=config.provider,
        model=config.model,
        reasoning_effort=config.reasoning_effort,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        timeout_seconds=config.timeout_seconds,
        max_retries=config.max_retries,
        llm=llm,
    )
    eff_cfg = TanimGenerationConfig(**{**config.__dict__, "provider": eff_prov, "model": eff_mod})
    wrapped = TracingChatModelWrapper(
        resolved_llm,
        recorder,
        active_stage="tanim_generation",
        model_label=eff_mod,
    )
    rec = run_tanim_generation(
        tanim_in,
        wrapped,
        config=eff_cfg,
        historical_reference_numbers=hist_nums,
        on_agent_event=on_agent_event,
    )
    if rec.execution_status == "completed" and rec.validation_report and rec.validation_report.is_valid:
        ckey = cache.save_stage(TANIM_SYNTHESIS_CACHE_STAGE, cache_payload, rec.model_dump())
        rec = rec.model_copy(update={"cache_key": ckey, "cache_saved_at": _utc_now_iso()})
    rec_dict = rec.model_dump()
    session.merge_generated_tanim(target_element_id, rec_dict, config=eff_cfg.to_safe_dict())
    save_target_generated_tanim(session.session_id, target_element_id, rec_dict, state_dir=state_dir)
    return rec_dict


def run_missing_tanim_stages_for_target(
    session: WorkbenchSession,
    target_element_id: str,
    *,
    historical_config: HistoricalGeneralDefinitionConfig,
    case_specific_config: CaseSpecificAdaptationConfig,
    synthesis_config: TanimGenerationConfig,
    cache: WorkbenchCacheStore,
    recorder: ExecutionTraceRecorder,
    extraction_modality_mode: ExtractionModalityMode = "combined_text_and_image",
    include_search_report: bool = False,
    human_confirmed_notes: Sequence[str] = (),
    historical_llm: Any | None = None,
    case_specific_llm: Any | None = None,
    synthesis_llm: Any | None = None,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
    on_agent_event: AgentEventCallback | None = None,
) -> dict[str, Any]:
    """Execute only missing or stale generation stages for one target Unsur."""
    t_status = session.compute_per_element_tanim_status().get(target_element_id) or {}
    ran: list[str] = []
    errors: dict[str, str] = {}

    # Branch A
    if t_status.get("general_def_status") in {"not_run", "stale", "failed", None}:
        try:
            run_historical_general_definition_for_target(
                session,
                target_element_id,
                config=historical_config,
                cache=cache,
                recorder=recorder,
                llm=historical_llm,
                state_dir=state_dir,
                on_agent_event=on_agent_event,
            )
            ran.append("general_definition")
        except (StructuredOutputIncompatibleError, MultimodalUnsupportedError):
            raise
        except Exception as exc:
            err_detail = f"{type(exc).__name__}: {exc}"
            errors["general_definition"] = err_detail
            recorder.record(
                stage_name="tanim_generation",
                operation_status="failed",
                service_or_agent="run_historical_general_definition_for_target",
                langgraph_node="resolve_historical_general_definition",
                symbol_obj=run_historical_general_definition_for_target,
                outputs_summary={"target_element_id": target_element_id},
                error_detail=err_detail,
            )

    # Branch B
    if t_status.get("case_specific_status") in {"not_run", "stale", "failed", None}:
        try:
            run_case_specific_adaptation_for_target(
                session,
                target_element_id,
                config=case_specific_config,
                cache=cache,
                recorder=recorder,
                extraction_modality_mode=extraction_modality_mode,
                include_search_report=include_search_report,
                human_confirmed_notes=human_confirmed_notes,
                llm=case_specific_llm,
                state_dir=state_dir,
                on_agent_event=on_agent_event,
            )
            ran.append("case_specific_adaptation")
        except (StructuredOutputIncompatibleError, MultimodalUnsupportedError):
            raise
        except Exception as exc:
            err_detail = f"{type(exc).__name__}: {exc}"
            errors["case_specific_adaptation"] = err_detail
            recorder.record(
                stage_name="tanim_generation",
                operation_status="failed",
                service_or_agent="run_case_specific_adaptation_for_target",
                langgraph_node="resolve_case_specific_adaptation",
                symbol_obj=run_case_specific_adaptation_for_target,
                outputs_summary={"target_element_id": target_element_id},
                error_detail=err_detail,
            )

    # Refresh status before synthesis
    t_status_after = session.compute_per_element_tanim_status().get(target_element_id) or {}
    can_synth = (
        target_element_id in session.historical_general_definitions_by_id
        and target_element_id in session.case_specific_adaptations_by_id
        and session.historical_general_definitions_by_id[target_element_id].get("execution_status") != "failed"
        and session.case_specific_adaptations_by_id[target_element_id].get("execution_status") != "failed"
    )
    if can_synth and t_status_after.get("final_tanim_status") in {"not_run", "stale", "failed", None}:
        try:
            run_final_tanim_synthesis_for_target(
                session,
                target_element_id,
                config=synthesis_config,
                cache=cache,
                recorder=recorder,
                llm=synthesis_llm,
                state_dir=state_dir,
                on_agent_event=on_agent_event,
            )
            ran.append("final_tanim")
        except (StructuredOutputIncompatibleError, MultimodalUnsupportedError):
            raise
        except Exception as exc:
            errors["final_tanim"] = f"{type(exc).__name__}: {exc}"

    return {
        "target_element_id": target_element_id,
        "stages_executed": ran,
        "errors": errors,
        "generated_tanim": session.generated_tanims_by_id.get(target_element_id),
    }


def apply_reference_mapping_updates(
    session: WorkbenchSession,
    updated_mappings: Sequence[Mapping[str, Any]],
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> dict[str, Any]:
    """Save corrected reference mappings, deterministically re-render drafts, and flag impacted approvals."""
    flagged_approved = session.set_reference_mappings([dict(m) for m in updated_mappings])
    save_reference_mappings(session.session_id, session.unsur_reference_mappings_by_id, state_dir=state_dir)

    elems = [ExtractedElement.model_validate(e) for e in session.approved_elements]
    maps = [UnsurReferenceMapping.model_validate(m) for m in session.get_reference_mappings()]
    rerendered_ids: list[str] = []

    for tid, raw_rec in list(session.generated_tanims_by_id.items()):
        rec = GeneratedTanimRecord.model_validate(raw_rec)
        if not rec.synthesized_tanim_with_element_ids:
            continue
        hist_nums = extract_historical_reference_numbers(
            session.selected_historical_definitions_by_id.get(tid, [])
        )
        updated = rerender_tanim_with_updated_references(
            rec,
            elems,
            maps,
            historical_reference_numbers=hist_nums,
        ).model_dump()
        session.generated_tanims_by_id[tid] = updated
        save_target_generated_tanim(session.session_id, tid, updated, state_dir=state_dir)
        rerendered_ids.append(tid)

    if flagged_approved:
        save_tanim_reviews_and_approvals(
            session.session_id,
            session.tanim_review_decisions_by_id,
            session.approved_tanims_by_id,
            state_dir=state_dir,
        )
    return {
        "rerendered_target_ids": rerendered_ids,
        "approved_flagged_for_renewed_review": flagged_approved,
    }


def apply_tanim_human_review(
    session: WorkbenchSession,
    *,
    target_element_id: str,
    action: TanimReviewAction,
    edited_tanim_text: str | None = None,
    feedback: str | None = None,
    reviewer_role: str = "developer",
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> dict[str, Any]:
    """Apply explicit human review preserving original LLM output separately from human edits."""
    raw_rec = session.generated_tanims_by_id.get(target_element_id)
    if not raw_rec:
        raise ValueError(f"No generated Tanım exists for {target_element_id!r}.")
    rec = GeneratedTanimRecord.model_validate(raw_rec)
    elems = [ExtractedElement.model_validate(e) for e in session.approved_elements]
    maps = [UnsurReferenceMapping.model_validate(m) for m in session.get_reference_mappings()]
    hist_nums = extract_historical_reference_numbers(
        session.selected_historical_definitions_by_id.get(target_element_id, [])
    )

    was_edited = action == "edit_and_approve" and edited_tanim_text is not None
    final_text = edited_tanim_text.strip() if was_edited and edited_tanim_text else rec.generated_tanim
    post_val = (
        validate_human_edited_tanim(final_text, elems, maps, historical_reference_numbers=hist_nums)
        if was_edited
        else rec.validation_report
    )
    decision = TanimReviewDecision(
        review_id=f"trev-{uuid.uuid4().hex[:8]}",
        invention_scope_id=session.session_id,
        target_element_id=target_element_id,
        tanim_run_id=rec.tanim_run_id,
        action=action,
        edited_tanim_text=edited_tanim_text.strip() if edited_tanim_text else None,
        feedback=feedback.strip() if feedback else None,
        reviewer_role=reviewer_role,  # type: ignore[arg-type]
        updated_reference_mappings=maps,
        post_edit_validation_report=post_val,
    )

    approved_dict: dict[str, Any] | None = None
    if action in {"approve", "edit_and_approve"}:
        if was_edited and post_val is not None and not post_val.is_valid:
            raise ValueError(
                "Cannot approve edited Tanım with validation errors: " + "; ".join(post_val.errors)
            )
        approved = ApprovedTanimRecord(
            invention_scope_id=session.session_id,
            target_element_id=target_element_id,
            target_element_name=rec.target_element_name,
            tanim_run_id=rec.tanim_run_id,
            review_decision_id=decision.review_id,
            original_general_definition_text=rec.general_definition.candidate_general_definition_phrase,
            original_case_specific_adaptation_text=rec.case_specific_adaptation.case_specific_adaptation_phrase,
            original_synthesized_tanim_with_ids=rec.synthesized_tanim_with_element_ids,
            original_generated_tanim=rec.generated_tanim,
            final_approved_tanim=final_text,
            was_human_edited=was_edited,
            reference_mapping_snapshot=maps,
            has_unresolved_references=bool(post_val and post_val.unresolved_reference_element_ids),
            needs_renewed_review=False,
            validation_report=post_val,
        )
        approved_dict = approved.model_dump()

    session.record_tanim_review(target_element_id, decision.model_dump(), approved_dict=approved_dict)
    save_target_generated_tanim(
        session.session_id,
        target_element_id,
        session.generated_tanims_by_id[target_element_id],
        state_dir=state_dir,
    )
    save_tanim_reviews_and_approvals(
        session.session_id,
        session.tanim_review_decisions_by_id,
        session.approved_tanims_by_id,
        state_dir=state_dir,
    )
    return {
        "decision": decision.model_dump(),
        "approved_tanim": approved_dict,
    }


def load_read_only_expert_tanim_for_comparison(
    patent_code: str,
    *,
    target_element_name: str | None = None,
    consolidated_xlsx_path: Path | str = DEFAULT_CONSOLIDATED_XLSX,
) -> list[dict[str, Any]]:
    """Mode B post-generation read-only expert Tanım lookup (NEVER passed to runtime prompts).

    Explicitly reports provenance and marks element mappings as ``verified_exact_name``
    or ``unverified`` — never assumes E01 maps to expert ref 1.
    """
    path = Path(consolidated_xlsx_path)
    if not path.is_file():
        return []
    code = patent_code.strip().upper()
    norm_target = normalize_turkish(target_element_name) if target_element_name else None

    try:
        sheet = read_xlsx_sheet(path, sheet_index=0)
    except Exception:
        return []

    matches: list[dict[str, Any]] = []
    for row_idx, row in enumerate(sheet.rows, start=2):
        fname = str(row.get("File Name") or "")
        if code.lower() not in fname.lower():
            continue
        exp_name = str(row.get("Unsur İsmi") or "").strip()
        exp_ref = str(row.get("Unsur Referansı") or "").strip()
        exp_tanim = str(row.get("Tanım") or "").strip()
        if not exp_tanim:
            continue
        if norm_target:
            exact = normalize_turkish(exp_name) == norm_target
            mapping_status = "verified_exact_name" if exact else "unverified"
        else:
            mapping_status = "unverified"
        matches.append(
            {
                "document_filename": path.name,
                "source_file_name": fname,
                "sheet_name": sheet.sheet_name,
                "excel_row": row_idx,
                "source_position": str(row.get("Konum") or ""),
                "expert_reference_number": exp_ref,
                "expert_element_name": exp_name,
                "expert_tanim": exp_tanim,
                "mapping_status": mapping_status,
            }
        )
    # Show verified_exact_name matches first
    matches.sort(key=lambda r: (0 if r["mapping_status"] == "verified_exact_name" else 1, r["excel_row"]))
    return matches
