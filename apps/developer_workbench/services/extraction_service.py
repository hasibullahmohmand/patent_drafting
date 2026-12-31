"""Extraction, LangGraph HITL execution, Phase 2 replay, and expert comparison service."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence
import uuid

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from apps.developer_workbench.services.cache_store import CacheLookupResult, WorkbenchCacheStore
from apps.developer_workbench.services.trace_recorder import (
    ExecutionTraceRecorder,
    TracingChatModelWrapper,
    _utc_now_iso,
)
from packages.agents.element_suggestions import run_element_suggestions
from packages.agents.invention_analysis import run_invention_analysis
from packages.domain.unsur import (
    ElementReviewDecision,
    ExtractedElement,
    InventionAnalysisResult,
    SourceDocument,
    UnsurExtractionResult,
)
from packages.evaluation.unsur_cases import ExpertReference
from packages.evaluation.unsur_comparison import compare_elements
from packages.graphs.unsur_workflow import (
    AgentEventCallback,
    INVENTION_ANALYSIS_AGENT_NAME,
    UNSUR_SUGGESTIONS_AGENT_NAME,
    _document_intake,
    _emit_agent_event,
    build_unsur_workflow,
)
from packages.models.llms.base import LLMConfig, create_chat_model, load_llm_config
from packages.prompts.unsur_extraction import (
    DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION,
    build_unsur_extraction_messages,
    load_unsur_extraction_prompt,
)
from packages.rag.retrieval import extract_approved_element_names


def compute_prompt_sha256(version: str) -> str:
    spec = load_unsur_extraction_prompt(version)
    return hashlib.sha256(spec.system_prompt.encode("utf-8")).hexdigest()


def build_extraction_cache_payload(
    *,
    stage: str,
    documents: Sequence[SourceDocument],
    prompt_version: str,
    model: str,
    reasoning_effort: str | None,
    include_images: bool,
    include_search_report: bool,
    review_feedback: str | None = None,
) -> dict[str, Any]:
    doc_hashes = {
        d.document_id: hashlib.sha256(d.text.encode("utf-8")).hexdigest()
        for d in documents
    }
    img_hashes: dict[str, str] = {}
    if include_images:
        for d in documents:
            for img in d.images:
                p = Path(img.local_path)
                if p.is_file():
                    img_hashes[img.image_id] = hashlib.sha256(p.read_bytes()).hexdigest()
                else:
                    img_hashes[img.image_id] = f"missing:{img.local_path}"
    return {
        "stage": stage,
        "source_content_hashes": doc_hashes,
        "image_content_hashes": img_hashes,
        "prompt_version": prompt_version,
        "prompt_sha256": compute_prompt_sha256(prompt_version),
        "model": model,
        "reasoning_effort": reasoning_effort or "default",
        "include_images": bool(include_images),
        "include_search_report": bool(include_search_report),
        "review_feedback": (review_feedback or "").strip(),
    }


def filter_documents_for_extraction(
    raw_documents: Sequence[Mapping[str, Any] | SourceDocument],
    *,
    selected_document_ids: Sequence[str] | None = None,
    include_images: bool = True,
    include_search_report: bool = True,
) -> list[SourceDocument]:
    """Validate and filter model-visible source documents (never alters source state)."""
    docs: list[SourceDocument] = []
    allowed_set = set(selected_document_ids) if selected_document_ids is not None else None
    for raw in raw_documents:
        doc = raw if isinstance(raw, SourceDocument) else SourceDocument.model_validate(raw)
        if allowed_set is not None and doc.document_id not in allowed_set:
            continue
        if not include_search_report and doc.document_type == "search_report":
            continue
        if not include_images and doc.images:
            doc = doc.model_copy(update={"images": []})
        docs.append(doc)
    if not docs:
        raise ValueError("No valid source documents remain after applying selection filters.")
    return docs


def normalize_documents_via_graph_node(
    documents: Sequence[SourceDocument],
    *,
    recorder: ExecutionTraceRecorder | None = None,
) -> list[SourceDocument]:
    """Reuse the actual LangGraph ``_document_intake`` node for normalization."""
    t0 = time.perf_counter()
    started = _utc_now_iso()
    raw_state = {"source_documents": [d.model_dump() for d in documents]}
    out = _document_intake(raw_state)
    normalized = [SourceDocument.model_validate(x) for x in out["normalized_documents"]]
    if recorder is not None:
        recorder.record(
            stage_name="document_intake",
            operation_status="executed",
            service_or_agent="_document_intake",
            symbol_obj=_document_intake,
            langgraph_node="document_intake",
            inputs_summary={"document_count": len(documents), "document_ids": [d.document_id for d in documents]},
            outputs_summary={"normalized_count": len(normalized)},
            started_at=started,
            ended_at=_utc_now_iso(),
            latency_seconds=time.perf_counter() - t0,
        )
    return normalized


def _resolve_llm(
    llm: Any | None,
    *,
    model: str | None = None,
    reasoning_effort: str | None = None,
    env_file: Path | str = ".env",
) -> tuple[Any, str, str | None]:
    if llm is not None:
        cfg = getattr(llm, "config", None)
        eff_model = model or (getattr(cfg, "model", None) if cfg else "custom_llm")
        eff_reason = reasoning_effort or (getattr(cfg, "reasoning_effort", None) if cfg else None)
        return llm, str(eff_model), eff_reason
    base_cfg = load_llm_config(env_file=env_file)
    overrides = LLMConfig(
        provider=base_cfg.provider or "openai",
        model=model or base_cfg.model,
        reasoning_effort=reasoning_effort or base_cfg.reasoning_effort,
        base_url=base_cfg.base_url,
        temperature=base_cfg.temperature,
        max_tokens=base_cfg.max_tokens,
        timeout_seconds=base_cfg.timeout_seconds,
        max_retries=base_cfg.max_retries,
        store=base_cfg.store,
        use_responses_api=base_cfg.use_responses_api,
    )
    created = create_chat_model(overrides)
    return created, overrides.model, overrides.reasoning_effort


def check_extraction_cache(
    cache: WorkbenchCacheStore,
    *,
    stage: str,
    documents: Sequence[SourceDocument],
    prompt_version: str,
    model: str,
    reasoning_effort: str | None,
    include_images: bool,
    include_search_report: bool,
    review_feedback: str | None = None,
) -> CacheLookupResult:
    payload = build_extraction_cache_payload(
        stage=stage,
        documents=documents,
        prompt_version=prompt_version,
        model=model,
        reasoning_effort=reasoning_effort,
        include_images=include_images,
        include_search_report=include_search_report,
        review_feedback=review_feedback,
    )
    return cache.check_stage(stage, payload)


def run_invention_analysis_stage(
    documents: Sequence[SourceDocument],
    *,
    cache: WorkbenchCacheStore,
    recorder: ExecutionTraceRecorder,
    llm: Any | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
    prompt_version: str = DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION,
    include_images: bool = True,
    include_search_report: bool = True,
    force_recompute: bool = False,
    on_agent_event: AgentEventCallback | None = None,
) -> dict[str, Any]:
    """Run Stage 2 Invention Analysis using actual agent + cache + trace."""
    normalized = normalize_documents_via_graph_node(documents, recorder=recorder)
    env_cfg = load_llm_config() if llm is None else getattr(llm, "config", None)
    eff_model = model or (getattr(env_cfg, "model", None) if env_cfg else "custom_llm") or "unset"
    eff_reason = reasoning_effort or (getattr(env_cfg, "reasoning_effort", None) if env_cfg else None)

    cache_payload = build_extraction_cache_payload(
        stage="invention_analysis",
        documents=normalized,
        prompt_version=prompt_version,
        model=eff_model,
        reasoning_effort=eff_reason,
        include_images=include_images,
        include_search_report=include_search_report,
    )
    if not force_recompute:
        hit = cache.check_stage("invention_analysis", cache_payload)
        if hit.status == "HIT" and isinstance(hit.payload, dict):
            recorder.record(
                stage_name="invention_analysis",
                operation_status="cached",
                service_or_agent="run_invention_analysis",
                symbol_obj=run_invention_analysis,
                langgraph_node="invention_analysis",
                model=eff_model,
                cache_hit=True,
                config_snapshot={"saved_at": hit.original_timestamp, "cache_key": hit.cache_key},
                outputs_summary=hit.payload.get("result") or {},
            )
            return {
                "result": hit.payload["result"],
                "metadata": {**dict(hit.payload.get("metadata") or {}), "cache_hit": True, "saved_at": hit.original_timestamp},
                "cache_key": hit.cache_key,
            }

    real_llm, resolved_model, resolved_reason = _resolve_llm(
        llm, model=model, reasoning_effort=reasoning_effort
    )
    wrapped = TracingChatModelWrapper(
        real_llm,
        recorder,
        active_stage="invention_analysis",
        model_label=resolved_model,
    )
    recs_before = len(getattr(real_llm, "call_records", []))
    _emit_agent_event(
        on_agent_event,
        status="started",
        agent_name=INVENTION_ANALYSIS_AGENT_NAME,
        node_name="invention_analysis",
    )
    t0 = time.perf_counter()
    try:
        res = run_invention_analysis(normalized, wrapped)
    except Exception as exc:
        _emit_agent_event(
            on_agent_event,
            status="failed",
            agent_name=INVENTION_ANALYSIS_AGENT_NAME,
            node_name="invention_analysis",
            latency_seconds=time.perf_counter() - t0,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    elapsed = time.perf_counter() - t0
    _emit_agent_event(
        on_agent_event,
        status="completed",
        agent_name=INVENTION_ANALYSIS_AGENT_NAME,
        node_name="invention_analysis",
        latency_seconds=elapsed,
    )
    new_recs = [r.to_dict() for r in getattr(real_llm, "call_records", [])[recs_before:]]

    bundle = {
        "result": res.model_dump(),
        "metadata": {
            "model": resolved_model,
            "reasoning_effort": resolved_reason,
            "latency_seconds": round(elapsed, 4),
            "call_records": new_recs,
            "cache_hit": False,
        },
    }
    cache_key = cache.save_stage("invention_analysis", cache_payload, bundle)
    return {**bundle, "cache_key": cache_key}


def run_unsur_extraction_stage(
    documents: Sequence[SourceDocument],
    *,
    cache: WorkbenchCacheStore,
    recorder: ExecutionTraceRecorder,
    invention_analysis: dict[str, Any] | None = None,
    llm: Any | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
    prompt_version: str = DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION,
    include_images: bool = True,
    include_search_report: bool = True,
    review_feedback: str | None = None,
    use_full_langgraph: bool = False,
    force_recompute: bool = False,
    on_agent_event: AgentEventCallback | None = None,
) -> dict[str, Any]:
    """Run Stage 3 Unsur Extraction via ``run_element_suggestions`` or full HITL StateGraph."""
    normalized = normalize_documents_via_graph_node(documents, recorder=recorder)
    env_cfg = load_llm_config() if llm is None else getattr(llm, "config", None)
    eff_model = model or (getattr(env_cfg, "model", None) if env_cfg else "custom_llm") or "unset"
    eff_reason = reasoning_effort or (getattr(env_cfg, "reasoning_effort", None) if env_cfg else None)

    stage_name = "unsur_workflow_hitl" if use_full_langgraph else "unsur_extraction"
    cache_payload = build_extraction_cache_payload(
        stage=stage_name,
        documents=normalized,
        prompt_version=prompt_version,
        model=eff_model,
        reasoning_effort=eff_reason,
        include_images=include_images,
        include_search_report=include_search_report,
        review_feedback=review_feedback,
    )
    if not force_recompute:
        hit = cache.check_stage(stage_name, cache_payload)
        if hit.status == "HIT" and isinstance(hit.payload, dict):
            recorder.record(
                stage_name="unsur_extraction",
                operation_status="cached",
                service_or_agent="build_unsur_workflow" if use_full_langgraph else "run_element_suggestions",
                symbol_obj=build_unsur_workflow if use_full_langgraph else run_element_suggestions,
                langgraph_node="suggest_elements",
                model=eff_model,
                cache_hit=True,
                config_snapshot={"saved_at": hit.original_timestamp, "cache_key": hit.cache_key, "prompt_version": prompt_version},
                outputs_summary={"element_count": len((hit.payload.get("extraction") or {}).get("elements") or [])},
            )
            return {
                **hit.payload,
                "cache_key": hit.cache_key,
                "metadata": {**dict(hit.payload.get("metadata") or {}), "cache_hit": True, "saved_at": hit.original_timestamp},
            }

    real_llm, resolved_model, resolved_reason = _resolve_llm(
        llm, model=model, reasoning_effort=reasoning_effort
    )
    wrapped = TracingChatModelWrapper(
        real_llm,
        recorder,
        active_stage="unsur_extraction",
        model_label=resolved_model,
    )
    recs_before = len(getattr(real_llm, "call_records", []))
    t0 = time.perf_counter()
    thread_id: str | None = None
    analysis_out = invention_analysis

    if use_full_langgraph:
        checkpointer = InMemorySaver()
        graph = build_unsur_workflow(
            wrapped,
            prompt_version=prompt_version,
            checkpointer=checkpointer,
            on_agent_event=on_agent_event,
        )
        thread_id = f"wb-{uuid.uuid4().hex[:10]}"
        paused_state = graph.invoke(
            {
                "project_id": thread_id,
                "source_documents": [d.model_dump() for d in normalized],
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        if "__interrupt__" in paused_state:
            recorder.record(
                stage_name="hitl_review",
                operation_status="executed",
                service_or_agent="review_elements_node",
                symbol_obj=build_unsur_workflow,
                langgraph_node="review_elements",
                outputs_summary={"status": "paused_at_interrupt", "thread_id": thread_id},
            )
        analysis_out = paused_state.get("invention_analysis")
        extraction = UnsurExtractionResult.model_validate(paused_state.get("suggested_elements") or {})
        used_version = str(paused_state.get("prompt_version") or prompt_version)
    else:
        parsed_analysis = (
            InventionAnalysisResult.model_validate(invention_analysis)
            if invention_analysis
            else None
        )
        _emit_agent_event(
            on_agent_event,
            status="started",
            agent_name=UNSUR_SUGGESTIONS_AGENT_NAME,
            node_name="suggest_elements",
        )
        agent_t0 = time.perf_counter()
        try:
            used_version, extraction = run_element_suggestions(
                normalized,
                wrapped,
                invention_analysis=parsed_analysis,
                review_feedback=review_feedback,
                prompt_version=prompt_version,
            )
        except Exception as exc:
            _emit_agent_event(
                on_agent_event,
                status="failed",
                agent_name=UNSUR_SUGGESTIONS_AGENT_NAME,
                node_name="suggest_elements",
                latency_seconds=time.perf_counter() - agent_t0,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        _emit_agent_event(
            on_agent_event,
            status="completed",
            agent_name=UNSUR_SUGGESTIONS_AGENT_NAME,
            node_name="suggest_elements",
            latency_seconds=time.perf_counter() - agent_t0,
        )

    elapsed = time.perf_counter() - t0
    new_recs = [r.to_dict() for r in getattr(real_llm, "call_records", [])[recs_before:]]

    bundle = {
        "prompt_version": used_version,
        "prompt_sha256": compute_prompt_sha256(used_version),
        "invention_analysis": analysis_out,
        "extraction": extraction.model_dump(),
        "normalized_documents": [d.model_dump() for d in normalized],
        "thread_id": thread_id,
        "metadata": {
            "model": resolved_model,
            "reasoning_effort": resolved_reason,
            "prompt_version": used_version,
            "include_images": include_images,
            "include_search_report": include_search_report,
            "latency_seconds": round(elapsed, 4),
            "call_records": new_recs,
            "cache_hit": False,
            "total_input_tokens": sum(int(r["input_tokens"]) for r in new_recs if r.get("input_tokens") is not None) if any(r.get("input_tokens") is not None for r in new_recs) else None,
            "total_output_tokens": sum(int(r["output_tokens"]) for r in new_recs if r.get("output_tokens") is not None) if any(r.get("output_tokens") is not None for r in new_recs) else None,
            "total_estimated_cost_usd": round(sum(float(r["estimated_cost_usd"]) for r in new_recs if r.get("estimated_cost_usd") is not None), 6) if any(r.get("estimated_cost_usd") is not None for r in new_recs) else None,
        },
    }
    cache_key = cache.save_stage(stage_name, cache_payload, bundle)
    return {**bundle, "cache_key": cache_key}


def apply_hitl_approval(
    *,
    action: str,
    original_elements: Sequence[Mapping[str, Any]],
    edited_elements: Sequence[Mapping[str, Any]] | None = None,
    feedback: str | None = None,
    recorder: ExecutionTraceRecorder | None = None,
) -> dict[str, Any]:
    """Validate and enforce the Phase 2 HITL review boundary preserving original AI output."""
    if action == "approve":
        raw_list = edited_elements if edited_elements is not None else original_elements
        validated = [ExtractedElement.model_validate(e) for e in raw_list]
        decision = ElementReviewDecision(
            action="approve",
            feedback=feedback,
            approved_elements=validated,
        )
        state = {
            "review_status": "approved",
            "review_feedback": decision.feedback,
            "approved_elements": [e.model_dump() for e in (decision.approved_elements or ())],
        }
        # Verify strict compatibility with Phase 3.1 HITL boundary helper.
        names = extract_approved_element_names(state)
        result = {**state, "approved_names": names}
    elif action == "revise":
        decision = ElementReviewDecision(action="revise", feedback=feedback)
        result = {
            "review_status": "revise_requested",
            "review_feedback": decision.feedback,
            "approved_elements": [],
            "approved_names": [],
        }
    else:
        decision = ElementReviewDecision(action="cancel", feedback=feedback)
        result = {
            "review_status": "cancelled",
            "review_feedback": decision.feedback,
            "approved_elements": [],
            "approved_names": [],
        }

    if recorder is not None:
        recorder.record(
            stage_name="hitl_review",
            operation_status="executed",
            service_or_agent="apply_hitl_approval",
            symbol_obj=extract_approved_element_names,
            langgraph_node="review_elements",
            inputs_summary={"action": action, "feedback": feedback or ""},
            outputs_summary={
                "review_status": result["review_status"],
                "approved_count": len(result["approved_elements"]),
            },
        )
    return result


def list_saved_phase2_runs(
    patent_code: str,
    *,
    evals_root: Path | str = Path("evaluations/unsur_extraction"),
) -> list[dict[str, Any]]:
    """Discover saved Phase 2.2–2.6 outputs for offline replay (zero LLM calls)."""
    base = Path(evals_root)
    code = patent_code.strip().upper()
    if not base.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for pdir in sorted(base.rglob(code)):
        if not pdir.is_dir() or not (pdir / "ai_elements.json").is_file():
            continue
        run_dir = pdir.parent
        meta_path = run_dir / "run_metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        found.append(
            {
                "label": f"{run_dir.parent.name}/{run_dir.name} ({code})",
                "patent_dir": str(pdir).replace("\\", "/"),
                "run_dir": str(run_dir).replace("\\", "/"),
                "prompt_version": meta.get("prompt_version"),
                "model": meta.get("requested_model") or meta.get("model"),
                "modality": meta.get("modality"),
                "include_search_report": meta.get("include_search_report"),
            }
        )
    return found


def load_saved_phase2_run(
    patent_dir: Path | str,
    *,
    recorder: ExecutionTraceRecorder | None = None,
) -> dict[str, Any]:
    """Load a saved Phase 2 run directory offline without invoking any LLM."""
    pdir = Path(patent_dir)
    analysis = (
        json.loads((pdir / "invention_analysis.json").read_text(encoding="utf-8"))
        if (pdir / "invention_analysis.json").is_file()
        else None
    )
    ai_elements = json.loads((pdir / "ai_elements.json").read_text(encoding="utf-8"))
    comparison = (
        json.loads((pdir / "comparison.json").read_text(encoding="utf-8"))
        if (pdir / "comparison.json").is_file()
        else None
    )
    meta_path = pdir.parent / "run_metadata.json"
    run_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    if recorder is not None:
        recorder.record(
            stage_name="unsur_extraction",
            operation_status="cached",
            service_or_agent="load_saved_phase2_run",
            file_path=str(pdir).replace("\\", "/"),
            symbol_name="load_saved_phase2_run",
            cache_hit=True,
            model=run_meta.get("requested_model") or run_meta.get("model"),
            config_snapshot=run_meta,
            outputs_summary={"element_count": len(ai_elements.get("elements") or [])},
        )
    return {
        "invention_analysis": analysis,
        "extraction": ai_elements,
        "comparison": comparison,
        "metadata": {
            **run_meta,
            "loaded_from": str(pdir).replace("\\", "/"),
            "cache_hit": True,
            "source_type": "saved_phase2_artifact",
        },
    }


def load_semantic_adjudication_for_case(
    patent_code: str,
    *,
    search_paths: Sequence[Path | str] = (
        "evaluations/unsur_extraction/phase_2_6/semantic_review/semantic_adjudication.json",
        "data/evaluation/prepared/semantic_adjudication_multimodal_v2.json",
        "data/evaluation/prepared/semantic_adjudication_heldout_v2.json",
        "data/evaluation/prepared/semantic_adjudication_multimodal_v1.json",
        "data/evaluation/prepared/semantic_adjudication_v1.json",
    ),
) -> dict[str, Any] | None:
    """Load the richest existing semantic adjudication manifest covering ``patent_code``."""
    code = patent_code.strip().upper()
    for raw_path in search_paths:
        p = Path(raw_path)
        if not p.is_file():
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        patents = doc.get("patents") or {}
        if code in patents:
            return {
                "manifest_path": str(p).replace("\\", "/"),
                "schema_version": doc.get("schema_version"),
                "entry": patents[code],
                "is_human_confirmed": all(
                    r.get("human_review_status") == "approved"
                    for r in (patents[code].get("expert_rows") or [])
                ) and bool(patents[code].get("expert_rows")),
            }
    return None


def compute_expert_comparison(
    *,
    expert_reference: ExpertReference,
    extraction: dict[str, Any],
    documents: Sequence[SourceDocument],
    adjudication_overlay: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run deterministic Phase 2 exact comparison and summarize provisional semantic metrics."""
    parsed = UnsurExtractionResult.model_validate(extraction)
    comp = compare_elements(expert_reference, parsed, documents)
    result = comp.to_dict()

    # Attach provisional semantic summary (strictly distinct from human-confirmed!)
    sem_summary: dict[str, Any] | None = None
    if adjudication_overlay and adjudication_overlay.get("entry"):
        entry = adjudication_overlay["entry"]
        expert_rows = list(entry.get("expert_rows") or [])
        add_rows = list(entry.get("additional_ai_elements") or [])
        exp_n = len(expert_rows) or expert_reference.elements.__len__()
        ai_n = len(parsed.elements)
        sem_tp = sum(1 for r in expert_rows if r.get("strict_semantic_tp"))
        p = sem_tp / ai_n if ai_n else 0.0
        r = sem_tp / exp_n if exp_n else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
        partial = sum(1 for row in expert_rows if row.get("match_category") == "PARTIAL_MATCH")
        gran = sum(1 for row in expert_rows if row.get("match_category") == "GRANULARITY_DIFFERENCE")
        redundant = sum(1 for row in add_rows if row.get("match_category") == "ADDITIONAL_REDUNDANT_ELEMENT")
        supported_add = sum(1 for row in add_rows if row.get("match_category") == "ADDITIONAL_SUPPORTED_ELEMENT")
        sem_summary = {
            "manifest_path": adjudication_overlay.get("manifest_path"),
            "is_human_confirmed": bool(adjudication_overlay.get("is_human_confirmed")),
            "provisional_tp": sem_tp,
            "provisional_fp": max(0, ai_n - sem_tp),
            "provisional_fn": max(0, exp_n - sem_tp),
            "provisional_precision": round(p, 4),
            "provisional_recall": round(r, 4),
            "provisional_f1": round(f1, 4),
            "partial_matches": partial,
            "granularity_differences": gran,
            "additional_supported": supported_add,
            "additional_redundant": redundant,
            "expert_rows": expert_rows,
            "additional_ai_elements": add_rows,
        }
    result["semantic_adjudication_summary"] = sem_summary
    return result
