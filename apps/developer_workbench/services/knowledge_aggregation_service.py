"""Orchestration, independent caching, trace & run persistence for Phase 4.1 Knowledge Aggregation."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
import uuid

from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.session_store import (
    DEFAULT_STATE_STORE_DIR,
    save_knowledge_review_annotations,
    save_target_knowledge_packet,
)
from apps.developer_workbench.services.trace_recorder import (
    ExecutionTraceRecorder,
    TracingChatModelWrapper,
    sanitize_mapping,
)
from apps.developer_workbench.state.session_state import WorkbenchSession
from packages.agents.knowledge_aggregation import (
    KnowledgeAggregationConfig,
    StructuredOutputIncompatibleError,
    build_packet_dependency_snapshot,
    run_knowledge_aggregation,
)
from packages.domain.knowledge import (
    KNOWLEDGE_PACKET_SCHEMA_VERSION,
    ElementKnowledgePacket,
    KnowledgeReviewAnnotation,
)
from packages.domain.retrieval import (
    TargetKnowledgeAggregationInput,
    assemble_knowledge_aggregation_input,
)
from packages.graphs.unsur_workflow import AgentEventCallback
from packages.models.llms.base import LLMConfig, create_chat_model, load_llm_config
from packages.prompts.knowledge_aggregation import compute_knowledge_prompt_sha256

KNOWLEDGE_CACHE_STAGE = "knowledge_aggregation_packet_v1"
DEFAULT_KA_RUNS_DIR = Path("evaluations/developer_workbench/knowledge_aggregation_runs")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _short_hash(payload: Any) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def resolve_ka_llm(
    config: KnowledgeAggregationConfig,
    *,
    llm: Any | None = None,
    env_file: Path | str = ".env",
) -> tuple[Any, str, str]:
    """Instantiate provider-independent LLM independently of Unsur Extraction config."""
    if llm is not None:
        cfg = getattr(llm, "config", None)
        prov = config.provider or (getattr(cfg, "provider", "") if cfg else "custom")
        mod = config.model or (getattr(cfg, "model", "") if cfg else "custom_llm")
        return llm, str(prov), str(mod)

    base_cfg = load_llm_config(env_file=env_file)
    provider = (config.provider or base_cfg.provider or "").strip().lower()
    model = (config.model or base_cfg.model or "").strip()
    if not provider:
        raise ValueError("Knowledge Aggregation provider is not configured (set LLM_PROVIDER or pick in UI).")
    if not model:
        raise ValueError("Knowledge Aggregation model is not configured (set LLM_MODEL or enter in UI).")

    use_responses = False if provider == "openrouter" else base_cfg.use_responses_api
    base_url = (
        base_cfg.base_url
        if (base_cfg.provider or "").strip().lower() == provider
        else None
    )
    llm_cfg = LLMConfig(
        provider=provider,
        model=model,
        reasoning_effort=config.reasoning_effort,
        base_url=base_url,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        timeout_seconds=config.timeout_seconds,
        max_retries=config.max_retries,
        store=False,
        use_responses_api=use_responses,
    )
    return create_chat_model(llm_cfg), provider, model


def build_ka_cache_payload(
    ka_input: TargetKnowledgeAggregationInput,
    config: KnowledgeAggregationConfig,
    *,
    prompt_sha256: str,
) -> dict[str, Any]:
    """Build exact per-target cache identity independent of retrieval embeddings/URLs."""
    dep = build_packet_dependency_snapshot(ka_input, config, prompt_sha256=prompt_sha256)
    return {
        "schema_version": KNOWLEDGE_PACKET_SCHEMA_VERSION,
        "aggregation_strategy": (
            "historical_knowledge_aggregation"
            if ka_input.selected_historical_definitions
            else "invention_only_control"
        ),
        "dependencies": dep,
        "provider": config.provider,
        "model": config.model,
        "generation": {
            "max_tokens": config.max_tokens,
            "reasoning_effort": config.reasoning_effort,
            "temperature": config.temperature,
            "max_historical_references": config.max_historical_references,
            "max_input_tokens": config.max_input_tokens,
            "context_preparation_strategy": config.context_preparation_strategy,
        },
    }


def _persist_ka_run_artifact(
    *,
    runs_dir: Path,
    packet: ElementKnowledgePacket,
    ka_input: TargetKnowledgeAggregationInput,
    cache_payload: Mapping[str, Any],
    trace_events: Sequence[dict[str, Any]],
) -> Path:
    """Write immutable collision-safe run artifacts (no secrets)."""
    run_folder = runs_dir / packet.packet_run_id / packet.target_element_id
    manifest = {
        "saved_at": _utc_now_iso(),
        "packet_run_id": packet.packet_run_id,
        "invention_scope_id": packet.invention_scope_id,
        "target_element_id": packet.target_element_id,
        "target_element_name": packet.target_element_name,
        "aggregation_strategy": packet.aggregation_strategy,
        "input_fingerprints": sanitize_mapping(cache_payload),
        "prompt_version": packet.execution_metadata.get("prompt_version"),
        "prompt_sha256": packet.execution_metadata.get("prompt_sha256"),
        "output_schema_version": packet.schema_version,
        "cache_hit": packet.cache_hit,
        "cache_key": packet.cache_key,
    }
    _write_json_atomic(run_folder / "manifest.json", manifest)
    _write_json_atomic(
        run_folder / "selected_historical_evidence.json",
        [s.model_dump() for s in ka_input.selected_historical_definitions],
    )
    _write_json_atomic(run_folder / "knowledge_packet.json", packet.model_dump())
    if packet.validation_report is not None:
        _write_json_atomic(run_folder / "validation_report.json", packet.validation_report.model_dump())
    _write_json_atomic(run_folder / "trace_events.json", list(trace_events))
    return run_folder


def _build_ka_input_for_target(
    session: WorkbenchSession,
    target_id: str,
) -> TargetKnowledgeAggregationInput:
    if not session.invention_analysis:
        raise ValueError("Invention Analysis (Stage 2) is required before Knowledge Aggregation.")
    if not session.intake_bundle or not session.intake_bundle.get("source_documents"):
        raise ValueError("Permitted source documents (Stage 1) are required before Knowledge Aggregation.")
    excl = sorted(int(x) for x in ((session.leakage_resolution or {}).get("excluded_db_patent_ids") or []))
    stage6_ranking = (session.patent_retrieval_result or {}).get("final_ranking") or []
    ret_rec = session.element_retrieval_results_by_id.get(target_id)
    sels = session.selected_historical_definitions_by_id.get(target_id, [])

    return assemble_knowledge_aggregation_input(
        invention_scope_id=session.session_id,
        target_element_id=target_id,
        invention_analysis=session.invention_analysis,
        source_documents=session.intake_bundle["source_documents"],
        all_approved_elements=session.approved_elements,
        selected_historical_definitions=sels,
        target_retrieval_record=ret_rec,
        shared_patent_retrieval_context=session.selected_patents_meta or stage6_ranking[:5],
        excluded_patent_ids=excl,
        source_patent_code=session.source_patent_code,
        invention_title=session.invention_title,
        retrieval_input_provenance=session.retrieval_input_provenance,
    )


def run_knowledge_aggregation_stage(
    session: WorkbenchSession,
    *,
    target_ids: Sequence[str],
    config: KnowledgeAggregationConfig,
    cache: WorkbenchCacheStore,
    recorder: ExecutionTraceRecorder,
    llm: Any | None = None,
    force_recompute: bool = False,
    runs_dir: Path | str = DEFAULT_KA_RUNS_DIR,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
    on_agent_event: AgentEventCallback | None = None,
    on_packet_complete: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute independent per-Unsur Knowledge Aggregation with cache, persistence & fault isolation."""
    if not target_ids:
        raise ValueError("Select at least one target Unsur for Knowledge Aggregation.")

    custom_prompts = config.resolved_custom_prompts()
    prompt_sha = compute_knowledge_prompt_sha256(config.prompt_version, custom_prompts=custom_prompts)
    resolved_llm: Any | None = None
    eff_provider = config.provider
    eff_model = config.model

    packets_out: dict[str, dict[str, Any]] = {}
    completed = 0
    failed = 0
    cache_hits = 0

    for tid in target_ids:
        try:
            ka_input = _build_ka_input_for_target(session, tid)
        except Exception as prep_err:
            failed += 1
            err_msg = f"{type(prep_err).__name__}: {prep_err}"
            fail_pkt = ElementKnowledgePacket(
                packet_run_id=f"ka-err-{uuid.uuid4().hex[:8]}",
                invention_scope_id=session.session_id,
                target_element_id=tid,
                target_element_name=tid,
                execution_status="failed",
                readiness_state="stale_input" if "stale" in err_msg.lower() else "missing_input",
                error_message=err_msg,
                execution_metadata={"provider": eff_provider, "model": eff_model, "prompt_version": config.prompt_version},
            )
            pkt_dict = fail_pkt.model_dump()
            packets_out[tid] = pkt_dict
            recorder.record(
                stage_name="knowledge_aggregation",
                operation_status="failed",
                service_or_agent="run_knowledge_aggregation_stage",
                symbol_obj=run_knowledge_aggregation_stage,
                outputs_summary={"target_element_id": tid, "error": err_msg},
            )
            continue

        if not ka_input.selected_historical_definitions and not config.allow_invention_only_control:
            failed += 1
            err_msg = (
                f"Target {tid} has no selected historical Tanım definitions. "
                "Select definitions in Stage 9 or enable allow_invention_only_control."
            )
            fail_pkt = ElementKnowledgePacket(
                packet_run_id=f"ka-miss-{uuid.uuid4().hex[:8]}",
                invention_scope_id=session.session_id,
                target_element_id=tid,
                target_element_name=ka_input.target_element.canonical_name,
                execution_status="failed",
                readiness_state="missing_input",
                error_message=err_msg,
                execution_metadata={"provider": eff_provider, "model": eff_model, "prompt_version": config.prompt_version},
            )
            packets_out[tid] = fail_pkt.model_dump()
            continue

        cache_payload = build_ka_cache_payload(ka_input, config, prompt_sha256=prompt_sha)

        # 1. Check independent per-target cache
        if not force_recompute:
            hit = cache.check_stage(KNOWLEDGE_CACHE_STAGE, cache_payload)
            if hit.status == "HIT" and isinstance(hit.payload, dict):
                try:
                    cached_pkt = ElementKnowledgePacket.model_validate(hit.payload)
                except Exception:
                    cached_pkt = None
                if (
                    cached_pkt is not None
                    and cached_pkt.target_element_id == tid
                    and cached_pkt.execution_status == "completed"
                ):
                    replayed = cached_pkt.model_copy(
                        update={
                            "cache_hit": True,
                            "cache_key": hit.cache_key,
                            "cache_saved_at": hit.original_timestamp,
                            "is_stale": False,
                            "stale_reasons": [],
                        }
                    )
                    replayed_dict = replayed.model_dump()
                    packets_out[tid] = replayed_dict
                    completed += 1
                    cache_hits += 1
                    recorder.record(
                        stage_name="knowledge_aggregation",
                        operation_status="cached",
                        service_or_agent="run_knowledge_aggregation",
                        symbol_obj=run_knowledge_aggregation,
                        model=cached_pkt.execution_metadata.get("model"),
                        cache_hit=True,
                        outputs_summary={
                            "target_element_id": tid,
                            "readiness_state": replayed.readiness_state,
                            "cache_key": hit.cache_key,
                        },
                    )
                    if on_packet_complete is not None:
                        on_packet_complete(tid, replayed_dict)
                    continue

        # 2. Live/mocked execution (lazy LLM resolution so pure cache hits require zero keys!)
        try:
            if resolved_llm is None:
                resolved_llm, eff_provider, eff_model = resolve_ka_llm(config, llm=llm)
                eff_cfg = KnowledgeAggregationConfig(
                    **{**config.__dict__, "provider": eff_provider, "model": eff_model}
                )
            else:
                eff_cfg = KnowledgeAggregationConfig(
                    **{**config.__dict__, "provider": eff_provider, "model": eff_model}
                )
            wrapped = TracingChatModelWrapper(
                resolved_llm,
                recorder,
                active_stage="knowledge_aggregation",
                model_label=eff_model,
            )
            trace_before = len(recorder.events)
            pkt = run_knowledge_aggregation(
                ka_input,
                wrapped,
                config=eff_cfg,
                on_agent_event=on_agent_event,
            )
            if pkt.execution_status == "completed" and pkt.validation_report and pkt.validation_report.is_valid:
                ckey = cache.save_stage(KNOWLEDGE_CACHE_STAGE, cache_payload, pkt.model_dump())
                pkt = pkt.model_copy(update={"cache_key": ckey, "cache_saved_at": _utc_now_iso()})
                completed += 1
            else:
                failed += 1

            pkt_dict = pkt.model_dump()
            packets_out[tid] = pkt_dict
            save_target_knowledge_packet(session.session_id, tid, pkt_dict, state_dir=state_dir)
            _persist_ka_run_artifact(
                runs_dir=Path(runs_dir),
                packet=pkt,
                ka_input=ka_input,
                cache_payload=cache_payload,
                trace_events=[e.to_dict() for e in recorder.events[trace_before:]],
            )
            if on_packet_complete is not None:
                on_packet_complete(tid, pkt_dict)
        except StructuredOutputIncompatibleError:
            raise
        except Exception as exc:
            failed += 1
            err_msg = f"{type(exc).__name__}: {exc}"
            fail_pkt = ElementKnowledgePacket(
                packet_run_id=f"ka-fail-{uuid.uuid4().hex[:8]}",
                invention_scope_id=session.session_id,
                target_element_id=tid,
                target_element_name=ka_input.target_element.canonical_name,
                execution_status="failed",
                readiness_state="execution_failed",
                error_message=err_msg,
                execution_metadata={"provider": eff_provider, "model": eff_model, "prompt_version": config.prompt_version},
            )
            fail_dict = fail_pkt.model_dump()
            packets_out[tid] = fail_dict
            save_target_knowledge_packet(session.session_id, tid, fail_dict, state_dir=state_dir)
            recorder.record(
                stage_name="knowledge_aggregation",
                operation_status="failed",
                service_or_agent="run_knowledge_aggregation",
                symbol_obj=run_knowledge_aggregation,
                outputs_summary={"target_element_id": tid, "error": err_msg},
            )

    return {
        "packets_by_id": packets_out,
        "summary_counts": {
            "total": len(target_ids),
            "completed": completed,
            "failed": failed,
            "cache_hits": cache_hits,
        },
    }


def add_knowledge_review_annotation(
    session: WorkbenchSession,
    *,
    target_element_id: str,
    packet_run_id: str,
    decision: str,
    issue_flags: Sequence[str] = (),
    notes: str = "",
    reviewer_role: str = "developer",
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> dict[str, Any]:
    """Persist a human review annotation separately without mutating the original packet."""
    ann = KnowledgeReviewAnnotation(
        review_id=f"krev-{uuid.uuid4().hex[:8]}",
        invention_scope_id=session.session_id,
        target_element_id=target_element_id,
        packet_run_id=packet_run_id,
        decision=decision,  # type: ignore[arg-type]
        issue_flags=[str(f).strip() for f in issue_flags if str(f).strip()],
        notes=notes.strip(),
        reviewer_role=reviewer_role,  # type: ignore[arg-type]
    ).model_dump()
    session.knowledge_review_annotations_by_id.setdefault(target_element_id, []).append(ann)
    save_knowledge_review_annotations(
        session.session_id,
        session.knowledge_review_annotations_by_id,
        state_dir=state_dir,
    )
    return ann
