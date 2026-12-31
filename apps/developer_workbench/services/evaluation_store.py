"""Immutable extraction attempt history, semantic evaluation cache & Attempt A vs B comparison."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence
import uuid

from pydantic import BaseModel, ConfigDict, Field

from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.trace_recorder import ExecutionTraceRecorder, TracingChatModelWrapper
from packages.domain.unsur import SourceDocument, UnsurExtractionResult
from packages.evaluation.semantic_evaluator import (
    ALIGNMENT_ALGORITHM_VERSION,
    DEFAULT_CONSOLIDATED_XLSX,
    DEFAULT_EVAL_ROOT,
    METRIC_PROTOCOL_VERSION,
    SEMANTIC_EVAL_SCHEMA_VERSION,
    TAXONOMY_VERSION,
    GroundTruthReference,
    GroundTruthVersion,
    SemanticEvaluationResult,
    load_ground_truth_reference,
    run_deterministic_semantic_evaluation,
    run_llm_semantic_adjudication,
)
from packages.evaluation.unsur_comparison import compare_elements
from packages.models.llms.base import LLMConfig, create_chat_model, load_llm_config
from packages.prompts.unsur_extraction import load_unsur_extraction_prompt
from packages.prompts.unsur_semantic_evaluation import (
    DEFAULT_SEMANTIC_EVAL_PROMPT_VERSION,
    compute_unsur_semantic_eval_prompt_sha256,
)

DEFAULT_ATTEMPTS_DIR = Path("evaluations/developer_workbench/extraction_attempts")
DEFAULT_SEMANTIC_EVALS_DIR = Path("evaluations/developer_workbench/semantic_evaluations")
SEMANTIC_EVAL_CACHE_STAGE = "unsur_semantic_eval_v1"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_name(raw: str) -> str:
    return "".join(c if (c.isalnum() or c in "_-") else "_" for c in str(raw))


def _sha256(payload: Any) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _write_json_atomic(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


class ExtractionAttemptRecord(BaseModel):
    """Immutable snapshot of a single Unsur Extraction attempt (never overwrites prior attempts)."""

    model_config = ConfigDict(extra="allow")

    attempt_id: str
    session_id: str | None = None
    patent_code: str | None = None
    entry_mode: str = "completed_case"
    label: str = ""
    created_at: str = Field(default_factory=_utc_now_iso)

    raw_extraction: dict[str, Any]
    extraction_content_hash: str
    invention_analysis: dict[str, Any] | None = None
    source_documents_summary: list[dict[str, Any]] = Field(default_factory=list)
    source_context_hash: str = ""
    modalities_used: list[str] = Field(default_factory=list)
    include_images: bool = True
    include_search_report: bool = True

    extraction_provider: str | None = None
    extraction_model: str | None = None
    reasoning_effort: str | None = None
    extraction_prompt_version: str | None = None
    extraction_prompt_sha256: str | None = None
    source_type: str = "live_or_cached_workbench"

    latency_seconds: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: float | None = None

    exact_metrics_by_gt: dict[str, dict[str, Any]] = Field(default_factory=dict)

    # Strictly separate post-HITL approved list (NEVER replaces raw_extraction metrics!)
    post_hitl_approved_elements: list[dict[str, Any]] | None = None
    post_hitl_exact_metrics_by_gt: dict[str, dict[str, Any]] = Field(default_factory=dict)
    post_hitl_updated_at: str | None = None


def _summarize_source_docs(documents: Sequence[SourceDocument | Mapping[str, Any]]) -> tuple[list[dict[str, Any]], str, list[str]]:
    summaries: list[dict[str, Any]] = []
    modalities: set[str] = {"text"}
    for raw in documents:
        doc = raw if isinstance(raw, SourceDocument) else SourceDocument.model_validate(raw)
        img_ids = [img.image_id for img in doc.images]
        if img_ids:
            modalities.add("visual")
        summaries.append(
            {
                "document_id": doc.document_id,
                "document_type": doc.document_type,
                "file_name": (doc.metadata or {}).get("file_name") or doc.title or "",
                "text_sha256": hashlib.sha256(doc.text.encode("utf-8")).hexdigest()[:16],
                "image_count": len(img_ids),
                "image_ids": img_ids,
            }
        )
    return summaries, _sha256(summaries), sorted(modalities)


def save_extraction_attempt(
    *,
    raw_extraction: Mapping[str, Any],
    source_documents: Sequence[SourceDocument | Mapping[str, Any]],
    patent_code: str | None = None,
    session_id: str | None = None,
    entry_mode: str = "completed_case",
    invention_analysis: Mapping[str, Any] | None = None,
    extraction_metadata: Mapping[str, Any] | None = None,
    extraction_config: Mapping[str, Any] | None = None,
    label: str = "",
    attempt_id: str | None = None,
    attempts_dir: Path | str = DEFAULT_ATTEMPTS_DIR,
    eval_root: Path | str = DEFAULT_EVAL_ROOT,
    consolidated_xlsx: Path | str = DEFAULT_CONSOLIDATED_XLSX,
) -> ExtractionAttemptRecord:
    """Persist an immutable extraction attempt (always generates a unique attempt_id if omitted)."""
    meta = dict(extraction_metadata or {})
    cfg = dict(extraction_config or {})
    code = patent_code.strip().upper() if patent_code and patent_code.strip() else None
    aid = attempt_id or f"att-{code or 'NEW'}-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"

    parsed_ext = UnsurExtractionResult.model_validate(raw_extraction)
    ext_dict = parsed_ext.model_dump()
    ext_hash = _sha256(ext_dict)
    doc_sums, src_hash, modalities = _summarize_source_docs(source_documents)

    pver = str(cfg.get("prompt_version") or meta.get("prompt_version") or "").strip() or None
    prompt_sha: str | None = None
    if pver in {"v1", "v2"}:
        try:
            prompt_sha = hashlib.sha256(load_unsur_extraction_prompt(pver).system_prompt.encode("utf-8")).hexdigest()
        except Exception:
            prompt_sha = None

    exact_by_gt: dict[str, dict[str, Any]] = {}
    parsed_docs = [d if isinstance(d, SourceDocument) else SourceDocument.model_validate(d) for d in source_documents]
    if code and entry_mode == "completed_case":
        for ver in ("GT-B", "GT-A"):
            try:
                gt = load_ground_truth_reference(
                    code,
                    gt_version=ver,  # type: ignore[arg-type]
                    eval_root=eval_root,
                    consolidated_xlsx=consolidated_xlsx,
                )
                comp = compare_elements(gt.to_expert_reference(), parsed_ext, parsed_docs)
                exact_by_gt[ver] = comp.exact_metrics.to_dict()
            except Exception:
                continue

    rec = ExtractionAttemptRecord(
        attempt_id=aid,
        session_id=session_id,
        patent_code=code,
        entry_mode=entry_mode,
        label=label or f"{code or 'NEW'} · {cfg.get('model') or meta.get('requested_model') or 'model'} · {pver or '?'}",
        raw_extraction=ext_dict,
        extraction_content_hash=ext_hash,
        invention_analysis=dict(invention_analysis) if invention_analysis else None,
        source_documents_summary=doc_sums,
        source_context_hash=src_hash,
        modalities_used=modalities,
        include_images=bool(cfg.get("include_images", "visual" in modalities)),
        include_search_report=bool(cfg.get("include_search_report", any(s["document_type"] == "search_report" for s in doc_sums))),
        extraction_provider=str(cfg.get("provider") or meta.get("provider") or "") or None,
        extraction_model=str(cfg.get("model") or meta.get("requested_model") or meta.get("model") or "") or None,
        reasoning_effort=str(cfg.get("reasoning_effort") or meta.get("reasoning_effort") or "") or None,
        extraction_prompt_version=pver,
        extraction_prompt_sha256=prompt_sha,
        source_type=str(meta.get("source_type") or ("cached_replay" if meta.get("cache_hit") else "live_extraction")),
        latency_seconds=float(meta["latency_seconds"]) if meta.get("latency_seconds") is not None else None,
        input_tokens=int(meta["total_input_tokens"]) if meta.get("total_input_tokens") is not None else None,
        output_tokens=int(meta["total_output_tokens"]) if meta.get("total_output_tokens") is not None else None,
        estimated_cost_usd=float(meta["total_estimated_cost_usd"]) if meta.get("total_estimated_cost_usd") is not None else None,
        exact_metrics_by_gt=exact_by_gt,
    )
    folder = Path(attempts_dir) / _safe_name(code or "NEW_INVENTION")
    path = folder / f"{_safe_name(aid)}.json"
    # Guarantee immutability: never overwrite an existing attempt file.
    if path.exists():
        aid = f"{aid}-{uuid.uuid4().hex[:4]}"
        rec = rec.model_copy(update={"attempt_id": aid})
        path = folder / f"{_safe_name(aid)}.json"
    _write_json_atomic(path, rec.model_dump())
    return rec


def list_extraction_attempts(
    patent_code: str | None = None,
    *,
    attempts_dir: Path | str = DEFAULT_ATTEMPTS_DIR,
) -> list[dict[str, Any]]:
    base = Path(attempts_dir)
    if not base.is_dir():
        return []
    targets = [base / _safe_name(patent_code.strip().upper())] if patent_code else [d for d in base.iterdir() if d.is_dir()]
    items: list[dict[str, Any]] = []
    for folder in targets:
        if not folder.is_dir():
            continue
        for p in sorted(folder.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                ex_b = (d.get("exact_metrics_by_gt") or {}).get("GT-B") or {}
                items.append(
                    {
                        "attempt_id": d.get("attempt_id", p.stem),
                        "patent_code": d.get("patent_code"),
                        "label": d.get("label") or p.stem,
                        "model": d.get("extraction_model"),
                        "prompt_version": d.get("extraction_prompt_version"),
                        "ai_count": len(((d.get("raw_extraction") or {}).get("elements") or [])),
                        "exact_f1_gtb": ex_b.get("f1"),
                        "modalities": ",".join(d.get("modalities_used") or []),
                        "latency_seconds": d.get("latency_seconds"),
                        "cost_usd": d.get("estimated_cost_usd"),
                        "created_at": d.get("created_at"),
                        "path": str(p).replace("\\", "/"),
                    }
                )
            except Exception:
                continue
    items.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
    return items


def load_extraction_attempt(
    attempt_id: str,
    *,
    patent_code: str | None = None,
    attempts_dir: Path | str = DEFAULT_ATTEMPTS_DIR,
) -> ExtractionAttemptRecord:
    base = Path(attempts_dir)
    safe_id = _safe_name(attempt_id)
    if patent_code:
        cand = base / _safe_name(patent_code.strip().upper()) / f"{safe_id}.json"
        if cand.is_file():
            return ExtractionAttemptRecord.model_validate(json.loads(cand.read_text(encoding="utf-8")))
    for p in base.rglob(f"{safe_id}.json"):
        return ExtractionAttemptRecord.model_validate(json.loads(p.read_text(encoding="utf-8")))
    raise FileNotFoundError(f"Extraction attempt {attempt_id!r} not found under {base}.")


def update_attempt_post_hitl(
    attempt_id: str,
    approved_elements: Sequence[Mapping[str, Any]],
    *,
    patent_code: str | None = None,
    source_documents: Sequence[SourceDocument | Mapping[str, Any]] = (),
    attempts_dir: Path | str = DEFAULT_ATTEMPTS_DIR,
    eval_root: Path | str = DEFAULT_EVAL_ROOT,
    consolidated_xlsx: Path | str = DEFAULT_CONSOLIDATED_XLSX,
) -> ExtractionAttemptRecord:
    """Record post-HITL approved list separately — NEVER modifies raw_extraction or primary metrics."""
    rec = load_extraction_attempt(attempt_id, patent_code=patent_code, attempts_dir=attempts_dir)
    approved_list = [dict(e) for e in approved_elements]
    post_exact: dict[str, dict[str, Any]] = {}
    if rec.patent_code and approved_list:
        parsed_docs = [d if isinstance(d, SourceDocument) else SourceDocument.model_validate(d) for d in source_documents]
        try:
            pseudo_ext = UnsurExtractionResult(elements=[e for e in approved_list])  # type: ignore[arg-type]
        except Exception:
            pseudo_ext = None
        if pseudo_ext is not None:
            for ver in ("GT-B", "GT-A"):
                try:
                    gt = load_ground_truth_reference(
                        rec.patent_code,
                        gt_version=ver,  # type: ignore[arg-type]
                        eval_root=eval_root,
                        consolidated_xlsx=consolidated_xlsx,
                    )
                    comp = compare_elements(gt.to_expert_reference(), pseudo_ext, parsed_docs)
                    post_exact[ver] = comp.exact_metrics.to_dict()
                except Exception:
                    continue
    updated = rec.model_copy(
        update={
            "post_hitl_approved_elements": approved_list,
            "post_hitl_exact_metrics_by_gt": post_exact,
            "post_hitl_updated_at": _utc_now_iso(),
        }
    )
    folder = Path(attempts_dir) / _safe_name(rec.patent_code or "NEW_INVENTION")
    _write_json_atomic(folder / f"{_safe_name(rec.attempt_id)}.json", updated.model_dump())
    return updated


def discover_importable_cached_attempts(
    patent_code: str,
    *,
    cache_dir: Path | str = Path("evaluations/developer_workbench/cache/unsur_workflow_hitl"),
) -> list[dict[str, Any]]:
    """Discover existing cached Unsur extraction outputs matching ``patent_code`` (read-only)."""
    code = patent_code.strip().upper()
    folder = Path(cache_dir)
    if not folder.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for p in sorted(folder.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            cfg = doc.get("config_snapshot") or {}
            src_keys = list((cfg.get("source_content_hashes") or {}).keys())
            if not any(code.lower() in k.lower() for k in src_keys):
                continue
            elems = (((doc.get("result") or {}).get("extraction") or {}).get("elements") or [])
            found.append(
                {
                    "cache_file": p.name,
                    "path": str(p).replace("\\", "/"),
                    "patent_code": code,
                    "saved_at": doc.get("saved_at"),
                    "model": cfg.get("model"),
                    "prompt_version": cfg.get("prompt_version"),
                    "source_doc_ids": src_keys,
                    "element_count": len(elems),
                    "include_images": cfg.get("include_images"),
                    "include_search_report": cfg.get("include_search_report"),
                }
            )
        except Exception:
            continue
    return found


# ---------------------------------------------------------------------------
# Independent Semantic Evaluation Cache & Persistence
# ---------------------------------------------------------------------------

def compute_semantic_eval_cache_key(
    *,
    extraction_content_hash: str,
    attempt_id: str | None,
    gt_version: str,
    gt_hash: str,
    source_context_hash: str,
    evaluation_mode: str,
    eval_prompt_hash: str | None,
    eval_provider: str | None,
    eval_model: str | None,
    eval_settings: Mapping[str, Any] | None = None,
) -> str:
    """Compute cache key covering all 11 reproducibility dimensions (Section 17)."""
    payload = {
        "extraction_content_hash": extraction_content_hash,
        "attempt_id": attempt_id or "detached",
        "gt_version": gt_version,
        "gt_hash": gt_hash,
        "source_context_hash": source_context_hash,
        "evaluation_mode": evaluation_mode,
        "eval_prompt_hash": eval_prompt_hash or "deterministic_none",
        "eval_schema_version": SEMANTIC_EVAL_SCHEMA_VERSION,
        "eval_provider": eval_provider or "local",
        "eval_model": eval_model or "deterministic_local",
        "eval_settings": dict(eval_settings or {}),
        "alignment_algorithm_version": ALIGNMENT_ALGORITHM_VERSION,
        "taxonomy_version": TAXONOMY_VERSION,
        "metric_protocol_version": METRIC_PROTOCOL_VERSION,
    }
    return _sha256(payload)


def _resolve_eval_llm(
    *,
    provider: str = "",
    model: str = "",
    reasoning_effort: str | None = None,
    llm: Any | None = None,
    env_file: Path | str = ".env",
) -> tuple[Any, str, str]:
    if llm is not None:
        cfg = getattr(llm, "config", None)
        return llm, str(provider or getattr(cfg, "provider", "custom")), str(model or getattr(cfg, "model", "custom"))
    base_cfg = load_llm_config(env_file=env_file)
    eff_prov = (provider or base_cfg.provider or "").strip().lower()
    eff_mod = (model or base_cfg.model or "").strip()
    if not eff_prov or not eff_mod:
        raise ValueError("Evaluation LLM provider and model must be configured for llm_assisted mode.")
    use_responses = False if eff_prov == "openrouter" else base_cfg.use_responses_api
    base_url = base_cfg.base_url if (base_cfg.provider or "").strip().lower() == eff_prov else None
    return (
        create_chat_model(
            LLMConfig(
                provider=eff_prov,
                model=eff_mod,
                reasoning_effort=reasoning_effort,
                base_url=base_url,
                timeout_seconds=120.0,
                max_retries=2,
                store=False,
                use_responses_api=use_responses,
            )
        ),
        eff_prov,
        eff_mod,
    )


def save_semantic_evaluation(
    eval_result: SemanticEvaluationResult,
    *,
    evals_dir: Path | str = DEFAULT_SEMANTIC_EVALS_DIR,
) -> Path:
    attempt_folder = _safe_name(eval_result.attempt_id or eval_result.patent_id)
    path = Path(evals_dir) / attempt_folder / f"{_safe_name(eval_result.eval_run_id)}.json"
    return _write_json_atomic(path, eval_result.model_dump())


def list_evaluations_for_attempt(
    attempt_id: str,
    *,
    evals_dir: Path | str = DEFAULT_SEMANTIC_EVALS_DIR,
) -> list[dict[str, Any]]:
    folder = Path(evals_dir) / _safe_name(attempt_id)
    if not folder.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(folder.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            pm = d.get("provisional_semantic_metrics") or {}
            hm = d.get("human_confirmed_semantic_metrics")
            out.append(
                {
                    "eval_run_id": d.get("eval_run_id", p.stem),
                    "attempt_id": d.get("attempt_id"),
                    "gt_version": d.get("gt_version"),
                    "evaluation_mode": d.get("evaluation_mode"),
                    "evaluation_model": d.get("evaluation_model") or "deterministic_local",
                    "prompt_version": d.get("evaluation_prompt_version") or "—",
                    "human_review_status": d.get("human_review_status"),
                    "provisional_f1": pm.get("f1"),
                    "human_confirmed_f1": hm.get("f1") if isinstance(hm, dict) else None,
                    "created_at": d.get("created_at"),
                    "path": str(p).replace("\\", "/"),
                }
            )
        except Exception:
            continue
    return out


def load_semantic_evaluation(
    attempt_id: str,
    eval_run_id: str,
    *,
    evals_dir: Path | str = DEFAULT_SEMANTIC_EVALS_DIR,
) -> SemanticEvaluationResult:
    path = Path(evals_dir) / _safe_name(attempt_id) / f"{_safe_name(eval_run_id)}.json"
    return SemanticEvaluationResult.model_validate(json.loads(path.read_text(encoding="utf-8")))


def run_and_cache_semantic_evaluation(
    *,
    attempt_id: str | None,
    gt_ref: GroundTruthReference,
    raw_extraction: Mapping[str, Any],
    source_documents: Sequence[SourceDocument | Mapping[str, Any]],
    evaluation_mode: str = "deterministic_local",
    eval_provider: str = "",
    eval_model: str = "",
    eval_prompt_version: str = DEFAULT_SEMANTIC_EVAL_PROMPT_VERSION,
    custom_prompt_text: str | None = None,
    reasoning_effort: str | None = None,
    cache: WorkbenchCacheStore | None = None,
    recorder: ExecutionTraceRecorder | None = None,
    llm: Any | None = None,
    force_recompute: bool = False,
    evals_dir: Path | str = DEFAULT_SEMANTIC_EVALS_DIR,
) -> SemanticEvaluationResult:
    """Execute deterministic or authorized LLM-assisted evaluation with independent caching."""
    ext_hash = _sha256(UnsurExtractionResult.model_validate(raw_extraction).model_dump())
    _, src_hash, _ = _summarize_source_docs(source_documents)
    custom_prompts = (
        {eval_prompt_version.strip(): custom_prompt_text.strip()}
        if (custom_prompt_text and custom_prompt_text.strip() and eval_prompt_version.strip() != "v1")
        else None
    )
    prompt_sha = (
        compute_unsur_semantic_eval_prompt_sha256(eval_prompt_version, custom_prompts=custom_prompts)
        if evaluation_mode == "llm_assisted"
        else None
    )
    ckey = compute_semantic_eval_cache_key(
        extraction_content_hash=ext_hash,
        attempt_id=attempt_id,
        gt_version=gt_ref.gt_version,
        gt_hash=gt_ref.gt_hash,
        source_context_hash=src_hash,
        evaluation_mode=evaluation_mode,
        eval_prompt_hash=prompt_sha,
        eval_provider=eval_provider if evaluation_mode == "llm_assisted" else "local",
        eval_model=eval_model if evaluation_mode == "llm_assisted" else "deterministic_local",
        eval_settings={"reasoning_effort": reasoning_effort} if evaluation_mode == "llm_assisted" else {},
    )
    cache_payload = {"cache_key_inputs_hash": ckey}

    if cache is not None and not force_recompute:
        hit = cache.check_stage(SEMANTIC_EVAL_CACHE_STAGE, cache_payload)
        if hit.status == "HIT" and isinstance(hit.payload, dict):
            try:
                replayed = SemanticEvaluationResult.model_validate(hit.payload).model_copy(
                    update={"cache_hit": True, "cache_key": ckey}
                )
                if recorder is not None:
                    recorder.record(
                        stage_name="semantic_evaluation",
                        operation_status="cached",
                        service_or_agent="run_and_cache_semantic_evaluation",
                        cache_hit=True,
                        model=replayed.evaluation_model or "deterministic_local",
                        outputs_summary={"attempt_id": attempt_id, "eval_run_id": replayed.eval_run_id, "gt_version": gt_ref.gt_version},
                    )
                return replayed
            except Exception:
                pass

    if evaluation_mode == "deterministic_local":
        result = run_deterministic_semantic_evaluation(
            gt_ref,
            raw_extraction,
            source_documents,
            attempt_id=attempt_id,
        )
    elif evaluation_mode == "llm_assisted":
        resolved_llm, eff_prov, eff_mod = _resolve_eval_llm(
            provider=eval_provider,
            model=eval_model,
            reasoning_effort=reasoning_effort,
            llm=llm,
        )
        wrapped = (
            TracingChatModelWrapper(
                resolved_llm,
                recorder,
                active_stage="semantic_evaluation",
                model_label=eff_mod,
            )
            if recorder is not None
            else resolved_llm
        )
        result = run_llm_semantic_adjudication(
            gt_ref,
            raw_extraction,
            source_documents,
            wrapped,
            attempt_id=attempt_id,
            provider=eff_prov,
            model=eff_mod,
            prompt_version=eval_prompt_version,
            custom_prompt_text=custom_prompt_text,
            images_available_to_judge=False,
        )
    else:
        raise ValueError(f"Unsupported evaluation_mode {evaluation_mode!r}.")

    result = result.model_copy(update={"cache_key": ckey, "cache_hit": False})
    if cache is not None:
        cache.save_stage(SEMANTIC_EVAL_CACHE_STAGE, cache_payload, result.model_dump())
    save_semantic_evaluation(result, evals_dir=evals_dir)
    if recorder is not None:
        recorder.record(
            stage_name="semantic_evaluation",
            operation_status="executed",
            service_or_agent="run_and_cache_semantic_evaluation",
            model=result.evaluation_model or "deterministic_local",
            outputs_summary={
                "attempt_id": attempt_id,
                "eval_run_id": result.eval_run_id,
                "mode": evaluation_mode,
                "gt_version": gt_ref.gt_version,
                "provisional_f1": result.provisional_semantic_metrics.f1,
            },
        )
    return result


# ---------------------------------------------------------------------------
# Attempt A vs Attempt B Comparison (Section 15)
# ---------------------------------------------------------------------------

def _delta_str(a: float | int | None, b: float | int | None, *, is_pct: bool = False) -> str:
    if a is None or b is None:
        return "N/A"
    diff = b - a
    if is_pct:
        return f"{diff * 100:+.1f} pp"
    if isinstance(a, float) or isinstance(b, float):
        return f"{diff:+.4f}"
    return f"{diff:+d}"


def compare_extraction_attempts(
    attempt_a: ExtractionAttemptRecord,
    eval_a: SemanticEvaluationResult,
    attempt_b: ExtractionAttemptRecord,
    eval_b: SemanticEvaluationResult,
) -> dict[str, Any]:
    """Build controlled side-by-side Attempt A vs Attempt B metrics and element-level diff."""
    warnings: list[str] = []
    if attempt_a.patent_code != attempt_b.patent_code:
        warnings.append(f"Patent case differs: {attempt_a.patent_code!r} vs {attempt_b.patent_code!r}.")
    if eval_a.gt_version != eval_b.gt_version or eval_a.gt_hash != eval_b.gt_hash:
        warnings.append(
            f"Ground truth differs: {eval_a.gt_version} ({eval_a.gt_hash[:8]}) vs {eval_b.gt_version} ({eval_b.gt_hash[:8]})."
        )
    if attempt_a.source_context_hash != attempt_b.source_context_hash:
        warnings.append("Input source documents or hashes differ between Attempt A and Attempt B.")
    if attempt_a.modalities_used != attempt_b.modalities_used:
        warnings.append(f"Input modalities differ: {attempt_a.modalities_used} vs {attempt_b.modalities_used}.")
    if attempt_a.extraction_prompt_version != attempt_b.extraction_prompt_version:
        warnings.append(f"Extraction prompt version differs: {attempt_a.extraction_prompt_version} vs {attempt_b.extraction_prompt_version}.")
    if eval_a.evaluation_mode != eval_b.evaluation_mode or eval_a.evaluation_prompt_sha256 != eval_b.evaluation_prompt_sha256:
        warnings.append("Evaluator mode/prompt differs between Attempt A and Attempt B.")

    def _sem_m(ev: SemanticEvaluationResult):
        return ev.human_confirmed_semantic_metrics or ev.provisional_semantic_metrics

    sa = _sem_m(eval_a)
    sb = _sem_m(eval_b)

    def _row(label: str, va: Any, vb: Any, *, is_pct: bool = False, fmt: str = "") -> dict[str, Any]:
        if fmt == "pct":
            da = f"{va * 100:.1f}%" if va is not None else "N/A"
            db = f"{vb * 100:.1f}%" if vb is not None else "N/A"
        elif fmt == "cost":
            da = f"${va:.5f}" if va is not None else "N/A"
            db = f"${vb:.5f}" if vb is not None else "N/A"
        else:
            da = "N/A" if va is None else str(va)
            db = "N/A" if vb is None else str(vb)
        return {"Metric": label, "Attempt A": da, "Attempt B": db, "Delta (B-A)": _delta_str(va, vb, is_pct=is_pct)}

    metric_rows = [
        _row("AI elements", eval_a.ai_count, eval_b.ai_count),
        _row("Expert elements", eval_a.expert_count, eval_b.expert_count),
        _row("Exact Precision", eval_a.exact_metrics.precision, eval_b.exact_metrics.precision, is_pct=True, fmt="pct"),
        _row("Exact Recall", eval_a.exact_metrics.recall, eval_b.exact_metrics.recall, is_pct=True, fmt="pct"),
        _row("Exact F1", eval_a.exact_metrics.f1, eval_b.exact_metrics.f1, is_pct=True, fmt="pct"),
        _row("Semantic Precision", sa.precision, sb.precision, is_pct=True, fmt="pct"),
        _row("Semantic Recall", sa.recall, sb.recall, is_pct=True, fmt="pct"),
        _row("Semantic F1", sa.f1, sb.f1, is_pct=True, fmt="pct"),
        _row("Fully matched elements (strict TP)", sa.tp, sb.tp),
        _row("Partial matches", eval_a.category_counts.get("PARTIAL_MATCH", 0), eval_b.category_counts.get("PARTIAL_MATCH", 0)),
        _row("Granularity differences", eval_a.category_counts.get("GRANULARITY_DIFFERENCE", 0), eval_b.category_counts.get("GRANULARITY_DIFFERENCE", 0)),
        _row("Missing elements", eval_a.category_counts.get("MISSING", 0), eval_b.category_counts.get("MISSING", 0)),
        _row("Additional supported", eval_a.category_counts.get("ADDITIONAL_SUPPORTED", 0), eval_b.category_counts.get("ADDITIONAL_SUPPORTED", 0)),
        _row("Additional redundant", eval_a.category_counts.get("ADDITIONAL_REDUNDANT", 0), eval_b.category_counts.get("ADDITIONAL_REDUNDANT", 0)),
        _row("Unsupported elements", eval_a.category_counts.get("UNSUPPORTED", 0), eval_b.category_counts.get("UNSUPPORTED", 0)),
        _row("Uncertain elements", eval_a.category_counts.get("UNCERTAIN", 0), eval_b.category_counts.get("UNCERTAIN", 0)),
        _row("Source-grounded AI elements", eval_a.source_groundedness_summary.get("source_supported_ai_elements"), eval_b.source_groundedness_summary.get("source_supported_ai_elements")),
        _row("Extraction latency (s)", attempt_a.latency_seconds, attempt_b.latency_seconds),
        _row("Extraction cost (USD)", attempt_a.estimated_cost_usd, attempt_b.estimated_cost_usd, fmt="cost"),
    ]

    # Element-level diff across expert ground-truth rows
    a_by_ref = {r.expert_ref: r for r in eval_a.expert_rows}
    b_by_ref = {r.expert_ref: r for r in eval_b.expert_rows}
    all_refs = sorted(set(a_by_ref) | set(b_by_ref))

    found_both: list[dict[str, Any]] = []
    only_a: list[dict[str, Any]] = []
    only_b: list[dict[str, Any]] = []
    missed_both: list[dict[str, Any]] = []
    diff_names: list[dict[str, Any]] = []
    diff_decomp: list[dict[str, Any]] = []
    ev_changes: list[dict[str, Any]] = []

    for ref in all_refs:
        ra = a_by_ref.get(ref)
        rb = b_by_ref.get(ref)
        ta = bool(ra and ra.effective_strict_tp())
        tb = bool(rb and rb.effective_strict_tp())
        name_a = (ra.human_ai_name if (ra and ra.human_review_status == "corrected") else ra.automated_ai_name) if ra else None
        name_b = (rb.human_ai_name if (rb and rb.human_review_status == "corrected") else rb.automated_ai_name) if rb else None
        exp_name = (ra or rb).expert_name if (ra or rb) else ref
        item = {
            "expert_ref": ref,
            "expert_name": exp_name,
            "attempt_a_ai": name_a or "—",
            "attempt_b_ai": name_b or "—",
            "attempt_a_cat": ra.effective_category() if ra else "—",
            "attempt_b_cat": rb.effective_category() if rb else "—",
        }
        if ta and tb:
            found_both.append(item)
            if name_a and name_b and name_a.strip().lower() != name_b.strip().lower():
                diff_names.append(item)
        elif ta and not tb:
            only_a.append(item)
        elif tb and not ta:
            only_b.append(item)
        else:
            missed_both.append(item)
        if (ra and ra.effective_category() == "GRANULARITY_DIFFERENCE") != (rb and rb.effective_category() == "GRANULARITY_DIFFERENCE"):
            diff_decomp.append(item)
        if ra and rb and (ra.evidence_status != rb.evidence_status or ra.evidence_document_id != rb.evidence_document_id):
            ev_changes.append(
                {
                    "expert_ref": ref,
                    "expert_name": exp_name,
                    "a_evidence": f"{ra.evidence_document_id} ({ra.evidence_status})",
                    "b_evidence": f"{rb.evidence_document_id} ({rb.evidence_status})",
                }
            )

    unsupported_adds = [
        {"attempt": "A", "ai_element_id": a.ai_element_id, "ai_name": a.ai_name, "evidence_status": a.evidence_status}
        for a in eval_a.additional_ai_rows
        if a.effective_category() == "UNSUPPORTED"
    ] + [
        {"attempt": "B", "ai_element_id": b.ai_element_id, "ai_name": b.ai_name, "evidence_status": b.evidence_status}
        for b in eval_b.additional_ai_rows
        if b.effective_category() == "UNSUPPORTED"
    ]

    return {
        "attempt_a_id": attempt_a.attempt_id,
        "attempt_b_id": attempt_b.attempt_id,
        "patent_code": attempt_a.patent_code,
        "gt_version": eval_a.gt_version,
        "is_clean_comparison": len(warnings) == 0,
        "comparability_warnings": warnings,
        "metric_comparison_rows": metric_rows,
        "element_level_diff": {
            "found_in_both": found_both,
            "only_in_a": only_a,
            "only_in_b": only_b,
            "missed_by_both": missed_both,
            "different_names_same_entity": diff_names,
            "different_decomposition": diff_decomp,
            "unsupported_additions": unsupported_adds,
            "evidence_changes": ev_changes,
        },
    }
