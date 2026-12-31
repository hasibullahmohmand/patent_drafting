"""Phase 4.1 Knowledge Aggregation Experiment Lab runner & engineering metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from packages.agents.knowledge_aggregation import (
    KnowledgeAggregationConfig,
    run_knowledge_aggregation,
)
from packages.domain.knowledge import ElementKnowledgePacket
from packages.domain.retrieval import (
    SelectedHistoricalDefinitionRecord,
    assemble_knowledge_aggregation_input,
)
from packages.models.llms.base import StructuredChatModel

DEFAULT_KA_EXPERIMENTS_ROOT = Path("evaluations/knowledge_aggregation")

REFERENCE_POLICIES: tuple[str, ...] = (
    "manual_selected",
    "top_3",
    "top_5",
    "top_10",
    "invention_only_control",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


@dataclass(frozen=True)
class KnowledgeAggregationExperimentConfig:
    """Reproducible manifest config for comparing Phase 4.1 KA strategies/models/prompts."""

    run_name: str
    case_id: str
    target_element_ids: tuple[str, ...]
    provider: str = "openrouter"
    model: str = "nvidia/nemotron-3.5-super-vl:free"
    prompt_version: str = "v1"
    custom_prompt_text: str | None = None
    reference_policy: str = "manual_selected"
    context_preparation_strategy: str = "standard_deduped"
    max_input_tokens: int = 24_000
    max_output_tokens: int = 4_096
    reasoning_effort: str | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.run_name.strip():
            raise ValueError("run_name must not be blank.")
        if self.reference_policy not in REFERENCE_POLICIES:
            raise ValueError(
                f"Unsupported reference_policy {self.reference_policy!r}. "
                f"Supported: {REFERENCE_POLICIES}"
            )
        if not self.target_element_ids:
            raise ValueError("Select at least one target_element_id.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def select_historical_definitions_for_policy(
    target_element_id: str,
    target_element_name: str,
    *,
    invention_scope_id: str,
    policy: str,
    retrieval_record: Mapping[str, Any] | None = None,
    manual_selections: Sequence[Mapping[str, Any]] = (),
) -> list[SelectedHistoricalDefinitionRecord]:
    """Derive explicit historical definitions for an experiment policy without mutating human selections."""
    if policy == "invention_only_control":
        return []
    if policy == "manual_selected":
        return [
            SelectedHistoricalDefinitionRecord.model_validate(s)
            for s in manual_selections
        ]
    if policy not in {"top_3", "top_5", "top_10"}:
        raise ValueError(f"Unsupported policy {policy!r}.")

    limit = int(policy.split("_")[1])
    if not retrieval_record:
        return []
    final_items = list(retrieval_record.get("final_ranking") or [])
    derived: list[SelectedHistoricalDefinitionRecord] = []
    seen_def_ids: set[int] = set()
    for cand in final_items:
        for d in cand.get("definitions") or []:
            did = d.get("definition_id")
            if did is None or int(did) in seen_def_ids:
                continue
            seen_def_ids.add(int(did))
            derived.append(
                SelectedHistoricalDefinitionRecord(
                    invention_scope_id=invention_scope_id,
                    target_element_id=target_element_id,
                    target_element_name=target_element_name,
                    historical_definition_id=int(did),
                    historical_element_id=int(cand.get("historical_element_id", cand.get("element_id", 0))),
                    historical_element_name=str(cand.get("historical_element_name") or cand.get("element_name") or ""),
                    historical_patent_id=int(cand.get("historical_patent_id", cand.get("patent_id", 0))),
                    historical_patent_code=str(cand.get("historical_patent_code") or cand.get("patent_code") or ""),
                    historical_patent_title=cand.get("historical_patent_title") or cand.get("title"),
                    definition_text=str(d.get("definition") or ""),
                    historical_patent_all_elements=list(cand.get("historical_patent_all_elements") or cand.get("all_elements") or []),
                    source_position=d.get("source_position"),
                    source_rows=[int(x) for x in (d.get("source_rows") or [])],
                    source_provenance=list(d.get("source_provenance") or []),
                    retrieval_run_id=retrieval_record.get("retrieval_run_id"),
                    config_fingerprint=retrieval_record.get("config_fingerprint"),
                    retrieval_rank=int(cand["final_rank"]) if cand.get("final_rank") is not None else None,
                    retrieval_provenance=str(cand.get("retrieval_provenance") or cand.get("provenance") or "unknown"),
                    scores={
                        "semantic_score": cand.get("semantic_score"),
                        "bm25_score": cand.get("bm25_score"),
                        "rrf_score": cand.get("rrf_score"),
                        "reranker_score": cand.get("reranker_score"),
                    },
                    selection_method="explicit_top_n",
                    selection_dependency_snapshot=dict(retrieval_record.get("dependency_snapshot") or {}),
                )
            )
            if len(derived) >= limit:
                return derived
    return derived


def compute_ka_engineering_metrics(
    packets: Sequence[ElementKnowledgePacket | Mapping[str, Any]],
    *,
    reviews_by_target: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Compute measured engineering metrics only (never Precision/Recall/F1 or accuracy claims)."""
    parsed = [
        p if isinstance(p, ElementKnowledgePacket) else ElementKnowledgePacket.model_validate(p)
        for p in packets
    ]
    n = len(parsed)
    if n == 0:
        return {
            "packet_count": 0,
            "execution_success_rate": None,
            "schema_validation_rate": None,
            "disclaimer": "Engineering metrics only — NOT technical correctness, expert-validated accuracy, or Precision/Recall/F1.",
        }

    exec_ok = sum(1 for p in parsed if p.execution_status == "completed")
    valid_ok = sum(
        1 for p in parsed if p.validation_report is not None and p.validation_report.is_valid
    )
    total_refs = sum((p.validation_report.total_refs_checked if p.validation_report else 0) for p in parsed)
    valid_refs = sum((p.validation_report.valid_refs_count if p.validation_report else 0) for p in parsed)
    total_quotes = sum((p.validation_report.total_quotes_checked if p.validation_report else 0) for p in parsed)
    ver_quotes = sum((p.validation_report.verified_quotes_count if p.validation_report else 0) for p in parsed)
    items_total = sum(
        len(p.invention_facts)
        + len(p.historical_technical_knowledge)
        + len(p.technical_terminology)
        + len(p.functional_patterns)
        + len(p.structural_patterns)
        + len(p.definition_writing_patterns)
        + len(p.applicability_assessments)
        + len(p.non_transferable_details)
        for p in parsed
    )
    uncertainties_total = sum(len(p.uncertainties) for p in parsed)
    in_toks = [int(p.execution_metadata["total_input_tokens"]) for p in parsed if p.execution_metadata.get("total_input_tokens") is not None]
    out_toks = [int(p.execution_metadata["total_output_tokens"]) for p in parsed if p.execution_metadata.get("total_output_tokens") is not None]
    lats = [float(p.execution_metadata["latency_seconds"]) for p in parsed if p.execution_metadata.get("latency_seconds") is not None]
    costs = [float(p.execution_metadata["total_estimated_cost_usd"]) for p in parsed if p.execution_metadata.get("total_estimated_cost_usd") is not None]
    bases = sorted({str(p.execution_metadata["cost_basis"]) for p in parsed if p.execution_metadata.get("cost_basis")})
    reviewed_count = sum(
        1
        for p in parsed
        if (reviews_by_target and reviews_by_target.get(p.target_element_id))
        or p.readiness_state == "human_reviewed"
    )

    return {
        "packet_count": n,
        "execution_success_rate": round(exec_ok / n, 4),
        "schema_validation_rate": round(valid_ok / n, 4),
        "valid_evidence_ref_rate": round(valid_refs / total_refs, 4) if total_refs > 0 else None,
        "verbatim_quote_verification_rate": round(ver_quotes / total_quotes, 4) if total_quotes > 0 else None,
        "extracted_knowledge_items_count": items_total,
        "reported_uncertainties_count": uncertainties_total,
        "total_input_tokens": sum(in_toks) if in_toks else None,
        "total_output_tokens": sum(out_toks) if out_toks else None,
        "total_latency_seconds": round(sum(lats), 4) if lats else None,
        "total_cost_usd": round(sum(costs), 6) if costs else None,
        "cost_basis": ",".join(bases) if bases else None,
        "human_review_status": f"{reviewed_count}/{n} reviewed",
        "disclaimer": (
            "Engineering metrics only — NOT technical correctness, expert-validated accuracy, "
            "or Precision/Recall/F1 (no ground truth assumed)."
        ),
    }


def run_knowledge_aggregation_experiment(
    config: KnowledgeAggregationExperimentConfig,
    *,
    invention_scope_id: str,
    invention_analysis: Mapping[str, Any],
    source_documents: Sequence[Mapping[str, Any]],
    all_approved_elements: Sequence[Mapping[str, Any]],
    retrieval_records_by_id: Mapping[str, Mapping[str, Any]],
    manual_selections_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    excluded_patent_ids: Sequence[int],
    llm: StructuredChatModel,
    authorized_remote: bool = False,
    experiments_root: Path | str = DEFAULT_KA_EXPERIMENTS_ROOT,
) -> dict[str, Any]:
    """Execute and persist an immutable Phase 4.1 Knowledge Aggregation experiment run."""
    if not authorized_remote:
        raise PermissionError(
            "Explicit authorized_remote=True confirmation is required before running a "
            "Knowledge Aggregation experiment."
        )

    out_dir = Path(experiments_root) / config.run_name
    if out_dir.exists() and any(out_dir.iterdir()):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_dir = Path(experiments_root) / f"{config.run_name}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    agent_cfg = KnowledgeAggregationConfig(
        provider=config.provider,
        model=config.model,
        prompt_version=config.prompt_version,
        custom_prompt_text=config.custom_prompt_text,
        max_tokens=config.max_output_tokens,
        reasoning_effort=config.reasoning_effort,
        max_input_tokens=config.max_input_tokens,
        context_preparation_strategy=config.context_preparation_strategy,
        allow_invention_only_control=(config.reference_policy == "invention_only_control"),
    )

    elem_by_id = {str(e.get("element_id")): e for e in all_approved_elements}
    packets: list[ElementKnowledgePacket] = []

    for tid in config.target_element_ids:
        elem = elem_by_id.get(tid)
        if elem is None:
            raise ValueError(f"target_element_id {tid!r} not found in all_approved_elements.")
        tname = str(elem.get("canonical_name") or elem.get("name") or "")
        ret_rec = retrieval_records_by_id.get(tid)
        sels = select_historical_definitions_for_policy(
            tid,
            tname,
            invention_scope_id=invention_scope_id,
            policy=config.reference_policy,
            retrieval_record=ret_rec,
            manual_selections=manual_selections_by_id.get(tid, ()),
        )
        ka_input = assemble_knowledge_aggregation_input(
            invention_scope_id=invention_scope_id,
            target_element_id=tid,
            invention_analysis=invention_analysis,
            source_documents=source_documents,
            all_approved_elements=all_approved_elements,
            selected_historical_definitions=sels,
            target_retrieval_record=ret_rec,
            excluded_patent_ids=excluded_patent_ids,
            source_patent_code=config.case_id,
        )
        pkt = run_knowledge_aggregation(ka_input, llm, config=agent_cfg)
        packets.append(pkt)
        _write_json_atomic(out_dir / "packets" / f"{tid}.json", pkt.model_dump())

    metrics = compute_ka_engineering_metrics(packets)
    manifest = {
        "created_at": _utc_now_iso(),
        "run_dir": str(out_dir).replace("\\", "/"),
        "config": config.to_dict(),
        "excluded_patent_ids": sorted(int(x) for x in excluded_patent_ids),
    }
    summary = {
        "manifest": manifest,
        "engineering_metrics": metrics,
        "targets": [p.target_element_id for p in packets],
    }
    _write_json_atomic(out_dir / "manifest.json", manifest)
    _write_json_atomic(out_dir / "summary.json", summary)
    return summary


def discover_ka_experiment_runs(
    root: Path | str = DEFAULT_KA_EXPERIMENTS_ROOT,
) -> list[dict[str, Any]]:
    base = Path(root)
    if not base.is_dir():
        return []
    runs: list[dict[str, Any]] = []
    for sub in sorted(base.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not sub.is_dir():
            continue
        sum_path = sub / "summary.json"
        if not sum_path.is_file():
            continue
        try:
            doc = json.loads(sum_path.read_text(encoding="utf-8"))
            cfg = (doc.get("manifest") or {}).get("config") or {}
            em = doc.get("engineering_metrics") or {}
            runs.append(
                {
                    "run_name": sub.name,
                    "case_id": cfg.get("case_id"),
                    "provider": cfg.get("provider"),
                    "model": cfg.get("model"),
                    "prompt_version": cfg.get("prompt_version"),
                    "reference_policy": cfg.get("reference_policy"),
                    "packet_count": em.get("packet_count"),
                    "schema_validation_rate": em.get("schema_validation_rate"),
                    "valid_evidence_ref_rate": em.get("valid_evidence_ref_rate"),
                    "verbatim_quote_verification_rate": em.get("verbatim_quote_verification_rate"),
                    "total_latency_seconds": em.get("total_latency_seconds"),
                    "path": str(sub).replace("\\", "/"),
                }
            )
        except Exception:
            continue
    return runs
