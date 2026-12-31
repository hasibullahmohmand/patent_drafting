"""Phase 4.3 Minimal Tanım Generation Experiment Lab runner & engineering metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from packages.agents.element_definitions import (
    CaseSpecificAdaptationConfig,
    TanimGenerationConfig,
    run_case_specific_adaptation,
    run_tanim_generation,
)
from packages.agents.knowledge_aggregation import (
    HistoricalGeneralDefinitionConfig,
    run_historical_general_definition,
)
from packages.domain.tanim import (
    ExtractionModalityMode,
    GeneratedTanimRecord,
    TanimGenerationInput,
    UnsurReferenceMapping,
    assemble_case_specific_adaptation_input,
    assemble_historical_general_definition_input,
    extract_historical_reference_numbers,
)
from packages.domain.unsur import ExtractedElement
from packages.models.llms.base import StructuredChatModel

DEFAULT_TANIM_EXPERIMENTS_ROOT = Path("evaluations/tanim_generation")

HISTORICAL_SOURCE_MODES: tuple[str, ...] = (
    "aggregated_historical_only",
    "direct_historical_tanim",
)
ARCHITECTURE_MODES: tuple[str, ...] = (
    "strict_two_branch",
    "mixed_context_comparison",
)
CASE_SPECIFIC_MODALITIES: tuple[ExtractionModalityMode, ...] = (
    "combined_text_and_image",
    "text_only",
    "image_only",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


@dataclass(frozen=True)
class TanimExperimentConfig:
    """Reproducible manifest config for Phase 4.3 Tanım Generation experiments & future ablations."""

    run_name: str
    case_id: str
    target_element_ids: tuple[str, ...]
    provider: str = "openrouter"
    model: str = "nvidia/nemotron-3.5-super-vl:free"
    historical_prompt_version: str = "v1"
    case_specific_prompt_version: str = "v1"
    synthesis_prompt_version: str = "v1"
    case_specific_modality: ExtractionModalityMode = "combined_text_and_image"
    include_search_report: bool = False
    historical_source_mode: str = "aggregated_historical_only"
    architecture_mode: str = "strict_two_branch"
    retrieval_config_label: str = "unspecified"
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.run_name.strip():
            raise ValueError("run_name must not be blank.")
        if not self.target_element_ids:
            raise ValueError("Select at least one target_element_id.")
        if self.case_specific_modality not in CASE_SPECIFIC_MODALITIES:
            raise ValueError(f"Unsupported case_specific_modality: {self.case_specific_modality!r}.")
        if self.historical_source_mode not in HISTORICAL_SOURCE_MODES:
            raise ValueError(f"Unsupported historical_source_mode: {self.historical_source_mode!r}.")
        if self.architecture_mode not in ARCHITECTURE_MODES:
            raise ValueError(f"Unsupported architecture_mode: {self.architecture_mode!r}.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_tanim_engineering_metrics(
    records: Sequence[GeneratedTanimRecord | Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute measured engineering metrics ONLY (never fabricated P/R/F1 or technical accuracy)."""
    parsed = [
        r if isinstance(r, GeneratedTanimRecord) else GeneratedTanimRecord.model_validate(r)
        for r in records
    ]
    n = len(parsed)
    if n == 0:
        return {
            "record_count": 0,
            "execution_success_rate": None,
            "structured_output_validation_rate": None,
            "valid_reference_rate": None,
            "valid_evidence_ref_rate": None,
            "disclaimer": "Engineering metrics only — NOT technical correctness, expert-validated accuracy, or Precision/Recall/F1.",
        }

    exec_ok = sum(1 for r in parsed if r.execution_status == "completed")
    val_ok = sum(1 for r in parsed if r.validation_report is not None and r.validation_report.is_valid)
    ref_rates = [
        r.validation_report.valid_reference_rate
        for r in parsed
        if r.validation_report is not None and r.validation_report.valid_reference_rate is not None
    ]
    ev_rates: list[float] = []
    for r in parsed:
        for vr in (r.general_definition.validation_report, r.case_specific_adaptation.validation_report):
            if vr is not None and vr.valid_evidence_ref_rate is not None:
                ev_rates.append(vr.valid_evidence_ref_rate)

    in_toks = 0
    out_toks = 0
    has_toks = False
    total_lat = 0.0
    has_lat = False
    total_cost = 0.0
    has_cost = False
    for r in parsed:
        for meta in (
            r.general_definition.execution_metadata,
            r.case_specific_adaptation.execution_metadata,
            r.execution_metadata,
        ):
            if meta.get("total_input_tokens") is not None:
                in_toks += int(meta["total_input_tokens"])
                has_toks = True
            if meta.get("total_output_tokens") is not None:
                out_toks += int(meta["total_output_tokens"])
                has_toks = True
            if meta.get("latency_seconds") is not None:
                total_lat += float(meta["latency_seconds"])
                has_lat = True
            if meta.get("total_estimated_cost_usd") is not None:
                total_cost += float(meta["total_estimated_cost_usd"])
                has_cost = True

    reviewed = sum(1 for r in parsed if r.human_review_status != "pending")
    return {
        "record_count": n,
        "execution_success_rate": round(exec_ok / n, 4),
        "structured_output_validation_rate": round(val_ok / n, 4),
        "valid_reference_rate": round(sum(ref_rates) / len(ref_rates), 4) if ref_rates else None,
        "valid_evidence_ref_rate": round(sum(ev_rates) / len(ev_rates), 4) if ev_rates else None,
        "total_input_tokens": in_toks if has_toks else None,
        "total_output_tokens": out_toks if has_toks else None,
        "total_latency_seconds": round(total_lat, 4) if has_lat else None,
        "total_cost_usd": round(total_cost, 6) if has_cost else None,
        "human_review_status": f"{reviewed}/{n} reviewed",
        "disclaimer": (
            "Engineering metrics only — NOT technical correctness, expert-validated accuracy, "
            "or Precision/Recall/F1 (no ground truth assumed)."
        ),
    }


def run_tanim_generation_experiment(
    config: TanimExperimentConfig,
    *,
    invention_scope_id: str,
    invention_analysis: Mapping[str, Any],
    source_documents: Sequence[Mapping[str, Any]],
    all_approved_elements: Sequence[Mapping[str, Any]],
    reference_mappings: Sequence[Mapping[str, Any]],
    selected_historical_definitions_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    excluded_patent_ids: Sequence[int],
    llm: StructuredChatModel,
    authorized_remote: bool = False,
    experiments_root: Path | str = DEFAULT_TANIM_EXPERIMENTS_ROOT,
) -> dict[str, Any]:
    """Execute and persist an immutable Phase 4.3 two-branch experiment run."""
    if not authorized_remote:
        raise PermissionError(
            "Explicit authorized_remote=True confirmation is required before running a Tanım Generation experiment."
        )

    out_dir = Path(experiments_root) / config.run_name
    if out_dir.exists() and any(out_dir.iterdir()):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_dir = Path(experiments_root) / f"{config.run_name}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    h_cfg = HistoricalGeneralDefinitionConfig(
        provider=config.provider,
        model=config.model,
        prompt_version=config.historical_prompt_version,
    )
    c_cfg = CaseSpecificAdaptationConfig(
        provider=config.provider,
        model=config.model,
        prompt_version=config.case_specific_prompt_version,
    )
    s_cfg = TanimGenerationConfig(
        provider=config.provider,
        model=config.model,
        prompt_version=config.synthesis_prompt_version,
    )

    elems = [ExtractedElement.model_validate(e) for e in all_approved_elements]
    maps = [UnsurReferenceMapping.model_validate(m) for m in reference_mappings]
    records: list[GeneratedTanimRecord] = []

    for tid in config.target_element_ids:
        sels = selected_historical_definitions_by_id.get(tid, ())
        hg_in = assemble_historical_general_definition_input(
            invention_scope_id=invention_scope_id,
            target_element_id=tid,
            all_approved_elements=elems,
            selected_historical_definitions=sels,
            excluded_patent_ids=excluded_patent_ids,
            source_patent_code=config.case_id,
        )
        csa_in = assemble_case_specific_adaptation_input(
            invention_scope_id=invention_scope_id,
            target_element_id=tid,
            invention_analysis=invention_analysis,
            source_documents=source_documents,
            all_approved_elements=elems,
            reference_mappings=maps,
            extraction_modality_mode=config.case_specific_modality,
            include_search_report=config.include_search_report,
            source_patent_code=config.case_id,
        )
        gd = run_historical_general_definition(hg_in, llm, config=h_cfg)
        csa = run_case_specific_adaptation(csa_in, llm, config=c_cfg)
        tanim_in = TanimGenerationInput(
            invention_scope_id=invention_scope_id,
            target_element_id=tid,
            target_element_name=csa_in.target_element.canonical_name,
            general_definition=gd,
            case_specific_adaptation=csa,
            all_approved_elements=elems,
            reference_mappings=maps,
        )
        hist_nums = extract_historical_reference_numbers(sels)
        rec = run_tanim_generation(tanim_in, llm, config=s_cfg, historical_reference_numbers=hist_nums)
        records.append(rec)
        _write_json_atomic(out_dir / "records" / f"{tid}.json", rec.model_dump())

    metrics = compute_tanim_engineering_metrics(records)
    manifest = {
        "created_at": _utc_now_iso(),
        "run_dir": str(out_dir).replace("\\", "/"),
        "config": config.to_dict(),
        "excluded_patent_ids": sorted(int(x) for x in excluded_patent_ids),
    }
    summary = {
        "manifest": manifest,
        "engineering_metrics": metrics,
        "targets": [r.target_element_id for r in records],
    }
    _write_json_atomic(out_dir / "manifest.json", manifest)
    _write_json_atomic(out_dir / "summary.json", summary)
    return summary


def discover_tanim_experiment_runs(
    root: Path | str = DEFAULT_TANIM_EXPERIMENTS_ROOT,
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
                    "modality": cfg.get("case_specific_modality"),
                    "hist_mode": cfg.get("historical_source_mode"),
                    "arch_mode": cfg.get("architecture_mode"),
                    "record_count": em.get("record_count"),
                    "execution_success_rate": em.get("execution_success_rate"),
                    "structured_output_validation_rate": em.get("structured_output_validation_rate"),
                    "valid_reference_rate": em.get("valid_reference_rate"),
                    "valid_evidence_ref_rate": em.get("valid_evidence_ref_rate"),
                    "total_latency_seconds": em.get("total_latency_seconds"),
                    "path": str(sub).replace("\\", "/"),
                }
            )
        except Exception:
            continue
    return runs


def compare_saved_tanim_runs(
    run_dir_a: Path | str,
    run_dir_b: Path | str,
) -> dict[str, Any]:
    """Side-by-side comparison of two saved Tanım Generation experiment runs."""
    pa = Path(run_dir_a)
    pb = Path(run_dir_b)
    sa = json.loads((pa / "summary.json").read_text(encoding="utf-8"))
    sb = json.loads((pb / "summary.json").read_text(encoding="utf-8"))
    return {
        "run_a": {"name": pa.name, "config": sa["manifest"]["config"], "metrics": sa["engineering_metrics"]},
        "run_b": {"name": pb.name, "config": sb["manifest"]["config"], "metrics": sb["engineering_metrics"]},
    }
