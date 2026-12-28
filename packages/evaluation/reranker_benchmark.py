"""Phase 3.4 Cross-Encoder Reranking Benchmark Runner (BAAI/bge-reranker-v2-m3).

Subcommands:
  - ``prepare-pairs``: Offline audit + exact canonical query-candidate pair generation
    from frozen Phase 3.2/3.3 Top-50 rankings (zero external HTTP calls).
  - ``checkpoint-audit``: Read-only recovery audit of completed/cached/remaining pairs.
  - ``smoke-test``: Non-confidential synthetic Turkish technical probe against `/health`,
    `/openapi.json`, and `/rerank` (zero patent data transmitted).
  - ``run-rerank``: Authorized remote scoring via ``RerankerProvider`` with incremental
    atomic score caching, progress logging, and resume safety (requires
    ``--authorized-remote-candidates``).
  - ``evaluate``: Fair before-and-after evaluation with ``qrels_v2`` -> ``qrels_v3``
    expansion, paired bootstrap CIs, AI-E2E separation, category breakdown, depth
    sensitivity, truncation/performance/integrity reports, and SVG visualizations.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Mapping, Sequence

from packages.evaluation.metrics import (
    DEFAULT_EVAL_KS,
    PRIMARY_RELEVANCE_THRESHOLD,
    _percentile_linear,
    _summarize_numeric,
    evaluate_ranking_set,
    recall_at_k,
    summarize_latencies,
    validate_qrel_record,
)
from packages.evaluation.reranker_charts import generate_phase34_charts
from packages.evaluation.retrieval_benchmark import (
    _propose_element_relevance,
    _propose_patent_relevance,
    audit_database_and_models,
)
from packages.models.rerankers.base import (
    BGE_RERANKER_V2_M3_SPEC,
    RerankerServiceError,
)
from packages.models.rerankers.config import load_reranker_config
from packages.models.rerankers.factory import create_reranker_provider
from packages.rag.database.connection import get_connection
from packages.rag.ingestion.text_builder import dedupe_elements_preserve_order
from packages.rag.search.reranking import (
    CrossEncoderRerankingService,
    RerankerScoreCache,
    compute_reranker_cache_key,
    rerank_prefix_with_scores,
)

PHASE34_SCHEMA_VERSION = "phase_3_4_v1"
DEFAULT_PHASE32_DIR = Path("evaluations/retrieval/phase_3_2/semantic_baseline_v1")
DEFAULT_PHASE33_DIR = Path("evaluations/retrieval/phase_3_3/hybrid_baseline_v1")
DEFAULT_PHASE34_DIR = Path("evaluations/retrieval/phase_3_4/cross_encoder_v1")

PATENT_DEFAULT_CONFIGS: tuple[str, ...] = ("bm25", "hybrid_qwen3", "hybrid_embeddinggemma")
ELEMENT_DEFAULT_CONFIGS: tuple[str, ...] = ("qwen3", "hybrid_qwen3", "hybrid_embeddinggemma")
ALL_SEVEN_CONFIGS: tuple[str, ...] = (
    "qwen3", "patentsberta", "embeddinggemma",
    "bm25", "hybrid_qwen3", "hybrid_patentsberta", "hybrid_embeddinggemma",
)
RERANK_DEPTHS: tuple[int, ...] = (10, 20, 30, 50)
FP16_SMOKE_TOLERANCE = 0.05


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fmt(val: float | None, digits: int = 4) -> str:
    return "n/a" if val is None else f"{val:.{digits}f}"


def _fmt_signed(val: float | None, digits: int = 4) -> str:
    return "n/a" if val is None else f"{val:+.{digits}f}"


def _ranking_file_for_config(cfg: str, folder: str, p32: Path, p33: Path) -> Path:
    if cfg in {"qwen3", "patentsberta", "embeddinggemma"}:
        return p32 / folder / "rankings" / f"{cfg}.json"
    return p33 / folder / f"{cfg}_rankings.json"


def _load_canonical_texts_from_postgres(
    *,
    dsn: str | None = None,
    env_file: Path | str | None = Path(".env"),
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Read-only lookup of canonical `all_elements` patent texts and `name_only` element texts."""
    patents: dict[str, dict[str, Any]] = {}
    elements: dict[str, dict[str, Any]] = {}
    with get_connection(dsn=dsn, env_file=env_file) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT p.id, p.patent_code, p.title, p.all_elements,
                       (
                           SELECT string_agg(sub.def_excerpt, ' ; ')
                           FROM (
                               SELECT LEFT(ed.definition, 120) AS def_excerpt
                               FROM element_definitions ed
                               JOIN patent_elements pe ON pe.id = ed.element_id
                               WHERE pe.patent_id = p.id
                               ORDER BY ed.id ASC
                               LIMIT 6
                           ) sub
                       ) AS def_ctx
                FROM patents p
                ORDER BY p.id ASC;
                """
            )
            for row in cur.fetchall():
                pid = int(row[0])
                elems = dedupe_elements_preserve_order([str(e) for e in (row[3] or ())])
                patents[f"PAT_{pid}"] = {
                    "patent_id": pid,
                    "patent_code": str(row[1]),
                    "title": str(row[2]) if row[2] is not None else None,
                    "all_elements": elems,
                    "text": ", ".join(elems),
                    "definition_context": str(row[4]) if row[4] is not None else "",
                }

            cur.execute(
                """
                SELECT pe.id, pe.patent_id, pe.element_name, p.patent_code, p.title,
                       (SELECT ed.definition FROM element_definitions ed WHERE ed.element_id = pe.id ORDER BY ed.id ASC LIMIT 1)
                FROM patent_elements pe
                JOIN patents p ON p.id = pe.patent_id
                ORDER BY pe.id ASC;
                """
            )
            for row in cur.fetchall():
                eid = int(row[0])
                elements[f"ELEM_{eid}"] = {
                    "element_id": eid,
                    "patent_id": int(row[1]),
                    "element_name": str(row[2]),
                    "patent_code": str(row[3]),
                    "title": str(row[4]) if row[4] is not None else None,
                    "text": str(row[2]),
                    "definition_preview": str(row[5])[:240] if row[5] is not None else "",
                }
    return patents, elements


def _prepare_task_pairs(
    *,
    queries: Sequence[Mapping[str, Any]],
    configs: Sequence[str],
    folder: str,
    is_patent: bool,
    p32: Path,
    p33: Path,
    canonical_lookup: Mapping[str, Mapping[str, Any]],
    candidate_top_k: int = 50,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    orig_by_cfg: dict[str, list[dict[str, Any]]] = {}
    unique_pairs: dict[tuple[str, str], dict[str, Any]] = {}
    total_requested = 0
    per_cfg_counts: dict[str, int] = {}

    for cfg in configs:
        rpath = _ranking_file_for_config(cfg, folder, p32, p33)
        rdoc = _read_json(rpath)
        by_q = {str(q["query_id"]): list(q.get("results") or ())[:candidate_top_k] for q in rdoc["queries"]}
        cfg_entries: list[dict[str, Any]] = []
        c_count = 0
        for q in queries:
            qid = str(q["query_id"])
            qtext = (
                ", ".join(dedupe_elements_preserve_order(q["original_unsur_list"]))
                if is_patent
                else str(q["query_text"])
            )
            cands = by_q.get(qid, [])
            cfg_entries.append(
                {
                    "query_id": qid,
                    "query_text": qtext,
                    "query_type": q.get("query_type") if is_patent else q.get("query_category"),
                    "results": cands,
                }
            )
            for item in cands:
                cid = str(item["candidate_id"])
                if cid not in canonical_lookup:
                    raise KeyError(f"Canonical text missing for candidate {cid!r} in {cfg}/{qid}.")
                ctext = str(canonical_lookup[cid]["text"])
                c_count += 1
                total_requested += 1
                key = (qid, cid)
                if key not in unique_pairs:
                    unique_pairs[key] = {
                        "query_id": qid,
                        "candidate_id": cid,
                        "query_text": qtext,
                        "candidate_text": ctext,
                        "configs_containing": [cfg],
                    }
                elif cfg not in unique_pairs[key]["configs_containing"]:
                    unique_pairs[key]["configs_containing"].append(cfg)
        orig_by_cfg[cfg] = cfg_entries
        per_cfg_counts[cfg] = c_count

    workload = {
        "configs": list(configs),
        "candidate_top_k": candidate_top_k,
        "per_config_pair_count": per_cfg_counts,
        "total_requested_pairs": total_requested,
        "unique_pairs": len(unique_pairs),
        "cache_reuse_pairs": total_requested - len(unique_pairs),
        "cache_reuse_ratio": (
            round((total_requested - len(unique_pairs)) / float(total_requested), 4)
            if total_requested
            else 0.0
        ),
    }
    pairs_doc = {
        "schema_version": PHASE34_SCHEMA_VERSION,
        "representation": "all_elements" if is_patent else "name_only",
        "leakage_policy": "Candidate pairs contain raw text ONLY — never qrels, grades, ranks, or human annotations.",
        "workload": workload,
        "pairs": list(unique_pairs.values()),
    }
    orig_doc = {
        "schema_version": PHASE34_SCHEMA_VERSION,
        "representation": "all_elements" if is_patent else "name_only",
        "configs": orig_by_cfg,
    }
    return pairs_doc, orig_doc, workload


def prepare_pairs(
    *,
    phase32_dir: Path | str = DEFAULT_PHASE32_DIR,
    phase33_dir: Path | str = DEFAULT_PHASE33_DIR,
    output_dir: Path | str = DEFAULT_PHASE34_DIR,
    all_seven: bool = False,
    candidate_top_k: int = 50,
    dsn: str | None = None,
    env_file: Path | str | None = Path(".env"),
    skip_db_audit: bool = False,
    patent_texts: Mapping[str, Mapping[str, Any]] | None = None,
    element_texts: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Audit DB/hashes and write exact query-candidate pair files for Phase 3.4."""
    p32 = Path(phase32_dir)
    p33 = Path(phase33_dir)
    out = Path(output_dir)

    p32_manifest = _read_json(p32 / "dataset_manifest.json")
    hash_checks = {}
    for rel, expected in p32_manifest["artifact_hashes"].items():
        actual = _sha256_file(p32 / rel)
        hash_checks[rel] = {"match": actual == expected, "sha256": actual}
        if actual != expected:
            raise ValueError(f"Phase 3.2 hash mismatch for {rel}")

    db_audit = None if skip_db_audit else audit_database_and_models(dsn=dsn, env_file=env_file)
    if patent_texts is None or element_texts is None:
        p_texts, e_texts = _load_canonical_texts_from_postgres(dsn=dsn, env_file=env_file)
        patent_texts = patent_texts or p_texts
        element_texts = element_texts or e_texts

    patent_ds = _read_json(p32 / "patent_level" / "queries.json")
    element_ds = _read_json(p32 / "element_level" / "queries.json")
    all_patent_qs = list(patent_ds["controlled_queries"]) + list(patent_ds["end_to_end_ai_queries"])
    all_elem_qs = list(element_ds["queries"])

    p_cfgs = ALL_SEVEN_CONFIGS if all_seven else PATENT_DEFAULT_CONFIGS
    e_cfgs = ALL_SEVEN_CONFIGS if all_seven else ELEMENT_DEFAULT_CONFIGS

    p_pairs, p_orig, p_work = _prepare_task_pairs(
        queries=all_patent_qs, configs=p_cfgs, folder="patent_level", is_patent=True,
        p32=p32, p33=p33, canonical_lookup=patent_texts, candidate_top_k=candidate_top_k,
    )
    e_pairs, e_orig, e_work = _prepare_task_pairs(
        queries=all_elem_qs, configs=e_cfgs, folder="element_level", is_patent=False,
        p32=p32, p33=p33, canonical_lookup=element_texts, candidate_top_k=candidate_top_k,
    )

    _write_json(out / "patent_level" / "query_candidate_pairs.json", p_pairs)
    _write_json(out / "patent_level" / "original_rankings.json", p_orig)
    _write_json(out / "element_level" / "query_candidate_pairs.json", e_pairs)
    _write_json(out / "element_level" / "original_rankings.json", e_orig)

    p33_p_comp = _read_json(p33 / "patent_level" / "model_comparison.json") if (p33 / "patent_level" / "model_comparison.json").is_file() else {}
    p33_e_comp = _read_json(p33 / "element_level" / "model_comparison.json") if (p33 / "element_level" / "model_comparison.json").is_file() else {}
    baselines = {
        "patent_primary_H3_ndcg10": ((p33_p_comp.get("controlled") or {}).get("provisional") or {}).get("hybrid_embeddinggemma", {}).get("overall", {}).get("metrics", {}).get("10", {}).get("nDCG@10"),
        "element_primary_H1_ndcg10": ((p33_e_comp.get("provisional") or {}).get("hybrid_qwen3", {}).get("overall", {}).get("metrics", {}).get("10", {}).get("nDCG@10")),
    }

    reranker_cfg = {
        "schema_version": PHASE34_SCHEMA_VERSION,
        "model_spec": BGE_RERANKER_V2_M3_SPEC.to_dict(),
        "primary_representations": {
            "patent_level": "all_elements (query: Unsur list, candidate: Unsur list; NO title, NO Tanım)",
            "element_level": "name_only (query: Unsur name, candidate: element name; NO Tanım, NO title)",
        },
        "default_inference_settings": {
            "max_length": 1024,
            "normalize": False,
            "batch_size": 16,
            "precision": "fp16 (GPU) / fp32 (CPU)",
            "candidate_top_k": candidate_top_k,
            "tie_break": "reranker_score DESC (12 dec), original_rank ASC, candidate_id ASC",
        },
        "primary_experiments": {
            "patent_level": {"P-A": "hybrid_embeddinggemma (no rerank)", "P-B": "hybrid_embeddinggemma + bge-reranker-v2-m3"},
            "element_level": {"E-A": "hybrid_qwen3 (no rerank)", "E-B": "hybrid_qwen3 + bge-reranker-v2-m3"},
        },
        "secondary_experiments": {
            "patent_level": [c for c in p_cfgs if c != "hybrid_embeddinggemma"],
            "element_level": [c for c in e_cfgs if c != "hybrid_qwen3"],
        },
        "optional_contextual_experiment_status": "not_executed (requires separate authorization and representation ablation)",
    }
    _write_json(out / "reranker_configuration.json", reranker_cfg)

    manifest = {
        "schema_version": PHASE34_SCHEMA_VERSION,
        "created_at": _utc_now_iso(),
        "live_reranking_status": "pending_remote_reranker_endpoint",
        "phase32_source_dir": str(p32).replace("\\", "/"),
        "phase33_source_dir": str(p33).replace("\\", "/"),
        "phase32_hash_checks": hash_checks,
        "phase33_verified_baselines": baselines,
        "database_audit": (
            {"table_counts": db_audit["table_counts"], "matches_expected_snapshot": db_audit["matches_expected_snapshot"]}
            if db_audit
            else None
        ),
        "workload_summary": {
            "patent_level": p_work,
            "element_level": e_work,
            "combined_total_requested": p_work["total_requested_pairs"] + e_work["total_requested_pairs"],
            "combined_unique_pairs": p_work["unique_pairs"] + e_work["unique_pairs"],
            "combined_cache_reuse": p_work["cache_reuse_pairs"] + e_work["cache_reuse_pairs"],
        },
    }
    _write_json(out / "dataset_manifest.json", manifest)
    return manifest


def audit_checkpoint(
    *,
    output_dir: Path | str = DEFAULT_PHASE34_DIR,
    write_report: bool = True,
) -> dict[str, Any]:
    """Audit Stage 2 progress, cache entries, remaining pairs, and partial outputs."""
    out = Path(output_dir)
    existing_files = sorted(
        str(p.relative_to(out)).replace("\\", "/")
        for p in out.rglob("*")
        if p.is_file()
    ) if out.is_dir() else []

    manifest_p = out / "dataset_manifest.json"
    manifest = _read_json(manifest_p) if manifest_p.is_file() else {}
    wl = manifest.get("workload_summary") or {}
    total_unique = int(wl.get("combined_unique_pairs") or 0)
    total_requested = int(wl.get("combined_total_requested") or 0)

    cache_p = out / ".cache" / "reranker_scores_cache.json"
    cache_entries = 0
    telemetry_sources: Counter[str] = Counter()
    if cache_p.is_file():
        cache = RerankerScoreCache(cache_p)
        cache_entries = len(cache)
        raw_cache = _read_json(cache_p)
        for entry in (raw_cache.get("scores") or {}).values():
            src = str(entry.get("telemetry_source") or "unknown_legacy")
            telemetry_sources[src] += 1

    stage2_started = bool(
        cache_entries > 0
        or (out / "patent_level" / "reranked_rankings.json").is_file()
        or (out / "element_level" / "reranked_rankings.json").is_file()
        or (out / "patent_level" / "qrels_v3.json").is_file()
        or (out / "element_level" / "qrels_v3.json").is_file()
    )
    remaining_unique = max(0, total_unique - cache_entries)

    summary = {
        "schema_version": PHASE34_SCHEMA_VERSION,
        "audited_at": _utc_now_iso(),
        "output_dir": str(out).replace("\\", "/"),
        "stage1_manifest_present": manifest_p.is_file(),
        "stage2_started": stage2_started,
        "total_requested_pairs": total_requested,
        "total_unique_pairs": total_unique,
        "cached_score_entries": cache_entries,
        "remaining_unique_pairs": remaining_unique,
        "cache_telemetry_sources": dict(telemetry_sources),
        "partial_rankings_present": {
            "patent_level": (out / "patent_level" / "reranked_rankings.json").is_file(),
            "element_level": (out / "element_level" / "reranked_rankings.json").is_file(),
        },
        "qrels_v3_present": {
            "patent_level": (out / "patent_level" / "qrels_v3.json").is_file(),
            "element_level": (out / "element_level" / "qrels_v3.json").is_file(),
        },
        "reports_present": {
            name: (out / name).is_file()
            for name in (
                "benchmark_report.md",
                "benchmark_summary.json",
                "reranking_comparison.csv",
                "performance_report.md",
                "truncation_report.md",
                "depth_sensitivity_report.md",
                "error_analysis.md",
                "integrity_report.json",
            )
        },
        "existing_file_count": len(existing_files),
        "existing_files": existing_files,
        "resume_safe": manifest_p.is_file(),
    }

    if write_report:
        _write_json(out / "checkpoint_recovery_summary.json", summary)
        md_lines = [
            "# Phase 3.4 Stage 2 Checkpoint Recovery Summary",
            "",
            f"- **Audited At:** `{summary['audited_at']}`",
            f"- **Stage 1 Manifest Present:** `{summary['stage1_manifest_present']}`",
            f"- **Stage 2 Previously Started:** `{summary['stage2_started']}`",
            f"- **Total Requested Pairs:** `{total_requested}`",
            f"- **Total Unique Pairs:** `{total_unique}`",
            f"- **Cached Score Entries:** `{cache_entries}`",
            f"- **Remaining Unique Pairs:** `{remaining_unique}`",
            f"- **Telemetry Sources in Cache:** `{dict(telemetry_sources) or 'none'}`",
            f"- **Partial Rankings:** `patent={summary['partial_rankings_present']['patent_level']}, element={summary['partial_rankings_present']['element_level']}`",
            f"- **qrels_v3 Present:** `patent={summary['qrels_v3_present']['patent_level']}, element={summary['qrels_v3_present']['element_level']}`",
            f"- **Resume Safe:** `{summary['resume_safe']}`",
            "",
            "## Existing Files",
            *[f"- `{f}`" for f in existing_files],
        ]
        (out / "checkpoint_recovery_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def run_smoke_test(
    *,
    env_file: Path | str | None = Path(".env"),
    provider: Any | None = None,
    tolerance: float = FP16_SMOKE_TOLERANCE,
) -> dict[str, Any]:
    """Run non-confidential synthetic Turkish smoke tests against the reranker endpoint."""
    cfg = load_reranker_config(env_file=env_file, require_base_url=(provider is None))
    prov = provider if provider is not None else create_reranker_provider(cfg)

    health = prov.health_check()
    openapi_ok, openapi_info = (
        prov.client.fetch_openapi()
        if hasattr(getattr(prov, "client", None), "fetch_openapi")
        else (None, "not_supported_by_mock")
    )

    synth_query = "Basınç tahliye valfi"
    synth_docs = [
        ("synth_rel", "Yüksek basınç emniyet ve tahliye valfi"),
        ("synth_part", "Hidrolik devre basınç sensörü"),
        ("synth_unrel", "Optik kamera lens koruma kapağı"),
    ]

    r1 = prov.rerank_documents(synth_query, synth_docs, max_length=cfg.max_length, normalize=False)
    r2 = prov.rerank_documents(synth_query, synth_docs, max_length=cfg.max_length, normalize=False)
    s1 = {item.candidate_id: item.score for item in r1.results}
    s2 = {item.candidate_id: item.score for item in r2.results}

    single_scores: dict[str, float] = {}
    for cid, text in synth_docs:
        sr = prov.rerank_documents(synth_query, [(cid, text)], max_length=cfg.max_length, normalize=False)
        single_scores[cid] = sr.results[0].score

    repeat_max_diff = max(abs(s1[cid] - s2[cid]) for cid, _ in synth_docs)
    batch_vs_single_max_diff = max(abs(s1[cid] - single_scores[cid]) for cid, _ in synth_docs)
    ordering_ok = s1["synth_rel"] > s1["synth_part"] > s1["synth_unrel"]
    all_finite = all(math.isfinite(v) for v in list(s1.values()) + list(s2.values()) + list(single_scores.values()))
    has_raw_logits = not r1.normalized
    has_token_meta = all(item.token_length is not None for item in r1.results)

    openapi_paths = sorted((openapi_info.get("paths") or {}).keys()) if openapi_ok and isinstance(openapi_info, dict) else []

    return {
        "status": "passed" if (ordering_ok and all_finite and repeat_max_diff <= tolerance and batch_vs_single_max_diff <= tolerance) else "warning",
        "executed_at": _utc_now_iso(),
        "synthetic_query": synth_query,
        "health": {
            "status": health.status,
            "device": health.device,
            "gpu": health.gpu,
            "model": health.model,
            "model_revision": health.model_revision,
            "precision": health.precision,
            "max_length": health.max_length,
            "auth_required": getattr(health, "auth_required", None),
            "default_normalize": getattr(health, "default_normalize", None),
            "gpu_memory_allocated_mb": getattr(health, "gpu_memory_allocated_mb", None),
            "loaded": health.loaded,
            "latency_seconds": round(health.latency_seconds, 4),
        },
        "openapi": {
            "ok": openapi_ok,
            "paths": openapi_paths,
            "error": None if openapi_ok else str(openapi_info),
        },
        "scores_batch_run1": s1,
        "scores_batch_run2": s2,
        "scores_single_pair": single_scores,
        "checks": {
            "expected_ordering_rel_gt_part_gt_unrel": ordering_ok,
            "all_scores_finite": all_finite,
            "raw_logits_mode": has_raw_logits,
            "token_metadata_present": has_token_meta,
            "repeat_max_abs_diff": round(repeat_max_diff, 6),
            "batch_vs_single_max_abs_diff": round(batch_vs_single_max_diff, 6),
            "tolerance": tolerance,
            "repeatability_ok": repeat_max_diff <= tolerance,
            "batch_vs_single_ok": batch_vs_single_max_diff <= tolerance,
        },
        "telemetry_sample": [
            {
                "id": item.candidate_id,
                "token_length": item.token_length,
                "query_token_length": getattr(item, "query_token_length", None),
                "candidate_token_length": getattr(item, "candidate_token_length", None),
                "untruncated_token_length": getattr(item, "untruncated_token_length", None),
                "truncated": item.truncated,
                "telemetry_source": getattr(item, "telemetry_source", None),
            }
            for item in r1.results
        ],
        "latency_batch_run1_seconds": round(r1.latency_seconds, 4),
        "server_inference_seconds": getattr(r1, "server_inference_seconds", None),
    }


def _compute_token_distribution(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "median": None, "p95": None, "min": None, "max": None}
    s = _summarize_numeric([float(v) for v in values])
    return {
        "count": s["count"],
        "median": s["median"],
        "p95": s["p95"],
        "min": int(s["min"]) if s["min"] is not None else None,
        "max": int(s["max"]) if s["max"] is not None else None,
    }


def run_rerank(
    *,
    output_dir: Path | str = DEFAULT_PHASE34_DIR,
    authorized_remote_candidates: bool = False,
    batch_size: int | None = None,
    progress_every: int = 10,
    env_file: Path | str | None = Path(".env"),
    provider: Any | None = None,
) -> dict[str, Any]:
    """Execute authorized live Cross-Encoder reranking with atomic cache & resume."""
    if not authorized_remote_candidates:
        raise PermissionError(
            "Refusing to transmit retrieved patent candidate texts to a remote reranker "
            "without explicit authorization (--authorized-remote-candidates)."
        )
    out = Path(output_dir)
    cfg = load_reranker_config(env_file=env_file, require_base_url=(provider is None))
    if batch_size is not None:
        cfg = replace(cfg, batch_size=int(batch_size))
    prov = provider if provider is not None else create_reranker_provider(cfg)
    health = prov.health_check()

    cache_path = out / ".cache" / "reranker_scores_cache.json"
    cache = RerankerScoreCache(cache_path)
    service = CrossEncoderRerankingService(
        prov,
        model_id=cfg.model,
        max_length=cfg.max_length,
        normalize=cfg.normalize,
        model_revision=getattr(health, "model_revision", None),
        precision=getattr(health, "precision", None),
        cache=cache,
    )

    manifest = _read_json(out / "dataset_manifest.json") if (out / "dataset_manifest.json").is_file() else {}
    total_unique_target = int((manifest.get("workload_summary") or {}).get("combined_unique_pairs") or 0)

    perf_records: dict[str, list[dict[str, Any]]] = {"patent_level": [], "element_level": []}
    trunc_summary: dict[str, dict[str, Any]] = {}
    t_start = time.perf_counter()
    completed_unique_keys: set[tuple[str, str]] = set()
    total_cache_hits = 0
    total_new_scored = 0
    new_api_calls = 0
    successful_requests = 0
    failed_requests = 0
    peak_gpu_mem: float | None = getattr(health, "gpu_memory_allocated_mb", None)

    try:
        for folder in ("patent_level", "element_level"):
            pairs_doc = _read_json(out / folder / "query_candidate_pairs.json")
            orig_doc = _read_json(out / folder / "original_rankings.json")
            text_map: dict[tuple[str, str], str] = {
                (str(p["query_id"]), str(p["candidate_id"])): str(p["candidate_text"])
                for p in pairs_doc["pairs"]
            }
            reranked_by_cfg: dict[str, list[dict[str, Any]]] = {}
            scores_export: list[dict[str, Any]] = []
            seen_score_keys: set[tuple[str, str]] = set()
            q_tok_lens: list[int] = []
            c_tok_lens: list[int] = []
            pair_tok_lens: list[int] = []
            untrunc_tok_lens: list[int] = []
            t_counts = {"truncated_pairs": 0, "query_truncated": 0, "candidate_truncated": 0}
            tel_sources: Counter[str] = Counter()
            processed_q = 0

            for cfg_name, q_entries in orig_doc["configs"].items():
                cfg_out = []
                for qe in q_entries:
                    qid = str(qe["query_id"])
                    qtext = str(qe["query_text"])
                    cands = list(qe["results"])
                    cand_texts = {str(c["candidate_id"]): text_map[(qid, str(c["candidate_id"]))] for c in cands}
                    try:
                        reranked, tel = service.rerank(
                            qtext,
                            cands,
                            cand_texts,
                            final_top_k=None,
                            inference_configuration=f"{folder}_{pairs_doc['representation']}",
                        )
                    except RerankerServiceError:
                        failed_requests += 1
                        raise
                    processed_q += 1
                    total_cache_hits += int(tel.get("cache_hits", 0))
                    scored_now = int(tel.get("scored_pairs", 0))
                    total_new_scored += scored_now
                    if scored_now > 0:
                        est_batches = max(1, math.ceil(scored_now / float(cfg.batch_size)))
                        new_api_calls += est_batches
                        successful_requests += est_batches
                    gpu_mem = tel.get("gpu_memory_allocated_mb")
                    if gpu_mem is not None:
                        peak_gpu_mem = gpu_mem if peak_gpu_mem is None else max(peak_gpu_mem, float(gpu_mem))

                    perf_records[folder].append({
                        "remote_embedding_seconds": tel["latency_seconds"] if scored_now > 0 else 0.0,
                        "db_retrieval_seconds": tel.get("server_inference_seconds"),
                        "end_to_end_seconds": tel["latency_seconds"],
                        "cache_hit": scored_now == 0,
                        "error": None,
                        "is_timeout": False,
                    })
                    r_dicts = [r.to_dict() for r in reranked]
                    for rd in r_dicts:
                        sk = (qid, str(rd["candidate_id"]))
                        completed_unique_keys.add(sk)
                        if sk not in seen_score_keys:
                            seen_score_keys.add(sk)
                            if rd.get("truncated"):
                                t_counts["truncated_pairs"] += 1
                            if rd.get("query_truncated"):
                                t_counts["query_truncated"] += 1
                            if rd.get("candidate_truncated"):
                                t_counts["candidate_truncated"] += 1
                            if rd.get("token_length") is not None:
                                pair_tok_lens.append(int(rd["token_length"]))
                            if rd.get("query_token_length") is not None:
                                q_tok_lens.append(int(rd["query_token_length"]))
                            if rd.get("candidate_token_length") is not None:
                                c_tok_lens.append(int(rd["candidate_token_length"]))
                            if rd.get("untruncated_token_length") is not None:
                                untrunc_tok_lens.append(int(rd["untruncated_token_length"]))
                            tel_sources[str(rd.get("telemetry_source") or "unknown")] += 1
                            scores_export.append({
                                "query_id": qid,
                                "candidate_id": rd["candidate_id"],
                                "reranker_score": rd["reranker_score"],
                                "token_length": rd["token_length"],
                                "query_token_length": rd.get("query_token_length"),
                                "candidate_token_length": rd.get("candidate_token_length"),
                                "untruncated_token_length": rd.get("untruncated_token_length"),
                                "truncated": rd["truncated"],
                                "query_truncated": rd["query_truncated"],
                                "candidate_truncated": rd["candidate_truncated"],
                                "telemetry_source": rd.get("telemetry_source"),
                            })
                    cfg_out.append({
                        "query_id": qid,
                        "query_type": qe.get("query_type"),
                        "telemetry": tel,
                        "results": r_dicts,
                    })
                    if progress_every > 0 and processed_q % progress_every == 0:
                        elapsed = time.perf_counter() - t_start
                        rate = total_new_scored / elapsed if elapsed > 0 and total_new_scored > 0 else 0.0
                        rem = max(0, total_unique_target - len(completed_unique_keys)) if total_unique_target else 0
                        eta = (rem / rate) if rate > 0 else None
                        retries = getattr(getattr(prov, "client", None), "total_retries_used", 0)
                        print(
                            f"[{folder}] q={processed_q} cfg={cfg_name} "
                            f"completed_unique={len(completed_unique_keys)} rem={rem} "
                            f"cache_hits={total_cache_hits} new_scored={total_new_scored} "
                            f"api_calls={new_api_calls} ok={successful_requests} err={failed_requests} "
                            f"retries={retries} elapsed={elapsed:.1f}s eta={f'{eta:.1f}s' if eta is not None else 'n/a'}",
                            flush=True,
                        )
                reranked_by_cfg[cfg_name] = cfg_out

            trunc_summary[folder] = {
                "unique_pairs": len(seen_score_keys),
                **t_counts,
                "truncation_rate": round(t_counts["truncated_pairs"] / float(len(seen_score_keys)), 6) if seen_score_keys else 0.0,
                "query_token_lengths": _compute_token_distribution(q_tok_lens),
                "candidate_token_lengths": _compute_token_distribution(c_tok_lens),
                "pair_token_lengths": _compute_token_distribution(pair_tok_lens),
                "untruncated_pair_token_lengths": _compute_token_distribution(untrunc_tok_lens),
                "telemetry_sources": dict(tel_sources),
            }
            _write_json(out / folder / "reranker_scores.json", {
                "model": cfg.model,
                "model_revision": getattr(health, "model_revision", None),
                "precision": getattr(health, "precision", None),
                "max_length": cfg.max_length,
                "normalized": cfg.normalize,
                "truncation_summary": trunc_summary[folder],
                "scores": scores_export,
            })
            _write_json(out / folder / "reranked_rankings.json", {
                "schema_version": PHASE34_SCHEMA_VERSION,
                "model": cfg.model,
                "representation": pairs_doc["representation"],
                "configs": reranked_by_cfg,
            })
    except Exception as exc:
        elapsed = time.perf_counter() - t_start
        cache.save()
        rem = max(0, total_unique_target - len(cache)) if total_unique_target else None
        _write_json(out / "run_metadata.json", {
            "schema_version": PHASE34_SCHEMA_VERSION,
            "status": "interrupted",
            "executed_at": _utc_now_iso(),
            "elapsed_seconds": round(elapsed, 3),
            "error_type": type(exc).__name__,
            "error_message": str(exc)[:300],
            "cache_entries_preserved": len(cache),
            "remaining_unique_pairs_estimate": rem,
            "failed_requests": failed_requests,
            "retries_used": getattr(getattr(prov, "client", None), "total_retries_used", 0),
            "config": cfg.to_safe_dict(),
        })
        raise

    wall_seconds = round(time.perf_counter() - t_start, 3)
    retries_used = getattr(getattr(prov, "client", None), "total_retries_used", 0)
    perf = {
        "schema_version": PHASE34_SCHEMA_VERSION,
        "status": "completed",
        "executed_at": _utc_now_iso(),
        "wall_clock_seconds": wall_seconds,
        "gpu": getattr(health, "gpu", None),
        "device": getattr(health, "device", None),
        "precision": getattr(health, "precision", None),
        "model_revision": getattr(health, "model_revision", None),
        "batch_size": cfg.batch_size,
        "cache_entries": len(cache),
        "total_cache_hits": total_cache_hits,
        "total_new_scored_pairs": total_new_scored,
        "effective_pairs_per_second": round(total_new_scored / wall_seconds, 3) if wall_seconds > 0 and total_new_scored > 0 else None,
        "new_api_calls": new_api_calls,
        "successful_requests": successful_requests,
        "failed_requests": failed_requests,
        "retries_used": retries_used,
        "peak_gpu_memory_allocated_mb": peak_gpu_mem,
        "truncation_summary": trunc_summary,
        "patent_level": summarize_latencies(perf_records["patent_level"]),
        "element_level": summarize_latencies(perf_records["element_level"]),
    }
    _write_json(out / "inference_performance.json", perf)
    _write_json(out / "run_metadata.json", {
        "schema_version": PHASE34_SCHEMA_VERSION,
        "status": "completed",
        "executed_at": _utc_now_iso(),
        "wall_clock_seconds": wall_seconds,
        "health": {
            "status": health.status,
            "device": health.device,
            "gpu": health.gpu,
            "model": health.model,
            "model_revision": health.model_revision,
            "precision": health.precision,
            "max_length": health.max_length,
            "auth_required": getattr(health, "auth_required", None),
            "gpu_memory_allocated_mb": getattr(health, "gpu_memory_allocated_mb", None),
        },
        "config": cfg.to_safe_dict(),
        "workload_execution": {
            "cache_entries": len(cache),
            "total_cache_hits": total_cache_hits,
            "total_new_scored_pairs": total_new_scored,
            "new_api_calls": new_api_calls,
            "failed_requests": failed_requests,
            "retries_used": retries_used,
        },
    })
    return perf


def _expand_qrels_v3(
    *,
    queries: Sequence[Mapping[str, Any]],
    base_pool_doc: Mapping[str, Any],
    base_qrels_doc: Mapping[str, Any],
    reranked_configs: Mapping[str, Sequence[Mapping[str, Any]]],
    is_patent: bool,
    eval_depth: int = 20,
    patent_lookup: Mapping[str, Mapping[str, Any]] | None = None,
    element_lookup: Mapping[str, Mapping[str, Any]] | None = None,
    extra_top_ids_by_query: Mapping[str, Sequence[str]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, str]]]:
    preserved = [dict(r, pool_version=r.get("pool_version", "phase_3_3_v2")) for r in base_qrels_doc.get("judgments") or ()]
    known = {(str(r["query_id"]), str(r["candidate_id"])) for r in preserved}
    q_by_id = {str(q["query_id"]): q for q in queries}
    new_judgments: list[dict[str, Any]] = []
    added_by_q: dict[str, list[dict[str, Any]]] = {}

    def _maybe_add(qid: str, cand_raw: Mapping[str, Any], source_tag: str) -> None:
        cid = str(cand_raw["candidate_id"])
        if (qid, cid) in known:
            return
        known.add((qid, cid))
        qobj = q_by_id.get(qid, {})
        cand_copy = dict(cand_raw)
        if is_patent:
            if patent_lookup and cid in patent_lookup:
                cand_copy.setdefault("all_elements", patent_lookup[cid].get("all_elements", []))
                cand_copy.setdefault("title", patent_lookup[cid].get("title"))
                cand_copy.setdefault("definition_context", patent_lookup[cid].get("definition_context", ""))
            grade, src, just, conf, rel = _propose_patent_relevance(qobj, cand_copy)
        else:
            if element_lookup and cid in element_lookup:
                cand_copy.setdefault("element_name", element_lookup[cid].get("element_name", ""))
                cand_copy.setdefault("title", element_lookup[cid].get("title"))
                cand_copy.setdefault("definition_preview", element_lookup[cid].get("definition_preview", ""))
            grade, src, just, conf, rel = _propose_element_relevance(qobj, cand_copy)
        rec = validate_qrel_record({
            "query_id": qid,
            "candidate_id": cid,
            "relevance_grade": grade,
            "judgment_source": src,
            "evidence": source_tag,
            "justification": just,
            "confidence": conf,
            "relationship_assessment": rel,
            "human_review_status": "pending",
            "pool_version": "phase_3_4_v3_added",
        })
        new_judgments.append(rec)
        added_by_q.setdefault(qid, []).append(rec)

    for _, q_entries in reranked_configs.items():
        for qe in q_entries:
            qid = str(qe["query_id"])
            for item in list(qe.get("results") or ())[:eval_depth]:
                _maybe_add(qid, item, "phase_3_4_rerank_promoted_top20")

    if extra_top_ids_by_query:
        for qid, cids in extra_top_ids_by_query.items():
            for cid in cids:
                _maybe_add(str(qid), {"candidate_id": str(cid)}, "phase_3_4_depth_prefix_top20")

    all_judgments = sorted(preserved + new_judgments, key=lambda r: (str(r["query_id"]), str(r["candidate_id"])))
    dist = Counter(r.get("relevance_grade") for r in all_judgments)
    qrels_v3 = {
        "schema_version": PHASE34_SCHEMA_VERSION,
        "qrels_version": "retrieval_qrels_v3",
        "base_qrels_version": "retrieval_qrels_v2",
        "generated_at": _utc_now_iso(),
        "summary": {
            "total_records": len(all_judgments),
            "preserved_phase33_count": len(preserved),
            "added_phase34_count": len(new_judgments),
            "confirmed_count": sum(1 for r in all_judgments if r["human_review_status"] == "confirmed"),
            "pending_count": sum(1 for r in all_judgments if r["human_review_status"] == "pending"),
            "grade_distribution": {str(k): dist.get(k, 0) for k in (0, 1, 2, 3)},
        },
        "judgments": all_judgments,
    }
    pool_doc = {
        "schema_version": PHASE34_SCHEMA_VERSION,
        "base_judgments_preserved": len(preserved),
        "new_candidates_added": len(new_judgments),
        "total_candidates": len(all_judgments),
        "added_by_query": {k: len(v) for k, v in sorted(added_by_q.items())},
    }
    csv_rows = [
        {
            "query_id": str(r["query_id"]),
            "candidate_id": str(r["candidate_id"]),
            "proposed_relevance_grade": str(r["relevance_grade"]),
            "evidence_source": str(r["judgment_source"]),
            "relevance_justification": str(r.get("justification") or ""),
            "confidence": str(r.get("confidence") or ""),
            "human_review_status": str(r["human_review_status"]),
            "human_relevance_grade": str(r["relevance_grade"]) if r["human_review_status"] == "confirmed" else "",
            "human_notes": str(r.get("human_notes") or ""),
            "pool_version": str(r.get("pool_version") or ""),
        }
        for r in all_judgments
    ]
    return pool_doc, qrels_v3, csv_rows


def _paired_bootstrap_ci(
    deltas: Sequence[float],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Seeded query-level paired bootstrap 95% confidence interval for mean metric delta."""
    n = len(deltas)
    if n == 0:
        return {"n_queries": 0, "mean_delta": None, "ci_low": None, "ci_high": None, "n_bootstrap": n_bootstrap, "seed": seed}
    mean_obs = sum(deltas) / float(n)
    if n == 1:
        return {"n_queries": 1, "mean_delta": round(mean_obs, 6), "ci_low": round(mean_obs, 6), "ci_high": round(mean_obs, 6), "n_bootstrap": n_bootstrap, "seed": seed}
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_bootstrap):
        sample_sum = sum(deltas[rng.randrange(n)] for _ in range(n))
        boot_means.append(sample_sum / float(n))
    lo = _percentile_linear(boot_means, 100.0 * (alpha / 2.0))
    hi = _percentile_linear(boot_means, 100.0 * (1.0 - alpha / 2.0))
    return {
        "n_queries": n,
        "mean_delta": round(mean_obs, 6),
        "ci_low": round(lo, 6) if lo is not None else None,
        "ci_high": round(hi, 6) if hi is not None else None,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
    }


def _first_relevant_rank(ranked_ids: Sequence[str], qrels: Mapping[str, int | None], threshold: int = PRIMARY_RELEVANCE_THRESHOLD) -> int | None:
    for rank, cid in enumerate(ranked_ids, start=1):
        g = qrels.get(cid)
        if g is not None and g >= threshold:
            return rank
    return None


def _analyze_ranking_changes(
    *,
    task_name: str,
    cfg_name: str,
    orig_by_q: Mapping[str, Sequence[str]],
    re_by_q: Mapping[str, Sequence[str]],
    ev_base: Mapping[str, Any],
    ev_re: Mapping[str, Any],
    qmap: Mapping[str, Mapping[str, int | None]],
    query_meta: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    wins = losses = ties = 0
    ndcg_deltas: list[float] = []
    promoted = {str(k): 0 for k in (5, 10, 20)}
    demoted = {str(k): 0 for k in (5, 10, 20)}
    nonrel_removed = {str(k): 0 for k in (5, 10, 20)}
    q_rows: list[dict[str, Any]] = []

    for qid in sorted(orig_by_q.keys()):
        b_list = list(orig_by_q[qid])
        r_list = list(re_by_q[qid])
        qrels = qmap.get(qid, {})
        rel_set = {cid for cid, g in qrels.items() if g is not None and g >= PRIMARY_RELEVANCE_THRESHOLD}

        b_ndcg = ev_base["per_query"][qid]["ndcg"]["10"]
        r_ndcg = ev_re["per_query"][qid]["ndcg"]["10"]
        delta = None
        if b_ndcg is not None and r_ndcg is not None:
            delta = r_ndcg - b_ndcg
            ndcg_deltas.append(delta)
            if delta > 1e-9:
                wins += 1
            elif delta < -1e-9:
                losses += 1
            else:
                ties += 1

        for k in (5, 10, 20):
            b_top = set(b_list[:k])
            r_top = set(r_list[:k])
            promoted[str(k)] += len((r_top - b_top) & rel_set)
            demoted[str(k)] += len((b_top - r_top) & rel_set)
            b_nonrel = {cid for cid in b_top if qrels.get(cid) is not None and qrels[cid] < PRIMARY_RELEVANCE_THRESHOLD}
            r_nonrel = {cid for cid in r_top if qrels.get(cid) is not None and qrels[cid] < PRIMARY_RELEVANCE_THRESHOLD}
            nonrel_removed[str(k)] += len(b_nonrel - r_nonrel)

        first_b = _first_relevant_rank(b_list, qrels)
        first_r = _first_relevant_rank(r_list, qrels)
        q_rows.append({
            "task": task_name,
            "config": cfg_name,
            "query_id": qid,
            "category_or_type": query_meta.get(qid, {}).get("query_category") or query_meta.get(qid, {}).get("query_type") or "",
            "base_nDCG@10": round(b_ndcg, 6) if b_ndcg is not None else "",
            "reranked_nDCG@10": round(r_ndcg, 6) if r_ndcg is not None else "",
            "delta_nDCG@10": round(delta, 6) if delta is not None else "",
            "base_P@10": round(ev_base["per_query"][qid]["precision"]["10"], 6),
            "reranked_P@10": round(ev_re["per_query"][qid]["precision"]["10"], 6),
            "base_first_rel_rank": first_b if first_b is not None else "",
            "reranked_first_rel_rank": first_r if first_r is not None else "",
        })

    info = {
        "ndcg10_wins_losses_ties": {"wins": wins, "losses": losses, "ties": ties},
        "ndcg10_paired_bootstrap_95ci": _paired_bootstrap_ci(ndcg_deltas, n_bootstrap=2000, seed=42),
        "relevant_promoted_into_topk": promoted,
        "relevant_demoted_outside_topk": demoted,
        "non_relevant_removed_from_topk": nonrel_removed,
    }
    return info, q_rows


def _build_truncation_report(perf: Mapping[str, Any], out: Path) -> None:
    trunc = perf.get("truncation_summary") or {}
    lines = [
        "# Phase 3.4 Truncation Analysis Report",
        "",
        "Default max sequence length: `1024` tokens (`BAAI/bge-reranker-v2-m3`, XLM-RoBERTa pair encoding).",
        "",
        "| Task | Unique Pairs | Truncated Pairs | Trunc Rate | Query Trunc | Cand Trunc | Pair Med / P95 / Max | Query Med / P95 / Max | Cand Med / P95 / Max | Telemetry Source |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |",
    ]
    for folder in ("patent_level", "element_level"):
        ts = trunc.get(folder) or {}
        if not ts:
            continue
        def _dist(d: Mapping[str, Any]) -> str:
            if not d or d.get("count", 0) == 0:
                return "n/a"
            return f"{_fmt(d.get('median'), 1)} / {_fmt(d.get('p95'), 1)} / {d.get('max')}"
        lines.append(
            f"| {folder} | {ts.get('unique_pairs', 'n/a')} | {ts.get('truncated_pairs', 'n/a')} | "
            f"{_fmt(ts.get('truncation_rate'), 4)} | {ts.get('query_truncated', 'n/a')} | {ts.get('candidate_truncated', 'n/a')} | "
            f"{_dist(ts.get('pair_token_lengths') or {})} | {_dist(ts.get('query_token_lengths') or {})} | "
            f"{_dist(ts.get('candidate_token_lengths') or {})} | `{ts.get('telemetry_sources', {})}` |"
        )
    lines.extend([
        "",
        "> **Note:** Patent-level `all_elements` lists are substantially longer than element-level `name_only` strings. Any `n/a` entries indicate older cached telemetry fields omitted separate query/candidate counts.",
    ])
    (out / "truncation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_performance_report(perf: Mapping[str, Any], wl: Mapping[str, Any], out: Path) -> None:
    lines = [
        "# Phase 3.4 Performance & Computational Cost Report",
        "",
        f"- **Device / GPU:** `{perf.get('device')}` / `{perf.get('gpu')}`",
        f"- **Precision:** `{perf.get('precision')}`",
        f"- **Batch Size:** `{perf.get('batch_size')}`",
        f"- **Model Revision:** `{perf.get('model_revision')}`",
        f"- **Peak GPU Memory Allocated (MB):** `{perf.get('peak_gpu_memory_allocated_mb')}`",
        f"- **Combined Requested / Unique / Reused Pairs:** `{wl.get('combined_total_requested', 0)}` / `{wl.get('combined_unique_pairs', 0)}` / `{wl.get('combined_cache_reuse', 0)}`",
        f"- **Total New Scored Pairs:** `{perf.get('total_new_scored_pairs')}`",
        f"- **Total Cache Hits (Run):** `{perf.get('total_cache_hits')}`",
        f"- **Offline Benchmark Wall-Clock Time (s):** `{perf.get('wall_clock_seconds')}`",
        f"- **Effective Throughput (pairs/s):** `{perf.get('effective_pairs_per_second')}`",
        f"- **API Calls / Successful / Failed / Retries:** `{perf.get('new_api_calls')}` / `{perf.get('successful_requests')}` / `{perf.get('failed_requests')}` / `{perf.get('retries_used')}`",
        "",
        "| Task | Cold Queries | Warm (Cached) Queries | Cold Remote Med (s) | Cold Remote P95 (s) | Server Infer Med (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for folder in ("patent_level", "element_level"):
        pf = perf.get(folder) or {}
        if not pf:
            continue
        cr = pf.get("cold_remote_embedding_seconds") or {}
        si = pf.get("db_retrieval_seconds") or {}
        lines.append(
            f"| {folder} | {pf.get('cold_count', 0)} | {pf.get('warm_count', 0)} | "
            f"{_fmt(cr.get('median'), 3)} | {_fmt(cr.get('p95'), 3)} | {_fmt(si.get('median'), 3)} |"
        )
    lines.extend([
        "",
        "> **Disclosure:** Offline benchmark wall-clock time reuses precomputed Phase 3.2/3.3 Top-50 rankings and is **not** equivalent to full online end-to-end RAG latency.",
    ])
    (out / "performance_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _evaluate_subset(
    *,
    task_label: str,
    task_key: str,
    orig_doc: Mapping[str, Any],
    rerank_doc: Mapping[str, Any],
    eval_qids: Sequence[str],
    qmap: Mapping[str, Mapping[str, int | None]],
    query_meta: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    eval_set = set(eval_qids)
    comp_configs: dict[str, Any] = {}
    changes_map: dict[str, Any] = {}
    comp_csv_rows: list[dict[str, Any]] = []
    q_csv_rows: list[dict[str, Any]] = []
    md_lines = [
        f"## {task_label}",
        "| Candidate Retrieval | Reranker | P@5 | P@10 | P@20 | R@5 | R@10 | R@20 | MRR@10 | nDCG@5 | nDCG@10 | nDCG@20 | Hit@10 | Cov@10 | n(Rel) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cfg_name in orig_doc["configs"]:
        orig_ids = {
            str(q["query_id"]): [str(r["candidate_id"]) for r in q["results"]]
            for q in orig_doc["configs"][cfg_name]
            if str(q["query_id"]) in eval_set
        }
        re_ids = {
            str(q["query_id"]): [str(r["candidate_id"]) for r in q["results"]]
            for q in rerank_doc["configs"][cfg_name]
            if str(q["query_id"]) in eval_set
        }
        ev_b = evaluate_ranking_set(
            orig_ids, qmap, ks=DEFAULT_EVAL_KS, recall_coverage_ks=(50,),
            threshold=PRIMARY_RELEVANCE_THRESHOLD, query_metadata=query_meta,
        )
        ev_r = evaluate_ranking_set(
            re_ids, qmap, ks=DEFAULT_EVAL_KS, recall_coverage_ks=(50,),
            threshold=PRIMARY_RELEVANCE_THRESHOLD, query_metadata=query_meta,
        )
        ch_info, q_rows = _analyze_ranking_changes(
            task_name=task_key, cfg_name=cfg_name,
            orig_by_q=orig_ids, re_by_q=re_ids,
            ev_base=ev_b, ev_re=ev_r, qmap=qmap, query_meta=query_meta,
        )
        changes_map[cfg_name] = ch_info
        q_csv_rows.extend(q_rows)
        comp_configs[cfg_name] = {"baseline": ev_b, "reranked": ev_r}

        for tag, ev in (("None", ev_b), ("BGE-M3", ev_r)):
            m5 = ev["overall"]["metrics"]["5"]
            m10 = ev["overall"]["metrics"]["10"]
            m20 = ev["overall"]["metrics"]["20"]
            n_rel = ev["overall"]["queries_with_relevant"]
            md_lines.append(
                f"| {cfg_name} | {tag} | {_fmt(m5['P@5'])} | {_fmt(m10['P@10'])} | {_fmt(m20['P@20'])} | "
                f"{_fmt(m5['R@5'])} | {_fmt(m10['R@10'])} | {_fmt(m20['R@20'])} | "
                f"{_fmt(m10['MRR@10'])} | {_fmt(m5['nDCG@5'])} | {_fmt(m10['nDCG@10'])} | {_fmt(m20['nDCG@20'])} | "
                f"{_fmt(m10['HitRate@10'])} | {_fmt(m10['JudgmentCoverage@10'])} | {n_rel} |"
            )
            comp_csv_rows.append({
                "task": task_key,
                "config": cfg_name,
                "reranker": tag,
                "queries_total": ev["overall"]["queries_total"],
                "queries_with_relevant": n_rel,
                "P@5": m5["P@5"], "P@10": m10["P@10"], "P@20": m20["P@20"],
                "R@5": m5["R@5"], "R@10": m10["R@10"], "R@20": m20["R@20"],
                "MRR@10": m10["MRR@10"],
                "nDCG@5": m5["nDCG@5"], "nDCG@10": m10["nDCG@10"], "nDCG@20": m20["nDCG@20"],
                "HitRate@10": m10["HitRate@10"],
                "JudgmentCoverage@10": m10["JudgmentCoverage@10"],
            })
    md_lines.append("")
    return {"configs": comp_configs}, changes_map, comp_csv_rows, q_csv_rows, md_lines


def evaluate_reranking(
    *,
    phase32_dir: Path | str = DEFAULT_PHASE32_DIR,
    phase33_dir: Path | str = DEFAULT_PHASE33_DIR,
    output_dir: Path | str = DEFAULT_PHASE34_DIR,
    env_file: Path | str | None = None,
    patent_lookup: Mapping[str, Mapping[str, Any]] | None = None,
    element_lookup: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare before-and-after reranking metrics fairly against identical `qrels_v3`."""
    p32 = Path(phase32_dir)
    p33 = Path(phase33_dir)
    out = Path(output_dir)

    if env_file is not None and patent_lookup is None and element_lookup is None:
        patent_lookup, element_lookup = _load_canonical_texts_from_postgres(env_file=env_file)

    patent_ds = _read_json(p32 / "patent_level" / "queries.json")
    element_ds = _read_json(p32 / "element_level" / "queries.json")
    p_ctrl_ids = [str(q["query_id"]) for q in patent_ds["controlled_queries"]]
    p_e2e_ids = [str(q["query_id"]) for q in patent_ds["end_to_end_ai_queries"]]
    p_all_qs = list(patent_ds["controlled_queries"]) + list(patent_ds["end_to_end_ai_queries"])
    e_all_qs = list(element_ds["queries"])
    e_all_ids = [str(q["query_id"]) for q in e_all_qs]

    p_meta = {str(q["query_id"]): dict(q) for q in p_all_qs}
    e_meta = {str(q["query_id"]): dict(q) for q in e_all_qs}

    manifest = _read_json(out / "dataset_manifest.json") if (out / "dataset_manifest.json").is_file() else {}
    perf = _read_json(out / "inference_performance.json") if (out / "inference_performance.json").is_file() else {}

    all_comp_rows: list[dict[str, Any]] = []
    all_q_rows: list[dict[str, Any]] = []
    cat_csv_rows: list[dict[str, Any]] = []
    elem_primary_cat_deltas: list[dict[str, Any]] = []
    ranking_changes: dict[str, Any] = {}
    depth_sensitivity: dict[str, Any] = {"depths": list(RERANK_DEPTHS)}
    integrity_checks: dict[str, Any] = {}
    qrels_summaries: dict[str, Any] = {}

    report_lines = [
        "# Phase 3.4 Cross-Encoder Reranking Benchmark Report (BAAI/bge-reranker-v2-m3)",
        "",
        "> **Status:** Provisional (`retrieval_qrels_v3`, `human_review_status='pending'`, **0 fabricated confirmed rows**). Before-and-after pairs share identical candidate sets and identical `qrels_v3`. Recall values are **pooled Recall**, not exhaustive corpus Recall.",
        "",
    ]
    summary_payload: dict[str, Any] = {
        "schema_version": PHASE34_SCHEMA_VERSION,
        "evaluated_at": _utc_now_iso(),
        "workload_summary": manifest.get("workload_summary") or {},
        "performance": perf,
    }

    for folder, is_patent, qs, subsets in (
        (
            "patent_level", True, p_all_qs,
            [("Patent-Level (Controlled Expert Queries)", "patent_level_controlled", p_ctrl_ids),
             ("Patent-Level (Phase 2.6 AI-Generated Queries — Separate, Not Human-Approved)", "patent_level_ai_e2e", p_e2e_ids)],
        ),
        (
            "element_level", False, e_all_qs,
            [("Element-Level (All Frozen Queries)", "element_level", e_all_ids)],
        ),
    ):
        orig_doc = _read_json(out / folder / "original_rankings.json")
        rerank_doc = _read_json(out / folder / "reranked_rankings.json")
        base_pool = _read_json(p33 / folder / "expanded_candidate_pool.json")
        base_qrels = _read_json(p33 / folder / "qrels_v2.json")

        # Build score lookup from reranked_rankings for offline depth-prefix expansion & evaluation
        scores_by_q: dict[str, dict[str, dict[str, Any]]] = {}
        for _, q_entries in rerank_doc["configs"].items():
            for qe in q_entries:
                qid = str(qe["query_id"])
                scores_by_q.setdefault(qid, {})
                for item in qe.get("results") or ():
                    scores_by_q[qid][str(item["candidate_id"])] = {"score": float(item["reranker_score"])}

        # Precompute depth-prefix top-20 candidates so qrels_v3 covers depth comparisons fairly too
        extra_top20: dict[str, list[str]] = {}
        for cfg_name, q_entries in orig_doc["configs"].items():
            for qe in q_entries:
                qid = str(qe["query_id"])
                cands = list(qe.get("results") or ())
                if not cands:
                    continue
                for depth in RERANK_DEPTHS:
                    if all(str(c["candidate_id"]) in scores_by_q.get(qid, {}) for c in cands[:min(depth, len(cands))]):
                        pref = rerank_prefix_with_scores(cands, scores_by_q[qid], rerank_depth=depth)
                        extra_top20.setdefault(qid, []).extend(pref[:20])

        pool_doc, qrels_v3, review_rows = _expand_qrels_v3(
            queries=qs, base_pool_doc=base_pool, base_qrels_doc=base_qrels,
            reranked_configs=rerank_doc["configs"], is_patent=is_patent,
            patent_lookup=patent_lookup if is_patent else None,
            element_lookup=element_lookup if not is_patent else None,
            extra_top_ids_by_query=extra_top20,
        )
        _write_json(out / folder / "expanded_candidate_pool.json", pool_doc)
        _write_json(out / folder / "qrels_v3.json", qrels_v3)
        _write_csv(out / folder / "human_review.csv", review_rows)
        qrels_summaries[folder] = qrels_v3["summary"]

        qmap: dict[str, dict[str, int | None]] = {}
        for r in qrels_v3["judgments"]:
            qmap.setdefault(str(r["query_id"]), {})[str(r["candidate_id"])] = r.get("relevance_grade")

        # Integrity verification: exact candidate-set membership & Recall@50 invariance
        membership_ok = True
        r50_invariance_ok = True
        mismatches: list[str] = []
        for cfg_name in orig_doc["configs"]:
            orig_map = {str(q["query_id"]): [str(r["candidate_id"]) for r in q["results"]] for q in orig_doc["configs"][cfg_name]}
            re_map = {str(q["query_id"]): [str(r["candidate_id"]) for r in q["results"]] for q in rerank_doc["configs"][cfg_name]}
            for qid, b_ids in orig_map.items():
                r_ids = re_map.get(qid, [])
                if set(b_ids) != set(r_ids) or len(b_ids) != len(r_ids):
                    membership_ok = False
                    mismatches.append(f"{folder}/{cfg_name}/{qid}: membership mismatch")
                br50 = recall_at_k(b_ids, qmap.get(qid, {}), 50, threshold=PRIMARY_RELEVANCE_THRESHOLD)
                rr50 = recall_at_k(r_ids, qmap.get(qid, {}), 50, threshold=PRIMARY_RELEVANCE_THRESHOLD)
                if br50 != rr50:
                    r50_invariance_ok = False
                    mismatches.append(f"{folder}/{cfg_name}/{qid}: Recall@50 changed {br50} vs {rr50}")
        integrity_checks[folder] = {
            "candidate_membership_identical": membership_ok,
            "recall_at_50_invariant": r50_invariance_ok,
            "mismatches": mismatches,
        }

        folder_meta = p_meta if is_patent else e_meta
        folder_comp_export: dict[str, Any] = {"qrels_v3_summary": qrels_v3["summary"]}
        for task_label, task_key, eval_qids in subsets:
            if not eval_qids:
                continue
            sub_comp, sub_changes, c_rows, q_rows, md_block = _evaluate_subset(
                task_label=task_label, task_key=task_key,
                orig_doc=orig_doc, rerank_doc=rerank_doc,
                eval_qids=eval_qids, qmap=qmap, query_meta=folder_meta,
            )
            folder_comp_export[task_key] = sub_comp
            summary_payload[task_key] = sub_comp
            ranking_changes[task_key] = sub_changes
            all_comp_rows.extend(c_rows)
            all_q_rows.extend(q_rows)
            report_lines.extend(md_block)

            # Element-level category breakdown
            if task_key == "element_level":
                for cfg_name, pair in sub_comp["configs"].items():
                    b_cats = (pair["baseline"].get("breakdowns") or {}).get("by_category") or {}
                    r_cats = (pair["reranked"].get("breakdowns") or {}).get("by_category") or {}
                    for cat_name in sorted(set(b_cats.keys()) | set(r_cats.keys())):
                        bm10 = (b_cats.get(cat_name) or {}).get("metrics", {}).get("10", {})
                        rm10 = (r_cats.get(cat_name) or {}).get("metrics", {}).get("10", {})
                        bn = bm10.get("nDCG@10")
                        rn = rm10.get("nDCG@10")
                        delta = (rn - bn) if (bn is not None and rn is not None) else None
                        cat_row = {
                            "config": cfg_name,
                            "category": cat_name,
                            "queries_total": (b_cats.get(cat_name) or {}).get("queries_total", 0),
                            "base_nDCG@10": bn,
                            "reranked_nDCG@10": rn,
                            "ndcg10_delta": round(delta, 6) if delta is not None else None,
                            "base_P@10": bm10.get("P@10"),
                            "reranked_P@10": rm10.get("P@10"),
                            "base_MRR@10": bm10.get("MRR@10"),
                            "reranked_MRR@10": rm10.get("MRR@10"),
                        }
                        cat_csv_rows.append(cat_row)
                        if cfg_name == "hybrid_qwen3":
                            elem_primary_cat_deltas.append(cat_row)

            # Reranking depth sensitivity (offline prefix experiment reusing Top-50 scores)
            if task_key in {"patent_level_controlled", "element_level"}:
                eval_set = set(eval_qids)
                task_depth: dict[str, dict[str, Any]] = {}
                for cfg_name in orig_doc["configs"]:
                    cfg_depth: dict[str, Any] = {}
                    for depth in RERANK_DEPTHS:
                        pref_rankings: dict[str, list[str]] = {}
                        for qe in orig_doc["configs"][cfg_name]:
                            qid = str(qe["query_id"])
                            if qid not in eval_set:
                                continue
                            cands = list(qe.get("results") or ())
                            pref_rankings[qid] = rerank_prefix_with_scores(cands, scores_by_q.get(qid, {}), rerank_depth=depth)
                        ev_d = evaluate_ranking_set(
                            pref_rankings, qmap, ks=DEFAULT_EVAL_KS, recall_coverage_ks=(),
                            threshold=PRIMARY_RELEVANCE_THRESHOLD,
                        )
                        m5 = ev_d["overall"]["metrics"]["5"]
                        m10 = ev_d["overall"]["metrics"]["10"]
                        m20 = ev_d["overall"]["metrics"]["20"]
                        cfg_depth[str(depth)] = {
                            "P@5": m5["P@5"],
                            "P@10": m10["P@10"],
                            "R@10": m10["R@10"],
                            "R@20": m20["R@20"],
                            "MRR@10": m10["MRR@10"],
                            "nDCG@10": m10["nDCG@10"],
                            "scored_candidates_per_query": depth,
                        }
                    task_depth[cfg_name] = cfg_depth
                depth_sensitivity[task_key] = task_depth

        _write_json(out / folder / "model_comparison.json", folder_comp_export)

    summary_payload["qrels_v3_summaries"] = qrels_summaries
    summary_payload["ranking_changes"] = ranking_changes
    summary_payload["element_primary_category_deltas"] = elem_primary_cat_deltas
    summary_payload["depth_sensitivity"] = depth_sensitivity
    summary_payload["integrity_checks"] = integrity_checks

    # Add bootstrap summary section to benchmark_report.md
    report_lines.extend([
        "## Paired Bootstrap 95% Confidence Intervals (nDCG@10, query-level, seed=42, n=2000)",
        "| Task | Config | n | Mean Δ nDCG@10 | 95% CI Low | 95% CI High | Wins / Ties / Losses |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ])
    for task_key, cfg_map in ranking_changes.items():
        for cfg_name, info in cfg_map.items():
            ci = info["ndcg10_paired_bootstrap_95ci"]
            wlt = info["ndcg10_wins_losses_ties"]
            report_lines.append(
                f"| {task_key} | {cfg_name} | {ci['n_queries']} | {_fmt_signed(ci['mean_delta'])} | "
                f"{_fmt_signed(ci['ci_low'])} | {_fmt_signed(ci['ci_high'])} | {wlt['wins']} / {wlt['ties']} / {wlt['losses']} |"
            )
    report_lines.append("")

    # Depth sensitivity markdown report
    d_lines = [
        "# Phase 3.4 Reranking Depth Sensitivity Report",
        "",
        "Offline prefix reranking over already-scored Top-50 pools (zero extra remote inference). Candidates outside the reranked prefix retain their exact original relative ordering.",
        "",
    ]
    for task_key in ("patent_level_controlled", "element_level"):
        t_block = depth_sensitivity.get(task_key) or {}
        if not t_block:
            continue
        d_lines.extend([
            f"## {task_key}",
            "| Config | Depth | Scored/Q | P@5 | P@10 | R@10 | R@20 | MRR@10 | nDCG@10 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for cfg_name, d_map in t_block.items():
            for depth in RERANK_DEPTHS:
                dm = d_map.get(str(depth)) or {}
                d_lines.append(
                    f"| {cfg_name} | Top-{depth} | {depth} | {_fmt(dm.get('P@5'))} | {_fmt(dm.get('P@10'))} | "
                    f"{_fmt(dm.get('R@10'))} | {_fmt(dm.get('R@20'))} | {_fmt(dm.get('MRR@10'))} | {_fmt(dm.get('nDCG@10'))} |"
                )
        d_lines.append("")
    (out / "depth_sensitivity_report.md").write_text("\n".join(d_lines) + "\n", encoding="utf-8")
    _write_json(out / "depth_sensitivity.json", depth_sensitivity)

    # Error analysis markdown report (sanitized query IDs + category deltas)
    err_lines = [
        "# Phase 3.4 Improvement & Regression Analysis (Sanitized)",
        "",
        "## Element-Level Category Breakdown (Primary: `hybrid_qwen3` vs `+ BGE-M3`)",
        "| Category | n | Base nDCG@10 | Reranked nDCG@10 | Δ nDCG@10 | Base MRR@10 | Reranked MRR@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in elem_primary_cat_deltas:
        err_lines.append(
            f"| {r['category']} | {r['queries_total']} | {_fmt(r['base_nDCG@10'])} | "
            f"{_fmt(r['reranked_nDCG@10'])} | {_fmt_signed(r['ndcg10_delta'])} | "
            f"{_fmt(r['base_MRR@10'])} | {_fmt(r['reranked_MRR@10'])} |"
        )
    err_lines.append("")
    for task_key in ("patent_level_controlled", "element_level"):
        cfg_rows = [r for r in all_q_rows if r["task"] == task_key and r["delta_nDCG@10"] != ""]
        target_cfg = "hybrid_embeddinggemma" if task_key == "patent_level_controlled" else "hybrid_qwen3"
        primary_rows = [r for r in cfg_rows if r["config"] == target_cfg]
        if primary_rows:
            sorted_r = sorted(primary_rows, key=lambda x: float(x["delta_nDCG@10"]), reverse=True)
            err_lines.extend([f"## Top Gains & Regressions — {task_key} (`{target_cfg}`)", ""])
            err_lines.append("**Top 5 Gains:**")
            for r in sorted_r[:5]:
                err_lines.append(f"- `{r['query_id']}` ({r['category_or_type']}): Δ nDCG@10 = `{float(r['delta_nDCG@10']):+.4f}` (first rel rank: `{r['base_first_rel_rank']}` → `{r['reranked_first_rel_rank']}`)")
            err_lines.append("")
            err_lines.append("**Top 5 Regressions:**")
            for r in sorted_r[-5:][::-1]:
                err_lines.append(f"- `{r['query_id']}` ({r['category_or_type']}): Δ nDCG@10 = `{float(r['delta_nDCG@10']):+.4f}` (first rel rank: `{r['base_first_rel_rank']}` → `{r['reranked_first_rel_rank']}`)")
            err_lines.append("")
    (out / "error_analysis.md").write_text("\n".join(err_lines) + "\n", encoding="utf-8")

    _build_truncation_report(perf, out)
    _build_performance_report(perf, manifest.get("workload_summary") or {}, out)

    _write_json(out / "benchmark_summary.json", summary_payload)
    _write_json(out / "ranking_changes.json", ranking_changes)
    _write_json(out / "integrity_report.json", {
        "schema_version": PHASE34_SCHEMA_VERSION,
        "evaluated_at": _utc_now_iso(),
        "qrels_v3_summaries": qrels_summaries,
        "candidate_and_recall50_checks": integrity_checks,
        "all_checks_passed": all(
            v["candidate_membership_identical"] and v["recall_at_50_invariant"]
            for v in integrity_checks.values()
        ),
    })
    _write_csv(out / "reranking_comparison.csv", all_comp_rows)
    _write_csv(out / "before_after_comparison.csv", all_comp_rows)
    _write_csv(out / "query_level_comparison.csv", all_q_rows)
    _write_csv(out / "category_breakdown.csv", cat_csv_rows)
    (out / "benchmark_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    chart_paths = generate_phase34_charts(summary=summary_payload, output_dir=out / "charts")
    summary_payload["generated_charts"] = chart_paths
    return summary_payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ARIES Phase 3.4 Cross-Encoder Reranking Benchmark.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare-pairs", help="Prepare exact query-candidate pairs offline.")
    p_prep.add_argument("--phase32-dir", type=Path, default=DEFAULT_PHASE32_DIR)
    p_prep.add_argument("--phase33-dir", type=Path, default=DEFAULT_PHASE33_DIR)
    p_prep.add_argument("--output-dir", type=Path, default=DEFAULT_PHASE34_DIR)
    p_prep.add_argument("--all-seven", action="store_true")
    p_prep.add_argument("--env-file", type=Path, default=Path(".env"))

    p_chk = sub.add_parser("checkpoint-audit", help="Audit Phase 3.4 Stage 2 checkpoint & cache state.")
    p_chk.add_argument("--output-dir", type=Path, default=DEFAULT_PHASE34_DIR)

    p_smk = sub.add_parser("smoke-test", help="Run non-confidential synthetic Turkish reranker smoke test.")
    p_smk.add_argument("--env-file", type=Path, default=Path(".env"))

    p_run = sub.add_parser("run-rerank", help="Score pairs via authorized remote reranker endpoint.")
    p_run.add_argument("--output-dir", type=Path, default=DEFAULT_PHASE34_DIR)
    p_run.add_argument("--authorized-remote-candidates", action="store_true")
    p_run.add_argument("--batch-size", type=int, default=None)
    p_run.add_argument("--progress-every", type=int, default=10)
    p_run.add_argument("--env-file", type=Path, default=Path(".env"))

    p_eval = sub.add_parser("evaluate", help="Evaluate before-and-after metrics on harmonized qrels_v3.")
    p_eval.add_argument("--phase32-dir", type=Path, default=DEFAULT_PHASE32_DIR)
    p_eval.add_argument("--phase33-dir", type=Path, default=DEFAULT_PHASE33_DIR)
    p_eval.add_argument("--output-dir", type=Path, default=DEFAULT_PHASE34_DIR)
    p_eval.add_argument("--env-file", type=Path, default=Path(".env"))

    args = parser.parse_args(argv)
    if args.command == "prepare-pairs":
        res = prepare_pairs(
            phase32_dir=args.phase32_dir, phase33_dir=args.phase33_dir,
            output_dir=args.output_dir, all_seven=args.all_seven, env_file=args.env_file,
        )
        print(json.dumps(res["workload_summary"], ensure_ascii=False, indent=2))
    elif args.command == "checkpoint-audit":
        res = audit_checkpoint(output_dir=args.output_dir)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.command == "smoke-test":
        res = run_smoke_test(env_file=args.env_file)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.command == "run-rerank":
        res = run_rerank(
            output_dir=args.output_dir,
            authorized_remote_candidates=args.authorized_remote_candidates,
            batch_size=args.batch_size,
            progress_every=args.progress_every,
            env_file=args.env_file,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.command == "evaluate":
        evaluate_reranking(
            phase32_dir=args.phase32_dir, phase33_dir=args.phase33_dir,
            output_dir=args.output_dir, env_file=args.env_file,
        )
        print(f"Saved Phase 3.4 evaluation reports under {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
