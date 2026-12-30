"""Phase 3.5 Contextual Representation Benchmark Runner.

Supports staged, checkpointed, resumable experiments on the frozen Phase 3.2
query sets (25 controlled + 5 AI-E2E patent queries; 70 element queries) without
altering Phase 3.2/3.3/3.4 artifacts or PostgreSQL:

  - Stage 1 (``semantic_representation_isolation``): isolates embedding model,
    query formulation, and stored candidate representation effects while reusing
    query vectors across candidate representations.
  - Stage 2 (``shortlisted_hybrid_rrf``): combines shortlisted semantic configs
    with Turkish-aware BM25 representations via RRF.
  - Stage 3 (``shortlisted_bge_reranking``): applies BAAI/bge-reranker-v2-m3
    (default Top-20) with configurable query/candidate representations, reusing
    cached pair scores.
  - Optional ``exhaustive`` mode: explicit opt-in only.

All outputs are stored under ``evaluations/retrieval/phase_3_5/<run_name>/``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from packages.evaluation.metrics import (
    DEFAULT_EVAL_KS,
    PRIMARY_RELEVANCE_THRESHOLD,
    evaluate_ranking_set,
    validate_qrel_record,
)
from packages.models.embeddings.factory import DEFAULT_PATENT_MODEL_KEYS
from packages.rag.ingestion.text_builder import dedupe_elements_preserve_order
from packages.rag.search.bm25 import (
    BM25Config,
    BM25SearchService,
    DEFAULT_BM25_CONFIG,
)
from packages.rag.search.fusion import RRFConfig
from packages.rag.search.hybrid import fuse_precomputed_rankings
from packages.rag.search.reranking import (
    CrossEncoderRerankingService,
    RerankerScoreCache,
)
from packages.rag.search.semantic import (
    ELEMENT_QUERY_FORMULATIONS,
    PATENT_QUERY_FORMULATIONS,
    format_element_query_for_formulation,
    format_patent_query_text,
)

PHASE35_SCHEMA_VERSION = "phase_3_5_v1"
DEFAULT_PHASE32_DIR = Path("evaluations/retrieval/phase_3_2/semantic_baseline_v1")
DEFAULT_PHASE34_DIR = Path("evaluations/retrieval/phase_3_4/cross_encoder_v1")
DEFAULT_PHASE35_ROOT = Path("evaluations/retrieval/phase_3_5")

PATENT_CANDIDATE_REPRESENTATIONS: tuple[str, ...] = (
    "all_elements",
    "title_all_elements",
)
ELEMENT_CANDIDATE_REPRESENTATIONS: tuple[str, ...] = (
    "name_only",
    "name_definition",
    "name_definition_title",
    "name_definition_elements",
    "full_context",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


@dataclass(frozen=True)
class Phase35ExperimentConfig:
    """Validated specification for a Phase 3.5 contextual representation run."""

    run_name: str
    stage: str = "semantic_representation_isolation"  # semantic_representation_isolation | shortlisted_hybrid_rrf | shortlisted_bge_reranking | exhaustive
    task: str = "patent"  # patent | element | both
    dataset_split: str = "controlled"  # controlled | ai_e2e | both
    models: tuple[str, ...] = DEFAULT_PATENT_MODEL_KEYS
    patent_query_formulations: tuple[str, ...] = ("all_elements", "title_all_elements")
    patent_candidate_representations: tuple[str, ...] = PATENT_CANDIDATE_REPRESENTATIONS
    element_query_formulations: tuple[str, ...] = ("element_name_only", "element_plus_all_elements")
    element_candidate_representations: tuple[str, ...] = ELEMENT_CANDIDATE_REPRESENTATIONS
    retrieval_methods: tuple[str, ...] = ("semantic",)  # semantic | bm25 | hybrid_rrf
    lexical_patent_representation: str = "all_elements"
    lexical_element_representation: str = "name_only"
    lexical_element_strategy: str = "target_only"  # target_only | weighted_target_context
    bm25_target_weight: float = 1.0
    bm25_context_weight: float = 0.25
    bm25_require_target_match: bool = True
    top_k: int = 50
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rrf_k: int = 60
    rrf_semantic_weight: float = 1.0
    rrf_bm25_weight: float = 1.0
    enable_bge: bool = False
    bge_depth: int = 20
    bge_batch_size: int = 16
    bge_max_length: int = 1024
    bge_query_representation: str = "default"
    bge_candidate_representation: str = "default"
    run_classification: str = "scientific_benchmark"  # scientific_benchmark | interactive_exploration
    phase32_dir: str = str(DEFAULT_PHASE32_DIR)
    phase34_dir: str = str(DEFAULT_PHASE34_DIR)
    allow_exhaustive: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.run_name.strip():
            raise ValueError("run_name must not be blank.")
        valid_stages = {
            "semantic_representation_isolation",
            "shortlisted_hybrid_rrf",
            "shortlisted_bge_reranking",
            "exhaustive",
        }
        if self.stage not in valid_stages:
            raise ValueError(f"Unsupported Phase 3.5 stage {self.stage!r}. Valid: {sorted(valid_stages)}")
        if self.stage == "exhaustive" and not self.allow_exhaustive:
            raise ValueError("Exhaustive mode requires explicit allow_exhaustive=True opt-in.")
        if self.task not in {"patent", "element", "both"}:
            raise ValueError(f"Unsupported task {self.task!r}.")
        if self.bge_depth not in {10, 20, 30, 50}:
            raise ValueError(f"bge_depth must be one of 10, 20, 30, 50; got {self.bge_depth}.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_frozen_phase32_queries(
    phase32_dir: Path | str = DEFAULT_PHASE32_DIR,
) -> dict[str, list[dict[str, Any]]]:
    """Load frozen Phase 3.2 queries preserving controlled vs AI-E2E separation."""
    root = Path(phase32_dir)
    pat_path = root / "patent_level" / "queries.json"
    elem_path = root / "element_level" / "queries.json"
    pat_doc = _read_json(pat_path) if pat_path.is_file() else {}
    elem_doc = _read_json(elem_path) if elem_path.is_file() else {}
    return {
        "patent_controlled": list(pat_doc.get("controlled_queries") or []),
        "patent_ai_e2e": list(pat_doc.get("end_to_end_ai_queries") or []),
        "element": list(elem_doc.get("queries") or []),
    }


def load_frozen_qrels_v3(
    phase34_dir: Path | str = DEFAULT_PHASE34_DIR,
    *,
    task: str,
) -> tuple[dict[str, Any], dict[str, dict[str, int | None]]]:
    """Load frozen Phase 3.4 ``qrels_v3.json`` without modifying it."""
    folder = "patent_level" if task == "patent" else "element_level"
    qrels_path = Path(phase34_dir) / folder / "qrels_v3.json"
    if not qrels_path.is_file():
        return {"judgments": [], "missing": True, "path": str(qrels_path)}, {}
    doc = _read_json(qrels_path)
    qmap: dict[str, dict[str, int | None]] = {}
    for rec in doc.get("judgments") or []:
        validate_qrel_record(rec)
        qmap.setdefault(str(rec["query_id"]), {})[str(rec["candidate_id"])] = rec.get("relevance_grade")
    return doc, qmap


def build_experiment_matrix(config: Phase35ExperimentConfig) -> list[dict[str, Any]]:
    """Expand a ``Phase35ExperimentConfig`` into deterministic experiment specs."""
    rows: list[dict[str, Any]] = []
    tasks = ("patent", "element") if config.task == "both" else (config.task,)

    for task in tasks:
        if task == "patent":
            q_forms = config.patent_query_formulations
            c_reps = config.patent_candidate_representations
            lex_rep = config.lexical_patent_representation
        else:
            q_forms = config.element_query_formulations
            c_reps = config.element_candidate_representations
            lex_rep = config.lexical_element_representation

        methods = list(config.retrieval_methods)
        if config.stage == "semantic_representation_isolation":
            methods = ["semantic"]
        elif config.stage == "shortlisted_hybrid_rrf" and "hybrid_rrf" not in methods:
            methods = ["hybrid_rrf"]

        for method in methods:
            model_list = ("bm25_only",) if method == "bm25" else config.models
            for model_key in model_list:
                for q_form in q_forms:
                    for c_rep in c_reps:
                        bge_flag = bool(config.enable_bge or config.stage == "shortlisted_bge_reranking")
                        exp_key = _sha256_text(
                            json.dumps(
                                {
                                    "task": task,
                                    "method": method,
                                    "model": model_key,
                                    "q_form": q_form,
                                    "c_rep": c_rep,
                                    "lex_rep": lex_rep if method in {"bm25", "hybrid_rrf"} else None,
                                    "bm25": [config.bm25_k1, config.bm25_b] if method in {"bm25", "hybrid_rrf"} else None,
                                    "rrf": [config.rrf_k, config.rrf_semantic_weight, config.rrf_bm25_weight] if method == "hybrid_rrf" else None,
                                    "bge": [config.bge_depth, config.bge_max_length, config.bge_query_representation, config.bge_candidate_representation] if bge_flag else None,
                                },
                                sort_keys=True,
                            )
                        )[:16]
                        label = f"{task}|{method}|{model_key}|q={q_form}|c={c_rep}"
                        if bge_flag:
                            label += f"|bge@{config.bge_depth}"
                        rows.append(
                            {
                                "experiment_key": exp_key,
                                "label": label,
                                "task": task,
                                "retrieval_method": method,
                                "model_key": None if method == "bm25" else model_key,
                                "query_formulation": q_form,
                                "candidate_representation": c_rep,
                                "lexical_representation": lex_rep if method in {"bm25", "hybrid_rrf"} else None,
                                "enable_bge": bge_flag,
                                "bge_depth": config.bge_depth if bge_flag else None,
                            }
                        )
    return rows


def estimate_phase35_workload(
    config: Phase35ExperimentConfig,
    *,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Estimate total experiments, unique embedding calls, and worst-case BGE pairs."""
    matrix = build_experiment_matrix(config)
    qsets = load_frozen_phase32_queries(config.phase32_dir)

    pat_q_count = 0
    if config.dataset_split in {"controlled", "both"}:
        pat_q_count += len(qsets["patent_controlled"])
    if config.dataset_split in {"ai_e2e", "both"}:
        pat_q_count += len(qsets["patent_ai_e2e"])
    elem_q_count = len(qsets["element"])

    out_path = Path(output_dir) if output_dir else (DEFAULT_PHASE35_ROOT / config.run_name)
    ckpt_path = out_path / "checkpoint.json"
    completed_keys: set[str] = set()
    if ckpt_path.is_file():
        ckpt = _read_json(ckpt_path)
        completed_keys = set(ckpt.get("completed_experiments", {}).keys())

    vec_cache_path = out_path / "query_vector_cache.json"
    cached_vec_keys: set[str] = set()
    if vec_cache_path.is_file():
        cached_vec_keys = set(_read_json(vec_cache_path).get("vectors", {}).keys())

    unique_embed_keys: set[tuple[str, str, str]] = set()
    bge_worst_case_pairs = 0
    remaining = 0

    for row in matrix:
        if row["experiment_key"] in completed_keys:
            continue
        remaining += 1
        qc = pat_q_count if row["task"] == "patent" else elem_q_count
        if row["model_key"]:
            unique_embed_keys.add((row["task"], row["model_key"], row["query_formulation"]))
        if row["enable_bge"] and row["bge_depth"]:
            bge_worst_case_pairs += qc * int(row["bge_depth"])

    est_embed_calls = 0
    for task, mk, qf in unique_embed_keys:
        qc = pat_q_count if task == "patent" else elem_q_count
        est_embed_calls += qc

    return {
        "run_name": config.run_name,
        "stage": config.stage,
        "total_experiments": len(matrix),
        "completed_experiments": len(completed_keys & {r["experiment_key"] for r in matrix}),
        "remaining_experiments": remaining,
        "patent_query_count": pat_q_count,
        "element_query_count": elem_q_count,
        "unique_model_query_formulations": len(unique_embed_keys),
        "estimated_embedding_queries_max": est_embed_calls,
        "cached_vector_entries_existing": len(cached_vec_keys),
        "estimated_bge_pairs_max": bge_worst_case_pairs,
        "matrix": matrix,
    }


def _vector_cache_key(model_key: str, formatted_query_text: str) -> str:
    return _sha256_text(f"{model_key}||{formatted_query_text}")


def _build_qrels_v4_preserving_v3(
    qrels_v3_doc: Mapping[str, Any],
    *,
    task: str,
    new_rankings_by_exp: Mapping[str, Mapping[str, Sequence[str]]],
    pool_depth: int = 20,
) -> dict[str, Any]:
    """Preserve every frozen ``qrels_v3`` judgment verbatim and record unjudged pool additions.

    Never fabricates numeric relevance grades for newly surfaced candidates:
    new items are recorded with ``relevance_grade=None`` and
    ``human_review_status='unjudged'`` so evaluation remains honest.
    """
    existing_judgments = [dict(j) for j in qrels_v3_doc.get("judgments") or []]
    seen_pairs = {(str(j["query_id"]), str(j["candidate_id"])) for j in existing_judgments}
    additions: list[dict[str, Any]] = []

    for exp_label, by_q in new_rankings_by_exp.items():
        for qid, ranked_ids in by_q.items():
            for cid in list(ranked_ids)[:pool_depth]:
                pair = (str(qid), str(cid))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                rec = {
                    "query_id": str(qid),
                    "candidate_id": str(cid),
                    "relevance_grade": None,
                    "judgment_source": "unjudged",
                    "human_review_status": "unjudged",
                    "pool_version": PHASE35_SCHEMA_VERSION,
                    "discovered_by": exp_label,
                }
                validate_qrel_record(rec)
                additions.append(rec)

    return {
        "schema_version": f"{PHASE35_SCHEMA_VERSION}_qrels_v4",
        "task": task,
        "generated_at": _utc_now_iso(),
        "preserved_v3_count": len(existing_judgments),
        "new_unjudged_pool_additions": len(additions),
        "note": (
            "All frozen qrels_v3 judgments are preserved verbatim. Newly surfaced "
            "candidates are explicitly marked unjudged (relevance_grade=None) — no "
            "grades are fabricated."
        ),
        "judgments": existing_judgments + additions,
    }


def _select_patent_queries(
    qsets: Mapping[str, list[dict[str, Any]]],
    dataset_split: str,
) -> list[dict[str, Any]]:
    if dataset_split == "controlled":
        return list(qsets["patent_controlled"])
    if dataset_split == "ai_e2e":
        return list(qsets["patent_ai_e2e"])
    return list(qsets["patent_controlled"]) + list(qsets["patent_ai_e2e"])


def _render_phase35_markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        f"# Phase 3.5 Contextual Representation Benchmark — `{summary['run_name']}`",
        "",
        f"- **Stage:** `{summary['stage']}`",
        f"- **Classification:** `{summary['run_classification']}`",
        f"- **Generated At:** `{summary['generated_at']}`",
        f"- **Status:** `{summary['status']}`",
        f"- **Completed Experiments:** `{summary['completed_count']} / {summary['total_count']}`",
        "",
        "| Experiment | Task | Method | Model | Query Form | Candidate Rep | BGE | P@10 | R@10 | nDCG@10 | MRR@10 | Coverage@10 |",
        "|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|",
    ]

    def _f(v: Any) -> str:
        return "n/a" if v is None else f"{float(v):.4f}"

    for row in summary.get("rows", []):
        m10 = row.get("metrics_at_10") or {}
        lines.append(
            f"| `{row['label']}` | {row['task']} | {row['retrieval_method']} | "
            f"{row.get('model_key') or '—'} | {row['query_formulation']} | "
            f"{row['candidate_representation']} | {row.get('bge_depth') or 'off'} | "
            f"{_f(m10.get('P@10'))} | {_f(m10.get('R@10'))} | {_f(m10.get('nDCG@10'))} | "
            f"{_f(m10.get('MRR@10'))} | {_f(m10.get('JudgmentCoverage@10'))} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_phase35_benchmark(
    config: Phase35ExperimentConfig,
    *,
    output_dir: Path | str | None = None,
    authorized_remote: bool = False,
    progress_callback: Callable[[int, int, str], None] | None = None,
    stop_check: Callable[[], bool] | None = None,
    semantic_service: Any | None = None,
    bm25_service_factory: Callable[[str, str], BM25SearchService] | None = None,
    reranker_service: CrossEncoderRerankingService | None = None,
    dsn: str | None = None,
    env_file: Path | str | None = ".env",
) -> dict[str, Any]:
    """Execute or resume a Phase 3.5 benchmark run with atomic checkpointing."""
    out_dir = Path(output_dir) if output_dir else (DEFAULT_PHASE35_ROOT / config.run_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    matrix = build_experiment_matrix(config)
    requires_remote = any(r["retrieval_method"] in {"semantic", "hybrid_rrf"} for r in matrix) or any(
        r["enable_bge"] for r in matrix
    )
    if requires_remote and not authorized_remote:
        raise PermissionError(
            "Phase 3.5 benchmark requires explicit authorized_remote=True before "
            "calling remote embedding or reranker endpoints."
        )

    ckpt_path = out_dir / "checkpoint.json"
    vec_cache_path = out_dir / "query_vector_cache.json"
    bge_cache_path = out_dir / "bge_score_cache.json"

    checkpoint: dict[str, Any] = (
        _read_json(ckpt_path)
        if ckpt_path.is_file()
        else {
            "schema_version": PHASE35_SCHEMA_VERSION,
            "run_name": config.run_name,
            "config": config.to_dict(),
            "created_at": _utc_now_iso(),
            "completed_experiments": {},
        }
    )
    completed: dict[str, Any] = checkpoint.setdefault("completed_experiments", {})

    vec_cache_doc: dict[str, Any] = (
        _read_json(vec_cache_path)
        if vec_cache_path.is_file()
        else {"schema_version": PHASE35_SCHEMA_VERSION, "vectors": {}}
    )
    vec_cache: dict[str, list[float]] = vec_cache_doc.setdefault("vectors", {})

    bge_cache = RerankerScoreCache(bge_cache_path)
    qsets = load_frozen_phase32_queries(config.phase32_dir)

    bm25_cache: dict[tuple[str, str], BM25SearchService] = {}

    def _get_bm25(pat_rep: str, elem_rep: str) -> BM25SearchService:
        key = (pat_rep, elem_rep)
        if key not in bm25_cache:
            bm25_cfg = BM25Config(k1=config.bm25_k1, b=config.bm25_b)
            if bm25_service_factory is not None:
                bm25_cache[key] = bm25_service_factory(pat_rep, elem_rep)
            else:
                bm25_cache[key] = BM25SearchService.from_postgres(
                    dsn=dsn,
                    env_file=env_file,
                    patent_representation=pat_rep,
                    element_representation=elem_rep,
                    config=bm25_cfg,
                )
        return bm25_cache[key]

    stopped_early = False
    total = len(matrix)
    rankings_by_task: dict[str, dict[str, dict[str, list[str]]]] = {"patent": {}, "element": {}}

    for idx, exp in enumerate(matrix, start=1):
        if stop_check is not None and stop_check():
            stopped_early = True
            break

        exp_key = exp["experiment_key"]
        label = exp["label"]
        if exp_key in completed:
            saved_rank_path = out_dir / "rankings" / f"{exp_key}.json"
            if saved_rank_path.is_file():
                saved_doc = _read_json(saved_rank_path)
                rankings_by_task[exp["task"]][label] = {
                    str(q["query_id"]): [str(c["candidate_id"]) for c in q.get("results", [])]
                    for q in saved_doc.get("queries", [])
                }
            if progress_callback is not None:
                progress_callback(idx, total, f"Skipped cached: {label}")
            continue

        if progress_callback is not None:
            progress_callback(idx, total, f"Running: {label}")

        task = exp["task"]
        method = exp["retrieval_method"]
        model_key = exp["model_key"]
        q_form = exp["query_formulation"]
        c_rep = exp["candidate_representation"]
        lex_rep = exp["lexical_representation"]
        enable_bge = bool(exp["enable_bge"])
        bge_depth = int(exp["bge_depth"] or config.bge_depth)

        queries = (
            _select_patent_queries(qsets, config.dataset_split)
            if task == "patent"
            else list(qsets["element"])
        )

        rrf_cfg = RRFConfig(
            k_rrf=config.rrf_k,
            semantic_weight=config.rrf_semantic_weight,
            bm25_weight=config.rrf_bm25_weight,
            semantic_candidate_depth=config.top_k,
            bm25_candidate_depth=config.top_k,
        )

        exp_query_results: list[dict[str, Any]] = []
        new_vectors_dirty = False

        for q in queries:
            if stop_check is not None and stop_check():
                stopped_early = True
                break
            qid = str(q["query_id"])
            excl_pids = [int(x) for x in q.get("exclude_patent_ids") or []]
            excl_eids = [int(x) for x in q.get("exclude_element_ids") or []]

            if task == "patent":
                elements = dedupe_elements_preserve_order(q.get("original_unsur_list") or [])
                title = q.get("title") or (q.get("source_available_metadata") or {}).get("title")
                effective_q_form = q_form if (q_form == "all_elements" or title) else "all_elements"
                sem_q_text = format_patent_query_text(
                    elements,
                    representation_name=effective_q_form,
                    title=title,
                )
            else:
                elem_name = str(q["query_text"])
                pat_elems = q.get("patent_elements") or None
                effective_q_form = (
                    q_form
                    if (q_form == "element_name_only" or pat_elems)
                    else "element_name_only"
                )
                sem_q_text = format_element_query_for_formulation(
                    elem_name,
                    query_formulation=effective_q_form,
                    patent_elements=pat_elems,
                )

            sem_dicts: list[dict[str, Any]] = []
            bm25_dicts: list[dict[str, Any]] = []

            if method in {"semantic", "hybrid_rrf"}:
                if semantic_service is None:
                    raise RuntimeError("semantic_service is required for semantic/hybrid Phase 3.5 runs.")
                vkey = _vector_cache_key(model_key, sem_q_text)
                q_vec = vec_cache.get(vkey)
                if q_vec is None:
                    if task == "patent":
                        _, q_vec, _ = semantic_service.embed_patent_query(
                            elements,
                            model_key=model_key,
                            query_representation=effective_q_form,
                            title=title,
                        )
                    else:
                        _, q_vec, _ = semantic_service.embed_element_query(
                            elem_name,
                            model_key=model_key,
                            query_formulation=effective_q_form,
                            patent_elements=pat_elems,
                        )
                    vec_cache[vkey] = [float(x) for x in q_vec]
                    new_vectors_dirty = True

                if task == "patent":
                    s_resp = semantic_service.retrieve_similar_patents(
                        elements,
                        model_key=model_key,
                        representation_name=c_rep,
                        query_representation=effective_q_form,
                        precomputed_query_vector=q_vec,
                        title=title,
                        top_k=config.top_k,
                        exclude_patent_ids=excl_pids or None,
                    )
                    sem_dicts = [
                        {
                            "candidate_id": f"PAT_{r.patent_id}",
                            "patent_id": r.patent_id,
                            "patent_code": r.patent_code,
                            "title": r.title,
                            "embedded_text": getattr(r, "embedded_text", ""),
                            "cosine_similarity": r.cosine_similarity,
                            "cosine_distance": r.cosine_distance,
                            "rank": r.rank,
                        }
                        for r in s_resp.results
                    ]
                else:
                    s_resp = semantic_service.retrieve_similar_elements(
                        elem_name,
                        model_key=model_key,
                        representation_name=c_rep,
                        query_formulation=effective_q_form,
                        patent_elements=pat_elems,
                        precomputed_query_vector=q_vec,
                        top_k=config.top_k,
                        exclude_patent_ids=excl_pids or None,
                        exclude_element_ids=excl_eids or None,
                        deduplicate_by_element=True,
                    )
                    sem_dicts = [
                        {
                            "candidate_id": f"ELEM_{r.element_id}",
                            "element_id": r.element_id,
                            "element_name": r.element_name,
                            "patent_id": r.patent_id,
                            "patent_code": r.patent_code,
                            "title": r.title,
                            "matched_definition_id": getattr(r, "matched_definition_id", None),
                            "embedded_text": getattr(r, "embedded_text", ""),
                            "cosine_similarity": r.cosine_similarity,
                            "cosine_distance": r.cosine_distance,
                            "rank": r.rank,
                        }
                        for r in s_resp.results
                    ]

            if method in {"bm25", "hybrid_rrf"}:
                bm25_svc = _get_bm25(
                    lex_rep if task == "patent" else config.lexical_patent_representation,
                    lex_rep if task == "element" else config.lexical_element_representation,
                )
                if task == "patent":
                    b_hits = bm25_svc.search_patents(
                        elements,
                        title=title,
                        query_representation=effective_q_form,
                        top_k=config.top_k,
                        exclude_patent_ids=excl_pids or None,
                    )
                else:
                    b_hits = bm25_svc.search_elements(
                        elem_name,
                        query_formulation=effective_q_form,
                        patent_elements=pat_elems,
                        lexical_strategy=config.lexical_element_strategy,
                        target_weight=config.bm25_target_weight,
                        context_weight=config.bm25_context_weight,
                        require_target_match=config.bm25_require_target_match,
                        top_k=config.top_k,
                        exclude_patent_ids=excl_pids or None,
                        exclude_element_ids=excl_eids or None,
                    )
                bm25_dicts = [h.to_dict() for h in b_hits]

            if method == "semantic":
                final_dicts = sem_dicts
            elif method == "bm25":
                final_dicts = bm25_dicts
            else:
                fused = fuse_precomputed_rankings(
                    sem_dicts,
                    bm25_dicts,
                    scope="patent" if task == "patent" else "definition",
                    representation=c_rep,
                    semantic_model=model_key,
                    config=rrf_cfg,
                    top_k=config.top_k,
                )
                final_dicts = [c.to_dict() for c in fused.results]

            if enable_bge and final_dicts:
                if reranker_service is None:
                    raise RuntimeError("reranker_service is required when enable_bge=True.")
                prefix = final_dicts[:bge_depth]
                tail = final_dicts[bge_depth:]
                cand_texts = {
                    str(c["candidate_id"]): str(
                        c.get("embedded_text") or c.get("bm25_text") or c.get("element_name") or c.get("title") or ""
                    )
                    for c in prefix
                }
                reranker_service.cache = bge_cache
                reranked, _ = reranker_service.rerank(
                    sem_q_text,
                    prefix,
                    cand_texts,
                    final_top_k=len(prefix),
                    inference_configuration=f"phase_3_5_{config.bge_max_length}_{config.bge_candidate_representation}",
                )
                final_dicts = [r.to_dict() for r in reranked] + tail

            exp_query_results.append(
                {
                    "query_id": qid,
                    "serialized_query": sem_q_text,
                    "results": final_dicts,
                }
            )

        if new_vectors_dirty:
            _write_json_atomic(vec_cache_path, vec_cache_doc)

        if stopped_early:
            break

        ranking_path = out_dir / "rankings" / f"{exp_key}.json"
        _write_json_atomic(
            ranking_path,
            {
                "schema_version": PHASE35_SCHEMA_VERSION,
                "experiment": exp,
                "queries": exp_query_results,
            },
        )
        rankings_by_task[task][label] = {
            q["query_id"]: [str(c["candidate_id"]) for c in q["results"]]
            for q in exp_query_results
        }
        completed[exp_key] = {
            "label": label,
            "completed_at": _utc_now_iso(),
            "query_count": len(exp_query_results),
            "ranking_file": f"rankings/{exp_key}.json",
        }
        checkpoint["updated_at"] = _utc_now_iso()
        _write_json_atomic(ckpt_path, checkpoint)

    # Evaluate completed experiments strictly against preserved qrels_v3 / expanded qrels_v4
    eval_rows: list[dict[str, Any]] = []
    qrels_v4_info: dict[str, Any] = {}
    for task in ("patent", "element"):
        task_rankings = rankings_by_task.get(task) or {}
        if not task_rankings:
            continue
        qrels_v3_doc, _ = load_frozen_qrels_v3(config.phase34_dir, task=task)
        qrels_v4_doc = _build_qrels_v4_preserving_v3(
            qrels_v3_doc,
            task=task,
            new_rankings_by_exp=task_rankings,
            pool_depth=20,
        )
        qrels_v4_path = out_dir / f"{task}_level" / "qrels_v4.json"
        _write_json_atomic(qrels_v4_path, qrels_v4_doc)
        qrels_v4_map: dict[str, dict[str, int | None]] = {}
        for rec in qrels_v4_doc["judgments"]:
            qrels_v4_map.setdefault(str(rec["query_id"]), {})[str(rec["candidate_id"])] = rec.get("relevance_grade")
        qrels_v4_info[task] = {
            "preserved_v3_count": qrels_v4_doc["preserved_v3_count"],
            "new_unjudged_pool_additions": qrels_v4_doc["new_unjudged_pool_additions"],
            "path": str(qrels_v4_path),
        }

        for exp in matrix:
            if exp["task"] != task or exp["label"] not in task_rankings:
                continue
            ev = evaluate_ranking_set(
                task_rankings[exp["label"]],
                qrels_v4_map,
                ks=DEFAULT_EVAL_KS,
                threshold=PRIMARY_RELEVANCE_THRESHOLD,
            )
            eval_rows.append(
                {
                    **exp,
                    "metrics_at_5": ev["overall"]["metrics"].get("5", {}),
                    "metrics_at_10": ev["overall"]["metrics"].get("10", {}),
                    "metrics_at_20": ev["overall"]["metrics"].get("20", {}),
                    "queries_with_relevant": ev["overall"]["queries_with_relevant"],
                    "queries_total": ev["overall"]["queries_total"],
                }
            )

    summary = {
        "schema_version": PHASE35_SCHEMA_VERSION,
        "run_name": config.run_name,
        "stage": config.stage,
        "run_classification": config.run_classification,
        "status": "stopped_partial" if stopped_early else "completed",
        "generated_at": _utc_now_iso(),
        "total_count": len(matrix),
        "completed_count": len(completed),
        "qrels_v4": qrels_v4_info,
        "rows": eval_rows,
        "config": config.to_dict(),
    }
    _write_json_atomic(out_dir / "summary.json", summary)
    _write_json_atomic(
        out_dir / "run_metadata.json",
        {
            "run_name": config.run_name,
            "run_classification": config.run_classification,
            "stage": config.stage,
            "status": summary["status"],
            "output_dir": str(out_dir),
            "generated_at": summary["generated_at"],
        },
    )
    if eval_rows:
        csv_path = out_dir / "comparison.csv"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
            fields = [
                "label", "task", "retrieval_method", "model_key",
                "query_formulation", "candidate_representation", "bge_depth",
                "P@10", "R@10", "nDCG@10", "MRR@10", "JudgmentCoverage@10",
            ]
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for r in eval_rows:
                m10 = r["metrics_at_10"]
                writer.writerow(
                    {
                        "label": r["label"],
                        "task": r["task"],
                        "retrieval_method": r["retrieval_method"],
                        "model_key": r.get("model_key") or "",
                        "query_formulation": r["query_formulation"],
                        "candidate_representation": r["candidate_representation"],
                        "bge_depth": r.get("bge_depth") or "",
                        "P@10": m10.get("P@10"),
                        "R@10": m10.get("R@10"),
                        "nDCG@10": m10.get("nDCG@10"),
                        "MRR@10": m10.get("MRR@10"),
                        "JudgmentCoverage@10": m10.get("JudgmentCoverage@10"),
                    }
                )
    (out_dir / "report.md").write_text(_render_phase35_markdown(summary), encoding="utf-8")
    return summary
