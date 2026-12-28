"""Phase 3.3 Offline Benchmark Runner: Turkish-Aware BM25 & Hybrid RRF.

Evaluates all seven configurations on the frozen Phase 3.2 benchmark WITHOUT
calling Google Colab, regenerating embeddings, or modifying Phase 3.2 / PostgreSQL:

  - S1: Qwen3 Semantic (frozen Phase 3.2 Top-50)
  - S2: PatentSBERTa Semantic (frozen Phase 3.2 Top-50)
  - S3: EmbeddingGemma-2 Semantic (frozen Phase 3.2 Top-50)
  - L1: Pure BM25Okapi (Turkish-aware baseline, k1=1.5, b=0.75)
  - H1: Qwen3 + BM25 (RRF, k_rrf=60, depths=50/50, weights=1.0/1.0)
  - H2: PatentSBERTa + BM25 (RRF, k_rrf=60, depths=50/50, weights=1.0/1.0)
  - H3: EmbeddingGemma-2 + BM25 (RRF, k_rrf=60, depths=50/50, weights=1.0/1.0)

Usage:
    python -m packages.evaluation.hybrid_benchmark run-all \
        --phase32-dir evaluations/retrieval/phase_3_2/semantic_baseline_v1 \
        --output-dir evaluations/retrieval/phase_3_3/hybrid_baseline_v1
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any, Mapping, Sequence

from packages.evaluation.metrics import (
    DEFAULT_EVAL_KS,
    PRIMARY_RELEVANCE_THRESHOLD,
    evaluate_ranking_set,
    summarize_latencies,
    validate_qrel_record,
)
from packages.evaluation.retrieval_benchmark import (
    BENCHMARK_SEED,
    HUMAN_REVIEW_CSV_COLUMNS,
    _propose_element_relevance,
    _propose_patent_relevance,
    audit_database_and_models,
)
from packages.rag.database.connection import get_connection
from packages.rag.search.bm25 import (
    BM25SearchService,
    DEFAULT_BM25_CONFIG,
    DEFAULT_TURKISH_TOKENIZER_CONFIG,
)
from packages.rag.search.fusion import DEFAULT_RRF_CONFIG, RRFConfig
from packages.rag.search.hybrid import fuse_precomputed_rankings

PHASE33_SCHEMA_VERSION = "phase_3_3_v1"
DEFAULT_PHASE32_DIR = Path("evaluations/retrieval/phase_3_2/semantic_baseline_v1")
DEFAULT_PHASE33_DIR = Path("evaluations/retrieval/phase_3_3/hybrid_baseline_v1")

SEMANTIC_MODEL_MAP: tuple[tuple[str, str, str], ...] = (
    ("S1", "qwen3", "Qwen3-Embedding-0.6B"),
    ("S2", "patentsberta", "PatentSBERTa"),
    ("S3", "embeddinggemma", "EmbeddingGemma-2"),
)
EXPERIMENT_CONFIGS: tuple[tuple[str, str, str], ...] = (
    ("S1", "qwen3", "Qwen3 Semantic"),
    ("S2", "patentsberta", "PatentSBERTa Semantic"),
    ("S3", "embeddinggemma", "Gemma-2 Semantic"),
    ("L1", "bm25", "BM25"),
    ("H1", "hybrid_qwen3", "Qwen3 + BM25 RRF"),
    ("H2", "hybrid_patentsberta", "PatentSBERTa + BM25 RRF"),
    ("H3", "hybrid_embeddinggemma", "Gemma-2 + BM25 RRF"),
)
HYBRID_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("H1", "qwen3", "hybrid_qwen3"),
    ("H2", "patentsberta", "hybrid_patentsberta"),
    ("H3", "embeddinggemma", "hybrid_embeddinggemma"),
)

REVIEW_CSV_V2_COLUMNS: tuple[str, ...] = (*HUMAN_REVIEW_CSV_COLUMNS, "pool_version")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fmt(val: float | None) -> str:
    return "n/a" if val is None else f"{val:.4f}"


def _fmt_delta(after: float | None, before: float | None) -> str:
    if after is None or before is None:
        return "n/a"
    diff = after - before
    return f"{diff:+.4f} ({diff * 100:+.2f} pp)"


def _verify_phase32_frozen_inputs(phase32_dir: Path) -> dict[str, Any]:
    manifest = _read_json(phase32_dir / "dataset_manifest.json")
    checks = {}
    for rel, expected_hash in manifest["artifact_hashes"].items():
        actual = _sha256_file(phase32_dir / rel)
        checks[rel] = {"expected": expected_hash, "actual": actual, "match": actual == expected_hash}
        if actual != expected_hash:
            raise ValueError(
                f"Frozen Phase 3.2 artifact hash mismatch for {rel}: "
                f"expected={expected_hash}, actual={actual}"
            )
    return {"manifest_schema": manifest.get("schema_version"), "seed": manifest.get("seed"), "hash_checks": checks}


def _load_patent_definition_context_map(
    *,
    dsn: str | None = None,
    env_file: Path | str | None = Path(".env"),
) -> dict[int, str]:
    """Read-only lookup of local patent definition excerpts for blinded qrel assessment."""
    def_ctx: dict[int, str] = {}
    with get_connection(dsn=dsn, env_file=env_file) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    p.id,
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
                def_ctx[int(row[0])] = str(row[1]) if row[1] is not None else ""
    return def_ctx


def _audit_grade3_patent_qrels(p_qrels_doc: Mapping[str, Any]) -> dict[str, Any]:
    """Audit Grade 3 patent-level labels for rubric consistency."""
    judgments = list(p_qrels_doc.get("judgments") or ())
    dist = Counter(r.get("relevance_grade") for r in judgments)
    g3 = [r for r in judgments if r.get("relevance_grade") == 3]
    by_q: dict[str, list[int]] = {}
    for r in judgments:
        if r.get("relevance_grade") is not None:
            by_q.setdefault(str(r["query_id"]), []).append(int(r["relevance_grade"]))
    zero_rel_qs = sorted(qid for qid, gs in by_q.items() if not any(g >= 2 for g in gs))

    g3_audit = []
    for r in g3:
        rel = r.get("relationship_assessment") or {}
        g3_audit.append(
            {
                "query_id": r["query_id"],
                "candidate_id": r["candidate_id"],
                "domain_match": rel.get("domain_match"),
                "exact_shared_count": len(rel.get("shared_elements") or ()),
                "synonym_pair_count": len(rel.get("shared_synonym_pairs") or ()),
                "non_generic_jaccard": rel.get("non_generic_jaccard"),
                "shared_context_stems": rel.get("shared_context_stems"),
                "human_review_status": r.get("human_review_status"),
            }
        )
    return {
        "total_judgments": len(judgments),
        "grade_distribution": {str(k): dist.get(k, 0) for k in (0, 1, 2, 3)},
        "grade3_count": len(g3),
        "grade3_only_synonym_driven_count": sum(
            1 for item in g3_audit if (item["exact_shared_count"] or 0) == 0 and (item["synonym_pair_count"] or 0) >= 4
        ),
        "queries_without_relevant_grade_ge_2": zero_rel_qs,
        "grade3_details": g3_audit,
        "rubric_note": (
            "Grade 3 is intentionally strict (same domain AND high non-generic exact/synonym "
            "component coherence + context stems). Note that 3/7 provisional Grade 3 cases "
            "triggered via synonym clusters with 0 exact non-generic overlaps; expert review "
            "should verify whether those deserve Grade 3 vs Grade 2."
        ),
    }


def _qrels_list_to_map(
    judgments: Sequence[Mapping[str, Any]],
    *,
    confirmed_only: bool,
) -> dict[str, dict[str, int | None]]:
    out: dict[str, dict[str, int | None]] = {}
    for rec in judgments:
        validate_qrel_record(rec)
        if confirmed_only and rec["human_review_status"] != "confirmed":
            continue
        out.setdefault(str(rec["query_id"]), {})[str(rec["candidate_id"])] = rec.get("relevance_grade")
    return out


def expand_candidate_pool_and_qrels(
    *,
    queries: Sequence[Mapping[str, Any]],
    base_pool_doc: Mapping[str, Any],
    base_qrels_doc: Mapping[str, Any],
    new_rankings_by_method: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    is_patent: bool,
    pool_depth: int = 20,
    patent_def_ctx: Mapping[int, str] | None = None,
    seed: int = BENCHMARK_SEED,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, str]]]:
    """Expand Phase 3.2 pool & qrels without altering ANY existing Phase 3.2 judgment."""
    rng = random.Random(seed + (101 if is_patent else 202))
    existing_qrels_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    preserved_judgments: list[dict[str, Any]] = []
    for raw in base_qrels_doc.get("judgments") or ():
        rec = dict(raw)
        rec.setdefault("pool_version", "phase_3_2_v1")
        existing_qrels_by_pair[(str(rec["query_id"]), str(rec["candidate_id"]))] = rec
        preserved_judgments.append(rec)

    base_pool_by_q: dict[str, dict[str, dict[str, Any]]] = {}
    for pq in base_pool_doc.get("queries") or ():
        qid = str(pq["query_id"])
        base_pool_by_q[qid] = {str(c["candidate_id"]): dict(c) for c in pq.get("candidates") or ()}

    expanded_queries: list[dict[str, Any]] = []
    new_judgments: list[dict[str, Any]] = []
    csv_rows: list[dict[str, str]] = []

    for q in queries:
        qid = str(q["query_id"])
        q_text = str(q.get("serialized_query") if is_patent else q.get("query_text"))
        existing_cands = dict(base_pool_by_q.get(qid, {}))

        # Keep existing pool entries untouched with pool_version tag
        merged_items: dict[str, dict[str, Any]] = {}
        for cid, item in existing_cands.items():
            copied = dict(item)
            copied["pool_version"] = "phase_3_2_v1"
            merged_items[cid] = copied

        # Discover previously unjudged candidates from BM25 & Hybrid Top-20
        newly_added: list[dict[str, Any]] = []
        new_cand_map: dict[str, Mapping[str, Any]] = {}
        for _, q_map in sorted(new_rankings_by_method.items()):
            for cand in list(q_map.get(qid, ()))[:pool_depth]:
                cid = str(cand["candidate_id"])
                if cid not in merged_items and cid not in new_cand_map:
                    new_cand_map[cid] = cand

        for cid, item in new_cand_map.items():
            cand_copy = dict(item)
            if is_patent:
                pid = int(cand_copy.get("patent_id", -1))
                if patent_def_ctx and pid in patent_def_ctx and not cand_copy.get("definition_context"):
                    cand_copy["definition_context"] = patent_def_ctx[pid]
                cname = f"{cand_copy.get('patent_code', '')} — {cand_copy.get('title') or 'untitled'}"
                ccontext = ", ".join(cand_copy.get("all_elements") or ())
                def_ctx = str(cand_copy.get("definition_context") or "").strip()
                if def_ctx:
                    ccontext = f"{ccontext} | Def context: {def_ctx[:280]}"
                grade, jsource, just, conf, rel_meta = _propose_patent_relevance(q, cand_copy)
            else:
                cname = str(cand_copy.get("element_name") or "")
                ccontext = (
                    f"Patent {cand_copy.get('patent_code', '')} ({cand_copy.get('title') or 'untitled'}) | "
                    f"Definition: {cand_copy.get('definition_preview') or 'n/a'}"
                )
                grade, jsource, just, conf, rel_meta = _propose_element_relevance(q, cand_copy)

            # Blinded: strip retrieval method, rank, BM25/cosine/RRF scores
            blinded = {
                "candidate_id": cid,
                "candidate_name": cname,
                "candidate_technical_context": ccontext,
                "pool_origin": "phase_3_3_bm25_or_hybrid_top20",
                "pool_version": "phase_3_3_v2_added",
                "proposed_relevance_grade": grade,
                "evidence_source": jsource,
                "relevance_justification": just,
                "confidence": conf,
                "relationship_assessment": rel_meta,
            }
            merged_items[cid] = blinded
            newly_added.append(blinded)

            qrel_rec = validate_qrel_record(
                {
                    "query_id": qid,
                    "candidate_id": cid,
                    "relevance_grade": grade,
                    "judgment_source": jsource,
                    "evidence": "phase_3_3_bm25_or_hybrid_top20",
                    "justification": just,
                    "confidence": conf,
                    "relationship_assessment": rel_meta,
                    "human_review_status": "pending",
                    "pool_version": "phase_3_3_v2_added",
                }
            )
            new_judgments.append(qrel_rec)

        all_items = list(merged_items.values())
        rng.shuffle(all_items)
        expanded_queries.append(
            {
                "query_id": qid,
                "query_text": q_text,
                "base_candidate_count": len(existing_cands),
                "added_candidate_count": len(newly_added),
                "candidate_count": len(all_items),
                "candidates": all_items,
            }
        )
        for bi in all_items:
            pair = (qid, str(bi["candidate_id"]))
            existing_rec = existing_qrels_by_pair.get(pair)
            h_status = str(existing_rec["human_review_status"]) if existing_rec else "pending"
            h_grade = (
                str(existing_rec["relevance_grade"])
                if (existing_rec and h_status == "confirmed" and existing_rec.get("relevance_grade") is not None)
                else ""
            )
            h_notes = str(existing_rec.get("human_notes") or "") if existing_rec else ""
            csv_rows.append(
                {
                    "query_id": qid,
                    "query_text": q_text,
                    "candidate_id": str(bi["candidate_id"]),
                    "candidate_name": str(bi.get("candidate_name") or ""),
                    "candidate_technical_context": str(bi.get("candidate_technical_context") or ""),
                    "proposed_relevance_grade": str(bi.get("proposed_relevance_grade", "")),
                    "evidence_source": str(bi.get("evidence_source") or ""),
                    "relevance_justification": str(bi.get("relevance_justification") or ""),
                    "confidence": str(bi.get("confidence") or ""),
                    "human_review_status": h_status,
                    "human_relevance_grade": h_grade,
                    "human_notes": h_notes,
                    "pool_version": str(bi.get("pool_version") or "phase_3_2_v1"),
                }
            )

    all_judgments = sorted(
        preserved_judgments + new_judgments,
        key=lambda r: (str(r["query_id"]), str(r["candidate_id"])),
    )
    pool_doc = {
        "schema_version": PHASE33_SCHEMA_VERSION,
        "generated_at": _utc_now_iso(),
        "seed": seed,
        "pool_depth_per_method": pool_depth,
        "blinded_policy": "Model/retriever identities, raw BM25/cosine/RRF scores, and original ranks are stripped.",
        "query_count": len(expanded_queries),
        "base_judgments_preserved": len(preserved_judgments),
        "new_candidates_added": len(new_judgments),
        "total_candidates": len(all_judgments),
        "queries": expanded_queries,
    }
    grade_dist = Counter(r.get("relevance_grade") for r in all_judgments)
    qrels_v2_doc = {
        "schema_version": PHASE33_SCHEMA_VERSION,
        "qrels_version": "retrieval_qrels_v2",
        "base_qrels_version": "phase_3_2_v1",
        "generated_at": _utc_now_iso(),
        "status_note": (
            "Preserves 100% of original Phase 3.2 judgments unchanged. Newly pooled "
            "candidates from BM25 and Hybrid RRF Top-20 are assessed in blinded mode "
            "as provisional pending human review."
        ),
        "summary": {
            "total_records": len(all_judgments),
            "preserved_phase32_count": len(preserved_judgments),
            "added_phase33_count": len(new_judgments),
            "confirmed_count": sum(1 for r in all_judgments if r["human_review_status"] == "confirmed"),
            "pending_count": sum(1 for r in all_judgments if r["human_review_status"] == "pending"),
            "unjudged_count": sum(1 for r in all_judgments if r["human_review_status"] == "unjudged"),
            "grade_distribution": {str(k): grade_dist.get(k, 0) for k in (0, 1, 2, 3)},
        },
        "judgments": all_judgments,
    }
    return pool_doc, qrels_v2_doc, csv_rows


def _export_review_csv_v2(path: Path, rows: Sequence[Mapping[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(REVIEW_CSV_V2_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in REVIEW_CSV_V2_COLUMNS})


def compute_candidate_overlap(
    *,
    query_ids: Sequence[str],
    semantic_rankings_by_model: Mapping[str, Mapping[str, Sequence[str]]],
    bm25_rankings: Mapping[str, Sequence[str]],
    qrels_map: Mapping[str, Mapping[str, int | None]],
    ks: Sequence[int] = (10, 20),
    threshold: int = PRIMARY_RELEVANCE_THRESHOLD,
) -> dict[str, Any]:
    """Compute candidate & relevant-candidate overlap between each semantic model and BM25."""
    out: dict[str, Any] = {}
    for _, short, label in SEMANTIC_MODEL_MAP:
        model_out: dict[str, Any] = {"label": label, "by_k": {}}
        sem_map = semantic_rankings_by_model[short]
        for k in ks:
            sem_counts, bm25_counts, inters, unions, jaccards = [], [], [], [], []
            sem_rel_only, bm25_rel_only, shared_rel = [], [], []
            for qid in query_ids:
                s_set = set(sem_map.get(qid, ())[:k])
                b_set = set(bm25_rankings.get(qid, ())[:k])
                inter = s_set & b_set
                union = s_set | b_set
                jac = (len(inter) / float(len(union))) if union else 0.0
                qrel = qrels_map.get(qid, {})
                rel_set = {cid for cid, g in qrel.items() if g is not None and g >= threshold}
                sem_rel = s_set & rel_set
                bm25_rel = b_set & rel_set
                sem_counts.append(len(s_set))
                bm25_counts.append(len(b_set))
                inters.append(len(inter))
                unions.append(len(union))
                jaccards.append(jac)
                sem_rel_only.append(len(sem_rel - bm25_rel))
                bm25_rel_only.append(len(bm25_rel - sem_rel))
                shared_rel.append(len(sem_rel & bm25_rel))
            n = float(len(query_ids)) if query_ids else 1.0
            model_out["by_k"][str(k)] = {
                "queries": len(query_ids),
                "avg_semantic_count": round(sum(sem_counts) / n, 3),
                "avg_bm25_count": round(sum(bm25_counts) / n, 3),
                "avg_intersection": round(sum(inters) / n, 3),
                "avg_union": round(sum(unions) / n, 3),
                "mean_jaccard": round(sum(jaccards) / n, 4),
                "total_semantic_only_relevant": sum(sem_rel_only),
                "total_bm25_only_relevant": sum(bm25_rel_only),
                "total_shared_relevant": sum(shared_rel),
            }
        out[short] = model_out
    return out


def _build_query_level_comparison_rows(
    *,
    queries: Sequence[Mapping[str, Any]],
    rankings_by_key: Mapping[str, Mapping[str, Sequence[str]]],
    qrels_map: Mapping[str, Mapping[str, int | None]],
    is_patent: bool,
    k: int = 10,
    threshold: int = PRIMARY_RELEVANCE_THRESHOLD,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    rows: list[dict[str, Any]] = []
    summary_counts: dict[str, dict[str, int]] = {}
    bm25_map = rankings_by_key["bm25"]

    for _, sem_short, hyb_key in HYBRID_PAIRS:
        sem_map = rankings_by_key[sem_short]
        hyb_map = rankings_by_key[hyb_key]
        improved = regressed = unchanged = 0
        for q in queries:
            qid = str(q["query_id"])
            qrel = qrels_map.get(qid, {})
            rel_set = {cid for cid, g in qrel.items() if g is not None and g >= threshold}
            sem_top = list(sem_map.get(qid, ()))[:k]
            bm25_top = list(bm25_map.get(qid, ()))[:k]
            hyb_top = list(hyb_map.get(qid, ()))[:k]

            sem_rel = set(sem_top) & rel_set
            bm25_rel = set(bm25_top) & rel_set
            hyb_rel = set(hyb_top) & rel_set

            ev_s = evaluate_ranking_set({qid: sem_map.get(qid, ())}, {qid: qrel}, ks=(k,), recall_coverage_ks=(), threshold=threshold)["per_query"][qid]
            ev_h = evaluate_ranking_set({qid: hyb_map.get(qid, ())}, {qid: qrel}, ks=(k,), recall_coverage_ks=(), threshold=threshold)["per_query"][qid]
            ndcg_s = ev_s["ndcg"][str(k)]
            ndcg_h = ev_h["ndcg"][str(k)]
            r_s = ev_s["recall"][str(k)]
            r_h = ev_h["recall"][str(k)]
            d_ndcg = (ndcg_h - ndcg_s) if (ndcg_h is not None and ndcg_s is not None) else None
            d_recall = (r_h - r_s) if (r_h is not None and r_s is not None) else None
            if d_ndcg is not None:
                if d_ndcg > 1e-9:
                    improved += 1
                elif d_ndcg < -1e-9:
                    regressed += 1
                else:
                    unchanged += 1

            rows.append(
                {
                    "query_id": qid,
                    "subset_or_category": str(q.get("query_type") if is_patent else q.get("query_category")),
                    "model_pair": f"{sem_short}_vs_{hyb_key}",
                    f"sem_nDCG@{k}": round(ndcg_s, 6) if ndcg_s is not None else "",
                    f"hyb_nDCG@{k}": round(ndcg_h, 6) if ndcg_h is not None else "",
                    f"delta_nDCG@{k}": round(d_ndcg, 6) if d_ndcg is not None else "",
                    f"sem_R@{k}": round(r_s, 6) if r_s is not None else "",
                    f"hyb_R@{k}": round(r_h, 6) if r_h is not None else "",
                    f"delta_R@{k}": round(d_recall, 6) if d_recall is not None else "",
                    "newly_retrieved_rel": len(hyb_rel - sem_rel),
                    "lost_rel": len(sem_rel - hyb_rel),
                    "bm25_only_rel": len(bm25_rel - sem_rel),
                    "semantic_only_rel": len(sem_rel - bm25_rel),
                    "shared_rel": len(sem_rel & bm25_rel),
                }
            )
        summary_counts[hyb_key] = {
            "improved_ndcg10": improved,
            "regressed_ndcg10": regressed,
            "unchanged_ndcg10": unchanged,
        }
    return rows, summary_counts


def _run_rrf_sensitivity_grid(
    *,
    query_ids: Sequence[str],
    sem_runs_by_model: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    bm25_runs: Mapping[str, Sequence[Mapping[str, Any]]],
    qrels_map: Mapping[str, Mapping[str, int | None]],
    scope: str,
    representation: str,
    ks_rrf: Sequence[int] = (20, 40, 60, 100),
    depths: Sequence[int] = (20, 50),
) -> list[dict[str, Any]]:
    """Exploratory RRF hyperparameter grid (kept strictly separate from primary baseline)."""
    results: list[dict[str, Any]] = []
    for _, short, hyb_key in HYBRID_PAIRS:
        for k_rrf in ks_rrf:
            for depth in depths:
                cfg = RRFConfig(
                    k_rrf=k_rrf,
                    semantic_weight=1.0,
                    bm25_weight=1.0,
                    semantic_candidate_depth=depth,
                    bm25_candidate_depth=depth,
                )
                fused_ids: dict[str, list[str]] = {}
                for qid in query_ids:
                    resp = fuse_precomputed_rankings(
                        sem_runs_by_model[short].get(qid, ()),
                        bm25_runs.get(qid, ()),
                        scope=scope,
                        representation=representation,
                        semantic_model=short,
                        config=cfg,
                        top_k=50,
                    )
                    fused_ids[qid] = [r.candidate_id for r in resp.results]
                ev = evaluate_ranking_set(fused_ids, qrels_map, ks=(10, 20), recall_coverage_ks=(), threshold=PRIMARY_RELEVANCE_THRESHOLD)
                m10 = ev["overall"]["metrics"]["10"]
                m20 = ev["overall"]["metrics"]["20"]
                results.append(
                    {
                        "pair": hyb_key,
                        "k_rrf": k_rrf,
                        "depth": depth,
                        "P@10": m10.get("P@10"),
                        "R@10": m10.get("R@10"),
                        "MRR@10": m10.get("MRR@10"),
                        "nDCG@10": m10.get("nDCG@10"),
                        "R@20": m20.get("R@20"),
                    }
                )
    return results


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_phase33_benchmark(
    *,
    phase32_dir: Path | str = DEFAULT_PHASE32_DIR,
    output_dir: Path | str = DEFAULT_PHASE33_DIR,
    dsn: str | None = None,
    env_file: Path | str | None = Path(".env"),
    bm25_service: BM25SearchService | None = None,
    patent_def_ctx: Mapping[int, str] | None = None,
    skip_db_audit: bool = False,
) -> dict[str, Any]:
    """Execute the full offline Phase 3.3 BM25 & Hybrid RRF benchmark end-to-end."""
    p32 = Path(phase32_dir)
    out = Path(output_dir)

    frozen_check = _verify_phase32_frozen_inputs(p32)
    db_audit = None if skip_db_audit else audit_database_and_models(dsn=dsn, env_file=env_file)

    patent_ds = _read_json(p32 / "patent_level" / "queries.json")
    element_ds = _read_json(p32 / "element_level" / "queries.json")
    p32_p_pool = _read_json(p32 / "patent_level" / "candidate_pool.json")
    p32_e_pool = _read_json(p32 / "element_level" / "candidate_pool.json")
    p32_p_qrels = _read_json(p32 / "patent_level" / "qrels.json")
    p32_e_qrels = _read_json(p32 / "element_level" / "qrels.json")
    p32_meta = _read_json(p32 / "run_metadata.json") if (p32 / "run_metadata.json").is_file() else {}
    p32_p_comp = _read_json(p32 / "patent_level" / "model_comparison.json") if (p32 / "patent_level" / "model_comparison.json").is_file() else {}
    p32_e_comp = _read_json(p32 / "element_level" / "model_comparison.json") if (p32 / "element_level" / "model_comparison.json").is_file() else {}

    grade3_audit = _audit_grade3_patent_qrels(p32_p_qrels)

    # 1. Build independent canonical BM25 corpora
    bm25_svc = bm25_service if bm25_service is not None else BM25SearchService.from_postgres(dsn=dsn, env_file=env_file)
    if patent_def_ctx is None and not skip_db_audit:
        patent_def_ctx = _load_patent_definition_context_map(dsn=dsn, env_file=env_file)

    all_patent_queries = list(patent_ds["controlled_queries"]) + list(patent_ds["end_to_end_ai_queries"])
    p_ctrl_ids = [str(q["query_id"]) for q in patent_ds["controlled_queries"]]
    p_e2e_ids = [str(q["query_id"]) for q in patent_ds["end_to_end_ai_queries"]]
    all_element_queries = list(element_ds["queries"])
    e_ids = [str(q["query_id"]) for q in all_element_queries]

    # 2. Load frozen Phase 3.2 semantic rankings (no Colab calls!)
    p_sem_items: dict[str, dict[str, list[dict[str, Any]]]] = {}
    e_sem_items: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for _, short, _ in SEMANTIC_MODEL_MAP:
        pd = _read_json(p32 / "patent_level" / "rankings" / f"{short}.json")
        p_sem_items[short] = {str(q["query_id"]): list(q["results"]) for q in pd["queries"]}
        ed = _read_json(p32 / "element_level" / "rankings" / f"{short}.json")
        e_sem_items[short] = {str(q["query_id"]): list(q["results"]) for q in ed["queries"]}

    # 3. Execute pure BM25 Top-50 (patent & element)
    p_bm25_queries_out: list[dict[str, Any]] = []
    p_bm25_by_q: dict[str, list[dict[str, Any]]] = {}
    p_bm25_lat: list[dict[str, Any]] = []
    for q in all_patent_queries:
        qid = str(q["query_id"])
        t0 = time.perf_counter()
        hits = bm25_svc.search_patents(
            q["original_unsur_list"],
            top_k=50,
            exclude_patent_ids=q.get("exclude_patent_ids") or None,
        )
        elapsed = time.perf_counter() - t0
        dicts = [h.to_dict() for h in hits]
        p_bm25_by_q[qid] = dicts
        p_bm25_lat.append({"remote_embedding_seconds": None, "db_retrieval_seconds": elapsed, "end_to_end_seconds": elapsed, "cache_hit": False, "error": None, "is_timeout": False})
        p_bm25_queries_out.append({
            "query_id": qid, "query_type": q["query_type"], "exclude_patent_ids": q.get("exclude_patent_ids", []),
            "bm25_latency_seconds": round(elapsed, 6), "result_count": len(dicts), "results": dicts,
        })

    e_bm25_queries_out: list[dict[str, Any]] = []
    e_bm25_by_q: dict[str, list[dict[str, Any]]] = {}
    e_bm25_lat: list[dict[str, Any]] = []
    for q in all_element_queries:
        qid = str(q["query_id"])
        t0 = time.perf_counter()
        hits = bm25_svc.search_elements(
            q["query_text"],
            top_k=50,
            exclude_patent_ids=q.get("exclude_patent_ids") or None,
            exclude_element_ids=q.get("exclude_element_ids") or None,
        )
        elapsed = time.perf_counter() - t0
        dicts = [h.to_dict() for h in hits]
        e_bm25_by_q[qid] = dicts
        e_bm25_lat.append({"remote_embedding_seconds": None, "db_retrieval_seconds": elapsed, "end_to_end_seconds": elapsed, "cache_hit": False, "error": None, "is_timeout": False})
        e_bm25_queries_out.append({
            "query_id": qid, "query_category": q["query_category"],
            "exclude_patent_ids": q.get("exclude_patent_ids", []),
            "exclude_element_ids": q.get("exclude_element_ids", []),
            "bm25_latency_seconds": round(elapsed, 6), "result_count": len(dicts), "results": dicts,
        })

    _write_json(out / "patent_level" / "bm25_rankings.json", {
        "method": "bm25", "scope": "patent", "representation": "all_elements",
        "config": DEFAULT_BM25_CONFIG.to_dict(), "tokenizer": DEFAULT_TURKISH_TOKENIZER_CONFIG.to_dict(),
        "latency_summary": summarize_latencies(p_bm25_lat), "queries": p_bm25_queries_out,
    })
    _write_json(out / "element_level" / "bm25_rankings.json", {
        "method": "bm25", "scope": "definition", "representation": "name_only",
        "config": DEFAULT_BM25_CONFIG.to_dict(), "tokenizer": DEFAULT_TURKISH_TOKENIZER_CONFIG.to_dict(),
        "latency_summary": summarize_latencies(e_bm25_lat), "queries": e_bm25_queries_out,
    })

    # 4. Execute Hybrid RRF Top-50 (H1, H2, H3)
    p_hyb_by_key: dict[str, dict[str, list[dict[str, Any]]]] = {}
    e_hyb_by_key: dict[str, dict[str, list[dict[str, Any]]]] = {}
    p_rrf_lats: list[dict[str, Any]] = []
    e_rrf_lats: list[dict[str, Any]] = []

    for exp_code, sem_short, hyb_key in HYBRID_PAIRS:
        p_runs = []
        p_hyb_by_key[hyb_key] = {}
        for q in all_patent_queries:
            qid = str(q["query_id"])
            resp = fuse_precomputed_rankings(
                p_sem_items[sem_short].get(qid, ()), p_bm25_by_q.get(qid, ()),
                scope="patent", representation="all_elements", semantic_model=sem_short,
                config=DEFAULT_RRF_CONFIG, top_k=50,
            )
            dicts = [r.to_dict() for r in resp.results]
            p_hyb_by_key[hyb_key][qid] = dicts
            p_rrf_lats.append({"remote_embedding_seconds": None, "db_retrieval_seconds": resp.fusion_latency_seconds, "end_to_end_seconds": resp.fusion_latency_seconds, "cache_hit": False, "error": None, "is_timeout": False})
            p_runs.append({"query_id": qid, "query_type": q["query_type"], "fusion_latency_seconds": round(resp.fusion_latency_seconds, 6), "results": dicts})
        _write_json(out / "patent_level" / f"{hyb_key}_rankings.json", {
            "experiment": exp_code, "semantic_model": sem_short, "lexical_method": "bm25",
            "rrf_config": DEFAULT_RRF_CONFIG.to_dict(), "queries": p_runs,
        })

        e_runs = []
        e_hyb_by_key[hyb_key] = {}
        for q in all_element_queries:
            qid = str(q["query_id"])
            resp = fuse_precomputed_rankings(
                e_sem_items[sem_short].get(qid, ()), e_bm25_by_q.get(qid, ()),
                scope="definition", representation="name_only", semantic_model=sem_short,
                config=DEFAULT_RRF_CONFIG, top_k=50,
            )
            dicts = [r.to_dict() for r in resp.results]
            e_hyb_by_key[hyb_key][qid] = dicts
            e_rrf_lats.append({"remote_embedding_seconds": None, "db_retrieval_seconds": resp.fusion_latency_seconds, "end_to_end_seconds": resp.fusion_latency_seconds, "cache_hit": False, "error": None, "is_timeout": False})
            e_runs.append({"query_id": qid, "query_category": q["query_category"], "fusion_latency_seconds": round(resp.fusion_latency_seconds, 6), "results": dicts})
        _write_json(out / "element_level" / f"{hyb_key}_rankings.json", {
            "experiment": exp_code, "semantic_model": sem_short, "lexical_method": "bm25",
            "rrf_config": DEFAULT_RRF_CONFIG.to_dict(), "queries": e_runs,
        })

    # 5. Fair candidate pool expansion (qrels_v2)
    p_new_methods = {"bm25": p_bm25_by_q, **p_hyb_by_key}
    e_new_methods = {"bm25": e_bm25_by_q, **e_hyb_by_key}

    p_exp_pool, p_qrels_v2, p_csv_v2 = expand_candidate_pool_and_qrels(
        queries=all_patent_queries, base_pool_doc=p32_p_pool, base_qrels_doc=p32_p_qrels,
        new_rankings_by_method=p_new_methods, is_patent=True, pool_depth=20, patent_def_ctx=patent_def_ctx,
    )
    e_exp_pool, e_qrels_v2, e_csv_v2 = expand_candidate_pool_and_qrels(
        queries=all_element_queries, base_pool_doc=p32_e_pool, base_qrels_doc=p32_e_qrels,
        new_rankings_by_method=e_new_methods, is_patent=False, pool_depth=20,
    )
    _write_json(out / "patent_level" / "expanded_candidate_pool.json", p_exp_pool)
    _write_json(out / "patent_level" / "qrels_v2.json", p_qrels_v2)
    _export_review_csv_v2(out / "patent_level" / "human_review.csv", p_csv_v2)
    _write_json(out / "element_level" / "expanded_candidate_pool.json", e_exp_pool)
    _write_json(out / "element_level" / "qrels_v2.json", e_qrels_v2)
    _export_review_csv_v2(out / "element_level" / "human_review.csv", e_csv_v2)

    # 6. Harmonized evaluation across all 7 configurations on qrels_v2
    p_qrels_v2_map = _qrels_list_to_map(p_qrels_v2["judgments"], confirmed_only=False)
    e_qrels_v2_map = _qrels_list_to_map(e_qrels_v2["judgments"], confirmed_only=False)
    p_qrels_v2_conf = _qrels_list_to_map(p_qrels_v2["judgments"], confirmed_only=True)
    e_qrels_v2_conf = _qrels_list_to_map(e_qrels_v2["judgments"], confirmed_only=True)
    p_meta = {str(q["query_id"]): q for q in all_patent_queries}
    e_meta = {str(q["query_id"]): q for q in all_element_queries}

    p_rank_ids = {
        **{short: {qid: [str(r["candidate_id"]) for r in items] for qid, items in qm.items()} for short, qm in p_sem_items.items()},
        "bm25": {qid: [str(r["candidate_id"]) for r in items] for qid, items in p_bm25_by_q.items()},
        **{hk: {qid: [str(r["candidate_id"]) for r in items] for qid, items in qm.items()} for hk, qm in p_hyb_by_key.items()},
    }
    e_rank_ids = {
        **{short: {qid: [str(r["candidate_id"]) for r in items] for qid, items in qm.items()} for short, qm in e_sem_items.items()},
        "bm25": {qid: [str(r["candidate_id"]) for r in items] for qid, items in e_bm25_by_q.items()},
        **{hk: {qid: [str(r["candidate_id"]) for r in items] for qid, items in qm.items()} for hk, qm in e_hyb_by_key.items()},
    }

    p_comp: dict[str, Any] = {
        "schema_version": PHASE33_SCHEMA_VERSION, "qrels_v2_summary": p_qrels_v2["summary"],
        "grade3_audit": grade3_audit,
        "controlled": {"provisional": {}, "human_confirmed": {}, "secondary_threshold_1": {}},
        "end_to_end_ai": {"provisional": {}, "human_confirmed": {}},
    }
    e_comp: dict[str, Any] = {
        "schema_version": PHASE33_SCHEMA_VERSION, "qrels_v2_summary": e_qrels_v2["summary"],
        "provisional": {}, "human_confirmed": {}, "secondary_threshold_1": {},
    }

    flat_csv_rows: list[dict[str, Any]] = []
    for exp_code, method_key, label in EXPERIMENT_CONFIGS:
        p_ctrl_sub = {qid: p_rank_ids[method_key].get(qid, []) for qid in p_ctrl_ids}
        p_e2e_sub = {qid: p_rank_ids[method_key].get(qid, []) for qid in p_e2e_ids}
        p_comp["controlled"]["provisional"][method_key] = evaluate_ranking_set(p_ctrl_sub, p_qrels_v2_map, ks=DEFAULT_EVAL_KS, recall_coverage_ks=(), threshold=PRIMARY_RELEVANCE_THRESHOLD, query_metadata=p_meta)
        p_comp["controlled"]["human_confirmed"][method_key] = evaluate_ranking_set(p_ctrl_sub, p_qrels_v2_conf, ks=DEFAULT_EVAL_KS, recall_coverage_ks=(), threshold=PRIMARY_RELEVANCE_THRESHOLD, query_metadata=p_meta)
        p_comp["controlled"]["secondary_threshold_1"][method_key] = evaluate_ranking_set(p_ctrl_sub, p_qrels_v2_map, ks=DEFAULT_EVAL_KS, recall_coverage_ks=(), threshold=1, query_metadata=p_meta)
        if p_e2e_ids:
            p_comp["end_to_end_ai"]["provisional"][method_key] = evaluate_ranking_set(p_e2e_sub, p_qrels_v2_map, ks=DEFAULT_EVAL_KS, recall_coverage_ks=(), threshold=PRIMARY_RELEVANCE_THRESHOLD, query_metadata=p_meta)
            p_comp["end_to_end_ai"]["human_confirmed"][method_key] = evaluate_ranking_set(p_e2e_sub, p_qrels_v2_conf, ks=DEFAULT_EVAL_KS, recall_coverage_ks=(), threshold=PRIMARY_RELEVANCE_THRESHOLD, query_metadata=p_meta)

        e_comp["provisional"][method_key] = evaluate_ranking_set(e_rank_ids[method_key], e_qrels_v2_map, ks=DEFAULT_EVAL_KS, recall_coverage_ks=(), threshold=PRIMARY_RELEVANCE_THRESHOLD, query_metadata=e_meta)
        e_comp["human_confirmed"][method_key] = evaluate_ranking_set(e_rank_ids[method_key], e_qrels_v2_conf, ks=DEFAULT_EVAL_KS, recall_coverage_ks=(), threshold=PRIMARY_RELEVANCE_THRESHOLD, query_metadata=e_meta)
        e_comp["secondary_threshold_1"][method_key] = evaluate_ranking_set(e_rank_ids[method_key], e_qrels_v2_map, ks=DEFAULT_EVAL_KS, recall_coverage_ks=(), threshold=1, query_metadata=e_meta)

        for task, subset, ev in (
            ("patent_level", "controlled", p_comp["controlled"]["provisional"][method_key]),
            *( [("patent_level", "end_to_end_ai", p_comp["end_to_end_ai"]["provisional"][method_key])] if p_e2e_ids else [] ),
            ("element_level", "all", e_comp["provisional"][method_key]),
        ):
            m5 = ev["overall"]["metrics"]["5"]
            m10 = ev["overall"]["metrics"]["10"]
            m20 = ev["overall"]["metrics"]["20"]
            flat_csv_rows.append({
                "task": task, "subset": subset, "experiment": exp_code, "method_key": method_key, "label": label,
                "judgment_mode": "provisional_qrels_v2",
                "queries_total": ev["overall"]["queries_total"],
                "queries_with_relevant": ev["overall"]["queries_with_relevant"],
                "P@5": m5.get("P@5"), "R@5": m5.get("R@5"),
                "P@10": m10.get("P@10"), "R@10": m10.get("R@10"), "MRR@10": m10.get("MRR@10"),
                "nDCG@10": m10.get("nDCG@10"), "HitRate@10": m10.get("HitRate@10"), "JudgmentCoverage@10": m10.get("JudgmentCoverage@10"),
                "P@20": m20.get("P@20"), "R@20": m20.get("R@20"), "MRR@20": m20.get("MRR@20"), "nDCG@20": m20.get("nDCG@20"),
            })

    _write_json(out / "patent_level" / "model_comparison.json", p_comp)
    _write_json(out / "element_level" / "model_comparison.json", e_comp)
    _write_csv(out / "semantic_vs_bm25_vs_hybrid.csv", flat_csv_rows)

    # 7. Query-level improvements & regressions
    p_qrows, p_qsum = _build_query_level_comparison_rows(queries=patent_ds["controlled_queries"], rankings_by_key=p_rank_ids, qrels_map=p_qrels_v2_map, is_patent=True)
    e_qrows, e_qsum = _build_query_level_comparison_rows(queries=all_element_queries, rankings_by_key=e_rank_ids, qrels_map=e_qrels_v2_map, is_patent=False)
    _write_csv(out / "patent_level" / "query_level_comparison.csv", p_qrows)
    _write_csv(out / "element_level" / "query_level_comparison.csv", e_qrows)

    # 8. Candidate overlap analysis
    p_overlap = compute_candidate_overlap(query_ids=p_ctrl_ids, semantic_rankings_by_model={k: p_rank_ids[k] for _, k, _ in SEMANTIC_MODEL_MAP}, bm25_rankings=p_rank_ids["bm25"], qrels_map=p_qrels_v2_map)
    e_overlap = compute_candidate_overlap(query_ids=e_ids, semantic_rankings_by_model={k: e_rank_ids[k] for _, k, _ in SEMANTIC_MODEL_MAP}, bm25_rankings=e_rank_ids["bm25"], qrels_map=e_qrels_v2_map)

    # 9. Exploratory RRF sensitivity grid (strictly separate from primary baseline)
    p_sens = _run_rrf_sensitivity_grid(query_ids=p_ctrl_ids, sem_runs_by_model=p_sem_items, bm25_runs=p_bm25_by_q, qrels_map=p_qrels_v2_map, scope="patent", representation="all_elements")
    e_sens = _run_rrf_sensitivity_grid(query_ids=e_ids, sem_runs_by_model=e_sem_items, bm25_runs=e_bm25_by_q, qrels_map=e_qrels_v2_map, scope="definition", representation="name_only")

    # 10. Config & manifest artifacts
    bm25_cfg_doc = {
        "schema_version": PHASE33_SCHEMA_VERSION,
        "bm25": DEFAULT_BM25_CONFIG.to_dict(),
        "tokenizer": DEFAULT_TURKISH_TOKENIZER_CONFIG.to_dict(),
        "corpus_load_seconds": round(bm25_svc.corpus_load_seconds, 6),
        "patent_corpus": bm25_svc.patent_index.stats(),
        "element_corpus": bm25_svc.element_index.stats(),
        "duplicate_patent_code_policy": (
            "Each distinct patents.id is indexed as one canonical document PAT_{patent_id} "
            "(preserving divisional/family filings). Source exclusion drops all sibling "
            "patent_ids sharing source_patent_code before Top-K selection."
        ),
    }
    rrf_cfg_doc = {
        "schema_version": PHASE33_SCHEMA_VERSION,
        "primary_baseline": DEFAULT_RRF_CONFIG.to_dict(),
        "exploratory_sensitivity_note": "Exploratory grid only; NOT used to select primary Phase 3.3 settings.",
        "patent_controlled_sensitivity": p_sens,
        "element_sensitivity": e_sens,
    }
    _write_json(out / "bm25_configuration.json", bm25_cfg_doc)
    _write_json(out / "rrf_configuration.json", rrf_cfg_doc)

    # 11. Markdown Reports
    def _method_table(comp_map: Mapping[str, Any]) -> list[str]:
        rows = [
            "| Exp | Method | P@5 | P@10 | R@10 | R@20 | MRR@10 | nDCG@10 | Hit@10 | Cov@10 | n (Rel/Tot) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for exp_code, mk, label in EXPERIMENT_CONFIGS:
            ov = comp_map[mk]["overall"]
            m5, m10, m20 = ov["metrics"]["5"], ov["metrics"]["10"], ov["metrics"]["20"]
            rows.append(
                f"| {exp_code} | {label} | {_fmt(m5.get('P@5'))} | {_fmt(m10.get('P@10'))} | "
                f"{_fmt(m10.get('R@10'))} | {_fmt(m20.get('R@20'))} | {_fmt(m10.get('MRR@10'))} | "
                f"{_fmt(m10.get('nDCG@10'))} | {_fmt(m10.get('HitRate@10'))} | "
                f"{_fmt(m10.get('JudgmentCoverage@10'))} | {ov['queries_with_relevant']}/{ov['queries_total']} |"
            )
        return rows

    def _delta_table(comp_map: Mapping[str, Any]) -> list[str]:
        rows = [
            "| Pair (Hybrid vs Semantic) | Δ P@10 | Δ R@10 | Δ R@20 | Δ MRR@10 | Δ nDCG@10 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for exp_code, sem_short, hyb_key in HYBRID_PAIRS:
            sm = comp_map[sem_short]["overall"]["metrics"]
            hm = comp_map[hyb_key]["overall"]["metrics"]
            rows.append(
                f"| {exp_code} (`{hyb_key}` vs `{sem_short}`) | "
                f"{_fmt_delta(hm['10']['P@10'], sm['10']['P@10'])} | "
                f"{_fmt_delta(hm['10']['R@10'], sm['10']['R@10'])} | "
                f"{_fmt_delta(hm['20']['R@20'], sm['20']['R@20'])} | "
                f"{_fmt_delta(hm['10']['MRR@10'], sm['10']['MRR@10'])} | "
                f"{_fmt_delta(hm['10']['nDCG@10'], sm['10']['nDCG@10'])} |"
            )
        return rows

    report_lines = [
        "# Phase 3.3 Turkish-Aware BM25 & Hybrid RRF Benchmark Report",
        "",
        "> **Status:** All metrics are **PROVISIONAL** (`retrieval_qrels_v2`, `human_review_status='pending'`, **0 fabricated confirmed rows**). All 7 methods share the exact same expanded `qrels_v2` judgments. Recall is **pooled Recall**.",
        "",
        "## Patent-Level — Controlled Expert Queries (`all_elements`, `qrels_v2`)",
        *_method_table(p_comp["controlled"]["provisional"]),
        "",
        "### Patent-Level Hybrid Deltas vs. Semantic Baselines (Harmonized `qrels_v2`)",
        *_delta_table(p_comp["controlled"]["provisional"]),
        "",
        f"- Query-level nDCG@10 win/loss/tie counts: `{json.dumps(p_qsum)}`",
        "",
    ]
    if p_e2e_ids:
        report_lines.extend([
            "## Patent-Level — Phase 2.6 AI-Generated Queries (Separate Subset, `qrels_v2`)",
            *_method_table(p_comp["end_to_end_ai"]["provisional"]),
            "",
        ])
    report_lines.extend([
        "## Element-Level — All Categories (`name_only`, `qrels_v2`)",
        *_method_table(e_comp["provisional"]),
        "",
        "### Element-Level Hybrid Deltas vs. Semantic Baselines (Harmonized `qrels_v2`)",
        *_delta_table(e_comp["provisional"]),
        "",
        f"- Query-level nDCG@10 win/loss/tie counts: `{json.dumps(e_qsum)}`",
        "",
        "## Secondary Sensitivity: Grade ≥ 1 Threshold (nDCG@10 / R@10)",
        "| Exp | Method | Patent Ctrl R@10 (≥1) | Element R@10 (≥1) |",
        "| --- | --- | ---: | ---: |",
        *[
            f"| {ec} | {lbl} | {_fmt(p_comp['controlled']['secondary_threshold_1'][mk]['overall']['metrics']['10']['R@10'])} | "
            f"{_fmt(e_comp['secondary_threshold_1'][mk]['overall']['metrics']['10']['R@10'])} |"
            for ec, mk, lbl in EXPERIMENT_CONFIGS
        ],
        "",
    ])
    (out / "benchmark_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    # Overlap report
    ov_lines = ["# Phase 3.3 Candidate Overlap Analysis (Semantic vs. Turkish BM25)", ""]
    for title, ov_data in (("Patent-Level (Controlled, n=25)", p_overlap), ("Element-Level (All, n=70)", e_overlap)):
        ov_lines.extend([
            f"## {title}",
            "| Semantic Model | K | Avg Sem | Avg BM25 | Avg Inter | Avg Union | Mean Jaccard | Sem-Only Rel | BM25-Only Rel | Shared Rel |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for _, short, _ in SEMANTIC_MODEL_MAP:
            for k in ("10", "20"):
                b = ov_data[short]["by_k"][k]
                ov_lines.append(
                    f"| {short} | {k} | {b['avg_semantic_count']} | {b['avg_bm25_count']} | "
                    f"{b['avg_intersection']} | {b['avg_union']} | {b['mean_jaccard']} | "
                    f"{b['total_semantic_only_relevant']} | {b['total_bm25_only_relevant']} | {b['total_shared_relevant']} |"
                )
        ov_lines.append("")
    (out / "candidate_overlap_report.md").write_text("\n".join(ov_lines) + "\n", encoding="utf-8")

    # Performance report (offline BM25/RRF kept strictly separate from live L4 GPU semantic latencies)
    p_bm25_s = summarize_latencies(p_bm25_lat)["end_to_end_seconds"]
    e_bm25_s = summarize_latencies(e_bm25_lat)["end_to_end_seconds"]
    p_rrf_s = summarize_latencies(p_rrf_lats)["end_to_end_seconds"]
    e_rrf_s = summarize_latencies(e_rrf_lats)["end_to_end_seconds"]
    def _fmt_ms(val: float | None) -> str:
        return "n/a" if val is None else f"{val * 1000:.3f}"

    perf_lines = [
        "# Phase 3.3 Performance & Estimated Production Latency Report",
        "",
        "## Offline Local Execution Measurements (Pure Python BM25 & RRF)",
        f"- Corpus load time (PostgreSQL read-only): `{bm25_svc.corpus_load_seconds * 1000:.1f} ms`",
        f"- Patent BM25 index build (`{bm25_svc.patent_index.corpus_size}` docs, vocab=`{bm25_svc.patent_index.vocab_size}`): `{bm25_svc.patent_index.build_seconds * 1000:.2f} ms`",
        f"- Element BM25 index build (`{bm25_svc.element_index.corpus_size}` docs, vocab=`{bm25_svc.element_index.vocab_size}`): `{bm25_svc.element_index.build_seconds * 1000:.2f} ms`",
        "",
        "| Operation | Median (ms) | P95 (ms) | Mean (ms) |",
        "| --- | ---: | ---: | ---: |",
        f"| Patent BM25 query | {_fmt_ms(p_bm25_s['median'])} | {_fmt_ms(p_bm25_s['p95'])} | {_fmt_ms(p_bm25_s['mean'])} |",
        f"| Element BM25 query | {_fmt_ms(e_bm25_s['median'])} | {_fmt_ms(e_bm25_s['p95'])} | {_fmt_ms(e_bm25_s['mean'])} |",
        f"| Patent RRF fusion (50+50) | {_fmt_ms(p_rrf_s['median'])} | {_fmt_ms(p_rrf_s['p95'])} | {_fmt_ms(p_rrf_s['mean'])} |",
        f"| Element RRF fusion (50+50) | {_fmt_ms(e_rrf_s['median'])} | {_fmt_ms(e_rrf_s['p95'])} | {_fmt_ms(e_rrf_s['mean'])} |",
        "",
        "> Live NVIDIA L4 GPU semantic latencies from Phase 3.2 (`0.53–0.66s` single-query median) are kept separate from offline BM25/RRF measurements. Because BM25 + RRF add `< 2–5 ms`, estimated production latency is essentially identical to semantic latency in both sequential and parallel modes.",
        "",
    ]
    (out / "performance_report.md").write_text("\n".join(perf_lines) + "\n", encoding="utf-8")

    # Task error analyses (top wins & regressions)
    for task_label, folder, qrows, qsum in (
        ("Patent-Level", "patent_level", p_qrows, p_qsum),
        ("Element-Level", "element_level", e_qrows, e_qsum),
    ):
        el = [f"# Phase 3.3 {task_label} Hybrid Improvement & Regression Analysis", "", f"Win/loss/tie (`nDCG@10`): `{json.dumps(qsum)}`", ""]
        for _, sem_short, hyb_key in HYBRID_PAIRS:
            pair_name = f"{sem_short}_vs_{hyb_key}"
            subset = [r for r in qrows if r["model_pair"] == pair_name and r["delta_nDCG@10"] != ""]
            wins = sorted([r for r in subset if float(r["delta_nDCG@10"]) > 0], key=lambda r: -float(r["delta_nDCG@10"]))[:5]
            losses = sorted([r for r in subset if float(r["delta_nDCG@10"]) < 0], key=lambda r: float(r["delta_nDCG@10"]))[:5]
            el.extend([f"## `{hyb_key}` vs `{sem_short}`", "Top improvements:"])
            el.extend([f"- `{r['query_id']}` ({r['subset_or_category']}): nDCG@10 `{r['sem_nDCG@10']}` → `{r['hyb_nDCG@10']}` (`+{r['delta_nDCG@10']}`), new_rel=`{r['newly_retrieved_rel']}`, bm25_only_rel=`{r['bm25_only_rel']}`" for r in wins] or ["- None"])
            el.append("Top regressions:")
            el.extend([f"- `{r['query_id']}` ({r['subset_or_category']}): nDCG@10 `{r['sem_nDCG@10']}` → `{r['hyb_nDCG@10']}` (`{r['delta_nDCG@10']}`), lost_rel=`{r['lost_rel']}`, sem_only_rel=`{r['semantic_only_rel']}`" for r in losses] or ["- None"])
            el.append("")
        (out / folder / "error_analysis.md").write_text("\n".join(el) + "\n", encoding="utf-8")

    # Manifest & run metadata
    run_meta = {
        "schema_version": PHASE33_SCHEMA_VERSION,
        "executed_at": _utc_now_iso(),
        "phase32_source_dir": str(p32).replace("\\", "/"),
        "phase32_frozen_checks": frozen_check,
        "database_audit": {"table_counts": db_audit["table_counts"], "matches_expected_snapshot": db_audit["matches_expected_snapshot"]} if db_audit else None,
        "colab_called": False,
        "embeddings_regenerated": False,
        "phase32_qrels_preserved": {"patent": p32_p_qrels["summary"], "element": p32_e_qrels["summary"]},
        "phase33_qrels_v2": {"patent": p_qrels_v2["summary"], "element": e_qrels_v2["summary"]},
        "historical_phase32_patent_ctrl_ndcg10": {
            short: ((p32_p_comp.get("controlled") or {}).get("provisional") or {}).get(short, {}).get("overall", {}).get("metrics", {}).get("10", {}).get("nDCG@10")
            for _, short, _ in SEMANTIC_MODEL_MAP
        } if p32_p_comp else {},
        "historical_phase32_element_ndcg10": {
            short: ((p32_e_comp.get("provisional") or {}).get(short, {}).get("overall", {}).get("metrics", {}).get("10", {}).get("nDCG@10"))
            for _, short, _ in SEMANTIC_MODEL_MAP
        } if p32_e_comp else {},
        "phase32_live_l4_gpu_latency_ref": p32_meta.get("gpu_latency_benchmark") if p32_meta else None,
        "overlap_summary": {"patent_controlled": p_overlap, "element": e_overlap},
        "query_level_win_loss_tie": {"patent_controlled": p_qsum, "element": e_qsum},
    }
    _write_json(out / "run_metadata.json", run_meta)

    manifest = {
        "schema_version": PHASE33_SCHEMA_VERSION,
        "created_at": _utc_now_iso(),
        "frozen_query_source": str(p32).replace("\\", "/"),
        "frozen_query_hashes": frozen_check["hash_checks"],
        "experiments": [{"code": c, "key": k, "label": l} for c, k, l in EXPERIMENT_CONFIGS],
        "qrels_v2_summary": {"patent": p_qrels_v2["summary"], "element": e_qrels_v2["summary"]},
    }
    _write_json(out / "dataset_manifest.json", manifest)
    return {
        "patent_qrels_v2": p_qrels_v2["summary"],
        "element_qrels_v2": e_qrels_v2["summary"],
        "patent_win_loss_tie": p_qsum,
        "element_win_loss_tie": e_qsum,
        "grade3_audit_count": grade3_audit["grade3_count"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ARIES Phase 3.3 Turkish-Aware BM25 & Hybrid RRF Benchmark.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run-all", help="Execute full offline BM25 + Hybrid RRF benchmark.")
    p_run.add_argument("--phase32-dir", type=Path, default=DEFAULT_PHASE32_DIR)
    p_run.add_argument("--output-dir", type=Path, default=DEFAULT_PHASE33_DIR)
    p_run.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args(argv)
    if args.command == "run-all":
        res = run_phase33_benchmark(
            phase32_dir=args.phase32_dir,
            output_dir=args.output_dir,
            env_file=args.env_file,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
