"""Retrieval experiments R1–R5 with query ablation A–E, proxy metrics and annotation pooling.

Why this module exists
----------------------
It runs every retrieval method under identical indexed content and leakage controls, and writes
machine-readable artifacts for the intermediate report:

    <out>/config.json                      resolved configuration, model ids, seeds, corpus size
    <out>/benchmark/                       queries, weak qrels, reference elements (+ annotation CSV)
    <out>/proxy/                           AUTOMATIC WEAK-LABEL results (diagnostic, not ground truth)
    <out>/human/                           pilot runs, pooled relevance-annotation CSV, human metrics
                                           (only if a filled annotation file is supplied)
    <out>/runtime.json, <out>/leakage_report.json, <out>/plots/

Methods: R1 exact normalized name; R2 BM25 (F5 stems); R3 dense (bge-m3 or e5); R4 RRF(R2, R3);
R5 context-aware fusion RRF(R1, R2, R3) — the name match acts as one signal among others. If no
dense model is available, R3/R4 are skipped and R5 is computed as RRF(R1, R2) and labelled
``R5_lexical_only``. Nothing is fabricated: skipped methods are reported as skipped.
"""

from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from evaluation.benchmarks.pilot_cases import (
    build_pilot_queries,
    build_reference_elements,
    load_case_data,
    write_reference_annotation_csv,
)
from evaluation.benchmarks.weak_retrieval import build_weak_benchmark
from evaluation.retrieval_metrics import evaluate_run
from rag.ingestion.jsonl_io import write_json, write_jsonl
from rag.retrieval.corpus import INDEX_FIELDS_VERSION, family_key, load_corpus
from rag.retrieval.lexical import BM25Retriever, ExactNameRetriever, reciprocal_rank_fusion
from rag.retrieval.queries import VARIANTS, LeakageFilter, RetrievalQuery, build_query_text, missing_context
from rag.retrieval.specificity import specificity_flags

CANDIDATE_DEPTH = 100
EVAL_K = 10
POOL_DEPTH = 10


@dataclass
class RetrievalConfig:
    kb_dir: Path
    output_dir: Path
    cases_dir: Path | None = None
    dense_model: str | None = None
    embedding_cache: Path | None = None
    weak_queries: int = 300
    seed: int = 42
    variants: tuple[str, ...] = VARIANTS
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    bm25_stem: str = "f5"
    rrf_k: int = 60
    human_labels: Path | None = None
    device: str | None = None
    batch_size: int = 32
    pilot_queries: Path | None = None  # pre-built pilot queries (export bundle) instead of cases_dir
    overwrite: bool = False
    notes: dict = field(default_factory=dict)


def _query_record(q, variant_texts):
    return {
        "query_id": q.query_id,
        "benchmark": q.benchmark,
        "family_key": q.family_key,
        "element_name": q.element_name,
        "invention_title": q.invention_title,
        "technical_explanation": q.technical_explanation,
        "related_elements": list(q.related_elements),
        "variant_texts": variant_texts,
        "metadata": q.metadata,
    }


def _write_jsonl_dicts(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as h:
        for row in rows:
            h.write(json.dumps(row, ensure_ascii=False) + "\n")


def query_to_record(q: RetrievalQuery) -> dict:
    """Full, loadable serialization of a query (incl. held-out texts for the leakage filter)."""
    return {
        "query_id": q.query_id, "benchmark": q.benchmark, "family_key": q.family_key,
        "element_name": q.element_name, "invention_title": q.invention_title,
        "technical_explanation": q.technical_explanation, "related_elements": list(q.related_elements),
        "held_out_texts": sorted(q.held_out_texts), "metadata": q.metadata,
    }


def load_queries(path: Path) -> list[RetrievalQuery]:
    with Path(path).open(encoding="utf-8") as h:
        rows = [json.loads(line) for line in h if line.strip()]
    return [
        RetrievalQuery(**{**r, "related_elements": tuple(r["related_elements"]), "held_out_texts": frozenset(r["held_out_texts"])})
        for r in rows
    ]


def run_retrieval_experiment(cfg: RetrievalConfig) -> dict:
    out = cfg.output_dir
    if (out / "config.json").exists() and not cfg.overwrite:
        raise FileExistsError(f"{out} already holds a completed run; choose a new --output-dir or pass --overwrite")
    for sub in ("benchmark", "proxy", "human", "plots"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    corpus = load_corpus(cfg.kb_dir / "definitions.jsonl")
    ids = [e.definition_id for e in corpus]
    timings["load_corpus_s"] = time.perf_counter() - t0

    # ---------------------------------------------------------------- benchmarks
    weak_queries, weak_qrels, weak_stats = build_weak_benchmark(corpus, n_queries=cfg.weak_queries, seed=cfg.seed)
    pilot_queries, references = [], []
    if cfg.cases_dir and (cfg.cases_dir / "case_documents.jsonl").exists():
        case_data = load_case_data(cfg.cases_dir)
        with (cfg.kb_dir / "elements.jsonl").open(encoding="utf-8") as h:
            kb_elements = [json.loads(line) for line in h]
        references = build_reference_elements(case_data, kb_elements)
        defs_by_family = defaultdict(list)
        for e in corpus:
            defs_by_family[e.family_key].append(e.definition_text_normalized)
        pilot_queries = build_pilot_queries(case_data, references, defs_by_family)
        write_jsonl(out / "benchmark" / "reference_elements.jsonl", references)
        write_reference_annotation_csv(references, out / "benchmark" / "reference_elements_annotation.csv")
    elif cfg.pilot_queries:
        pilot_queries = load_queries(cfg.pilot_queries)
    all_queries = weak_queries + pilot_queries

    # ---------------------------------------------------------------- indexes
    t0 = time.perf_counter()
    r1 = ExactNameRetriever(corpus)
    r2 = BM25Retriever(corpus, k1=cfg.bm25_k1, b=cfg.bm25_b, stem=cfg.bm25_stem)
    timings["build_lexical_indexes_s"] = time.perf_counter() - t0
    dense, encoder, dense_meta, dense_status = None, None, None, "disabled"
    if cfg.dense_model:
        try:
            from rag.retrieval.dense import ENCODER_SPECS, DenseEncoder, DenseRetriever, EncoderSpec, load_or_build_embeddings

            spec = ENCODER_SPECS.get(cfg.dense_model, EncoderSpec(cfg.dense_model))
            t0 = time.perf_counter()
            encoder = DenseEncoder(spec, device=cfg.device, batch_size=cfg.batch_size)
            timings["load_dense_model_s"] = time.perf_counter() - t0
            vectors, dense_meta = load_or_build_embeddings(encoder, [e.index_text for e in corpus], cfg.embedding_cache or out / "embeddings")
            dense = DenseRetriever(vectors, ids)
            dense_status = "ok"
        except Exception as exc:  # noqa: BLE001 - dense is optional; record why it was skipped
            dense_status = f"skipped: {type(exc).__name__}: {exc}"[:400]

    leak = LeakageFilter(corpus)
    leakage_rows = [{"query_id": q.query_id, "benchmark": q.benchmark, **leak.audit(q)} for q in all_queries]

    # ---------------------------------------------------------------- runs
    runs: dict[str, dict[str, list[tuple[int, float]]]] = {}
    variant_texts = {q.query_id: {v: build_query_text(q, v) for v in cfg.variants} for q in all_queries}
    allowed = {q.query_id: leak.allowed_fn(q) for q in all_queries}

    t0 = time.perf_counter()
    runs["R1_exact_name"] = {q.query_id: r1.search(q.element_name, CANDIDATE_DEPTH, allowed[q.query_id]) for q in all_queries}
    timings["R1_s"] = time.perf_counter() - t0
    for v in cfg.variants:
        t0 = time.perf_counter()
        runs[f"R2_bm25|{v}"] = {
            q.query_id: r2.search(variant_texts[q.query_id][v], CANDIDATE_DEPTH, allowed[q.query_id]) for q in all_queries
        }
        timings[f"R2_{v}_s"] = time.perf_counter() - t0
        if dense is not None:
            t0 = time.perf_counter()
            qvecs = encoder.encode([variant_texts[q.query_id][v] for q in all_queries], is_query=True)
            runs[f"R3_dense|{v}"] = {
                q.query_id: dense.search_vector(qvecs[n], CANDIDATE_DEPTH, allowed[q.query_id]) for n, q in enumerate(all_queries)
            }
            timings[f"R3_{v}_s"] = time.perf_counter() - t0
            runs[f"R4_hybrid_rrf|{v}"] = {
                qid: reciprocal_rank_fusion([runs[f"R2_bm25|{v}"][qid], runs[f"R3_dense|{v}"][qid]], CANDIDATE_DEPTH, cfg.rrf_k)
                for qid in variant_texts
            }
            runs[f"R5_context_fusion|{v}"] = {
                qid: reciprocal_rank_fusion(
                    [runs["R1_exact_name"][qid], runs[f"R2_bm25|{v}"][qid], runs[f"R3_dense|{v}"][qid]], CANDIDATE_DEPTH, cfg.rrf_k
                )
                for qid in variant_texts
            }
        else:
            runs[f"R5_lexical_only|{v}"] = {
                qid: reciprocal_rank_fusion([runs["R1_exact_name"][qid], runs[f"R2_bm25|{v}"][qid]], CANDIDATE_DEPTH, cfg.rrf_k)
                for qid in variant_texts
            }

    # ---------------------------------------------------------------- proxy (weak-label) evaluation
    weak_ids = {q.query_id for q in weak_queries}
    proxy_metrics, per_query = {}, {}
    for name, run in runs.items():
        ranked = {qid: [ids[i] for i, _ in hits] for qid, hits in run.items() if qid in weak_ids}
        result = evaluate_run(ranked, weak_qrels, ks=(1, 5, 10), threshold=2)
        proxy_metrics[name] = result["summary"]
        per_query[name] = result["per_query"]
        _write_jsonl_dicts(
            out / "proxy" / "runs" / f"{name.replace('|', '__')}.jsonl",
            ({"query_id": qid, "ranking": [{"definition_id": ids[i], "score": round(s, 6)} for i, s in hits[:EVAL_K]]}
             for qid, hits in run.items() if qid in weak_ids),
        )
    write_json(out / "proxy" / "metrics.json", {
        "label_type": "automatic_weak_labels_not_ground_truth",
        "warning": "Name-based weak labels favour exact-name matching (R1) by construction; not evidence of semantic quality.",
        "benchmark": weak_stats,
        "metrics": proxy_metrics,
    })
    write_json(out / "proxy" / "per_query_metrics.json", per_query)
    _comparison_tables(proxy_metrics, out / "proxy")
    write_json(out / "proxy" / "error_analysis.json", _error_analysis(per_query, weak_queries, runs, ids, corpus))

    # ---------------------------------------------------------------- pilot pooling for human annotation
    pilot_summary = {}
    if pilot_queries:
        pilot_ids = {q.query_id for q in pilot_queries}
        pool_methods = [m for m in runs if m == "R1_exact_name" or m.endswith("|E") or m.endswith("|A")]
        _pooled_annotation_csv(pilot_queries, runs, pool_methods, corpus, out / "human" / "retrieval_relevance_annotation.csv")
        for name, run in runs.items():
            _write_jsonl_dicts(
                out / "human" / "pilot_runs" / f"{name.replace('|', '__')}.jsonl",
                ({"query_id": qid, "ranking": [{"definition_id": ids[i], "score": round(s, 6)} for i, s in hits[:EVAL_K]]}
                 for qid, hits in run.items() if qid in pilot_ids),
            )
        pilot_summary = {"pilot_queries": len(pilot_queries), "pooled_methods": pool_methods}
        if cfg.human_labels and cfg.human_labels.exists():
            pilot_summary["human_metrics"] = _evaluate_human(cfg.human_labels, runs, ids, pilot_ids)
        else:
            pilot_summary["human_metrics"] = "not_available: no filled relevance annotation file supplied"
        write_json(out / "human" / "summary.json", pilot_summary)

    _write_jsonl_dicts(out / "benchmark" / "queries.jsonl", (_query_record(q, variant_texts[q.query_id]) for q in all_queries))
    write_json(out / "benchmark" / "weak_qrels.json", weak_qrels)
    write_json(out / "leakage_report.json", _leakage_summary(leakage_rows, weak_queries, pilot_queries))
    missing = {v: sum(1 for q in weak_queries if missing_context(q, v)) for v in cfg.variants}
    config = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
        "corpus_size": len(corpus),
        "index_fields_version": INDEX_FIELDS_VERSION,
        "candidate_depth": CANDIDATE_DEPTH,
        "eval_k": EVAL_K,
        "dense_status": dense_status,
        "dense_embedding_meta": dense_meta,
        "weak_benchmark": weak_stats,
        "pilot_queries": len(pilot_queries),
        "reference_elements": len(references),
        "weak_queries_missing_context_by_variant": missing,
        "methods_run": sorted(runs),
    }
    write_json(out / "config.json", config)
    write_json(out / "runtime.json", {k: round(v, 3) for k, v in timings.items()})
    _plots(proxy_metrics, out / "plots")
    return config | {"proxy_metrics": proxy_metrics, "pilot": pilot_summary}


def _comparison_tables(metrics: dict, out_dir: Path) -> None:
    cols = ["hit@1", "hit@10", "precision@10", "recall@10", "mrr@10", "ndcg@10", "evaluated_queries"]
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "comparison_table.csv").open("w", encoding="utf-8", newline="") as h:
        w = csv.writer(h)
        w.writerow(["method", "variant", *cols])
        for name, m in sorted(metrics.items()):
            method, _, variant = name.partition("|")
            w.writerow([method, variant or "name_only", *[m.get(c, "") for c in cols]])
    lines = ["| method | variant | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 2)]
    for name, m in sorted(metrics.items()):
        method, _, variant = name.partition("|")
        lines.append(f"| {method} | {variant or 'name_only'} | " + " | ".join(str(m.get(c, "")) for c in cols) + " |")
    (out_dir / "comparison_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _error_analysis(per_query, weak_queries, runs, ids, corpus) -> dict:
    by_q = {q.query_id: q for q in weak_queries}
    failures = defaultdict(list)
    for name, rows in per_query.items():
        for qid, row in rows.items():
            if row.get("hit@10", 0) == 0:
                failures[qid].append(name)
    all_fail = [qid for qid, methods in failures.items() if len(methods) == len(per_query)]
    examples = []
    for qid in sorted(failures, key=lambda q: -len(failures[q]))[:25]:
        q = by_q[qid]
        examples.append({
            "query_id": qid,
            "element_name": q.element_name,
            "failed_methods": sorted(failures[qid]),
            "bm25_E_top3_names": [corpus[i].element_name for i, _ in runs.get("R2_bm25|E", {}).get(qid, [])[:3]],
        })
    return {
        "note": "Failures are relative to weak name-based labels; a 'failure' may still be semantically relevant.",
        "queries_failed_by_all_methods": len(all_fail),
        "failure_counts_by_method": {m: sum(1 for r in rows.values() if r.get("hit@10", 0) == 0) for m, rows in per_query.items()},
        "examples": examples,
    }


def _pooled_annotation_csv(queries, runs, methods, corpus, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as h:
        w = csv.writer(h)
        w.writerow([
            "query_id", "case_id", "element_name", "invention_title", "candidate_definition_id",
            "candidate_element_name", "candidate_definition_text", "candidate_patent_title", "candidate_project_code",
            "retrieved_by(method:rank)", "specificity_markers", "potentially_reusable_general",
            "relevance(0|1|2)", "annotator", "note",
        ])
        for q in queries:
            pooled: dict[int, list[str]] = defaultdict(list)
            for m in methods:
                for rank, (i, _) in enumerate(runs[m][q.query_id][:POOL_DEPTH], start=1):
                    pooled[i].append(f"{m}:{rank}")
            # Order candidates deterministically (by best rank, then id) — NOT by method, to reduce bias.
            for i in sorted(pooled, key=lambda i: (min(int(x.rsplit(":", 1)[1]) for x in pooled[i]), corpus[i].definition_id)):
                e = corpus[i]
                flags = specificity_flags(e.definition_text)
                w.writerow([
                    q.query_id, q.metadata.get("case_id", ""), q.element_name, q.invention_title or "", e.definition_id,
                    e.element_name, e.definition_text, e.patent_title or "", e.parent_project_code or "",
                    "; ".join(pooled[i]), "; ".join(flags["specificity_markers"]), flags["potentially_reusable_general"], "", "", "",
                ])


def _evaluate_human(path: Path, runs, ids, pilot_ids) -> dict:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with path.open(encoding="utf-8-sig") as h:
        for row in csv.DictReader(h):
            grade = (row.get("relevance(0|1|2)") or "").strip()
            if grade in ("0", "1", "2"):
                qrels[row["query_id"]][row["candidate_definition_id"]] = int(grade)
    if not qrels:
        return {"status": "annotation file has no filled relevance grades"}
    result = {"label_type": "human_annotated", "judged_queries": len(qrels), "metrics": {}}
    for name, run in runs.items():
        ranked = {qid: [ids[i] for i, _ in hits] for qid, hits in run.items() if qid in pilot_ids and qid in qrels}
        result["metrics"][name] = evaluate_run(ranked, qrels, ks=(1, 5, 10), threshold=2)["summary"]
    return result


def _leakage_summary(rows, weak_queries, pilot_queries) -> dict:
    def agg(bench):
        sel = [r for r in rows if r["benchmark"] == bench]
        return {
            "queries": len(sel),
            "mean_excluded_same_family": round(sum(r["excluded_same_family"] for r in sel) / max(len(sel), 1), 2),
            "queries_with_cross_partition_exact_duplicates": sum(1 for r in sel if r["excluded_cross_partition_exact_duplicates"]),
            "total_cross_partition_exact_duplicates_excluded": sum(r["excluded_cross_partition_exact_duplicates"] for r in sel),
        }
    benches = sorted({r["benchmark"] for r in rows})
    return {
        "policy": "exclude same patent family (base project code) and exact-duplicate definition texts of the query's own held-out texts",
        "by_benchmark": {b: agg(b) for b in benches},
        "limitations": [
            "Family detection uses the base project code only; related patents with different codes are not detected.",
            "Near-duplicate (non-identical) definition texts across families are not excluded.",
        ],
    }


def _plots(metrics: dict, plot_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    methods = sorted({n.partition("|")[0] for n in metrics if "|" in n})
    variants = sorted({n.partition("|")[2] for n in metrics if "|" in n})
    if not methods:
        return
    plot_dir.mkdir(parents=True, exist_ok=True)
    for metric in ("ndcg@10", "hit@10", "mrr@10"):
        fig, ax = plt.subplots(figsize=(8, 4))
        width = 0.8 / len(methods)
        for n, m in enumerate(methods):
            vals = [metrics.get(f"{m}|{v}", {}).get(metric, 0) for v in variants]
            ax.bar([x + n * width for x in range(len(variants))], vals, width, label=m)
        if "R1_exact_name" in metrics:
            ax.axhline(metrics["R1_exact_name"].get(metric, 0), color="grey", linestyle="--", linewidth=1, label="R1_exact_name")
        ax.set_xticks([x + width * (len(methods) - 1) / 2 for x in range(len(variants))])
        ax.set_xticklabels([f"variant {v}" for v in variants])
        ax.set_ylabel(metric)
        ax.set_title(f"Weak-label proxy benchmark: {metric} (not ground truth)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(plot_dir / f"proxy_{metric.replace('@', '_at_')}.png", dpi=130)
        plt.close(fig)
