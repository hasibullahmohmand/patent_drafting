"""CLI: ``python -m evaluation.experiments.retrieval --kb-dir data/processed --output-dir data/experiments/retrieval/<run>``.

Add ``--dense-model BAAI/bge-m3`` (or ``intfloat/multilingual-e5-base``) to include R3/R4/R5.
Embeddings are cached in ``--embedding-cache`` (keep it under ``data/``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evaluation.experiments.retrieval_experiment import RetrievalConfig, run_retrieval_experiment
from rag.retrieval.queries import VARIANTS


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    p = argparse.ArgumentParser(prog="python -m evaluation.experiments.retrieval")
    p.add_argument("--kb-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--cases-dir", type=Path, default=None)
    p.add_argument("--dense-model", default=None)
    p.add_argument("--embedding-cache", type=Path, default=None)
    p.add_argument("--weak-queries", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--variants", default="".join(VARIANTS), help="subset of ABCDE")
    p.add_argument("--human-labels", type=Path, default=None, help="filled retrieval_relevance_annotation.csv")
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--pilot-queries", type=Path, default=None, help="pre-built pilot_queries.jsonl (alternative to --cases-dir)")
    p.add_argument("--overwrite", action="store_true", help="allow replacing a completed run in --output-dir")
    args = p.parse_args(argv)
    cfg = RetrievalConfig(
        kb_dir=args.kb_dir,
        output_dir=args.output_dir,
        cases_dir=args.cases_dir,
        dense_model=args.dense_model,
        embedding_cache=args.embedding_cache,
        weak_queries=args.weak_queries,
        seed=args.seed,
        variants=tuple(args.variants),
        human_labels=args.human_labels,
        device=args.device,
        batch_size=args.batch_size,
        pilot_queries=args.pilot_queries,
        overwrite=args.overwrite,
    )
    result = run_retrieval_experiment(cfg)
    print(f"dense: {result['dense_status']} | corpus: {result['corpus_size']} | weak queries: {result['weak_benchmark']['queries']} | pilot queries: {result['pilot_queries']}")
    print("PROXY (weak labels, not ground truth):")
    for name, m in sorted(result["proxy_metrics"].items()):
        print(f"  {name:28s} hit@10={m.get('hit@10')} mrr@10={m.get('mrr@10')} ndcg@10={m.get('ndcg@10')} p@10={m.get('precision@10')}")
    print(json.dumps({"artifacts": str(args.output_dir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
