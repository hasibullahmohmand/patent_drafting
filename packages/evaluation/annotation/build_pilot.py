"""CLI: build or import the ground-truth annotation pilot (local files only).

    python -m evaluation.annotation.build_pilot build \
        --retrieval-dir data/experiments/retrieval/lexical_baseline_seed42 \
        --kb-dir data/processed --cases-dir data/processed/cases \
        --output-dir data/annotation/ground_truth_pilot_v1

    python -m evaluation.annotation.build_pilot import \
        --workbook data/annotation/ground_truth_pilot_v1/ground_truth_pilot_v1.xlsx \
        --key data/annotation/ground_truth_pilot_v1/_key/annotation_key_v1.jsonl \
        --output-dir data/annotation/ground_truth_pilot_v1/imported

Add ``--extra-run-dir`` (repeatable) to pool dense/hybrid pilot runs from Colab (same JSONL format
as ``human/pilot_runs``) into a new version directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evaluation.annotation.ground_truth_pilot import PilotConfig, build_pilot, import_annotations


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    p = argparse.ArgumentParser(prog="python -m evaluation.annotation.build_pilot")
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--retrieval-dir", type=Path, required=True)
    b.add_argument("--kb-dir", type=Path, required=True)
    b.add_argument("--cases-dir", type=Path, required=True)
    b.add_argument("--output-dir", type=Path, required=True)
    b.add_argument("--n-queries", type=int, default=24)
    b.add_argument("--max-candidates", type=int, default=12)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--extra-run-dir", type=Path, action="append", default=[])
    b.add_argument("--overwrite", action="store_true")
    i = sub.add_parser("import")
    i.add_argument("--workbook", type=Path, required=True)
    i.add_argument("--key", type=Path, required=True)
    i.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args(argv)
    if args.command == "build":
        manifest = build_pilot(PilotConfig(args.retrieval_dir, args.kb_dir, args.cases_dir, args.output_dir, n_queries=args.n_queries,
                                           max_candidates=args.max_candidates, seed=args.seed, extra_run_dirs=tuple(args.extra_run_dir),
                                           overwrite=args.overwrite))
        print(json.dumps({k: manifest[k] for k in ("n_queries_sampled", "n_items", "methods_pooled", "profiles", "per_case_queries",
                                                   "name_relation_hints", "outputs")}, ensure_ascii=False, indent=2))
    else:
        report = import_annotations(args.workbook, args.key, args.output_dir)
        print(json.dumps({k: report[k] for k in ("judged_items", "judged_queries", "problems")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
