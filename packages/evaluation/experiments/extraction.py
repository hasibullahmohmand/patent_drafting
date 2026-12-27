"""CLI: ``python -m evaluation.experiments.extraction --cases-dir data/processed/cases --kb-dir data/processed
--output-dir data/experiments/extraction/<run> --backend dry-run|qwen``.

``dry-run`` works anywhere and only prepares inputs. ``qwen`` needs a CUDA GPU (e.g. Colab).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from evaluation.experiments.extraction_experiment import ExtractionConfig, run_extraction_experiment


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    p = argparse.ArgumentParser(prog="python -m evaluation.experiments.extraction")
    p.add_argument("--cases-dir", type=Path, required=True)
    p.add_argument("--kb-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--backend", choices=("dry-run", "qwen"), default="dry-run")
    p.add_argument("--conditions", default="ABCD")
    p.add_argument("--cases", nargs="*", default=())
    p.add_argument("--max-chars", type=int, default=12000)
    p.add_argument("--max-images", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--quantization", choices=("4bit",), default=None)
    p.add_argument("--max-pixels", type=int, default=768 * 28 * 28)
    p.add_argument("--reference-annotations", type=Path, default=None)
    p.add_argument("--manual-mappings", type=Path, default=None)
    args = p.parse_args(argv)
    cfg = ExtractionConfig(
        cases_dir=args.cases_dir, kb_dir=args.kb_dir, output_dir=args.output_dir, backend=args.backend,
        conditions=tuple(args.conditions), case_ids=tuple(args.cases), max_chars=args.max_chars,
        max_images=args.max_images, max_new_tokens=args.max_new_tokens, model_id=args.model_id, dtype=args.dtype,
        quantization=args.quantization, max_pixels=args.max_pixels,
        reference_annotations=args.reference_annotations, manual_mappings=args.manual_mappings,
    )
    result = run_extraction_experiment(cfg)
    print(f"status: {result['status']} | requests prepared: {result['requests_prepared']}")
    for cond, m in sorted(result.get("metrics", {}).items()):
        print(f"  {cond}: micro_strict={m['micro_strict']} unresolved={m['unresolved_predictions']} verified_refs={m['references_verified']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
