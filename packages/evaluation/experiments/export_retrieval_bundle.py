"""Minimal, image-free bundle for running retrieval experiments on an external GPU runtime (Colab).

Why this module exists
----------------------
Dense retrieval is too slow on the local CPU. This module packages only what notebook 01 needs,
as two separate ZIP files so that pilot-case data can be withheld:

``retrieval_bundle_<tag>.zip`` (knowledge base only):
    code/                    domain, rag (ingestion.jsonl_io, retrieval, documents.patent_reference_list),
                             evaluation (retrieval metrics, benchmarks, retrieval experiment)
    kb/definitions.jsonl     corpus records reduced to the fields retrieval reads
                             (no source file names, row provenance or quality flags)
    reference/lexical_baseline/   metrics, tables, config and weak-query list of the local lexical run
    requirements.txt, BUNDLE_MANIFEST.json (file checksums, exclusions)

``retrieval_pilot_queries_<tag>.zip`` (optional; case-derived):
    pilot_queries.jsonl      pre-built pilot queries (element names, BBF title, research-report feature
                             snippets, related names, held-out texts); no documents or blocks

Not included: raw archives, case documents and blocks, BBFs, images, personal data, .git,
credentials, virtual environments, model weights, embeddings. The weak-label benchmark is rebuilt
deterministically from the corpus (seed 42), so Colab evaluates the same 300 queries as the local
lexical baseline; the notebook checks this against ``reference/lexical_baseline/weak_query_ids.json``.
CLI: ``python -m evaluation.experiments.export_retrieval_bundle --kb-dir ... --cases-dir ... --lexical-run ... --output-dir data/exports``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

from evaluation.benchmarks.pilot_cases import build_pilot_queries, build_reference_elements, load_case_data
from evaluation.experiments.retrieval_experiment import query_to_record
from rag.retrieval.corpus import load_corpus

PACKAGES_ROOT = Path(__file__).resolve().parents[2]
CODE_FILES = (
    "domain/__init__.py", "domain/normalization.py", "domain/identifiers.py", "domain/patent.py",
    "domain/provenance.py", "domain/elements.py", "domain/cases.py",
    "rag/__init__.py", "rag/ingestion/__init__.py", "rag/ingestion/jsonl_io.py",
    "rag/documents/__init__.py", "rag/documents/patent_reference_list.py",
    "rag/retrieval/__init__.py", "rag/retrieval/text.py", "rag/retrieval/corpus.py", "rag/retrieval/lexical.py",
    "rag/retrieval/dense.py", "rag/retrieval/queries.py", "rag/retrieval/specificity.py",
    "evaluation/__init__.py", "evaluation/retrieval_metrics.py",
    "evaluation/benchmarks/__init__.py", "evaluation/benchmarks/weak_retrieval.py", "evaluation/benchmarks/pilot_cases.py",
    "evaluation/experiments/__init__.py", "evaluation/experiments/retrieval_experiment.py", "evaluation/experiments/retrieval.py",
)
CORPUS_FIELDS = (
    "definition_id", "element_id", "document_id", "parent_project_code", "patent_title", "element_name_raw",
    "element_name_normalized", "definition_text", "definition_text_normalized", "cooccurring_elements",
)
REFERENCE_FILES = ("proxy/metrics.json", "proxy/comparison_table.md", "proxy/comparison_table.csv", "config.json", "runtime.json")
REQUIREMENTS = "# preinstalled on Colab: torch, transformers, numpy, matplotlib, pydantic>=2\ntransformers>=4.40\npydantic>=2\nnumpy\nmatplotlib\n"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def export(kb_dir: Path, cases_dir: Path | None, lexical_run: Path, output_dir: Path, tag: str) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    main_zip = output_dir / f"retrieval_bundle_{tag}.zip"
    pilot_zip = output_dir / f"retrieval_pilot_queries_{tag}.zip"
    for z in (main_zip, pilot_zip):
        if z.exists():
            raise FileExistsError(f"{z} exists; use a new --tag")
    manifest: dict = {"bundle": main_zip.name, "files": {}, "excluded": [
        "raw archives", "case documents, content blocks, BBFs, research reports, final patents", "images",
        "personal / administrative data", ".git", "credentials", "virtual environments", "model weights", "embeddings",
        "definition fields: source_file_name, source_position, provenance, quality_flags, raw references",
    ]}

    corpus_lines = []
    with (kb_dir / "definitions.jsonl").open(encoding="utf-8") as h:
        for line in h:
            d = json.loads(line)
            corpus_lines.append(json.dumps({k: d[k] for k in CORPUS_FIELDS}, ensure_ascii=False))
    corpus_bytes = ("\n".join(corpus_lines) + "\n").encode("utf-8")

    weak_ids = []
    with (lexical_run / "benchmark" / "queries.jsonl").open(encoding="utf-8") as h:
        for line in h:
            r = json.loads(line)
            if r["benchmark"].startswith("weak_label"):
                weak_ids.append(r["query_id"])

    with zipfile.ZipFile(main_zip, "w", zipfile.ZIP_DEFLATED) as z:
        def add(name: str, data: bytes) -> None:
            z.writestr(name, data)
            manifest["files"][name] = {"bytes": len(data), "sha256": _sha(data)}

        for rel in CODE_FILES:
            add(f"code/{rel}", (PACKAGES_ROOT / rel).read_bytes())
        add("kb/definitions.jsonl", corpus_bytes)
        for rel in REFERENCE_FILES:
            add(f"reference/lexical_baseline/{rel}", (lexical_run / rel).read_bytes())
        add("reference/lexical_baseline/weak_query_ids.json", json.dumps(weak_ids, indent=0).encode("utf-8"))
        add("requirements.txt", REQUIREMENTS.encode("utf-8"))
        manifest["corpus_records"] = len(corpus_lines)
        manifest["weak_queries_in_reference"] = len(weak_ids)
        z.writestr("BUNDLE_MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=1))

    pilot_info = None
    if cases_dir and (cases_dir / "case_documents.jsonl").exists():
        corpus = load_corpus(kb_dir / "definitions.jsonl")
        case_data = load_case_data(cases_dir)
        with (kb_dir / "elements.jsonl").open(encoding="utf-8") as h:
            kb_elements = [json.loads(line) for line in h]
        references = build_reference_elements(case_data, kb_elements)
        defs_by_family = defaultdict(list)
        for e in corpus:
            defs_by_family[e.family_key].append(e.definition_text_normalized)
        queries = build_pilot_queries(case_data, references, defs_by_family)
        lines = [json.dumps(query_to_record(q), ensure_ascii=True) for q in queries]  # escapes lone surrogates from legacy text
        data = ("\n".join(lines) + "\n").encode("utf-8")
        with zipfile.ZipFile(pilot_zip, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("pilot_queries.jsonl", data)
            z.writestr("PILOT_MANIFEST.json", json.dumps({
                "queries": len(queries), "sha256": _sha(data),
                "note": "Case-derived (BBF title, research-report feature snippets, auto reference names). "
                        "Use only if external processing of pilot-case data is approved.",
            }, indent=1))
        pilot_info = {"zip": str(pilot_zip), "queries": len(queries)}
    return {"main_zip": str(main_zip), "main_zip_bytes": main_zip.stat().st_size, "corpus_records": len(corpus_lines),
            "weak_queries_in_reference": len(weak_ids), "pilot": pilot_info}


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    p = argparse.ArgumentParser(prog="python -m evaluation.experiments.export_retrieval_bundle")
    p.add_argument("--kb-dir", type=Path, required=True)
    p.add_argument("--cases-dir", type=Path, default=None, help="omit to skip the pilot-queries ZIP")
    p.add_argument("--lexical-run", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--tag", default="v1")
    args = p.parse_args(argv)
    print(json.dumps(export(args.kb_dir, args.cases_dir, args.lexical_run, args.output_dir, args.tag), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
