"""Sanitized experiment bundle for external runtimes (e.g. Google Colab).

Why this module exists
----------------------
GPU experiments run outside this machine. Only what the experiments need may leave it, and
never personal or administrative content. The bundle mirrors the ``data/processed`` layout so
the same commands work unchanged:

    <bundle>/processed/{patents,elements,definitions}.jsonl     Phase 1 knowledge base
    <bundle>/processed/cases/case_documents.jsonl                without file names / archive paths
    <bundle>/processed/cases/content_blocks.jsonl                administrative blocks removed
    <bundle>/processed/cases/research_features.jsonl
    <bundle>/processed/cases/model_inputs/…                      sanitized extraction inputs
    <bundle>/processed/cases/images/…                            only images referenced by model inputs
    <bundle>/processed/cases/image_label_annotation.csv
    <bundle>/bundle_manifest.json                                contents, exclusions, PII check

The export aborts if pattern-based PII (e-mail, national ID, IBAN, phone) is found in exported
case text. Nothing is uploaded automatically; the user decides whether and where to upload it.
CLI: ``python -m rag.documents.export_bundle --processed-dir data/processed --output data/exports/<name>``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from rag.documents.archives import sha256_file
from rag.documents.privacy import REDACTION_PATTERNS

_DOC_FIELDS_DROPPED = ("display_name", "archive_relative_path", "source_archive")


def _pii_hits(text: str) -> int:
    return sum(len(p.findall(text)) for _, p in REDACTION_PATTERNS)


def export_bundle(processed_dir: Path, output: Path) -> dict:
    processed_dir, output = Path(processed_dir), Path(output)
    cases_in, cases_out = processed_dir / "cases", output / "processed" / "cases"
    cases_out.mkdir(parents=True, exist_ok=True)
    manifest = {"included": {}, "excluded": {}, "pii_pattern_hits": 0}

    for name in ("patents.jsonl", "elements.jsonl", "definitions.jsonl"):
        shutil.copy2(processed_dir / name, output / "processed" / name)
        manifest["included"][name] = sha256_file(output / "processed" / name)

    hits = 0
    kept_docs = 0
    with (cases_in / "case_documents.jsonl").open(encoding="utf-8") as src, (cases_out / "case_documents.jsonl").open("w", encoding="utf-8", newline="\n") as dst:
        for line in src:
            doc = json.loads(line)
            for key in _DOC_FIELDS_DROPPED:
                doc.pop(key, None)
            dst.write(json.dumps(doc, ensure_ascii=False) + "\n")
            kept_docs += 1
    manifest["included"]["case_documents.jsonl"] = f"{kept_docs} documents; dropped fields: {list(_DOC_FIELDS_DROPPED)}"

    kept, dropped = 0, 0
    with (cases_in / "content_blocks.jsonl").open(encoding="utf-8") as src, (cases_out / "content_blocks.jsonl").open("w", encoding="utf-8", newline="\n") as dst:
        for line in src:
            block = json.loads(line)
            if block["administrative"]:
                dropped += 1
                continue
            hits += _pii_hits(block["text"])
            dst.write(line)
            kept += 1
    manifest["included"]["content_blocks.jsonl"] = f"{kept} blocks"
    manifest["excluded"]["administrative_blocks"] = dropped

    shutil.copy2(cases_in / "research_features.jsonl", cases_out / "research_features.jsonl")
    shutil.copy2(cases_in / "image_label_annotation.csv", cases_out / "image_label_annotation.csv")
    image_paths = set()
    for f in sorted((cases_in / "model_inputs").glob("*/*.json")):
        payload = json.loads(f.read_text(encoding="utf-8"))
        hits += _pii_hits(payload["text"])
        target = cases_out / "model_inputs" / f.parent.name / f.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)
        image_paths.update(i["relative_path"] for i in payload["images"])
    for rel in sorted(image_paths):
        target = cases_out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cases_in / rel, target)
    manifest["included"]["model_input_images"] = len(image_paths)
    manifest["excluded"]["other_files"] = ["images not referenced by model inputs", "pdf_pages.jsonl", "case_inventory.jsonl", "preparation_report.json", "raw archives"]
    manifest["pii_pattern_hits"] = hits
    if hits:
        shutil.rmtree(output)
        raise RuntimeError(f"Export aborted: {hits} PII-pattern hits in case text; inspect redaction rules.")
    (output / "bundle_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    p = argparse.ArgumentParser(prog="python -m rag.documents.export_bundle")
    p.add_argument("--processed-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    manifest = export_bundle(args.processed_dir, args.output)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
