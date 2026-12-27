"""CLI: ``python -m rag.documents --collection davinci=<dir> --collection liftup=<dir> --output-dir <dir>``.

Optional ``--archive name=<file.rar>`` extracts an archive into ``<extract-root>/<name>`` first
(the archive is only read). ``--separate-resource`` records datasets that must stay separate
from the knowledge base (e.g. the EPO split workbook): checksum, sheet sizes and columns only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag.documents.archives import extract_archive, sha256_file
from rag.documents.case_preparation import inventory_collection, prepare_cases, select_pilot_cases, write_outputs


def _pairs(values: list[str]) -> dict[str, Path]:
    pairs = {}
    for value in values:
        name, _, path = value.partition("=")
        if not name or not path:
            raise SystemExit(f"expected name=path, got {value!r}")
        pairs[name] = Path(path)
    return pairs


def _separate_resource(path: Path) -> dict:
    info = {"file_name": path.name, "sha256": sha256_file(path), "merged_into_knowledge_base": False}
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook

        wb = load_workbook(path, read_only=True)
        try:
            info["sheets"] = []
            for ws in wb.worksheets:
                header = next(ws.iter_rows(max_row=1, values_only=True), ())
                info["sheets"].append({"name": ws.title, "rows_including_header": ws.max_row, "columns": [str(c) for c in header]})
        finally:
            wb.close()
    return info


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    p = argparse.ArgumentParser(prog="python -m rag.documents", description="Prepare pilot invention case documents.")
    p.add_argument("--archive", action="append", default=[], help="name=path of an archive to extract first")
    p.add_argument("--extract-root", type=Path, default=None, help="where --archive contents are extracted")
    p.add_argument("--collection", action="append", default=[], help="name=directory of extracted case files")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--kb-dir", type=Path, required=True, help="Phase 1 output dir (patents.jsonl)")
    p.add_argument("--max-liftup", type=int, default=4)
    p.add_argument("--cases", nargs="*", default=None, help="explicit case ids, e.g. davinci:P9000")
    p.add_argument("--separate-resource", action="append", default=[], type=Path)
    args = p.parse_args(argv)

    archives = _pairs(args.archive)
    collections = _pairs(args.collection)
    archive_manifests = {}
    for name, archive in archives.items():
        if args.extract_root is None:
            raise SystemExit("--extract-root is required with --archive")
        dest = args.extract_root / name
        manifest = extract_archive(archive, dest)
        archive_manifests[name] = {"archive": archive.name, "archive_sha256": sha256_file(archive), "files": len(manifest)}
        collections.setdefault(name, dest)

    kb_codes = set()
    with (args.kb_dir / "patents.jsonl").open(encoding="utf-8") as h:
        for line in h:
            code = json.loads(line).get("parent_project_code")
            if code:
                kb_codes.add(code)

    inventory = []
    for name, root in collections.items():
        inventory.extend(inventory_collection(name, root))
    selected = select_pilot_cases(inventory, kb_codes, max_liftup=args.max_liftup, explicit=args.cases)
    out = prepare_cases(inventory, selected, args.output_dir, {n: Path(a).name for n, a in archives.items()})
    extra = {
        "archives_extracted": archive_manifests,
        "separate_resources": [_separate_resource(r) for r in args.separate_resource],
    }
    report = write_outputs(out, inventory, selected, args.output_dir, extra)
    pilot = report["pilot"]
    print(f"selected cases: {len(selected)} | documents: {pilot['documents']} (processed {pilot['processed_documents']})")
    print(f"text blocks: {pilot['text_blocks']} | images: {pilot['images']} | scanned pages: {pilot['scanned_pages_ocr_deferred']}")
    print(f"model-input files: {pilot['model_input_files_exported']} | errors: {len(report['errors'])}")
    return 0 if not report["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
