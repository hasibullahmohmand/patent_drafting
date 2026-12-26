"""Command-line interface: ``python -m rag.ingestion --input <xlsx> --output-dir <dir>``.

Why this module exists
----------------------
It is the composition root that wires ingestion (``rag``) to quality evaluation
(``evaluation``). Paths are always arguments; nothing machine-specific is hard-coded.
Exit code is non-zero if the schema is invalid, if referential integrity fails or if any
input row cannot be accounted for.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from evaluation.data_quality import QUALITY_REPORT_FILE, build_quality_report, load_outputs
from rag.ingestion.jsonl_io import write_json
from rag.ingestion.pipeline import run_ingestion
from rag.ingestion.schema import SchemaValidationError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m rag.ingestion",
        description="Ingest the patent element-definition workbook into JSONL knowledge-base files.",
    )
    parser.add_argument("--input", required=True, type=Path, help="Path to the source .xlsx file.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for JSONL outputs.")
    parser.add_argument("--sheet", default=None, help="Worksheet name (default: first sheet).")
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help=f"Quality report path (default: <output-dir>/{QUALITY_REPORT_FILE}).",
    )
    return parser


def _make_console_safe() -> None:
    """Avoid UnicodeEncodeError for Turkish text on legacy Windows code pages (e.g. cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")


def main(argv: Sequence[str] | None = None) -> int:
    _make_console_safe()
    args = build_parser().parse_args(argv)
    if not args.input.is_file():
        print(f"error: input file not found: {args.input}", file=sys.stderr)
        return 2
    try:
        result = run_ingestion(args.input, args.output_dir, args.sheet)
    except SchemaValidationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # The report is computed from the files just written, so it validates the real outputs.
    outputs = load_outputs(args.output_dir)
    report = build_quality_report(result.knowledge_base.source, *outputs)
    report_path = args.report or args.output_dir / QUALITY_REPORT_FILE
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(report_path, report)

    accounting = report["record_accounting"]
    integrity = report["referential_integrity"]
    entities = report["entities"]
    for name, path in result.output_files.items():
        print(f"wrote {name}: {path}")
    print(f"wrote quality report: {report_path}")
    print(
        f"rows={accounting['total_data_rows']} accepted={accounting['accepted_definitions']} "
        f"duplicates={accounting['duplicate_rows_excluded']} invalid={accounting['invalid_rows']} "
        f"empty={accounting['empty_rows']} | documents={entities['unique_source_documents']} "
        f"elements={entities['unique_document_element_groups']} | "
        f"accounting_balanced={accounting['all_records_accounted_for']} "
        f"integrity_passed={integrity['passed']}"
    )
    return 0 if accounting["all_records_accounted_for"] and integrity["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
