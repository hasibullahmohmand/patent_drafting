"""Transactional relational ingestion pipeline from Excel to PostgreSQL.

Usage:
    python -m packages.rag.ingestion.pipeline \\
        --input "data/processed/TUSAŞ_Tarifname_Consolidated.xlsx" \\
        [--dry-run] [--env-file .env]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Sequence

from packages.rag.database.connection import get_connection
from packages.rag.database.repositories import (
    fetch_table_counts,
    upsert_definitions,
    upsert_elements,
    upsert_patents,
)
from packages.rag.ingestion.excel_loader import read_xlsx_sheet
from packages.rag.ingestion.preprocessing import CleanedDataset, clean_sheet


@dataclass(frozen=True)
class IngestionSummary:
    """Outcome metrics for a single relational ingestion run."""

    input_path: str
    dry_run: bool
    raw_rows: int
    dropped_rows: int
    patents_upserted: int
    elements_upserted: int
    definitions_upserted: int
    db_counts: dict[str, int] | None
    elapsed_seconds: float


def _ensure_safe_to_ingest(dataset: CleanedDataset) -> None:
    validation = dataset.validation
    if validation.unrecognized_file_names:
        raise ValueError(
            "Aborting ingestion due to unrecognized patent filenames: "
            + ", ".join(validation.unrecognized_file_names[:5])
        )
    if validation.placeholder_matches:
        raise ValueError(
            f"Aborting ingestion due to {len(validation.placeholder_matches)} placeholder records."
        )


def run_relational_ingestion(
    input_path: Path | str,
    *,
    dsn: str | None = None,
    env_file: Path | str | None = None,
    dry_run: bool = False,
) -> IngestionSummary:
    """Load, validate, clean, and atomically upsert Excel records into PostgreSQL."""
    started = time.perf_counter()
    source_path = Path(input_path)

    sheet = read_xlsx_sheet(source_path)
    dataset = clean_sheet(sheet)
    _ensure_safe_to_ingest(dataset)

    if dry_run:
        elapsed = round(time.perf_counter() - started, 3)
        return IngestionSummary(
            input_path=str(source_path),
            dry_run=True,
            raw_rows=dataset.report.raw_rows,
            dropped_rows=len(dataset.report.dropped_rows),
            patents_upserted=len(dataset.patents),
            elements_upserted=len(dataset.elements),
            definitions_upserted=len(dataset.definitions),
            db_counts=None,
            elapsed_seconds=elapsed,
        )

    with get_connection(dsn=dsn, env_file=env_file) as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                patent_ids = upsert_patents(cur, dataset.patents)
                element_ids = upsert_elements(cur, dataset.elements, patent_ids)
                defs_count = upsert_definitions(cur, dataset.definitions, element_ids)
                db_counts = fetch_table_counts(cur)

    elapsed = round(time.perf_counter() - started, 3)
    return IngestionSummary(
        input_path=str(source_path),
        dry_run=False,
        raw_rows=dataset.report.raw_rows,
        dropped_rows=len(dataset.report.dropped_rows),
        patents_upserted=len(patent_ids),
        elements_upserted=len(element_ids),
        definitions_upserted=defs_count,
        db_counts=db_counts,
        elapsed_seconds=elapsed,
    )


def _print_summary(summary: IngestionSummary) -> None:
    mode = "DRY-RUN" if summary.dry_run else "COMMITTED"
    print(f"Relational Ingestion [{mode}] ({summary.elapsed_seconds:.3f}s)")
    print(f"  Input file:           {summary.input_path}")
    print(f"  Raw rows / dropped:   {summary.raw_rows} / {summary.dropped_rows}")
    print(f"  Patents upserted:     {summary.patents_upserted}")
    print(f"  Elements upserted:    {summary.elements_upserted}")
    print(f"  Definitions upserted: {summary.definitions_upserted}")
    if summary.db_counts is not None:
        print("  Database table counts:")
        for table, count in summary.db_counts.items():
            print(f"    {table:26s} {count}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest cleaned patent RAG Excel data into PostgreSQL.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/TUSAŞ_Tarifname_Consolidated.xlsx"),
        help="Path to consolidated .xlsx workbook.",
    )
    parser.add_argument("--env-file", type=Path, default=Path(".env"), help="Path to .env file.")
    parser.add_argument("--dry-run", action="store_true", help="Validate & clean without writing to PostgreSQL.")
    args = parser.parse_args(argv)

    summary = run_relational_ingestion(
        args.input,
        env_file=args.env_file,
        dry_run=args.dry_run,
    )
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
