"""Reproducible audit and consolidation of the two corporate RAG Excel datasets.

Compares the master TUSAŞ workbook against the secondary EPO_Split workbook,
documents why extra columns and stale P#### subsets are excluded, appends the
missing numeric-named patents (preserving per-patent integrity), and verifies
the resulting workbook.

Usage:
    python -m packages.rag.ingestion.consolidate_datasets \\
        --master "data/raw/TUSAŞ_Tarifname Unsur Referans ve Tanım Verileri.xlsx" \\
        --secondary "data/raw/Tarifname_Unsurlar_EPO_Split.xlsx" \\
        --output "data/processed/TUSAŞ_Tarifname_Consolidated.xlsx"
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import sys
from typing import Sequence

from packages.rag.ingestion.excel_loader import (
    CORE_COLUMNS,
    WorkbookSheet,
    append_rows_to_xlsx,
    read_xlsx_sheet,
)

PATENT_ID_RE = re.compile(r"^(P\d+)")
NUMERIC_FILE_RE = re.compile(r"^(\d+)\.xlsx$")
PLACEHOLDER_TITLES = frozenset({"boş_1", "bakılacak_1", "sil_1"})
CASE_SPECIFIC_COL = "Case Specific Definition"
CGK_COL = "Common General Knowledge"


@dataclass(frozen=True)
class MissingPatentSummary:
    """Integrity stats for a patent file present in secondary but absent in master."""

    file_name: str
    title: str
    row_count: int
    unique_elements_b: int
    listed_elements_g: int
    missing_g_in_b: int
    shared_generic_definitions_in_master: int


@dataclass(frozen=True)
class DatasetAuditReport:
    """Structured audit summary comparing master and secondary workbooks."""

    master_valid_rows: int
    master_empty_rows: list[int]
    master_unique_files: int
    master_unique_patent_ids: int
    master_unique_elements: int
    secondary_valid_rows: int
    secondary_empty_rows: list[int]
    secondary_unique_files: int
    secondary_unique_patent_ids: int
    secondary_unique_elements: int
    secondary_extra_columns: list[str]
    exact_bc_overlap_rows: int
    exact_bc_overlap_pct: float
    secondary_pids_direct_in_master: int
    secondary_pids_matched_via_tanim: dict[str, str]
    secondary_placeholder_title_files: dict[str, str]
    case_specific_non_empty: int
    case_specific_vb_artifacts: int
    cgk_non_empty: int
    cgk_unique_values: int
    cgk_verbatim_in_own_tanim: int
    cgk_equal_first_tanim: int
    missing_patent_files: list[MissingPatentSummary]
    total_rows_to_append: int


def extract_patent_id(file_name: str) -> str | None:
    """Return leading ``P####`` patent ID if present, otherwise ``None``."""
    match = PATENT_ID_RE.match(file_name.strip())
    return match.group(1) if match else None


def is_numeric_patent_file(file_name: str) -> bool:
    """Return ``True`` for numeric-only source filenames such as ``2757.xlsx``."""
    return bool(NUMERIC_FILE_RE.match(file_name.strip()))


def _split_all_elements(raw_value: str) -> set[str]:
    return {part.strip().lower() for part in raw_value.split(",") if part.strip()}


def _validate_core_headers(sheet: WorkbookSheet, label: str) -> None:
    expected = list(CORE_COLUMNS)
    if sheet.headers[: len(expected)] != expected:
        raise ValueError(
            f"{label} workbook columns A-G mismatch: expected {expected}, got {sheet.headers[:len(expected)]}"
        )


def audit_datasets(master: WorkbookSheet, secondary: WorkbookSheet) -> DatasetAuditReport:
    """Audit overlap, extra columns, P#### coverage, and missing patents."""
    _validate_core_headers(master, "Master")
    _validate_core_headers(secondary, "Secondary")

    master_files = {r["File Name"] for r in master.rows if r["File Name"]}
    master_pids = {pid for fn in master_files if (pid := extract_patent_id(fn)) is not None}
    master_elements = {r["Unsur İsmi"] for r in master.rows if r["Unsur İsmi"]}
    master_bc = {(r["Unsur İsmi"], r["Tanım"]) for r in master.rows}
    master_tanim_to_files: dict[str, set[str]] = defaultdict(set)
    for row in master.rows:
        if row["Tanım"]:
            master_tanim_to_files[row["Tanım"]].add(row["File Name"])

    sec_files = {r["File Name"] for r in secondary.rows if r["File Name"]}
    sec_pids = {pid for fn in sec_files if (pid := extract_patent_id(fn)) is not None}
    sec_elements = {r["Unsur İsmi"] for r in secondary.rows if r["Unsur İsmi"]}

    exact_bc_overlap = sum(1 for r in secondary.rows if (r["Unsur İsmi"], r["Tanım"]) in master_bc)
    overlap_pct = round(100.0 * exact_bc_overlap / len(secondary.rows), 1) if secondary.rows else 0.0

    sec_by_file: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in secondary.rows:
        sec_by_file[row["File Name"]].append(row)

    # Check P#### IDs present in secondary that are not directly matched by ID in master
    pids_direct = sum(1 for pid in sec_pids if pid in master_pids)
    pids_via_tanim: dict[str, str] = {}
    for pid in sorted(sec_pids - master_pids):
        matching_files = [fn for fn in sec_files if extract_patent_id(fn) == pid]
        resolved_targets: set[str] = set()
        for fn in matching_files:
            for row in sec_by_file[fn]:
                resolved_targets.update(master_tanim_to_files.get(row["Tanım"], ()))
        pids_via_tanim[fn] = ", ".join(sorted(resolved_targets))

    placeholder_files = {
        fn: rows[0]["Tarifname Başlığı"]
        for fn, rows in sorted(sec_by_file.items())
        if rows and rows[0]["Tarifname Başlığı"] in PLACEHOLDER_TITLES
    }

    # Audit Case Specific Definition (Col I) and Common General Knowledge (Col H)
    cs_non_empty = 0
    cs_vb_artifacts = 0
    if CASE_SPECIFIC_COL in secondary.headers:
        for row in secondary.rows:
            val = row.get(CASE_SPECIFIC_COL, "").strip()
            if val:
                cs_non_empty += 1
                if f"vb. {val}" in row["Tanım"]:
                    cs_vb_artifacts += 1

    cgk_non_empty = 0
    cgk_by_element: dict[str, set[str]] = defaultdict(set)
    first_tanim_by_element: dict[str, str] = {}
    all_tanim_by_element: dict[str, set[str]] = defaultdict(set)
    if CGK_COL in secondary.headers:
        for row in secondary.rows:
            elem = row["Unsur İsmi"]
            first_tanim_by_element.setdefault(elem, row["Tanım"])
            all_tanim_by_element[elem].add(row["Tanım"])
            cgk = row.get(CGK_COL, "").strip()
            if cgk:
                cgk_non_empty += 1
                cgk_by_element[elem].add(cgk)

    cgk_unique_vals = sum(len(vals) for vals in cgk_by_element.values())
    cgk_verbatim = sum(
        1
        for elem, vals in cgk_by_element.items()
        if len(vals) == 1 and next(iter(vals)) in all_tanim_by_element[elem]
    )
    cgk_first = sum(
        1
        for elem, vals in cgk_by_element.items()
        if len(vals) == 1 and next(iter(vals)) == first_tanim_by_element[elem]
    )

    # Identify genuinely missing patents (no P#### match in master and not resolved via Tanım)
    missing_summaries: list[MissingPatentSummary] = []
    total_to_append = 0
    for fn in sorted(sec_by_file.keys()):
        pid = extract_patent_id(fn)
        if pid is not None and (pid in master_pids or fn in pids_via_tanim):
            continue
        rows = sec_by_file[fn]
        b_set = {r["Unsur İsmi"].strip().lower() for r in rows if r["Unsur İsmi"].strip()}
        g_set = _split_all_elements(rows[0]["Tarifnamede Geçen Tüm Unsurlar"])
        shared_generic = sum(1 for r in rows if (r["Unsur İsmi"], r["Tanım"]) in master_bc)
        missing_summaries.append(
            MissingPatentSummary(
                file_name=fn,
                title=rows[0]["Tarifname Başlığı"],
                row_count=len(rows),
                unique_elements_b=len(b_set),
                listed_elements_g=len(g_set),
                missing_g_in_b=len(g_set - b_set),
                shared_generic_definitions_in_master=shared_generic,
            )
        )
        total_to_append += len(rows)

    return DatasetAuditReport(
        master_valid_rows=len(master.rows),
        master_empty_rows=master.empty_row_numbers,
        master_unique_files=len(master_files),
        master_unique_patent_ids=len(master_pids),
        master_unique_elements=len(master_elements),
        secondary_valid_rows=len(secondary.rows),
        secondary_empty_rows=secondary.empty_row_numbers,
        secondary_unique_files=len(sec_files),
        secondary_unique_patent_ids=len(sec_pids),
        secondary_unique_elements=len(sec_elements),
        secondary_extra_columns=secondary.headers[len(CORE_COLUMNS) :],
        exact_bc_overlap_rows=exact_bc_overlap,
        exact_bc_overlap_pct=overlap_pct,
        secondary_pids_direct_in_master=pids_direct,
        secondary_pids_matched_via_tanim=pids_via_tanim,
        secondary_placeholder_title_files=placeholder_files,
        case_specific_non_empty=cs_non_empty,
        case_specific_vb_artifacts=cs_vb_artifacts,
        cgk_non_empty=cgk_non_empty,
        cgk_unique_values=cgk_unique_vals,
        cgk_verbatim_in_own_tanim=cgk_verbatim,
        cgk_equal_first_tanim=cgk_first,
        missing_patent_files=missing_summaries,
        total_rows_to_append=total_to_append,
    )


def _row_sort_key(row: dict[str, str]) -> tuple[str, int, str, str]:
    ref = row["Unsur Referansı"].strip()
    numeric_ref = int(ref) if ref.isdigit() else sys.maxsize
    return (row["File Name"], numeric_ref, ref, row["Unsur İsmi"])


def select_and_sort_missing_rows(
    secondary: WorkbookSheet,
    missing_files: Sequence[str],
) -> list[dict[str, str]]:
    """Extract all A-G rows for ``missing_files`` and sort by patent and ref number."""
    target_set = set(missing_files)
    selected = [
        {col: row.get(col, "") for col in CORE_COLUMNS}
        for row in secondary.rows
        if row["File Name"] in target_set
    ]
    selected.sort(key=_row_sort_key)
    return selected


def _verify_consolidated_output(
    output_path: Path,
    expected_total_rows: int,
    missing_summaries: Sequence[MissingPatentSummary],
) -> None:
    result = read_xlsx_sheet(output_path)
    if result.headers != list(CORE_COLUMNS):
        raise ValueError(f"Output headers mismatch: {result.headers}")
    if len(result.rows) != expected_total_rows:
        raise ValueError(f"Expected {expected_total_rows} rows, got {len(result.rows)}")
    if result.empty_row_numbers:
        raise ValueError(f"Output still contains empty rows: {result.empty_row_numbers}")

    empty_file_names = sum(1 for r in result.rows if not r["File Name"].strip())
    if empty_file_names:
        raise ValueError(f"Output contains {empty_file_names} rows with empty File Name")

    counts = Counter(r["File Name"] for r in result.rows)
    for item in missing_summaries:
        actual = counts[item.file_name]
        if actual != item.row_count:
            raise ValueError(
                f"Row count mismatch for {item.file_name}: expected {item.row_count}, got {actual}"
            )


def consolidate(
    master_path: Path,
    secondary_path: Path,
    output_path: Path | None = None,
    *,
    audit_only: bool = False,
    report_json: Path | None = None,
) -> DatasetAuditReport:
    """Run dataset audit and optionally write + verify the consolidated workbook."""
    master = read_xlsx_sheet(master_path)
    secondary = read_xlsx_sheet(secondary_path)
    report = audit_datasets(master, secondary)

    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8")

    if not audit_only:
        if output_path is None:
            raise ValueError("--output is required unless --audit-only is set.")
        missing_files = [item.file_name for item in report.missing_patent_files]
        rows_to_append = select_and_sort_missing_rows(secondary, missing_files)
        total_rows = append_rows_to_xlsx(master_path, output_path, rows_to_append)
        expected_rows = report.master_valid_rows + report.total_rows_to_append
        if total_rows != expected_rows:
            raise ValueError(f"Expected {expected_rows} rows after append, got {total_rows}")
        _verify_consolidated_output(output_path, expected_rows, report.missing_patent_files)

    return report


def _print_summary(report: DatasetAuditReport, output_path: Path | None, audit_only: bool) -> None:
    print(f"Master valid rows:    {report.master_valid_rows} (empty rows: {report.master_empty_rows})")
    print(f"Master unique files:  {report.master_unique_files} (P#### IDs: {report.master_unique_patent_ids})")
    print(f"Secondary valid rows: {report.secondary_valid_rows} (extra cols: {report.secondary_extra_columns})")
    print(
        f"Overlap (Unsur,Tanim): {report.exact_bc_overlap_rows}/{report.secondary_valid_rows} "
        f"({report.exact_bc_overlap_pct}%)"
    )
    print(
        f"Secondary P#### in master: {report.secondary_pids_direct_in_master} direct + "
        f"{len(report.secondary_pids_matched_via_tanim)} via Tanim match"
    )
    print(
        f"Case Specific Def:    {report.case_specific_non_empty}/{report.secondary_valid_rows} non-empty "
        f"(vb. artifacts: {report.case_specific_vb_artifacts})"
    )
    print(
        f"Common General Knowl: {report.cgk_unique_values} unique values; "
        f"verbatim in own Tanim: {report.cgk_verbatim_in_own_tanim}/{report.cgk_unique_values}"
    )
    print(
        f"Missing patent files: {len(report.missing_patent_files)} files, "
        f"{report.total_rows_to_append} rows to append"
    )
    if not audit_only and output_path is not None:
        final_rows = report.master_valid_rows + report.total_rows_to_append
        print(f"Consolidated output verified: {output_path} ({final_rows} data rows)")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit and consolidate corporate RAG Excel datasets.")
    parser.add_argument("--master", type=Path, required=True, help="Path to master TUSAŞ Excel workbook.")
    parser.add_argument("--secondary", type=Path, required=True, help="Path to secondary EPO_Split Excel workbook.")
    parser.add_argument("--output", type=Path, default=None, help="Output path for consolidated .xlsx file.")
    parser.add_argument("--audit-only", action="store_true", help="Run audit without writing an output workbook.")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional JSON path for audit metrics.")
    args = parser.parse_args(argv)

    report = consolidate(
        master_path=args.master,
        secondary_path=args.secondary,
        output_path=args.output,
        audit_only=args.audit_only,
        report_json=args.report_json,
    )
    _print_summary(report, args.output, args.audit_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
