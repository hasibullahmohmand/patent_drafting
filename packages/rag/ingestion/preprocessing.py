"""Deterministic data cleaning and normalization for consolidated RAG Excel datasets.

Transforms raw validated rows into deduplicated patent, element, and definition
records matching ``deploy/postgres/schema.sql`` while preserving exact Excel
row provenance (``source_rows``).

Usage:
    python -m packages.rag.ingestion.preprocessing \\
        --input "data/processed/TUSAŞ_Tarifname_Consolidated.xlsx"
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Sequence

from packages.rag.ingestion.excel_loader import WorkbookSheet, read_xlsx_sheet
from packages.rag.ingestion.validators import (
    ValidationReport,
    collapse_whitespace,
    extract_patent_code,
    normalize_turkish,
    split_all_elements,
    validate_sheet,
)


@dataclass(frozen=True)
class CleanedPatent:
    """Cleaned record corresponding to the ``patents`` table."""

    patent_code: str
    file_name: str
    title: str
    all_elements: list[str]
    all_elements_source: str


@dataclass(frozen=True)
class CleanedElement:
    """Cleaned record corresponding to the ``patent_elements`` table."""

    patent_file_name: str
    reference_number: str
    element_name: str
    element_name_norm: str


@dataclass(frozen=True)
class CleanedDefinition:
    """Cleaned record corresponding to the ``element_definitions`` table."""

    patent_file_name: str
    reference_number: str
    element_name: str
    definition: str
    definition_hash: str
    source_position: str | None
    source_rows: list[int]
    source_provenance: list[dict[str, int | str | None]]


@dataclass(frozen=True)
class DroppedRow:
    """Audit record for a source row excluded during cleaning."""

    excel_row: int
    file_name: str
    reference_number: str
    element_name: str
    reason: str


@dataclass(frozen=True)
class CleaningReport:
    """Summary of transformations applied during preprocessing."""

    raw_rows: int
    dropped_rows: list[DroppedRow]
    merged_case_collision_files: dict[str, str]
    resolved_multi_all_elements_files: list[str]
    fallback_all_elements_files: list[str]
    cleaned_patents: int
    cleaned_elements: int
    cleaned_definitions: int
    merged_duplicate_definitions: int
    long_element_name_warnings: list[tuple[int, str, str, str]]


@dataclass(frozen=True)
class CleanedDataset:
    """Full output of validation and cleaning ready for database ingestion."""

    patents: list[CleanedPatent]
    elements: list[CleanedElement]
    definitions: list[CleanedDefinition]
    validation: ValidationReport
    report: CleaningReport


def _pick_canonical_text(candidates: Sequence[str]) -> str:
    """Prefer a title/uppercase-bearing variant over an all-lowercase duplicate."""
    unique = list(dict.fromkeys(c for c in candidates if c))
    if not unique:
        return ""
    return max(unique, key=lambda s: (any(ch.isupper() for ch in s), -unique.index(s)))


def _dedupe_tokens_turkish(tokens: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for tok in tokens:
        norm = normalize_turkish(tok)
        if norm and norm not in seen:
            seen.add(norm)
            result.append(tok)
    return result


def _resolve_all_elements(
    raw_g_counts: Counter[str],
    patent_element_names: Sequence[str],
) -> tuple[list[str], str]:
    """Select the ``all_elements`` candidate matching the patent's actual elements.

    Returns ``(deduped_elements, all_elements_source)``.
    """
    actual_norm = {normalize_turkish(name) for name in patent_element_names if name}
    best_tokens: list[str] = []
    best_score: tuple[int, int, int] = (-1, -1, -1)

    for raw_g, freq in raw_g_counts.items():
        tokens = _dedupe_tokens_turkish(split_all_elements(raw_g))
        overlap = sum(1 for tok in tokens if normalize_turkish(tok) in actual_norm)
        score = (overlap, freq, len(tokens))
        if score > best_score:
            best_score = score
            best_tokens = tokens

    if best_score[0] <= 0:
        return _dedupe_tokens_turkish(patent_element_names), "reconstructed_from_elements"
    source = "selected_highest_overlap" if len(raw_g_counts) > 1 else "original_column_g"
    return best_tokens, source


def _compute_definition_hash(definition: str) -> str:
    return hashlib.sha256(definition.encode("utf-8")).hexdigest()


def clean_sheet(sheet: WorkbookSheet) -> CleanedDataset:
    """Validate and clean ``sheet`` into deduplicated patent/element/definition records."""
    validation = validate_sheet(sheet)

    dropped_rows: list[DroppedRow] = []
    raw_files_by_norm: dict[str, list[str]] = defaultdict(list)

    # First pass: drop empty definitions and collect whitespace-cleaned rows
    staged_rows: list[tuple[int, dict[str, str]]] = []
    for excel_row, row in enumerate(sheet.rows, start=2):
        file_name = collapse_whitespace(row.get("File Name", ""))
        ref = collapse_whitespace(row.get("Unsur Referansı", ""))
        name = collapse_whitespace(row.get("Unsur İsmi", ""))
        definition = collapse_whitespace(row.get("Tanım", ""))
        konum = collapse_whitespace(row.get("Konum", ""))
        title = collapse_whitespace(row.get("Tarifname Başlığı", ""))
        raw_g = collapse_whitespace(row.get("Tarifnamede Geçen Tüm Unsurlar", ""))

        if not definition:
            dropped_rows.append(
                DroppedRow(
                    excel_row=excel_row,
                    file_name=file_name,
                    reference_number=ref,
                    element_name=name,
                    reason="empty_definition",
                )
            )
            continue

        raw_files_by_norm[normalize_turkish(file_name)].append(file_name)
        staged_rows.append(
            (
                excel_row,
                {
                    "file_name": file_name,
                    "ref": ref,
                    "name": name,
                    "definition": definition,
                    "konum": konum,
                    "title": title,
                    "raw_g": raw_g,
                },
            )
        )

    canonical_file_map: dict[str, str] = {}
    merged_case_files: dict[str, str] = {}
    for norm_fn, variants in raw_files_by_norm.items():
        canonical = _pick_canonical_text(variants)
        canonical_file_map[norm_fn] = canonical
        for variant in set(variants):
            if variant != canonical:
                merged_case_files[variant] = canonical

    # Group patent-level metadata & deduplicate elements/definitions
    titles_by_patent: dict[str, list[str]] = defaultdict(list)
    g_counts_by_patent: dict[str, Counter[str]] = defaultdict(Counter)
    element_names_by_patent: dict[str, list[str]] = defaultdict(list)

    elements_map: dict[tuple[str, str, str], CleanedElement] = {}
    defs_provenance: dict[tuple[str, str, str, str], dict[int, str | None]] = defaultdict(dict)
    defs_text: dict[tuple[str, str, str, str], str] = {}

    for excel_row, item in staged_rows:
        canonical_fn = canonical_file_map[normalize_turkish(item["file_name"])]
        titles_by_patent[canonical_fn].append(item["title"])
        g_counts_by_patent[canonical_fn][item["raw_g"]] += 1
        element_names_by_patent[canonical_fn].append(item["name"])

        elem_key = (canonical_fn, item["ref"], item["name"])
        if elem_key not in elements_map:
            elements_map[elem_key] = CleanedElement(
                patent_file_name=canonical_fn,
                reference_number=item["ref"],
                element_name=item["name"],
                element_name_norm=normalize_turkish(item["name"]),
            )

        def_hash = _compute_definition_hash(item["definition"])
        def_key = (canonical_fn, item["ref"], item["name"], def_hash)
        pos = item["konum"] if item["konum"] else None
        defs_provenance[def_key][excel_row] = pos
        defs_text.setdefault(def_key, item["definition"])

    patents: list[CleanedPatent] = []
    resolved_multi_g: list[str] = []
    fallback_g: list[str] = []

    for canonical_fn in titles_by_patent:
        g_counts = g_counts_by_patent[canonical_fn]
        all_elements, elements_source = _resolve_all_elements(
            g_counts, element_names_by_patent[canonical_fn]
        )
        if elements_source == "selected_highest_overlap":
            resolved_multi_g.append(canonical_fn)
        elif elements_source == "reconstructed_from_elements":
            if len(g_counts) > 1:
                resolved_multi_g.append(canonical_fn)
            fallback_g.append(canonical_fn)

        patents.append(
            CleanedPatent(
                patent_code=extract_patent_code(canonical_fn),
                file_name=canonical_fn,
                title=_pick_canonical_text(titles_by_patent[canonical_fn]),
                all_elements=all_elements,
                all_elements_source=elements_source,
            )
        )

    definitions: list[CleanedDefinition] = []
    for def_key, row_pos_map in defs_provenance.items():
        canonical_fn, ref, name, def_hash = def_key
        provenance = [
            {"row": r, "position": row_pos_map[r]}
            for r in sorted(row_pos_map)
        ]
        source_rows = [entry["row"] for entry in provenance]
        primary_pos = next((entry["position"] for entry in provenance if entry["position"]), None)
        definitions.append(
            CleanedDefinition(
                patent_file_name=canonical_fn,
                reference_number=ref,
                element_name=name,
                definition=defs_text[def_key],
                definition_hash=def_hash,
                source_position=primary_pos,  # type: ignore[arg-type]
                source_rows=source_rows,  # type: ignore[arg-type]
                source_provenance=provenance,
            )
        )

    merged_dup_defs = len(staged_rows) - len(definitions)
    report = CleaningReport(
        raw_rows=len(sheet.rows),
        dropped_rows=dropped_rows,
        merged_case_collision_files=merged_case_files,
        resolved_multi_all_elements_files=sorted(resolved_multi_g),
        fallback_all_elements_files=sorted(fallback_g),
        cleaned_patents=len(patents),
        cleaned_elements=len(elements_map),
        cleaned_definitions=len(definitions),
        merged_duplicate_definitions=merged_dup_defs,
        long_element_name_warnings=validation.long_element_names,
    )

    return CleanedDataset(
        patents=patents,
        elements=list(elements_map.values()),
        definitions=definitions,
        validation=validation,
        report=report,
    )


def _print_report(dataset: CleanedDataset) -> None:
    v = dataset.validation
    r = dataset.report
    print(f"Raw data rows:         {r.raw_rows}")
    print(f"Dropped rows:          {len(r.dropped_rows)} ({[(d.excel_row, d.file_name, d.reason) for d in r.dropped_rows]})")
    print(f"Merged case filenames: {r.merged_case_collision_files}")
    print(f"Cleaned patents:       {r.cleaned_patents} (exact dup groups in raw: {v.exact_duplicate_groups}, diff-pos groups: {v.same_definition_diff_position_groups})")
    print(f"Cleaned elements:      {r.cleaned_elements}")
    print(f"Cleaned definitions:   {r.cleaned_definitions} (merged duplicates: {r.merged_duplicate_definitions})")
    source_counts = dict(Counter(p.all_elements_source for p in dataset.patents))
    print(f"Resolved multi-G:      {r.resolved_multi_all_elements_files}")
    print(f"Fallback all_elements: {r.fallback_all_elements_files}")
    print(f"all_elements_source:   {source_counts}")
    print(f"Long name warnings:    {len(r.long_element_name_warnings)}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and clean consolidated patent RAG Excel data.")
    parser.add_argument("--input", type=Path, required=True, help="Path to consolidated .xlsx workbook.")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional JSON path for validation + cleaning report.")
    args = parser.parse_args(argv)

    sheet = read_xlsx_sheet(args.input)
    dataset = clean_sheet(sheet)

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"validation": asdict(dataset.validation), "cleaning": asdict(dataset.report)}
        args.report_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    _print_report(dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
