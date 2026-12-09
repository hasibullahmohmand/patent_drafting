"""Read-only validation and Turkish-aware normalization helpers for consolidated RAG sheets."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re
import unicodedata

from packages.rag.ingestion.excel_loader import CORE_COLUMNS, WorkbookSheet

PATENT_CODE_P_RE = re.compile(r"^(P\d+)")
PATENT_CODE_NUM_RE = re.compile(r"^(\d+)\.xlsx$", re.IGNORECASE)
PLACEHOLDER_RE = re.compile(r"\b(sil_\d+|boş_\d+|bakılacak_\d+)\b", re.IGNORECASE)
LONG_ELEMENT_THRESHOLD = 80


@dataclass(frozen=True)
class ValidationReport:
    """Audit findings across the consolidated workbook before cleaning."""

    total_rows: int
    empty_cells_by_column: dict[str, list[int]]
    unrecognized_file_names: list[str]
    case_collision_file_names: dict[str, list[str]]
    exact_duplicate_groups: int
    exact_duplicate_extra_rows: int
    same_definition_diff_position_groups: int
    inconsistent_title_files: dict[str, list[str]]
    inconsistent_all_elements_files: dict[str, int]
    zero_overlap_all_elements_files: list[str]
    whitespace_issue_counts: dict[str, int]
    long_element_names: list[tuple[int, str, str, str]]
    placeholder_matches: list[tuple[int, str, str, str]]


def collapse_whitespace(text: str) -> str:
    """Strip edges and collapse internal whitespace/newlines to single spaces."""
    return " ".join(text.split())


def normalize_turkish(text: str) -> str:
    """Normalize text with Turkish-aware casing (``İ``->``i``, ``I``->``ı``) and NFC."""
    nfc = unicodedata.normalize("NFC", text)
    mapped = nfc.replace("İ", "i").replace("I", "ı").lower()
    return collapse_whitespace(mapped)


def try_extract_patent_code(file_name: str) -> str | None:
    """Extract grouped patent code (``P####`` or numeric stem) or return ``None``."""
    cleaned = collapse_whitespace(file_name)
    if match := PATENT_CODE_P_RE.match(cleaned):
        return match.group(1)
    if match := PATENT_CODE_NUM_RE.match(cleaned):
        return match.group(1)
    return None


def extract_patent_code(file_name: str) -> str:
    """Extract grouped patent code or raise ``ValueError`` for unknown filename formats."""
    code = try_extract_patent_code(file_name)
    if code is None:
        raise ValueError(f"Unrecognized patent File Name format: {file_name!r}")
    return code


def split_all_elements(raw_value: str) -> list[str]:
    """Split comma-separated ``Tarifnamede Geçen Tüm Unsurlar`` into clean tokens."""
    return [token for part in raw_value.split(",") if (token := collapse_whitespace(part))]


def validate_sheet(sheet: WorkbookSheet) -> ValidationReport:
    """Validate headers and collect data-quality findings without mutating rows."""
    expected_headers = list(CORE_COLUMNS)
    if sheet.headers[: len(expected_headers)] != expected_headers:
        raise ValueError(
            f"Expected headers {expected_headers}, got {sheet.headers[:len(expected_headers)]}"
        )

    empty_cells: dict[str, list[int]] = defaultdict(list)
    unrecognized_files: set[str] = set()
    files_by_norm: dict[str, set[str]] = defaultdict(set)
    full_dup_groups: dict[tuple[str, str, str, str, str], list[int]] = defaultdict(list)
    no_pos_groups: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)

    titles_by_file: dict[str, set[str]] = defaultdict(set)
    g_by_file: dict[str, set[str]] = defaultdict(set)
    actual_b_by_file: dict[str, set[str]] = defaultdict(set)

    ws_issues: dict[str, int] = {col: 0 for col in CORE_COLUMNS}
    long_names: list[tuple[int, str, str, str]] = []
    placeholders: list[tuple[int, str, str, str]] = []

    for excel_row, row in enumerate(sheet.rows, start=2):
        for col in CORE_COLUMNS:
            val = row.get(col, "")
            if not val.strip():
                empty_cells[col].append(excel_row)
            if val != val.strip() or "  " in val or "\n" in val or "\t" in val:
                ws_issues[col] += 1

        fn = row.get("File Name", "")
        ref = row.get("Unsur Referansı", "")
        name = row.get("Unsur İsmi", "")
        tanim = row.get("Tanım", "")
        konum = row.get("Konum", "")
        title = row.get("Tarifname Başlığı", "")
        all_g = row.get("Tarifnamede Geçen Tüm Unsurlar", "")

        if fn:
            if try_extract_patent_code(fn) is None:
                unrecognized_files.add(fn)
            files_by_norm[normalize_turkish(fn)].add(fn)
            titles_by_file[fn].add(title)
            g_by_file[fn].add(all_g)
            if name.strip():
                actual_b_by_file[fn].add(normalize_turkish(name))

        full_dup_groups[(fn, ref, name, tanim, konum)].append(excel_row)
        no_pos_groups[(fn, ref, name, tanim)].add(konum)

        if len(name) > LONG_ELEMENT_THRESHOLD:
            long_names.append((excel_row, fn, ref, name))

        if PLACEHOLDER_RE.search(f"{title} {name}"):
            placeholders.append((excel_row, fn, title, name))

    case_collisions = {
        norm: sorted(names) for norm, names in sorted(files_by_norm.items()) if len(names) > 1
    }

    exact_dup_groups = sum(1 for rows in full_dup_groups.values() if len(rows) > 1)
    exact_dup_extra = sum(len(rows) - 1 for rows in full_dup_groups.values() if len(rows) > 1)
    diff_pos_groups = sum(1 for pos_set in no_pos_groups.values() if len(pos_set) > 1)

    inconsistent_titles = {
        fn: sorted(ts) for fn, ts in sorted(titles_by_file.items()) if len(ts) > 1
    }
    inconsistent_g = {
        fn: len(gs) for fn, gs in sorted(g_by_file.items()) if len(gs) > 1
    }

    zero_overlap_files: list[str] = []
    for fn, gs in sorted(g_by_file.items()):
        b_set = actual_b_by_file.get(fn, set())
        if not b_set:
            continue
        best_overlap = max(
            len(b_set & {normalize_turkish(tok) for tok in split_all_elements(g)})
            for g in gs
        )
        if best_overlap == 0:
            zero_overlap_files.append(fn)

    return ValidationReport(
        total_rows=len(sheet.rows),
        empty_cells_by_column={k: v for k, v in empty_cells.items() if v},
        unrecognized_file_names=sorted(unrecognized_files),
        case_collision_file_names=case_collisions,
        exact_duplicate_groups=exact_dup_groups,
        exact_duplicate_extra_rows=exact_dup_extra,
        same_definition_diff_position_groups=diff_pos_groups,
        inconsistent_title_files=inconsistent_titles,
        inconsistent_all_elements_files=inconsistent_g,
        zero_overlap_all_elements_files=zero_overlap_files,
        whitespace_issue_counts={k: v for k, v in ws_issues.items() if v},
        long_element_names=long_names,
        placeholder_matches=placeholders,
    )
