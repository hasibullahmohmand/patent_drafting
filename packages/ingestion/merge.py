"""Add the patents that only the second corporate workbook contains to the main workbook."""

import warnings
from dataclasses import dataclass
from pathlib import Path

import openpyxl

from packages.ingestion.excel_parser import PRIMARY_HEADERS
from packages.ingestion.normalization import normalize_search_key

_FILE = PRIMARY_HEADERS.index("File Name")
_DEFINITION = PRIMARY_HEADERS.index("Tanım")
_TITLE = PRIMARY_HEADERS.index("Tarifname Başlığı")
# The same patent can have another file name; then its definitions still agree.
_SAME_PATENT_OVERLAP = 0.5

Row = tuple[object, ...]


@dataclass(frozen=True, slots=True)
class AddedPatent:
    file_name: str
    title: str
    rows: int


@dataclass(frozen=True, slots=True)
class MergePlan:
    main_rows: tuple[Row, ...]
    added_rows: tuple[Row, ...]
    added: tuple[AddedPatent, ...]


def _read(path: Path) -> list[Row]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = book.active.iter_rows(values_only=True)
        width = len(PRIMARY_HEADERS)
        header = tuple(str(h or "").strip() for h in next(rows)[:width])
        if header != PRIMARY_HEADERS:
            raise ValueError(f"'{path.name}' does not start with the expected columns.")
        return [row[:width] for row in rows if any(v not in (None, "") for v in row[:width])]
    finally:
        book.close()


def _by_patent(rows: list[Row]) -> dict[str, list[Row]]:
    grouped: dict[str, list[Row]] = {}
    for row in rows:
        if row[_FILE]:
            grouped.setdefault(str(row[_FILE]), []).append(row)
    return grouped


def _definitions(rows: list[Row]) -> set[str]:
    return {normalize_search_key(str(r[_DEFINITION])) or "" for r in rows if r[_DEFINITION]}


def plan_merge(main: Path, second: Path) -> MergePlan:
    main_rows = _read(main)
    known = [_definitions(rows) for rows in _by_patent(main_rows).values()]
    names = set(_by_patent(main_rows))
    added_rows: list[Row] = []
    added: list[AddedPatent] = []
    for file_name, rows in sorted(_by_patent(_read(second)).items()):
        own = _definitions(rows)
        if (
            not own
            or file_name in names
            or any(
                len(own & other) >= _SAME_PATENT_OVERLAP * min(len(own), len(other))
                for other in known
                if other
            )
        ):
            continue
        added_rows.extend(rows)
        added.append(AddedPatent(file_name, str(rows[0][_TITLE] or ""), len(rows)))
    return MergePlan(tuple(main_rows), tuple(added_rows), tuple(added))


def write_merged(plan: MergePlan, target: Path) -> None:
    if target.exists():
        raise FileExistsError(f"'{target}' already exists.")
    book = openpyxl.Workbook(write_only=True)
    sheet = book.create_sheet("Sheet1")
    sheet.append(list(PRIMARY_HEADERS))
    for row in (*plan.main_rows, *plan.added_rows):
        sheet.append(list(row))
    book.save(target)
