"""Lossless OpenXML (.xlsx) reader and row-appender using Python's standard library.

Preserves exact string representations (such as leading zeros, alphanumeric
reference signs like ``H``/``T``, and coordinate tuples like ``(6, 0)``) without
implicit spreadsheet type coercion or external dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import os
import shutil
import tempfile
from typing import Sequence
import xml.etree.ElementTree as ET
import zipfile

CORE_COLUMNS: tuple[str, ...] = (
    "Unsur Referansı",
    "Unsur İsmi",
    "Tanım",
    "Konum",
    "Tarifname Başlığı",
    "File Name",
    "Tarifnamede Geçen Tüm Unsurlar",
)

MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
XML_NS = "http://www.w3.org/XML/1998/namespace"

_MAIN_TAG = f"{{{MAIN_NS}}}"
_REL_ATTR = f"{{{REL_NS}}}id"
_XML_SPACE_ATTR = f"{{{XML_NS}}}space"


@dataclass(frozen=True)
class WorkbookSheet:
    """In-memory representation of a single worksheet."""

    sheet_name: str
    headers: list[str]
    rows: list[dict[str, str]]
    total_xml_rows: int
    empty_row_numbers: list[int]


def _col_letters_to_index(letters: str) -> int:
    index = 0
    for ch in letters:
        if ch.isalpha():
            index = index * 26 + (ord(ch.upper()) - ord("A") + 1)
    return index - 1


def _index_to_col_letters(index: int) -> str:
    letters: list[str] = []
    n = index + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        letters.append(chr(ord("A") + rem))
    return "".join(reversed(letters))


def _cell_col_letters(cell_ref: str) -> str:
    return "".join(ch for ch in cell_ref if ch.isalpha())


def _register_xml_namespaces(xml_bytes: bytes) -> None:
    """Register every namespace prefix present in ``xml_bytes`` before serializing."""
    for _, (prefix, uri) in ET.iterparse(BytesIO(xml_bytes), events=("start-ns",)):
        ET.register_namespace(prefix, uri)


def _read_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    strings: list[str] = []
    for si in root.findall(f"{_MAIN_TAG}si"):
        parts = [t.text or "" for t in si.findall(f".//{_MAIN_TAG}t")]
        strings.append("".join(parts))
    return strings


def _resolve_sheet_target(zf: zipfile.ZipFile, sheet_index: int) -> tuple[str, str]:
    wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
    rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))

    rel_map: dict[str, str] = {}
    for rel in rels_root.findall(f"{{{PKG_REL_NS}}}Relationship"):
        rel_id = rel.attrib.get("Id")
        target = rel.attrib.get("Target")
        if rel_id and target:
            rel_map[rel_id] = target

    sheets = wb_root.findall(f".//{_MAIN_TAG}sheet")
    if sheet_index < 0 or sheet_index >= len(sheets):
        raise IndexError(f"Sheet index {sheet_index} out of range (found {len(sheets)} sheets).")

    sheet_el = sheets[sheet_index]
    sheet_name = sheet_el.attrib["name"]
    rel_id = sheet_el.attrib[_REL_ATTR]
    raw_target = rel_map[rel_id].lstrip("/")
    target = raw_target if raw_target in zf.namelist() else f"xl/{raw_target}"
    return sheet_name, target


def _decode_cell_value(cell: ET.Element, shared_strings: list[str]) -> str:
    cell_type = cell.attrib.get("t")
    v_el = cell.find(f"{_MAIN_TAG}v")
    is_el = cell.find(f"{_MAIN_TAG}is")

    if cell_type == "s" and v_el is not None and v_el.text is not None:
        return shared_strings[int(v_el.text)]
    if cell_type == "inlineStr" and is_el is not None:
        return "".join(t.text or "" for t in is_el.findall(f".//{_MAIN_TAG}t"))
    if v_el is not None and v_el.text is not None:
        return v_el.text
    return ""


def read_xlsx_sheet(path: Path | str, sheet_index: int = 0) -> WorkbookSheet:
    """Read a worksheet from an ``.xlsx`` file as ordered string dictionaries."""
    xlsx_path = Path(path)
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared_strings = _read_shared_strings(zf)
        sheet_name, target = _resolve_sheet_target(zf, sheet_index)
        sheet_root = ET.fromstring(zf.read(target))

    xml_rows = sheet_root.findall(f".//{_MAIN_TAG}sheetData/{_MAIN_TAG}row")
    if not xml_rows:
        return WorkbookSheet(
            sheet_name=sheet_name,
            headers=[],
            rows=[],
            total_xml_rows=0,
            empty_row_numbers=[],
        )

    header_cells: dict[int, str] = {}
    for cell in xml_rows[0].findall(f"{_MAIN_TAG}c"):
        col_idx = _col_letters_to_index(_cell_col_letters(cell.attrib.get("r", "")))
        header_cells[col_idx] = _decode_cell_value(cell, shared_strings)

    max_col = max(header_cells.keys(), default=-1)
    headers = [header_cells.get(i, f"Column_{i + 1}") for i in range(max_col + 1)]

    data_rows: list[dict[str, str]] = []
    empty_row_numbers: list[int] = []

    for row_idx, row_el in enumerate(xml_rows[1:], start=2):
        row_num = int(row_el.attrib.get("r", str(row_idx)))
        row_dict = {h: "" for h in headers}
        has_any_value = False

        for cell in row_el.findall(f"{_MAIN_TAG}c"):
            col_idx = _col_letters_to_index(_cell_col_letters(cell.attrib.get("r", "")))
            if 0 <= col_idx < len(headers):
                value = _decode_cell_value(cell, shared_strings)
                if value != "":
                    has_any_value = True
                row_dict[headers[col_idx]] = value

        if has_any_value:
            data_rows.append(row_dict)
        else:
            empty_row_numbers.append(row_num)

    return WorkbookSheet(
        sheet_name=sheet_name,
        headers=headers,
        rows=data_rows,
        total_xml_rows=len(xml_rows),
        empty_row_numbers=empty_row_numbers,
    )


def _row_has_value(row_el: ET.Element) -> bool:
    for cell in row_el.findall(f"{_MAIN_TAG}c"):
        v_el = cell.find(f"{_MAIN_TAG}v")
        is_el = cell.find(f"{_MAIN_TAG}is")
        if v_el is not None and (v_el.text or "") != "":
            return True
        if is_el is not None and any((t.text or "") != "" for t in is_el.findall(f".//{_MAIN_TAG}t")):
            return True
    return False


def _needs_xml_space_preserve(value: str) -> bool:
    if not value:
        return False
    return value[0].isspace() or value[-1].isspace() or "\n" in value or "\r" in value


def append_rows_to_xlsx(
    template_path: Path | str,
    output_path: Path | str,
    rows_to_append: Sequence[dict[str, str]],
    columns: Sequence[str] = CORE_COLUMNS,
    sheet_index: int = 0,
    drop_empty_trailing_rows: bool = True,
) -> int:
    """Append string rows to a copy of ``template_path`` and save to ``output_path``.

    Returns the total number of non-empty data rows (excluding the header row).
    """
    src_path = Path(template_path)
    dst_path = Path(output_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(src_path, "r") as src_zf:
        _, sheet_target = _resolve_sheet_target(src_zf, sheet_index)
        ss_bytes = src_zf.read("xl/sharedStrings.xml")
        sheet_bytes = src_zf.read(sheet_target)

        _register_xml_namespaces(ss_bytes)
        ss_root = ET.fromstring(ss_bytes)

        _register_xml_namespaces(sheet_bytes)
        sheet_root = ET.fromstring(sheet_bytes)

        si_nodes = ss_root.findall(f"{_MAIN_TAG}si")
        unique_count = len(si_nodes)
        total_count = int(ss_root.attrib.get("count", str(unique_count)))

        plain_str_map: dict[str, int] = {}
        for idx, si in enumerate(si_nodes):
            r_nodes = si.findall(f"{_MAIN_TAG}r")
            t_nodes = si.findall(f"{_MAIN_TAG}t")
            if not r_nodes and len(t_nodes) == 1:
                text = t_nodes[0].text or ""
                plain_str_map.setdefault(text, idx)

        sheet_data = sheet_root.find(f"{_MAIN_TAG}sheetData")
        if sheet_data is None:
            raise ValueError(f"Worksheet {sheet_target} is missing <sheetData>.")

        if drop_empty_trailing_rows:
            existing = list(sheet_data.findall(f"{_MAIN_TAG}row"))
            while existing and not _row_has_value(existing[-1]):
                sheet_data.remove(existing.pop())

        remaining = sheet_data.findall(f"{_MAIN_TAG}row")
        last_row_num = int(remaining[-1].attrib["r"]) if remaining else 1
        col_letters = [_index_to_col_letters(i) for i in range(len(columns))]

        next_row_num = last_row_num + 1
        for row_dict in rows_to_append:
            row_el = ET.SubElement(
                sheet_data,
                f"{_MAIN_TAG}row",
                {"r": str(next_row_num), "spans": f"1:{len(columns)}"},
            )
            for col_name, col_letter in zip(columns, col_letters):
                val = row_dict.get(col_name, "")
                if val == "":
                    continue
                if val not in plain_str_map:
                    si_el = ET.SubElement(ss_root, f"{_MAIN_TAG}si")
                    t_el = ET.SubElement(si_el, f"{_MAIN_TAG}t")
                    if _needs_xml_space_preserve(val):
                        t_el.set(_XML_SPACE_ATTR, "preserve")
                    t_el.text = val
                    plain_str_map[val] = unique_count
                    unique_count += 1

                ss_idx = plain_str_map[val]
                total_count += 1

                c_el = ET.SubElement(
                    row_el,
                    f"{_MAIN_TAG}c",
                    {"r": f"{col_letter}{next_row_num}", "t": "s"},
                )
                v_el = ET.SubElement(c_el, f"{_MAIN_TAG}v")
                v_el.text = str(ss_idx)

            next_row_num += 1

        final_last_row = next_row_num - 1
        last_col_letter = col_letters[-1]
        new_ref = f"A1:{last_col_letter}{final_last_row}"

        dim_el = sheet_root.find(f"{_MAIN_TAG}dimension")
        if dim_el is not None:
            dim_el.set("ref", new_ref)

        af_el = sheet_root.find(f"{_MAIN_TAG}autoFilter")
        if af_el is not None:
            af_el.set("ref", new_ref)

        ss_root.set("count", str(total_count))
        ss_root.set("uniqueCount", str(unique_count))

        new_ss_bytes = ET.tostring(ss_root, encoding="utf-8", xml_declaration=True)
        new_sheet_bytes = ET.tostring(sheet_root, encoding="utf-8", xml_declaration=True)

        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_xlsx_", suffix=".xlsx", dir=str(dst_path.parent))
        os.close(fd)
        Path(tmp_name).unlink(missing_ok=True)
        try:
            with zipfile.ZipFile(tmp_name, "w", compression=zipfile.ZIP_DEFLATED) as dst_zf:
                for info in src_zf.infolist():
                    if info.filename == "xl/sharedStrings.xml":
                        dst_zf.writestr(info.filename, new_ss_bytes)
                    elif info.filename == sheet_target:
                        dst_zf.writestr(info.filename, new_sheet_bytes)
                    else:
                        dst_zf.writestr(info, src_zf.read(info.filename))
            shutil.move(tmp_name, dst_path)
        finally:
            Path(tmp_name).unlink(missing_ok=True)

    return final_last_row - 1
