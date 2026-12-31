"""One Excel file per experiment: where the errors start, element by element, with the spans."""

import json
from pathlib import Path

import openpyxl
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .pipeline import NODE_LABELS, NODES
from .scoring import FAIL, OK, CaseScore, node_table

HEAD = PatternFill("solid", fgColor="17252A")
COLORS = {OK: "DCEFE3", FAIL: "F8D7D3"}
MAX_CELL = 30_000


def _cell(value):
    if isinstance(value, (list, dict)):
        value = json.dumps(value, ensure_ascii=False)
    if isinstance(value, str):
        value = value[:MAX_CELL]
        # Model text must never run as a spreadsheet formula.
        return "'" + value if value[:1] in ("=", "+", "-", "@") else value
    return value


def _sheet(book, title: str, headers: list[str], rows: list[list], widths: list[int]):
    sheet = book.create_sheet(title)
    sheet.append(headers)
    for row in rows:
        sheet.append([_cell(v) for v in row])
    for cell in sheet[1]:
        cell.font, cell.fill = Font(bold=True, color="FFFFFF"), HEAD
    for i, width in enumerate(widths, start=1):
        sheet.column_dimensions[get_column_letter(i)].width = width
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if cell.value in COLORS:
                cell.fill = PatternFill("solid", fgColor=COLORS[cell.value])
    sheet.freeze_panes = "A2"
    if rows:
        sheet.auto_filter.ref = sheet.dimensions
    return sheet


def write_report(path: Path, settings: dict, cases: list[CaseScore], failed: list, spans: list):
    book = openpyxl.Workbook()
    book.remove(book.active)
    table = node_table(cases)
    present = sum(len(c.elements) for c in cases)
    absent = sum(len(c.absent) for c in cases)
    extra = sum(len(c.extra) for c in cases)

    summary = _sheet(
        book,
        "Özet",
        ["Aşama", "Ölçülen", "Hatalı", "Hata oranı", "İlk hatanın başladığı", "Kök neden payı"],
        [
            [
                NODE_LABELS[t["node"]],
                t["measured"],
                t["wrong"],
                t["error_rate"],
                t["root"],
                t["root_share"],
            ]
            for t in table
        ],
        [30, 12, 12, 12, 22, 16],
    )
    for row in summary.iter_rows(min_row=2, max_row=1 + len(NODES)):
        row[3].number_format = row[5].number_format = "0%"
    chart = BarChart()
    chart.type, chart.title, chart.height, chart.width = "bar", "Hatanın başladığı aşama", 7, 16
    chart.add_data(Reference(summary, min_col=5, min_row=1, max_row=6), titles_from_data=True)
    chart.set_categories(Reference(summary, min_col=1, min_row=2, max_row=6))
    chart.legend = None
    summary.add_chart(chart, "H2")
    good = sum(1 for c in cases for e in c.elements if not e.root)
    facts = [
        ("Raporda bulunabilecek unsur (tekrarlar dahil)", present),
        ("Bunlardan baştan sona doğru olan", good),
        ("Raporda hiç olmayan, hata sayılmayan unsur", absent),
        ("Sistemin bulduğu, tarifnamede olmayan unsur", extra),
        ("Tamamlanamayan çalışma", len(failed)),
        ("LLM isteği", sum(1 for s in spans if s["kind"] == "llm")),
        ("Toplam token", sum(s.get("input_tokens", 0) + s.get("output_tokens", 0) for s in spans)),
        ("Maliyet ($)", round(sum(s.get("cost_usd", 0) for s in spans), 4)),
    ]
    for i, (label, value) in enumerate([*facts, *settings.items()], start=9):
        summary.cell(i, 1, label)
        summary.cell(i, 2, _cell(value) if not isinstance(value, bool) else str(value))
        summary.cell(i, 1).alignment = Alignment(wrap_text=True)

    elements = [e for c in cases for e in c.elements]
    headers = ["Vaka", "Tekrar", "Beklenen unsur", "Sistemin bulduğu"]
    headers += [NODE_LABELS[n] for n in NODES] + ["Hata nerede başladı", "Gerekçeler"]
    _sheet(
        book,
        "Unsurlar",
        headers,
        [
            [
                e.case_id,
                e.repetition,
                e.expected,
                e.found,
                *(e.status.get(n, "") for n in NODES),
                NODE_LABELS.get(e.root, ""),
                "\n".join(f"{NODE_LABELS[n]}: {r}" for n, r in e.reason.items() if r),
            ]
            for e in elements
        ],
        [8, 7, 24, 24, 13, 13, 13, 13, 13, 20, 70],
    )
    _sheet(
        book,
        "Tanımlar",
        [
            "Vaka",
            "Tekrar",
            "Unsur",
            "Kaynak kayıtlar",
            "Genel tanım",
            "Hakem",
            "İnsan (E/H)",
            "Buluşa özgü tanım",
            "Uzmanın tanımı",
            "Hakem",
            "İnsan (E/H)",
        ],
        [
            [
                e.case_id,
                e.repetition,
                e.found,
                e.sources,
                e.general,
                e.status.get("write_general", ""),
                "",
                e.specific,
                e.filed,
                e.status.get("write_specific", ""),
                "",
            ]
            for e in elements
            if e.found
        ],
        [8, 7, 22, 32, 45, 10, 10, 45, 45, 10, 10],
    )
    _sheet(
        book,
        "Vakalar",
        [
            "Vaka",
            "Tekrar",
            "Beklenen",
            "Bulunan",
            "Fazladan bulunan",
            "Raporda olmayan",
            "Seçilen patentler",
        ],
        [
            [
                c.case_id,
                c.repetition,
                len(c.elements),
                sum(1 for e in c.elements if e.found),
                ", ".join(c.extra),
                ", ".join(c.absent),
                "\n".join(c.patents),
            ]
            for c in cases
        ]
        + [[case_id, rep, "", "", "", "", f"TAMAMLANAMADI: {why}"] for case_id, rep, why in failed],
        [8, 7, 10, 10, 45, 45, 50],
    )
    _sheet(
        book,
        "Spanlar",
        ["Trace", "Vaka", "Tekrar", "Span", "Tür", "Üst span", "Süre (ms)", "Durum", "Model"]
        + ["Girdi token", "Çıktı token", "Hata", "Girdi", "Çıktı"],
        [
            [
                s["trace_id"],
                s["case_id"],
                s["repetition"],
                s["name"],
                s["kind"],
                next((p["name"] for p in spans if p["span_id"] == s["parent_id"]), ""),
                s["duration_ms"],
                s["status"],
                s.get("model", ""),
                s.get("input_tokens", ""),
                s.get("output_tokens", ""),
                s.get("error") or "",
                str(_cell(s["input"]))[:400],
                str(_cell(s["output"]))[:400],
            ]
            for s in sorted(spans, key=lambda s: s["start"])
        ],
        [18, 8, 7, 28, 10, 22, 11, 9, 26, 11, 11, 40, 60, 60],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)


def human_agreement(path: Path) -> list[tuple[str, int, int]]:
    """Compare the judge with the E/H marks a person typed into 'Tanımlar'."""
    sheet = openpyxl.load_workbook(path)["Tanımlar"]
    out = []
    for label, judge_col, human_col in (("Genel tanım", 5, 6), ("Buluşa özgü tanım", 9, 10)):
        same = total = 0
        for row in sheet.iter_rows(min_row=2, values_only=True):
            human = str(row[human_col] or "").strip().upper()
            if human[:1] in ("E", "H") and row[judge_col] in (OK, FAIL):
                total += 1
                same += (human[0] == "E") == (row[judge_col] == OK)
        out.append((label, same, total))
    return out
