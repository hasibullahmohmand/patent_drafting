"""Answer key: which filed elements could be found in the report at all.

The attorney adds many elements while drafting. Counting those as model errors would be wrong,
so every expected element is marked present or absent, and a person can overrule the mark.
"""

from dataclasses import dataclass
from pathlib import Path

import openpyxl
from openpyxl.styles import Font
from pydantic import BaseModel

from . import prompts
from .cases import Case
from .corpus import Corpus
from .llm import Model
from .text import low, mentioned, stems, strip_numerals

HEADERS = [
    "Vaka",
    "Ref.",
    "Unsur",
    "Tarifnamedeki tanım",
    "Adı raporda geçiyor",
    "Hakem: raporda var",
    "Kanıt paragrafı",
    "Paragraf metni",
    "İnsan kararı (E/H)",
]


@dataclass(frozen=True)
class Expected:
    name: str
    numeral: str
    definition: str
    present: bool
    decided_by: str


class Presence(BaseModel):
    name: str
    present: bool
    paragraph: str = ""


class PresenceList(BaseModel):
    items: list[Presence]


def build_rows(cases: list[Case], corpus: Corpus, judge: Model | None) -> list[list[str]]:
    rows = []
    for case in cases:
        gold = corpus.gold(case.case_id)
        verdicts: dict[str, Presence] = {}
        if judge is not None:
            wanted = "\n".join(f"- {n}: {strip_numerals(d[0].text)}" for n, d in gold.items())
            user = f"Rapor:\n{case.numbered()}\n\nUnsurlar:\n{wanted}"
            answer = judge.ask(prompts.JUDGE_PRESENT, user, PresenceList)
            verdicts = {low(i.name).strip(): i for i in answer.items}
        text = stems(case.text)
        for name, definitions in gold.items():
            verdict = verdicts.get(low(name).strip())
            quote, mark, place = "", "", ""
            if verdict is not None:
                place = verdict.paragraph.strip("[] ")
                number = place[1:] if place[:1] == "p" else ""
                valid = number.isdigit() and 1 <= int(number) <= len(case.paragraphs)
                quote = case.paragraphs[int(number) - 1] if valid else ""
                # A "yes" without a real paragraph is not accepted as a yes.
                mark = "E" if verdict.present and valid else "H"
            rows.append(
                [
                    case.case_id,
                    definitions[0].numeral,
                    name,
                    definitions[0].text,
                    "E" if mentioned(name, text) else "H",
                    mark,
                    place,
                    quote,
                    "",
                ]
            )
    return rows


def save(rows: list[list[str]], path: Path) -> None:
    """Write the key; decisions a person already entered are carried over."""
    previous = {}
    if path.exists():
        for row in openpyxl.load_workbook(path).active.iter_rows(min_row=2, values_only=True):
            if row[8]:
                previous[(row[0], row[2])] = row[8]
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Cevap anahtarı"
    sheet.append(HEADERS)
    for row in rows:
        sheet.append([*row[:8], previous.get((row[0], row[2]), "")])
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for letter, width in zip("ABCDEFGHI", (8, 7, 26, 60, 12, 12, 10, 60, 14), strict=True):
        sheet.column_dimensions[letter].width = width
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)


def load(path: Path) -> dict[str, list[Expected]]:
    if not path.exists():
        raise SystemExit("Cevap anahtarı yok. Önce 'anahtar' komutunu çalıştırın.")
    key: dict[str, list[Expected]] = {}
    for row in openpyxl.load_workbook(path).active.iter_rows(min_row=2, values_only=True):
        case_id, numeral, name, definition, by_name, by_judge, _, _, human = row[:9]
        if not case_id:
            continue
        value, source = (
            (human, "insan") if human else (by_judge, "hakem") if by_judge else (by_name, "ad")
        )
        present = str(value).strip().upper().startswith("E")
        # The name itself standing in the report is proof enough unless a person says no.
        if source == "hakem" and by_name == "E":
            present = True
        key.setdefault(case_id, []).append(
            Expected(name, str(numeral or ""), definition, present, source)
        )
    return key
