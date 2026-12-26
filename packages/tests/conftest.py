"""Synthetic Turkish patent fixtures. No real dataset content is used in tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from openpyxl import Workbook

HEADER = (
    "Unsur Referansı",
    "Unsur İsmi",
    "Tanım",
    "Konum",
    "Tarifname Başlığı",
    "File Name",
    "Tarifnamede Geçen Tüm Unsurlar",
)

DOC_A = "P9001_1_Bir İnsansız Hava Aracı.xlsx"
DOC_B = "P9001_2_Bir Kanat Katlama Mekanizması.xlsx"
DOC_C = "P9002_Bir  Kara Aracı"  # no extension and a double space, both occur in real data
COOC_A = "gövde, kanat, iç ışık ünitesi, İtki ünitesi"

GOVDE_DEF_1 = "Deneme amaçlı tanımlanan, iç hacmi örnek bileşenleri barındıran bir gövde (10)"
GOVDE_DEF_2 = "Kanat (II) ile birlikte sentetik test senaryosunda kullanılan gövde (10)"
WHITESPACE_DEF = "  Gövdeye (10)   bağlı\nbir kanat (II) "

# (row_number, cells) — row 1 is the header
SYNTHETIC_ROWS: list[tuple] = [
    ("10", "gövde", GOVDE_DEF_1, "(1, 0)", "Bir İnsansız Hava Aracı", DOC_A, COOC_A),  # 2
    (10, "Gövde", GOVDE_DEF_2, "(2, 0)", "Bir İnsansız Hava Aracı", DOC_A, COOC_A),  # 3 same element
    ("10", "gövde", GOVDE_DEF_1, "(1, 0)", "Bir İnsansız Hava Aracı", DOC_A, COOC_A),  # 4 exact dup of 2
    ("B", "İç Işık Ünitesi", "Gövde (10) içinde yer alan iç ışık ünitesi (B)", "(3, 0)",
     "Bir İnsansız Hava Aracı", DOC_A, COOC_A),  # 5
    ("II", "kanat", WHITESPACE_DEF, "(4, 1)", "Bir İnsansız Hava Aracı", DOC_A, COOC_A),  # 6
    (None, None, None, None, None, None, None),  # 7 empty
    ("11", "kanat", None, "(5, 0)", "Bir İnsansız Hava Aracı", DOC_A, COOC_A),  # 8 missing definition
    ("12", "itki ünitesi", "   ", "(6, 0)", "Bir İnsansız Hava Aracı", DOC_A, COOC_A),  # 9 blank definition
    ("4a", "menteşe", "Kanadı (II) gövdeye (10) bağlayan menteşe (4a)", "(1, 0)",
     "Bir Kanat Katlama Mekanizması", DOC_B, "menteşe, kanat"),  # 10
    ("10", "gövde", "Paletli yürüyüş takımını taşıyan zırhlı gövde (10)", "(1, 0)",
     "Bir Kara Aracı", DOC_C, "gövde, palet"),  # 11 same name/ref, different patent
    ("10", "gövde", GOVDE_DEF_1, "(1, 0)", "Bir İnsansız Hava Aracı", DOC_A, COOC_A),  # 12 2nd dup of 2
    ("13", "sensör", "Gövdeye (10) bağlı sensör (13)", "konum bilinmiyor",
     "Bir Kara Aracı", DOC_C, None),  # 13 unparsable position, no co-occurrence list
]


def write_workbook(path: Path, rows: list[tuple], header: tuple = HEADER, sheet: str = "Sheet1") -> Path:
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = sheet
    worksheet.append(list(header))
    for row in rows:
        worksheet.append(list(row))
    workbook.save(path)
    return path


@pytest.fixture
def synthetic_xlsx(tmp_path: Path) -> Path:
    return write_workbook(tmp_path / "sentetik_unsurlar.xlsx", SYNTHETIC_ROWS)
