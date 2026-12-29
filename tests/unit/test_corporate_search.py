import pandas as pd
import pytest

from packages.rag.clean_data import COLUMNS, build
from packages.rag.corporate_search import CorporateSearch, remove_reference_numbers

# Small invented data: the real workbook must not be needed for tests.
ROWS = [
    ("2", "Lazer", "parçaları hizalayan ışını üreten lazer (2)", "(0, 0)", "montaj fikstürü", "P0001_a.xlsx", "lazer, fikstür"),
    ("3", "fikstür", "parçayı sabit tutan fikstür (3)", "(0, 1)", "montaj fikstürü", "P0001_a.xlsx", "lazer, fikstür"),
    ("5", "lazer", "metal tozunu eriten lazer (5)", "(0, 0)", "eklemeli imalat cihazı", "P0002_b.xlsx", "lazer, toz haznesi"),
    ("6", "toz haznesi", "toz depolayan toz haznesi (6)", "(0, 1)", "eklemeli imalat cihazı", "P0002_b.xlsx", "lazer, toz haznesi"),
    ("2", "gövde", "Bir gövde (2)", "(0, 0)", "tank", "P0003_c.xlsx", "gövde"),
    ("2", "gövde", "yakıt taşıyan gövde (2)", "(1, 0)", "tank", "P0003_c.xlsx", "gövde"),
    ("2", "gövde", "Bir gövde (2)", "(0, 0)", "tank", "P0004_d.xlsx", "gövde"),
    ("2", "gövde", "yakıt taşıyan gövde (2)", "(1, 0)", "tank", "P0004_d.xlsx", "gövde"),
]


@pytest.fixture
def search(tmp_path):
    workbook, clean_table = tmp_path / "raw.xlsx", tmp_path / "clean.csv"
    pd.DataFrame(ROWS, columns=list(COLUMNS)).to_excel(workbook, index=False)
    build(workbook).to_csv(clean_table, index=False, encoding="utf-8-sig")
    return CorporateSearch(clean_table)


def test_old_reference_numbers_are_removed():
    assert remove_reference_numbers("gövde (2) üzerindeki mil (10a)") == "gövde üzerindeki mil"


def test_context_chooses_between_records_with_the_same_name(search):
    assert search.search("lazer", "eklemeli imalat", ["toz haznesi"])[0].patent == "P0002"
    assert search.search("lazer", "montaj", ["fikstür"])[0].patent == "P0001"


def test_same_name_always_comes_first(search):
    names = [record.same_name for record in search.search("lazer", "toz haznesi", ["toz haznesi", "fikstür"])]
    assert names == sorted(names, reverse=True)


def test_excluded_patent_is_never_returned(search):
    assert all(r.patent != "P0002" for r in search.search("lazer", "toz", exclude_patents={"P0002"}))


def test_source_id_points_to_the_excel_row(search):
    assert search.search("fikstür")[0].source_id == "P0001-R3"


def test_unknown_element_returns_nothing(search):
    assert search.search("zzzz") == []


def test_records_that_only_repeat_the_name_are_not_returned(search):
    assert [record.source_id for record in search.search("gövde")] == ["P0003-R7", "P0004-R9"]


def test_copy_of_an_excluded_patent_is_excluded_too(search):
    # P0004 is the same document as P0003 under another code.
    assert search.search("gövde", exclude_patents={"P0004"}) == []
