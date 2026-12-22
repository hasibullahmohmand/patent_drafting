import pandas as pd
import pytest

from packages.rag.corporate_search import (
    CorporateSearch,
    normalize,
    remove_reference_numbers,
    says_something,
)

# Small invented data: the real workbook must not be needed for tests.
ROWS = [
    ("2", "Lazer", "parçaları hizalayan ışını üreten lazer (2)", "(0, 0)", "montaj fikstürü", "P0001_a.xlsx", "lazer, fikstür"),
    ("3", "fikstür", "parçayı sabit tutan fikstür (3)", "(0, 1)", "montaj fikstürü", "P0001_a.xlsx", "lazer, fikstür"),
    ("5", "lazer", "metal tozunu eriten lazer (5)", "(0, 0)", "eklemeli imalat cihazı", "P0002_b.xlsx", "lazer, toz haznesi"),
    ("6", "toz haznesi", "toz depolayan toz haznesi (6)", "(0, 1)", "eklemeli imalat cihazı", "P0002_b.xlsx", "lazer, toz haznesi"),
]


@pytest.fixture
def search(tmp_path):
    columns = ["Unsur Referansı", "Unsur İsmi", "Tanım", "Konum", "Tarifname Başlığı", "File Name", "Tüm Unsurlar"]
    workbook = tmp_path / "sample.xlsx"
    pd.DataFrame(ROWS, columns=columns).to_excel(workbook, index=False)
    return CorporateSearch(workbook)


def test_turkish_lowercase():
    assert normalize("  IŞIK  İticisi ") == "ışık iticisi"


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


def test_records_that_only_repeat_the_name_are_ignored():
    assert not says_something("gövde", "Bir gövde")
    assert not says_something("mil", "en az bir mil")
    assert says_something("gövde", "yakıt taşıyan bir gövde")
