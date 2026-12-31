import numpy as np
import pandas as pd
import pytest

from packages.rag.clean_data import COLUMNS, build
from packages.rag.corporate_search import CorporateSearch, RetrievalPolicy, reciprocal_rank_fusion, remove_reference_numbers, take_turns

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


class FakeEmbedder:
    """Knows two meanings, dust and everything else, so tests need no real model."""

    name = "fake"

    def __init__(self):
        self.document_calls = 0

    def _vector(self, text):
        dust = any(word in text for word in ("toz", "depo", "kutu"))
        return [0.0, 1.0] if dust else [1.0, 0.0]

    def documents(self, texts):
        self.document_calls += 1
        return np.array([self._vector(text) for text in texts], dtype=np.float32)

    def query(self, text):
        return np.array(self._vector(text), dtype=np.float32)


@pytest.fixture
def table(tmp_path):
    workbook, clean_table = tmp_path / "raw.xlsx", tmp_path / "clean.csv"
    pd.DataFrame(ROWS, columns=list(COLUMNS)).to_excel(workbook, index=False)
    build(workbook).to_csv(clean_table, index=False, encoding="utf-8-sig")
    return clean_table


@pytest.fixture
def search(table):
    return CorporateSearch(table)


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


def test_function_helps_the_word_search(search):
    assert search.search("lazer", function="metal tozunu eritir")[0].patent == "P0002"
    assert search.search("lazer", function="parçaları hizalar")[0].patent == "P0001"


def test_part_with_another_name_is_found_by_meaning(table):
    assert CorporateSearch(table).search("kutu") == []  # words alone cannot find it
    found = CorporateSearch(table, FakeEmbedder()).search("kutu", limit=2)
    assert "toz haznesi" in [record.element_name for record in found]
    assert all(record.similar_meaning and not record.same_name for record in found)


def test_same_name_with_incompatible_function_is_not_a_corporate_match(table):
    # A matching name alone cannot overrule the current function.
    found = CorporateSearch(table, FakeEmbedder()).search("fikstür", function="toz tutar", limit=2)
    assert "fikstür" not in [record.element_name for record in found]


def test_excluded_patent_is_not_found_by_meaning_either(table):
    found = CorporateSearch(table, FakeEmbedder()).search("kutu", exclude_patents={"P0002"})
    assert found == []  # excluding the only suitable source must not return an unrelated match


def test_vectors_are_calculated_only_once(table):
    first, second = FakeEmbedder(), FakeEmbedder()
    CorporateSearch(table, first)
    CorporateSearch(table, second)
    assert (first.document_calls, second.document_calls) == (1, 0)


def test_vectors_are_calculated_again_if_the_model_changes(table):
    CorporateSearch(table, FakeEmbedder())
    other = FakeEmbedder()
    other.name = "another model"
    CorporateSearch(table, other)
    assert other.document_calls == 1


def test_two_rankings_take_turns_without_repeats():
    assert take_turns([1, 2, 3], [2, 4]) == [1, 2, 4, 3]
    assert take_turns([], [5, 6]) == [5, 6]


def test_other_names_come_only_from_the_meaning_search(table):
    # The word "parçaları" points to P0001, but the meaning (dust) points to P0002.
    question = {"element_name": "kutu", "function": "parçaları tutan toz deposu", "limit": 2}
    assert "P0001" in [record.patent for record in CorporateSearch(table).search(**question)]
    assert {r.patent for r in CorporateSearch(table, FakeEmbedder()).search(**question)} == {"P0002"}


def test_explanatory_parentheses_survive_reference_cleanup():
    assert remove_reference_numbers("kapak (cap, kapak) (12a), hazne (sump) ve mil (4, 5)") == "kapak (cap, kapak), hazne (sump) ve mil"


def test_weak_dense_results_are_rejected_even_when_top_ranked(table):
    class Weak(FakeEmbedder):
        def query(self, text):
            return np.array([0.1, 0.1], dtype=np.float32)
    assert CorporateSearch(table, Weak()).search("bilinmeyen parça") == []


def test_title_and_other_parts_alone_cannot_identify_an_unknown_element(search):
    assert search.search("bilinmeyen parça", title="montaj fikstürü", other_elements=["lazer", "fikstür"]) == []


def test_only_explicit_synonym_mapping_counts_as_a_term_match(table):
    index = CorporateSearch(table, synonyms={"kutu": "toz haznesi"})
    found = index.search("kutu")
    assert found and all(r.element_name == "toz haznesi" and r.match_kind == "synonym" for r in found)


def test_rrf_combines_candidate_positions_without_using_score_scales():
    scores = reciprocal_rank_fusion([0, 1], [2, 1])
    assert scores[1] > scores[0] == scores[2]


def test_database_shaped_records_and_files_use_identical_ranking(table):
    file_index = CorporateSearch(table, FakeEmbedder())
    rows = file_index.table.to_dict("records")
    for row, vector in zip(rows, file_index.vectors):
        row["embedding"] = vector
    database_index = CorporateSearch.from_records(rows, FakeEmbedder())
    for query in [dict(element_name="lazer", title="eklemeli imalat", other_elements=["toz haznesi"]),
                  dict(element_name="kutu"), dict(element_name="kutu", exclude_patents={"P0002"})]:
        assert database_index.search(**query) == file_index.search(**query)


def test_close_meaning_is_enough_without_common_words(table):
    # An inventor says "depo", the patent says "toz haznesi": no common word, the same meaning.
    found = CorporateSearch(table, FakeEmbedder()).search("depo", function="pislikleri biriktirir", limit=5)
    assert any(record.element_name == "toz haznesi" and record.function_overlap == 0 for record in found)
