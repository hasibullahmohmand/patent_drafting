import pandas as pd
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from packages.agents.invention_analysis import (
    add_ordinals, analyze_invention, chunks, correct_spelling, joined_names, mentions, merge_names, pieces, read_whole_text,
    name_in_text, same_name, split_sentences)
from packages.evaluation.try_invention_analysis import TEXTS, compare, expected_elements

TEXT = "Gövdeye bir menteşe takılıyor. Kanat bu menteşe ile katlanıyor.\nKilit pimi kanadı açık tutuyor."


class FakeModel:
    """Lists prepared names for every sentence and describes each part in the same way."""

    def __init__(self, *names, sentence=1, whole=()):
        self.names = list(names)
        self.sentence = sentence
        self.whole = whole
        self.requests = []

    def with_structured_output(self, schema, include_raw):
        def answer(messages):
            self.requests.append(messages[1].content)
            if schema.__name__ == "PartNames":
                data = {"names": self.names.pop(0)}
            elif schema.__name__ == "FoundElements":
                data = {"elements": [{"name": n, "function": "ilk okumadaki işlev", "sentence": 1} for n in self.whole]}
            else:
                data = {"function": "işlev", "relations": [], "sentence": self.sentence}
            parsed = None if None in data.values() else schema(**data)
            return {"raw": AIMessage(""), "parsed": parsed, "parsing_error": None}

        return RunnableLambda(answer)


def names_of(analysis):
    return [element.name for element in analysis.elements]


def test_text_is_split_into_sentences():
    assert len(split_sentences(TEXT)) == 3


def test_parts_of_all_sentences_are_collected_once_in_text_order():
    model = FakeModel(["menteşe", "gövdeye"], ["Kanat", "menteşe"], ["kilit pimi", "kanadı"])
    analysis = analyze_invention(model, TEXT.replace("Gövdeye", "Gövdenin üstüne gövdeye"))
    assert names_of(analysis) == ["menteşe", "gövdeye", "kanat", "kilit pimi"]


def test_a_part_is_described_only_from_its_own_sentences():
    model = FakeModel(["menteşe"], ["kanat"], ["kilit pimi"], sentence=2)
    analysis = analyze_invention(model, TEXT)
    request = next(r for r in model.requests if "PARÇA: kanat" in r)
    assert "Kilit pimi kanadı" in request and "Gövdeye" not in request
    assert {e.name: e.evidence for e in analysis.elements} == {
        "menteşe": "Kanat bu menteşe ile katlanıyor.",
        "kanat": "Kilit pimi kanadı açık tutuyor.",
        "kilit pimi": "Kilit pimi kanadı açık tutuyor.",  # there is no second sentence about it
    }


@pytest.mark.parametrize("number", [0, -1, 50])
def test_impossible_sentence_numbers_are_harmless(number):
    analysis = analyze_invention(FakeModel([], [], ["kilit pimi"], sentence=number), TEXT)
    assert analysis.elements[0].evidence == "Kilit pimi kanadı açık tutuyor."


def test_name_that_is_not_in_its_sentence_is_dropped_and_reported():
    analysis = analyze_invention(FakeModel(["menteşe", "motor"], [], []), TEXT)
    assert names_of(analysis) == ["menteşe"] and analysis.not_in_text == ["motor"]


def test_no_element_at_all_is_an_error():
    with pytest.raises(ValueError):
        analyze_invention(FakeModel(["motor"], [], []), TEXT)
    with pytest.raises(ValueError):
        analyze_invention(FakeModel(None, None), TEXT)


def test_names_are_found_with_turkish_suffixes():
    assert mentions("Kanatçığın ucundaki uzantı", "kanatçık") and mentions("birinci tutucuya bağlı", "birinci tutucu")
    assert mentions("boşluktaki yağ", "boşluk") and mentions("kanat ağında", "kanat ağı")
    assert not mentions("ikinci tutucuya bağlı", "birinci tutucu") and not mentions("anahtar", "")


@pytest.mark.parametrize("base, name, same", [
    ("kanat", "kanadın", True), ("gövde", "gövdenin", True), ("ana mahfaza", "ana mahfazanın", True),
    ("kanat", "kanatçık", False), ("kanal", "kanat", False), ("flanş", "kanat flanşı", False),
])
def test_forms_of_a_name_are_not_confused_with_other_parts(base, name, same):
    assert same_name(base, name) is same


def test_names_are_merged_and_repeated_ones_are_found():
    names = merge_names(["Tutucular", "birinci tutucu", "ikinci tutucunun", "ikinci tutucu", "tutucu"])
    assert sorted(names) == ["birinci tutucu", "ikinci tutucu", "tutucu"]
    assert pieces(names, ["Tutucular ve birinci tutucu, ikinci tutucu"]) == ["tutucu"]


def test_whole_text_method_also_drops_invented_names():
    analysis = read_whole_text(FakeModel(whole=["kanat", "motor"]), TEXT)
    assert names_of(analysis) == ["kanat"] and analysis.not_in_text == ["motor"]


def test_missed_and_extra_elements_are_counted():
    analysis = analyze_invention(FakeModel(["gövdeye"], ["kanat"], []), TEXT)
    assert compare(analysis, ["gövde", "menteşe"]) == (["menteşe"], ["kanat"])


def test_trial_expects_only_elements_that_the_text_mentions():
    table = pd.DataFrame({"patent": ["P0257"] * 2, "name": ["Kanatçık", "paraşüt"], "all_elements": ["kanatçık, pompa, zemin"] * 2})
    assert expected_elements(table, "P0257") == ["kanatçık", "pompa"]


def test_first_reading_keeps_its_description_and_the_second_adds_missed_parts():
    model = FakeModel(["gövdeye"], ["kanat"], ["kilit pimi"], whole=["kanat", "menteşe"])
    analysis = analyze_invention(model, TEXT)
    functions = {e.name: e.function for e in analysis.elements}
    assert functions == {"gövdeye": "işlev", "menteşe": "ilk okumadaki işlev",
                         "kanat": "ilk okumadaki işlev", "kilit pimi": "işlev"}
    assert not any("PARÇA: kanat" in request for request in model.requests)


@pytest.mark.parametrize("written, meant", [("flaş", "flanş"), ("iletim hatı", "iletim hattı"), ("kanal", None), ("", None)])
def test_spelling_is_corrected_but_other_parts_are_not_guessed(written, meant):
    assert correct_spelling(written, "Flanşın üzerindeki kanat ve iletim hattı") == meant


def test_ordinals_become_part_of_the_name():
    text = ["Boru üzerindeki birinci ayar bölgesi, borunun döndürülmesini sağlıyor.", "Adaptörün ikinci ayar bölgesi var."]
    names = add_ordinals(["ayar bölgesi", "boru"], text)
    assert "birinci ayar bölgesi" in names and "ikinci ayar bölgesi" in names
    assert pieces(names, text) == ["ayar bölgesi"]


def test_a_piece_that_also_stands_alone_is_kept():
    assert pieces(["flanş", "kanat flanşı"], ["Kanat flanşı uzundur.", "Flanş eğimlidir."]) == []


def test_two_parts_read_as_one_are_separated_but_real_compounds_stay():
    text = ["Dişli pompadan uzanıyor.", "Birinci bağlayıcı boruyu tutuyor.", "Kanat flanşına ve kanat ağında takılı."]
    names = ["dişli", "pompa", "dişli pompa", "birinci bağlayıcı", "boru", "birinci bağlayıcı boru",
             "kanat", "flanş", "kanat flanşı", "ağ", "kanat ağı", "kanat flanş"]
    assert joined_names(names, text) == ["dişli pompa", "birinci bağlayıcı boru"]


@pytest.mark.parametrize("written, meant", [
    ("aparata bağlı aparat ağı", "aparat ağı"), ("flaşın", "flanş"), ("Aparat", "aparat"), ("roket motoru", None)])
def test_name_is_looked_up_in_the_text(written, meant):
    assert name_in_text(written, ["Aparatın flanşı var.", "Aparat ağı uzundur."]) == meant


def test_materials_and_places_are_not_parts():
    text = "Kapağın üzerindeki yay yağ taşıyor."
    analysis = analyze_invention(FakeModel(["kapak", "üzerindeki", "yağ"], whole=["yay"]), text)
    assert set(names_of(analysis)) == {"kapak", "yay"} and set(analysis.not_a_part) == {"üzerindeki", "yağ"}


def test_cut_names_are_completed():
    assert correct_spelling("kutusu", "Kutunun üzerinde kapak var") == "kutu"
    assert merge_names(["merkez ağ", "merkez ağı", "gövde", "gövdeyi"]) == ["gövde", "merkez ağı"]


def test_long_text_is_read_in_pieces():
    sentences = ["a" * 3000, "b" * 3000, "c" * 100, "d" * 6000]
    assert [len(group) for group in chunks(sentences)] == [1, 2, 1]


def test_cut_compound_is_a_piece_but_a_real_part_is_not():
    assert pieces(["hattı", "iletim hattı"], ["İletim hattı uzundur.", "Yastık hattı çizmez."]) == ["hattı"]
    assert pieces(["kapı", "ön kapı"], ["Ön kapı açılır.", "Kapıya kilit takılır."]) == []


def test_the_invention_itself_is_not_a_part():
    from packages.agents.invention_analysis import is_the_invention

    assert is_the_invention("mekanizma", "Kapak kilitleme mekanizması") and is_the_invention("sistem", "Akışkan tahliye sistemi")
    assert not is_the_invention("kanat", "Katlanır Kanat")
    assert not is_the_invention("kapak", "Kapak kilitleme mekanizması")
    assert not is_the_invention("hareket mekanizması", "Kapak kilitleme mekanizması")
