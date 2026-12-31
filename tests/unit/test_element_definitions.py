import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from packages.agents.element_definitions import add_at_least, build_request, ends_with_name, same_root, suggest_definitions, tidy
from packages.domain.schemas import DefinitionSuggestions, TechnicalElement
from packages.rag.corporate_search import CorporateRecord

ELEMENT = TechnicalElement(
    name="kilit pimi",
    function="kanadı açık konumda sabitler",
    relations=["gövdedeki deliğe girer"],
    evidence="Kilit pimi kanadı açık konumda sabitler.",
)
RECORDS = [
    CorporateRecord("P0001-R2", "P0001", "kapı", "kilit pimi", "kapağı sabitleyen kilit pimi", True, 9.0),
    CorporateRecord("P0002-R3", "P0002", "kapı", "yay", "geri iten yay", False, 1.0),
]


class FakeModel:
    """Returns prepared answers, so tests need neither Ollama nor a GPU."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    def with_structured_output(self, schema, include_raw):
        def answer(messages):
            self.requests.append(messages)
            return {"raw": AIMessage("cevap"), "parsed": self.answers.pop(0), "parsing_error": None}

        return RunnableLambda(answer)


def options(*sources, name="kilit pimi", texts=("sabitleyen", "tutan", "kilitleyen")):
    return DefinitionSuggestions(
        element_name=name,
        suggestions=[{"text": f"kanadı {t} {name}", "source_ids": list(sources)} for t in texts],
    )


def test_good_answer_is_accepted_at_once():
    result = suggest_definitions(FakeModel(options("P0001-R2")), ELEMENT, "katlanır kanat", RECORDS)
    assert result.attempts == 1 and result.problems == []
    assert result.output.suggestions[0].source_ids == ["P0001-R2"]


def test_unrelated_records_do_not_reach_the_model():
    model = FakeModel(options("P0001-R2"))
    suggest_definitions(model, ELEMENT, "katlanır kanat", RECORDS)
    request = model.requests[0][1].content
    assert "P0001-R2" in request and "P0002-R3" not in request


def test_record_with_another_name_reaches_the_model_if_its_meaning_is_similar():
    synonym = CorporateRecord("P0003-R4", "P0003", "kapı", "mandal", "kapağı sabitleyen mandal", False, 0.0, True)
    model = FakeModel(options("P0003-R4"))
    result = suggest_definitions(model, ELEMENT, "katlanır kanat", [synonym])
    assert "P0003-R4" in model.requests[0][1].content
    assert result.output.suggestions[0].source_ids == ["P0003-R4"]


def test_mistake_is_reported_back_and_corrected():
    model = FakeModel(options("P9999-R1"), options("P0001-R2"))
    result = suggest_definitions(model, ELEMENT, "katlanır kanat", RECORDS)
    assert result.attempts == 2 and result.problems == []
    assert "P9999-R1" in model.requests[1][-1].content


def test_invented_source_never_reaches_the_expert():
    result = suggest_definitions(FakeModel(*[options("P9999-R1")] * 3), ELEMENT, "katlanır kanat", RECORDS)
    assert result.attempts == 3 and result.problems
    assert not any(s.has_corporate_source for s in result.output.suggestions)


def test_changed_term_and_repeated_options_are_found():
    bad = options(name="emniyet pimi", texts=("tutan", "tutan", "tutan"))
    result = suggest_definitions(FakeModel(bad, bad, bad), ELEMENT, "katlanır kanat", [])
    assert any("farklı" in p for p in result.problems) and any("adı geçmiyor" in p for p in result.problems)


def test_unreadable_answers_raise_an_error():
    with pytest.raises(ValueError):
        suggest_definitions(FakeModel(None, None, None), ELEMENT, "katlanır kanat", RECORDS)


def test_request_says_when_there_is_no_corporate_record():
    assert "Uygun kayıt yok." in build_request(ELEMENT, "katlanır kanat", [])


def test_feature_from_an_old_patent_is_sent_back():
    leaked = DefinitionSuggestions(
        element_name="kilit pimi",
        suggestions=[{"text": t, "source_ids": ["P0001-R2"]} for t in (
            "kapağı sabitleyen kilit pimi", "kanadı sabitleyen kilit pimi", "kanadı açık konumda tutan kilit pimi")],
    )
    model = FakeModel(leaked, options("P0001-R2"))
    result = suggest_definitions(model, ELEMENT, "katlanır kanat", RECORDS)
    feedback = model.requests[1][-1].content
    assert result.attempts == 2 and result.problems == []
    assert "1. öneriye" in feedback and "kapağı" in feedback and "2. öneriye" not in feedback


@pytest.mark.parametrize("first, second", [("giren", "girer"), ("delik", "deliğe"), ("kanat", "kanadı"), ("sabitler", "sabitleyen"), ("pim", "pimin"), ("geçiyor", "geçen")])
def test_forms_of_the_same_word_match(first, second):
    assert same_root(first, second)


def test_similar_looking_words_do_not_match():
    assert not same_root("kanal", "kanat") and not same_root("kanal", "kanadı")
    assert not same_root("burç", "bu") and not same_root("yerleşen", "yer")


def test_records_are_hidden_if_the_model_keeps_copying():
    copy = options("P0001-R2", texts=("kapağı tutan", "kapağı açan", "kapağı kilitleyen"))
    model = FakeModel(copy, copy, options("P0001-R2"))
    result = suggest_definitions(model, ELEMENT, "katlanır kanat", RECORDS)
    assert "P0001-R2" not in model.requests[2][1].content
    assert result.problems == [] and not result.used_records
    assert not any(s.has_corporate_source for s in result.output.suggestions)


def test_sentence_is_sent_back_because_a_definition_ends_with_the_name():
    sentence = DefinitionSuggestions(
        element_name="kilit pimi",
        suggestions=[{"text": t} for t in (
            "kilit pimi kanadı sabitler.", "deliğe giren kilit pimi", "deliğe girerek kanadı sabitleyen kilit pimi.")],
    )
    model = FakeModel(sentence, options())
    result = suggest_definitions(model, ELEMENT, "katlanır kanat", [])
    feedback = model.requests[1][-1].content
    assert result.attempts == 2 and result.problems == []
    assert "1. öneri 'kilit pimi' ile bitmiyor" in feedback and "2. öneri '" not in feedback and "3. öneri '" not in feedback


@pytest.mark.parametrize("text, good", [
    ("kanadı tutan en az bir braket", True), ("kanadı tutan braketler", True), ("Kanadı tutan Braket.", True),
    ("braket kanadı tutar", False), ("kanadı tutan brakettir", False), ("kanadı tutan anabraket", False),
])
def test_ending_of_a_definition(text, good):
    assert ends_with_name(text, "braket") is good


@pytest.mark.parametrize("text, invention, expected", [
    ("dişliyle dönen braket", "braket", "dişliyle dönen en az bir braket"),
    ("kanadı tutan bir braket.", "braket", "kanadı tutan en az bir braket"),
    ("kanadı tutan braket", "iki braket birbirine temas eder", "kanadı tutan en az iki braket"),
    ("kanadı tutan en az bir braket", "braket", "kanadı tutan en az bir braket"),
    ("kanadı tutan iki braket", "braket", "kanadı tutan iki braket"),
    ("kanadı tutan braketler", "braket", "kanadı tutan braketler"),
    ("braket kanadı tutar", "braket", "braket kanadı tutar"),
])
def test_at_least_is_added_right_before_the_name(text, invention, expected):
    assert add_at_least(text, "braket", invention) == expected


def test_only_the_last_option_gets_at_least():
    result = suggest_definitions(FakeModel(options()), ELEMENT, "katlanır kanat", [])
    assert ["en az bir kilit pimi" in s.text for s in result.output.suggestions] == [False, False, True]


@pytest.mark.parametrize("text, expected", [
    ("flaşın öbür tarafındaki uzantı", "flanşın öbür tarafındaki uzantı"),
    ("üst üste gelerek kenetlenen en az bir, gövdede bulunan flanş", "üst üste gelerek kenetlenen, gövdede bulunan flanş"),
    ("gövdeye bağlı en az bir flanş", "gövdeye bağlı en az bir flanş"),
    ("kanalın yanındaki flanş", "kanalın yanındaki flanş"),  # another word, not a misspelled 'kanat'
    ("kanala bağlı flanş", "kanala bağlı flanş"),
])
def test_small_mistakes_are_corrected(text, expected):
    assert tidy(text, ["flanş", "gövde", "uzantı", "kanat"], "Flanş üst üste gelip kenetleniyor.") == expected


def test_old_name_of_another_part_is_sent_back_to_the_model():
    old = options(texts=("cluster casing'e bağlayan", "tutan", "kilitleyen"))
    model = FakeModel(old, options())
    suggest_definitions(model, ELEMENT, "katlanır kanat", [], None, {"cluster casing": "mahfaza"})
    assert "'cluster casing' yazılmış. Onun yerine 'mahfaza' yaz" in model.requests[1][-1].content
