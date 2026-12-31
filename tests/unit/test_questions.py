from packages.agents.questions import answer_sentences, is_useful, questions_about
from packages.domain.schemas import TechnicalElement


def ask(name, function, text):
    element = TechnicalElement(name=name, function=function, evidence=text)
    return [question.kind for question in questions_about(element, text)]


def test_only_missing_facts_are_asked():
    assert ask("yay", "belirtilmemiş", "Yay kullanılıyor.") == ["function", "place"]
    assert ask("yay", "iter", "Yay kullanılıyor.") == ["place"]
    assert ask("yay", "iter", "Yay kaymayı önlüyor.") == ["place"]
    assert ask("yay", "iter", "Yay gövdenin içinde duruyor.") == []
    assert ask("yay", "iter", "Yay pime bağlanıyor.") == []


def test_empty_sentence_is_not_a_function():
    text = "Yay gövdenin içinde duruyor."
    for empty in ("Mekanizmanın bir parçasıdır.", "Mekanizmanın bir parçasıdır ve kol ile birlikte kullanılır.", "Belirtilmemiş."):
        assert ask("yay", empty, text) == ["function"]
    for real in ("Kapağı kilitlemek için kullanılır.", "Pimi iter."):
        assert ask("yay", real, text) == []


def test_answer_keeps_the_name_of_its_part():
    assert answer_sentences("yay", "Pimi iter. Yay çeliktir.") == ["Yay: Pimi iter.", "Yay çeliktir."]
    assert not is_useful("yay", "Bilinmiyor.") and not is_useful("", "Evet.") and is_useful("yay", "pimin üzerinde")


def test_questions_of_a_free_document_do_not_become_statements():
    from packages.agents.questions import statements

    text = "GÖRÜŞME NOTU\n1. Yay çelik mi?\nCEVAP: Yay titanyumdan üretiliyor.\nSoru 2 - Kapağın yeri\nEvet.\nKapak gövdenin üzerinde duruyor. Başka yeri olur mu?"
    assert statements(text) == "Yay titanyumdan üretiliyor.\nKapak gövdenin üzerinde duruyor."


def test_nobody_is_asked_what_the_aircraft_is_fixed_to():
    from packages.agents.questions import questions_about

    vehicle = TechnicalElement(name="hava aracı", function="belirtilmemiş", evidence="cümle")
    assert questions_about(vehicle, "Hava aracı ağırlaşıyor.") == []
