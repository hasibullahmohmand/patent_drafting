import pytest

from packages.agents.element_definitions import participle, tidy
from packages.agents.paraphrase import changed_scope
from packages.agents.relations import missing_suffixes, reversed_places
from packages.agents.specification import missing_problem, without_own_parts

TEXT = """Uçaktaki bakım kapağının uçuşta açılmasını önlemek istiyoruz. Gövdenin üzerinde bir kapak var.
Yay gövdenin içinde, pimin arkasında durur. Pim gövdenin içinde durur ve kapaktaki deliğe girer."""
NAMES = ["kapak", "gövde", "pim", "yay", "kol", "mil"]


@pytest.mark.parametrize("name, definition, wrong", [
    ("gövde", "kapak üzerinde bulunan gövde", True), ("gövde", "kapağın üzerinde bulunan en az bir gövde", True),
    ("kapak", "gövdenin üzerinde bulunan kapak", False), ("yay", "gövdenin içinde, pimin arkasında duran yay", False),
    ("pim", "gövdenin içinde duran pim", False), ("gövde", "kapağı ve pimi taşıyan gövde", False)])
def test_reversed_place_is_noticed(name, definition, wrong):
    assert bool(reversed_places(definition, name, NAMES, TEXT)) == wrong


def test_missing_suffix_is_noticed():
    assert missing_suffixes("kol pime bağlı mil", NAMES)
    assert not missing_suffixes("kolu pime bağlayan mil", NAMES)
    assert not missing_suffixes("kapağı kilitleyen, gövdenin içinde duran ve kapaktaki deliğe giren pim", NAMES)


@pytest.mark.parametrize("verb, expected", [
    ("kapatır", "kapatan"), ("taşır", "taşıyan"), ("iter", "iten"), ("bağlar", "bağlayan"), ("çeker", "çeken"),
    ("engeller", "engelleyen"), ("bulunur", "bulunan"), ("tutar", "tutan"), ("korur", "koruyan"), ("sağlar", "sağlayan")])
def test_participle(verb, expected):
    assert participle(verb) == expected


def test_verb_before_the_name_is_corrected_and_a_noun_is_not():
    invention = "İşlevi: Bakım açıklığını kapatır.\nSilindir gövdeye bağlı."
    assert tidy("bakım açıklığını kapatır en az bir kapak", ["kapak"], invention) == "bakım açıklığını kapatan en az bir kapak"
    assert tidy("silindir içindeki kapak", ["kapak"], invention) == "silindir içindeki kapak"


def test_place_that_moved_to_another_word_is_noticed():
    old = "gövdenin üzerinde bulunan ve bakım açıklığını kapatan en az bir kapak"
    new = "gövdenin üzerindeki bakım açıklığını kapatmak üzere tasarlanmış en az bir kapak"
    assert any("üzerinde" in problem for problem in changed_scope(old, new, "kapak", ["gövde"]))
    assert not changed_scope("gövdenin üzerinde bulunan en az bir kapak", "gövdenin üzerindeki en az bir kapak", "kapak", ["gövde"])


def test_prior_art_does_not_describe_the_invention():
    problem = "Bakım kapağı uçuşta açılabilmektedir. Yay pimi kilitli konuma doğru iter."
    assert without_own_parts(problem, ["pim", "yay"])[0] == "Bakım kapağı uçuşta açılabilmektedir."
    assert "Uçaktaki bakım kapağının" in missing_problem(TEXT, ["pim", "yay"])
