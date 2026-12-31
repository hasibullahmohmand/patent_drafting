"""Invented documents with the layout of the company templates."""

import pytest

pytest.importorskip("patent_api")
from packages.agents.report_roles import link_to_report  # noqa: E402
from packages.domain.schemas import TechnicalElement  # noqa: E402
from patent_api.services.company_documents import is_new, read_form, read_report  # noqa: E402

FORM = """BULUŞ BİLDİRİM FORMU
Adı Soyadı | Örnek Kişi
Buluş’a İlişkin Bilgiler
Tekniğin bilinen durumunu ve tekniğin bilinen durumundaki problemleri/eksiklikleri açıklayınız. (Buluşunuzun ilgili olduğu alanda hâlihazırda kullanılan uygulamalar, benzer niteliğe sahip ürünler/yöntemler)
Bakım kapakları uçuşta açılabiliyor.
Buluşunuzun, tekniğin bilenen durumundan farklı olan unsurlarını açıklayınız.
Kapağı bir pim kilitliyor. Yay pimi itiyor.
Buluşunuza ait fotoğraf, resim, teknik resim, 3d model, video vb. görselleri ekleyiniz.
Buluş Sahibinin/Sahiplerinin adı/soyadı, imzası
Örnek Kişi"""

REPORT = """YÖNETİCİ ÖZETİ
Tekniğin bilinen durumunda kapaklar vida ile kapatılmaktadır.
Buluşta yer alan unsurlar aşağıdaki gibidir:
Gövdeye menteşe ile bağlanan kapak
Kapağı (3) kilitleyen pim
Pimi kilitli konuma iten yay
Kolu pime bağlayan mil
Şekil 1: Buluşun görünümü
6769 sayılı Sınai Mülkiyet Kanunu uyarınca mevcut buluş incelendiğinde buluş içerisinde yer alan 1. ve 4. unsurun yenilik ve buluş basamağı içermediği, 2. unsurun yenilik ve buluş basamağı içerdiği düşünülmektedir.
AMAÇ
“Kapak Kilitleme Mekanizması” ile ilgili buluş incelenmiştir.
ANAHTAR KELİMELER
Araştırma yapılırken kullanılan anahtar kelimeler;
latch* AND spring
BULUŞTA YER ALAN UNSURLARIN MEVCUT PATENTLER İLE İLGİLİ İLİŞKİSİ
US1234567 numaralı patent bir roket motoru içermektedir.
İlgili kısım incelendiğinde 1 numaralı unsurun yenilik ve buluş basamağı içermediği değerlendirilmiştir.
Tekniğin bilinen durumundaki dokümanlar ile 3 numaralı unsur yenilik ve buluş basamağı içermektedir."""


def role_from_report(name, report):
    part = link_to_report([TechnicalElement(name=name, function="işlevi", evidence="cümle")], report)[0][0]
    return part.role, part.report_numbers[0] if part.role else 0


def test_form_gives_only_the_invention():
    text = read_form(FORM)
    assert text == "Bakım kapakları uçuşta açılabiliyor.\n\nKapağı bir pim kilitliyor. Yay pimi itiyor."
    assert read_form("Kapağı bir pim kilitliyor.") is None


def test_report_gives_elements_with_the_verdict():
    report = read_report(REPORT)
    assert [e["is_new"] for e in report["elements"]] == [False, True, True, False]
    assert report["elements"][1]["text"] == "Kapağı kilitleyen pim" and report["title"] == "Kapak Kilitleme Mekanizması"
    assert report["documents"] == ["US1234567"]
    assert "roket" not in report["text"] and "latch" not in report["text"] and "vida" in report["text"]
    assert read_report(FORM) is None


@pytest.mark.parametrize("verdict, new", [
    ("yenilik ve buluş basamağı içerdiği", True), ("yenilik ve buluş basamağı içermektedir", True),
    ("yenilik ve buluş basamağı içermediği", False), ("yenilik ve buluş basamağı içermemektedir", False),
    ("yenilik içerdiği, ancak buluş basamağı içermediği", False),
    ("yenilik içermekte ancak buluş basamağı içermemektedir", False), ("yenilik içerdiği", None)])
def test_new_needs_novelty_and_an_inventive_step(verdict, new):
    assert is_new(verdict) == new


def test_report_proposes_the_role_of_a_part():
    elements = read_report(REPORT)["elements"]
    names = ("kapak", "pim", "yay", "mil", "kol", "menteşe", "somun")
    parts, _ = link_to_report([TechnicalElement(name=n, function="işlevi", evidence="cümle") for n in names], elements)
    assert {p.name: p.role for p in parts} == {"kapak": "known", "pim": "new", "yay": "new", "mil": "known", "kol": "", "menteşe": "", "somun": ""}


def test_novelty_without_inventive_step_is_preserved_separately():
    text = "Buluşta yer alan unsurlar aşağıdaki gibidir:\nKapağı kilitleyen pim\nAMAÇ\n1. unsurun yenilik içerdiği, ancak buluş basamağı içermediği değerlendirilmiştir."
    feature = read_report(text)["elements"][0]
    assert feature["novelty"] is True and feature["inventive_step"] is False
    assert "buluş basamağı içermediği" in feature["verdict"]
    assert role_from_report("pim", [feature]) == ("dependent", 1)


def test_combination_decision_is_not_transferred_to_every_part():
    text = "Buluşta yer alan unsurlar aşağıdaki gibidir:\nbir gövde\nbir kapak\nbir pim\nAMAÇ\n1. ve 2. unsurun yenilik ve buluş basamağı içermediği, 3. unsurun ise 1. ve 2. unsur ile birlikte değerlendirildiğinde yenilik içerdiği ancak buluş basamağı içermediği sonucuna varılmıştır."
    features = read_report(text)["elements"]
    assert [(e["novelty"], e["inventive_step"]) for e in features] == [(False, False), (False, False), (True, False)]
    assert features[2]["combination"] == [1, 2]
    assert role_from_report("pim", features) == ("", 0)


def test_conflicting_report_decisions_require_review():
    text = "Buluşta yer alan unsurlar aşağıdaki gibidir:\nbir pim\nAMAÇ\n1. unsurun yenilik ve buluş basamağı içerdiği belirtilmiştir.\nbir pim\nUS1234567 numaralı doküman incelenmiştir.\nİlgili unsurun yenilik ve buluş basamağı içermediği değerlendirilmiştir."
    feature = read_report(text)["elements"][0]
    assert feature["review_required"] and len(feature["conflicts"]) == 2
    assert feature["documents"] == ["US1234567"]
    assert role_from_report("pim", [feature]) == ("", 0)


def test_legacy_false_decisions_are_not_guessed():
    assert role_from_report("pim", [{"number": 1, "text": "bir pim", "is_new": False}]) == ("", 0)


def test_numbers_in_one_sentence():
    text = "Buluşta yer alan unsurlar aşağıdaki gibidir:\nbir pim\nbir yay\nbir kol\nAMAÇ\n1, 2 ve 3. unsurun yenilik ve buluş basamağı içerdiği düşünülmektedir."
    assert [e["is_new"] for e in read_report(text)["elements"]] == [True, True, True]


def test_number_list_with_spaces_and_dots_preserves_every_subject():
    text = "Buluşta yer alan unsurlar aşağıdaki gibidir:\nbir pim\nbir yay\nbir kol\nAMAÇ\n1.  2. ve 3. unsurun yenilik ve buluş basamağı içerdiği sonucuna varılmıştır."
    assert [e["novelty"] for e in read_report(text)["elements"]] == [True, True, True]


def test_verdict_below_the_title_of_an_element():
    text = """Buluşta yer alan unsurlar aşağıdaki gibidir:
Kapağı kilitleyen pim
Pimi iten yay
AMAÇ
Kapağı kilitleyen pim
2 numaralı unsur, 1 numaralı unsur ile birlikte yenilik ve buluş basamağı içermektedir.
İlgili unsurun yenilik içerdiği, ancak tekniğin bilinen kişisi için buluş basamağı içermediği değerlendirilmiştir."""
    assert [e["is_new"] for e in read_report(text)["elements"]] == [False, True]


def test_a_verdict_is_proposed_only_for_the_part_that_the_element_is_about():
    yes, no = {"novelty": True, "inventive_step": True}, {"novelty": False, "inventive_step": False}
    report = [{"number": 1, "text": "Kapağın gövdeye menteşe ile bağlanması", **no},
              {"number": 2, "text": "Kilit piminin kapağı gövdeye kilitlemesi", **yes},
              {"number": 3, "text": "Kapağın çift yönlü açılması", **yes},
              {"number": 4, "text": "Pimi iten yay", "novelty": True, "inventive_step": False},
              {"number": 5, "text": "Bakımın hızlı yapılması", **yes}]
    parts = [TechnicalElement(name=n, function="işlevi", evidence="cümle") for n in ("gövde", "kapak", "menteşe", "pim", "kilit pimi", "yay")]
    linked, without_part = link_to_report(parts, report)
    assert {p.name: (p.role, p.report_numbers) for p in linked} == {
        "gövde": ("", [1, 2]), "kapak": ("new", [1, 2, 3]), "menteşe": ("", [1]), "pim": ("", [4]),
        "kilit pimi": ("new", [2]), "yay": ("dependent", [4])}
    assert without_part == [5]
    assert link_to_report(parts, []) == (parts, [])
