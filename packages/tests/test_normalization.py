import unicodedata

import pytest

from domain.identifiers import make_definition_id, make_document_id, make_element_id, parse_source_file_name
from domain.normalization import (
    cell_to_text,
    normalize_element_name,
    normalize_reference,
    parse_position_components,
    split_cooccurring_elements,
    turkish_lower,
)


def test_turkish_dotted_and_dotless_i():
    assert turkish_lower("IŞIK") == "ışık"
    assert turkish_lower("İTKİ ÜNİTESİ") == "itki ünitesi"
    assert "\u0307" not in turkish_lower("İç")  # no stray combining dot


def test_element_name_unicode_and_whitespace_normalization():
    decomposed = unicodedata.normalize("NFD", "Gövde Parçası")
    assert normalize_element_name(f"  {decomposed}\u00a0\n ") == "gövde parçası"
    assert normalize_element_name("ÇIKINTI   AÇIKLIĞI") == "çıkıntı açıklığı"


@pytest.mark.parametrize(
    ("raw", "value", "kind", "coerced"),
    [
        (10, "10", "numeric", False),
        ("10", "10", "numeric", False),
        (10.0, "10", "numeric", True),
        (" 4a ", "4a", "alphanumeric", False),
        ("II", "II", "alphabetic", False),
        ("Vc", "Vc", "alphabetic", False),  # case preserved
        ("010", "010", "numeric", False),  # leading zero preserved
        ("Ç", "Ç", "alphabetic", False),
        ("10.1", "10.1", "other", False),
    ],
)
def test_reference_normalization(raw, value, kind, coerced):
    ref = normalize_reference(raw)
    assert (ref.value, ref.kind, ref.coerced_from_float) == (value, kind, coerced)


def test_blank_reference_rejected():
    with pytest.raises(ValueError):
        normalize_reference("  ")


def test_cell_to_text_is_exact():
    assert cell_to_text(10) == cell_to_text("10") == "10"
    assert cell_to_text("gövde ") != cell_to_text("gövde")
    assert cell_to_text(None) is None


def test_position_parsing_is_opaque_indices():
    assert parse_position_components("(6, 0)") == (6, 0)
    assert parse_position_components(" (12,3) ") == (12, 3)
    assert parse_position_components("konum bilinmiyor") is None


def test_cooccurring_split_keeps_order_and_spelling():
    assert split_cooccurring_elements("Gövde, kanat,, İtki  ünitesi ,") == ("Gövde", "kanat", "İtki ünitesi")


def test_identifiers_are_deterministic_and_scoped():
    doc_a, doc_b = make_document_id("P9901_A.xlsx"), make_document_id("P9902_B.xlsx")
    assert doc_a == make_document_id(" P9901_A.xlsx ")
    assert make_document_id("P9903_Örnek  Sistem") != make_document_id("P9903_Örnek Sistem")
    assert doc_a.startswith("doc_") and len(doc_a) == 20
    assert make_element_id(doc_a, "10", "gövde") != make_element_id(doc_b, "10", "gövde")
    assert make_definition_id(["a", None]) == make_definition_id(["a", None])
    assert make_definition_id(["a", None]) != make_definition_id(["a", ""])


@pytest.mark.parametrize(
    ("name", "code", "suffix", "part", "stem"),
    [
        ("P9101_Örnek Araç.xlsx", "P9101", None, None, "P9101_Örnek Araç"),
        ("P9102_1_Örnek Ayar Düzeneği.xlsx", "P9102", None, "1", "P9102_1_Örnek Ayar Düzeneği"),
        ("P9103_Deneme Ölçüm Düzeneği", "P9103", None, None, "P9103_Deneme Ölçüm Düzeneği"),
        ("P9104_3D Örnek Parça.xlsx", "P9104", None, None, "P9104_3D Örnek Parça"),
        ("P9105A_Örnek Fren Düzeneği.xlsx", "P9105", "A", None, "P9105A_Örnek Fren Düzeneği"),
        ("P9106A2_3_örnek kol sistemi", "P9106", "A2", "3", "P9106A2_3_örnek kol sistemi"),
        ("P9107-Örnek Kaplama.xlsx", "P9107", None, None, "P9107-Örnek Kaplama"),
        ("P9108 Örnek Hareket Düzeneği.xlsx", "P9108", None, None, "P9108 Örnek Hareket Düzeneği"),
        ("Rapor Taslağı.xlsx", None, None, None, "Rapor Taslağı"),
    ],
)
def test_parse_source_file_name(name, code, suffix, part, stem):
    parts = parse_source_file_name(name)
    assert (parts.parent_project_code, parts.project_code_suffix, parts.document_part, parts.stem) == (
        code,
        suffix,
        part,
        stem,
    )
