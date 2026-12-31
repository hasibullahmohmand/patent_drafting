"""Pure rules added for the architecture guide: model identity, privacy, report scope, claims."""

import pytest

from packages.documents.research_report import is_prior_art_statement
from packages.domain.enums import RelationType, SearchRepresentationType
from packages.domain.retrieval import SearchQuery
from packages.drafting.claims import relation_phrase
from packages.governance.security import is_administrative_text, redact_personal_identifiers
from packages.knowledge.representation import QualifiedProposition, UniversalElement
from packages.rag.model_selection import (
    EmbeddingSelectionError,
    retrieval_identity,
    select_embedding_model,
)
from packages.rag.promotion_overlay import PromotionOverlay

QWEN = {
    "id": 1,
    "model_id": "Qwen/Qwen3-Embedding-0.6B",
    "config_fingerprint": "q",
    "artifact_fingerprint": "qa",
}
BGE = {
    "id": 2,
    "model_id": "BAAI/bge-m3",
    "config_fingerprint": "b",
    "artifact_fingerprint": "ba",
}


def test_model_selection_never_guesses_between_embedding_spaces() -> None:
    default = QWEN["model_id"]
    assert select_embedding_model([], default_model_id=default) is None
    assert select_embedding_model([BGE], default_model_id=default)["id"] == 2
    assert select_embedding_model([BGE, QWEN], default_model_id=default)["id"] == 1
    assert select_embedding_model([BGE, QWEN], requested_model_id="BAAI/bge-m3")["id"] == 2
    with pytest.raises(EmbeddingSelectionError, match="no persisted"):
        select_embedding_model([BGE], requested_model_id=default)
    other = {**QWEN, "id": 3, "config_fingerprint": "q2"}
    with pytest.raises(EmbeddingSelectionError, match="Multiple configurations"):
        select_embedding_model([QWEN, other], requested_model_id=default)
    with pytest.raises(EmbeddingSelectionError):
        select_embedding_model([QWEN, other], default_model_id=default)


def test_retrieval_identity_changes_with_model_corpus_and_memory() -> None:
    base = {
        "representation_type": "B",
        "corpus_fingerprint": "c",
        "method": "hybrid",
        "config_fingerprint": "q",
        "artifact_fingerprint": "qa",
        "promotion_fingerprint": "p",
        "top_k": 5,
    }
    first = retrieval_identity(**base)
    assert first == retrieval_identity(**base)
    for key in base:
        value = 6 if key == "top_k" else "changed"
        assert retrieval_identity(**{**base, key: value}) != first, key


def _query(name: str, text: str) -> SearchQuery:
    return SearchQuery(
        element_name=name,
        technical_description=text,
        representation_type=SearchRepresentationType("B"),
        top_k=5,
    )


def test_unrelated_corporate_memory_is_not_padded_into_results() -> None:
    promotions = [
        {
            "id": i,
            "promotion_key": f"k{i}",
            "version_number": 1,
            "canonical_term": term,
            "definition_text": text,
            "aliases": [],
        }
        for i, (term, text) in enumerate(
            [("valf", "akışkan debisini sınırlayan eleman"), ("motor", "dönme hareketi üretir")], 1
        )
    ]
    hits = PromotionOverlay().search(
        query=_query("valf", "akışkan debisini sınırlar"), promotions=promotions
    )
    assert [h.canonical_term for h in hits] == ["valf"]


def test_personal_identifiers_are_removed_and_technical_numbers_stay() -> None:
    text = (
        "İletişim: ad.soyad@example.com, 0532 000 00 00, 10000000146. "
        "Basınç 12345678901 Pa, parça 30 bar."
    )
    clean = redact_personal_identifiers(text)
    assert "@" not in clean and "0532" not in clean and "10000000146" not in clean
    assert "12345678901 Pa" in clean and "30 bar" in clean


def test_only_pure_people_fields_count_as_administrative() -> None:
    assert is_administrative_text("Buluşçu: Ad Soyad\nSicil No: 123")
    assert not is_administrative_text("Buluşçu: Ad Soyad\nSensör (12) basıncı ölçer.")
    assert not is_administrative_text("Birim: bar")


def test_prior_art_sentences_are_recognised() -> None:
    assert is_prior_art_statement("D1 belgesi yalnızca kompresör anlatmaktadır.")
    assert not is_prior_art_statement("Sensör akış hattındaki basıncı ölçer.")


def test_relation_wording_keeps_both_sides_and_the_condition() -> None:
    elements = {
        i: UniversalElement.model_construct(element_id=i, canonical_name=n)
        for i, n in (("a", "Sensör"), ("b", "Kontrolör"))
    }
    relation = QualifiedProposition.model_construct(
        proposition_id="p",
        subject_element_id="a",
        predicate="veri gönderir",
        object_value="Kontrolör",
        target_element_id="b",
        relation_type=RelationType.FUNCTIONAL,
        condition="basınç 5 bar üstünde",
    )
    text = relation_phrase(relation, elements=elements, terms={"b": "Kontrol birimi"})
    assert text == (
        "Sensör ile Kontrol birimi arasındaki bağlantı "
        "(veri gönderir; koşul: basınç 5 bar üstünde)"
    )
