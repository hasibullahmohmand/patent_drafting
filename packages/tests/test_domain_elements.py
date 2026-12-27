import pytest
from pydantic import ValidationError

from packages.domain.elements import (
    TechnicalElement,
    TechnicalFact,
    TechnicalRelation,
)
from packages.domain.enums import EvidenceType, RelationType
from packages.domain.sources import Evidence, SourceReference


@pytest.fixture
def text_evidence() -> Evidence:
    return Evidence(
        source_reference=SourceReference(
            source_id="doc-001",
            page_number=2,
        ),
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        excerpt="Motor (20), mil (21) ile bağlantılıdır.",
    )


def test_valid_technical_element(text_evidence):
    element = TechnicalElement(
        element_id="element-001",
        name="motor",
        reference_number="20",
        evidence=[text_evidence],
    )

    assert element.name == "motor"
    assert element.reference_number == "20"
    assert len(element.evidence) == 1


def test_element_without_reference_number(text_evidence):
    element = TechnicalElement(
        element_id="element-001",
        name="motor",
        evidence=[text_evidence],
    )

    assert element.reference_number is None


def test_alphanumeric_reference_number(text_evidence):
    element = TechnicalElement(
        element_id="element-001",
        name="motor",
        reference_number="20a",
        evidence=[text_evidence],
    )

    assert element.reference_number == "20a"


def test_empty_element_name_is_rejected(text_evidence):
    with pytest.raises(ValidationError):
        TechnicalElement(
            element_id="element-001",
            name="   ",
            evidence=[text_evidence],
        )


def test_empty_element_id_is_rejected(text_evidence):
    with pytest.raises(ValidationError):
        TechnicalElement(
            element_id="",
            name="motor",
            evidence=[text_evidence],
        )


def test_element_requires_evidence():
    with pytest.raises(ValidationError):
        TechnicalElement(
            element_id="element-001",
            name="motor",
            evidence=[],
        )


def test_element_aliases(text_evidence):
    element = TechnicalElement(
        element_id="element-001",
        name="motor",
        aliases=["elektrik motoru", "tahrik motoru"],
        evidence=[text_evidence],
    )

    assert len(element.aliases) == 2


def test_alias_lists_are_independent(text_evidence):
    first = TechnicalElement(
        element_id="element-001",
        name="motor",
        evidence=[text_evidence],
    )

    second = TechnicalElement(
        element_id="element-002",
        name="mil",
        evidence=[text_evidence],
    )

    first.aliases.append("tahrik motoru")

    assert second.aliases == []


def test_valid_technical_fact(text_evidence):
    fact = TechnicalFact(
        fact_id="fact-001",
        statement="Motor, mil ile bağlantılıdır.",
        element_ids=["element-001", "element-002"],
        evidence=[text_evidence],
    )

    assert len(fact.element_ids) == 2


def test_fact_without_element_ids(text_evidence):
    fact = TechnicalFact(
        fact_id="fact-001",
        statement="Sistem, dönme hareketi üretmektedir.",
        evidence=[text_evidence],
    )

    assert fact.element_ids == []


def test_fact_requires_evidence():
    with pytest.raises(ValidationError):
        TechnicalFact(
            fact_id="fact-001",
            statement="Motor, mil ile bağlantılıdır.",
            evidence=[],
        )


def test_empty_fact_statement_is_rejected(text_evidence):
    with pytest.raises(ValidationError):
        TechnicalFact(
            fact_id="fact-001",
            statement="",
            evidence=[text_evidence],
        )


def test_valid_technical_relation(text_evidence):
    relation = TechnicalRelation(
        relation_id="relation-001",
        source_element_id="element-001",
        target_element_id="element-002",
        relation_type=RelationType.CONNECTION,
        description="Motor, mil ile bağlantılıdır.",
        evidence=[text_evidence],
    )

    assert relation.relation_type is RelationType.CONNECTION
    assert relation.source_element_id == "element-001"
    assert relation.target_element_id == "element-002"


def test_relation_requires_evidence():
    with pytest.raises(ValidationError):
        TechnicalRelation(
            relation_id="relation-001",
            source_element_id="element-001",
            target_element_id="element-002",
            relation_type=RelationType.CONNECTION,
            description="Motor, mil ile bağlantılıdır.",
            evidence=[],
        )


def test_empty_relation_description_is_rejected(text_evidence):
    with pytest.raises(ValidationError):
        TechnicalRelation(
            relation_id="relation-001",
            source_element_id="element-001",
            target_element_id="element-002",
            relation_type=RelationType.CONNECTION,
            description="",
            evidence=[text_evidence],
        )


def test_relation_json_round_trip(text_evidence):
    relation = TechnicalRelation(
        relation_id="relation-001",
        source_element_id="element-001",
        target_element_id="element-002",
        relation_type=RelationType.CONNECTION,
        description="Motor, mil ile bağlantılıdır.",
        evidence=[text_evidence],
    )

    restored = TechnicalRelation.model_validate_json(relation.model_dump_json())

    assert restored == relation


def test_element_cannot_set_verification_status(text_evidence):
    with pytest.raises(ValidationError):
        TechnicalElement(
            element_id="element-001",
            name="motor",
            evidence=[text_evidence],
            verification_status="verified",
        )
