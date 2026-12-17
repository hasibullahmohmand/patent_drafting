import pytest
from pydantic import ValidationError

from packages.domain.base import DomainModel
from packages.domain.enums import (
    EvidenceType,
    InformationPriority,
    RelationType,
    SourceType,
    VerificationStatus,
)


class ExampleEvidence(DomainModel):
    source_type: SourceType
    evidence_type: EvidenceType


def test_source_type_value():
    assert SourceType.DOCUMENT.value == "document"


def test_evidence_type_value():
    assert EvidenceType.MODEL_INFERENCE.value == "model_inference"


def test_verification_status_value():
    assert VerificationStatus.UNVERIFIED.value == "unverified"


def test_relation_type_value():
    assert RelationType.CONNECTION.value == "connection"


def test_information_priority_value():
    assert InformationPriority.CRITICAL.value == "critical"


def test_invalid_source_type():
    with pytest.raises(ValueError):
        SourceType("unknown_source")


def test_enum_serialization():
    model = ExampleEvidence(
        source_type=SourceType.DOCUMENT,
        evidence_type=EvidenceType.EXPLICIT_TEXT,
    )

    assert model.model_dump(mode="json") == {
        "source_type": "document",
        "evidence_type": "explicit_text",
    }


def test_json_enum_validation():
    model = ExampleEvidence.model_validate_json(
        '{"source_type": "document", "evidence_type": "explicit_text"}'
    )

    assert model.source_type is SourceType.DOCUMENT
    assert model.evidence_type is EvidenceType.EXPLICIT_TEXT


def test_invalid_json_enum_value():
    with pytest.raises(ValidationError):
        ExampleEvidence.model_validate_json(
            '{"source_type": "invalid", "evidence_type": "explicit_text"}'
        )


def test_strict_python_enum_validation():
    with pytest.raises(ValidationError):
        ExampleEvidence.model_validate(
            {
                "source_type": "document",
                "evidence_type": "explicit_text",
            }
        )
