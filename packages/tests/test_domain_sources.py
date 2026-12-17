import pytest
from pydantic import ValidationError

from packages.domain.enums import EvidenceType, SourceType
from packages.domain.sources import (
    Evidence,
    SourceDocument,
    SourceReference,
)


def test_valid_source_document():
    document = SourceDocument(
        source_id="doc-001",
        source_type=SourceType.DOCUMENT,
        file_name="research_report.pdf",
    )

    assert document.source_id == "doc-001"
    assert document.source_type is SourceType.DOCUMENT


def test_empty_source_id_is_rejected():
    with pytest.raises(ValidationError):
        SourceDocument(
            source_id="   ",
            source_type=SourceType.DOCUMENT,
        )


def test_valid_sha256():
    document = SourceDocument(
        source_id="doc-001",
        source_type=SourceType.DOCUMENT,
        sha256="a" * 64,
    )

    assert len(document.sha256) == 64


def test_invalid_sha256_is_rejected():
    with pytest.raises(ValidationError):
        SourceDocument(
            source_id="doc-001",
            source_type=SourceType.DOCUMENT,
            sha256="invalid-hash",
        )


def test_valid_document_reference():
    reference = SourceReference(
        source_id="doc-001",
        page_number=5,
        figure_number="2a",
    )

    assert reference.page_number == 5
    assert reference.figure_number == "2a"


def test_zero_page_number_is_rejected():
    with pytest.raises(ValidationError):
        SourceReference(
            source_id="doc-001",
            page_number=0,
        )


def test_negative_paragraph_number_is_rejected():
    with pytest.raises(ValidationError):
        SourceReference(
            source_id="doc-001",
            paragraph_number=-1,
        )


def test_valid_spreadsheet_reference():
    reference = SourceReference(
        source_id="excel-001",
        sheet_name="Sheet1",
        excel_row_number=152,
        original_location="(6, 0)",
    )

    assert reference.excel_row_number == 152
    assert reference.original_location == "(6, 0)"


def test_spreadsheet_row_requires_sheet_name():
    with pytest.raises(ValidationError):
        SourceReference(
            source_id="excel-001",
            excel_row_number=152,
        )


def test_valid_text_evidence():
    evidence = Evidence(
        source_reference=SourceReference(
            source_id="doc-001",
            page_number=5,
        ),
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        excerpt="Motor, gövdenin arka bölümünde bulunmaktadır.",
    )

    assert evidence.evidence_type is EvidenceType.EXPLICIT_TEXT
    assert evidence.source_reference.page_number == 5


def test_text_evidence_requires_excerpt():
    with pytest.raises(ValidationError):
        Evidence(
            source_reference=SourceReference(
                source_id="doc-001",
            ),
            evidence_type=EvidenceType.EXPLICIT_TEXT,
        )


def test_visual_evidence_without_excerpt():
    evidence = Evidence(
        source_reference=SourceReference(
            source_id="drawing-001",
            figure_number="2a",
        ),
        evidence_type=EvidenceType.VISUAL_OBSERVATION,
    )

    assert evidence.excerpt is None


def test_evidence_json_round_trip():
    evidence = Evidence(
        source_reference=SourceReference(
            source_id="doc-001",
            page_number=3,
        ),
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        excerpt="Gövde üzerinde bir motor bulunmaktadır.",
    )

    restored = Evidence.model_validate_json(evidence.model_dump_json())

    assert restored == evidence


def test_evidence_cannot_set_verification_status():
    with pytest.raises(ValidationError):
        Evidence(
            source_reference=SourceReference(
                source_id="doc-001",
            ),
            evidence_type=EvidenceType.EXPLICIT_TEXT,
            excerpt="Teknik bilgi.",
            verification_status="verified",
        )
