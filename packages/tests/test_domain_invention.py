import pytest
from pydantic import ValidationError

from packages.domain.elements import (
    TechnicalElement,
    TechnicalFact,
    TechnicalRelation,
)
from packages.domain.enums import (
    ConflictType,
    EvidenceType,
    InformationPriority,
    InformationStatus,
    LocalizationStatus,
    RelationType,
    SourceType,
    VisualType,
)
from packages.domain.invention import (
    Invention,
    MissingInformation,
    TechnicalConflict,
)
from packages.domain.sources import (
    Evidence,
    SourceDocument,
    SourceReference,
)
from packages.domain.visuals import (
    BoundingBox,
    VisualAsset,
    VisualEvidence,
)


@pytest.fixture
def source() -> SourceDocument:
    return SourceDocument(
        source_id="doc-001",
        source_type=SourceType.DOCUMENT,
        file_name="research_report.pdf",
    )


@pytest.fixture
def evidence() -> Evidence:
    return Evidence(
        source_reference=SourceReference(
            source_id="doc-001",
            page_number=2,
        ),
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        excerpt="Motor (20), mil (21) ile bağlantılıdır.",
    )


@pytest.fixture
def elements(evidence) -> list[TechnicalElement]:
    return [
        TechnicalElement(
            element_id="element-001",
            name="motor",
            reference_number="20",
            evidence=[evidence],
        ),
        TechnicalElement(
            element_id="element-002",
            name="mil",
            reference_number="21",
            evidence=[evidence],
        ),
    ]


@pytest.fixture
def missing_information() -> MissingInformation:
    return MissingInformation(
        information_id="missing-001",
        description="The connection mechanism is not explained.",
        question="How are the motor and shaft connected?",
        reason="The connection must be described accurately.",
        priority=InformationPriority.CRITICAL,
        related_element_ids=["element-001", "element-002"],
    )


@pytest.fixture
def visual_asset() -> VisualAsset:
    return VisualAsset(
        visual_id="visual-001",
        source_reference=SourceReference(
            source_id="doc-001",
            page_number=3,
        ),
        visual_type=VisualType.TECHNICAL_DRAWING,
        width_px=1000,
        height_px=1000,
    )


def test_empty_invention():
    invention = Invention(
        invention_id="invention-001",
    )

    assert invention.elements == []
    assert invention.technical_problem is None


def test_valid_invention(source, elements):
    invention = Invention(
        invention_id="invention-001",
        sources=[source],
        elements=elements,
    )

    assert len(invention.elements) == 2


def test_duplicate_source_ids(source):
    with pytest.raises(
        ValidationError,
        match="Duplicate source identifier",
    ):
        Invention(
            invention_id="invention-001",
            sources=[source, source],
        )


def test_duplicate_element_ids(source, elements):
    with pytest.raises(
        ValidationError,
        match="Duplicate element identifier",
    ):
        Invention(
            invention_id="invention-001",
            sources=[source],
            elements=[elements[0], elements[0]],
        )


def test_unknown_evidence_source(elements):
    with pytest.raises(
        ValidationError,
        match="Unknown source identifiers",
    ):
        Invention(
            invention_id="invention-001",
            elements=elements,
        )


def test_valid_relation(source, elements, evidence):
    relation = TechnicalRelation(
        relation_id="relation-001",
        source_element_id="element-001",
        target_element_id="element-002",
        relation_type=RelationType.CONNECTION,
        description="The motor is connected to the shaft.",
        evidence=[evidence],
    )

    invention = Invention(
        invention_id="invention-001",
        sources=[source],
        elements=elements,
        relations=[relation],
    )

    assert len(invention.relations) == 1


def test_relation_with_unknown_element(source, elements, evidence):
    relation = TechnicalRelation(
        relation_id="relation-001",
        source_element_id="element-001",
        target_element_id="element-999",
        relation_type=RelationType.CONNECTION,
        description="A proposed connection.",
        evidence=[evidence],
    )

    with pytest.raises(
        ValidationError,
        match="Unknown element identifiers",
    ):
        Invention(
            invention_id="invention-001",
            sources=[source],
            elements=elements,
            relations=[relation],
        )


def test_fact_with_unknown_element(source, evidence):
    fact = TechnicalFact(
        fact_id="fact-001",
        statement="The motor rotates the shaft.",
        element_ids=["element-999"],
        evidence=[evidence],
    )

    with pytest.raises(
        ValidationError,
        match="Unknown element identifiers",
    ):
        Invention(
            invention_id="invention-001",
            sources=[source],
            facts=[fact],
        )


def test_technical_problem_requires_known_source(evidence):
    problem = TechnicalFact(
        fact_id="problem-001",
        statement="The connection mechanism requires clarification.",
        evidence=[evidence],
    )

    with pytest.raises(
        ValidationError,
        match="Unknown source identifiers",
    ):
        Invention(
            invention_id="invention-001",
            technical_problem=problem,
        )


def test_duplicate_fact_ids(source, evidence):
    fact = TechnicalFact(
        fact_id="fact-001",
        statement="A technical statement.",
        evidence=[evidence],
    )

    with pytest.raises(
        ValidationError,
        match="Duplicate fact identifier",
    ):
        Invention(
            invention_id="invention-001",
            sources=[source],
            technical_problem=fact,
            facts=[fact],
        )


def test_missing_information_defaults_to_open(missing_information):
    assert missing_information.status is InformationStatus.OPEN
    assert missing_information.answer is None


@pytest.mark.parametrize(
    "status",
    [
        InformationStatus.ANSWERED,
        InformationStatus.RESOLVED,
    ],
)
def test_information_status_requires_answer(
    missing_information,
    status,
):
    data = missing_information.model_dump()
    data["status"] = status

    with pytest.raises(
        ValidationError,
        match="requires an answer",
    ):
        MissingInformation.model_validate(data)


def test_answered_information_remains_open(
    source,
    elements,
    missing_information,
):
    data = missing_information.model_dump()
    data["status"] = InformationStatus.ANSWERED
    data["answer"] = "A mechanical coupling is used."

    answered = MissingInformation.model_validate(data)

    invention = Invention(
        invention_id="invention-001",
        sources=[source],
        elements=elements,
        missing_information=[answered],
    )

    assert invention.open_information == [answered]
    assert invention.has_critical_missing_information


def test_resolved_information_is_not_open(
    source,
    elements,
    missing_information,
):
    data = missing_information.model_dump()
    data["status"] = InformationStatus.RESOLVED
    data["answer"] = "A mechanical coupling is used."

    resolved = MissingInformation.model_validate(data)

    invention = Invention(
        invention_id="invention-001",
        sources=[source],
        elements=elements,
        missing_information=[resolved],
    )

    assert invention.open_information == []
    assert not invention.has_critical_missing_information


def test_critical_missing_information(
    source,
    elements,
    missing_information,
):
    invention = Invention(
        invention_id="invention-001",
        sources=[source],
        elements=elements,
        missing_information=[missing_information],
    )

    assert invention.has_critical_missing_information


def test_missing_information_with_unknown_element(
    missing_information,
):
    with pytest.raises(
        ValidationError,
        match="Unknown element identifiers",
    ):
        Invention(
            invention_id="invention-001",
            missing_information=[missing_information],
        )


def test_conflict_requires_multiple_evidence_items(evidence):
    with pytest.raises(ValidationError):
        TechnicalConflict(
            conflict_id="conflict-001",
            conflict_type=ConflictType.REFERENCE_MISMATCH,
            description="Conflicting reference numbers.",
            priority=InformationPriority.HIGH,
            evidence=[evidence],
        )


def test_valid_conflict(source, elements, evidence):
    second_evidence = Evidence(
        source_reference=SourceReference(
            source_id="doc-001",
            page_number=4,
        ),
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        excerpt="Motor (25), mil (21) ile bağlantılıdır.",
    )

    conflict = TechnicalConflict(
        conflict_id="conflict-001",
        conflict_type=ConflictType.REFERENCE_MISMATCH,
        description="The motor has two different reference numbers.",
        priority=InformationPriority.HIGH,
        related_element_ids=["element-001"],
        evidence=[evidence, second_evidence],
    )

    invention = Invention(
        invention_id="invention-001",
        sources=[source],
        elements=elements,
        conflicts=[conflict],
    )

    assert len(invention.conflicts) == 1


def test_visual_asset_requires_known_source(visual_asset):
    with pytest.raises(
        ValidationError,
        match="Unknown source identifiers",
    ):
        Invention(
            invention_id="invention-001",
            visual_assets=[visual_asset],
        )


def test_visual_evidence_requires_known_visual(source, elements):
    visual_evidence = VisualEvidence(
        visual_evidence_id="ve-001",
        visual_id="visual-999",
        element_id="element-001",
        localization_status=LocalizationStatus.AMBIGUOUS,
        observation="The motor location is uncertain.",
    )

    with pytest.raises(
        ValidationError,
        match="Unknown visual identifiers",
    ):
        Invention(
            invention_id="invention-001",
            sources=[source],
            elements=elements,
            visual_evidence=[visual_evidence],
        )


def test_unknown_parent_visual(source):
    cropped = VisualAsset(
        visual_id="visual-002",
        source_reference=SourceReference(
            source_id="doc-001",
        ),
        visual_type=VisualType.TECHNICAL_DRAWING,
        width_px=500,
        height_px=500,
        parent_visual_id="visual-999",
        crop_region=BoundingBox(
            x_min=0.1,
            y_min=0.1,
            x_max=0.6,
            y_max=0.6,
        ),
    )

    with pytest.raises(
        ValidationError,
        match="Unknown parent visual identifiers",
    ):
        Invention(
            invention_id="invention-001",
            sources=[source],
            visual_assets=[cropped],
        )


def test_cyclic_visual_parent_relationship(source):
    region = BoundingBox(
        x_min=0.1,
        y_min=0.1,
        x_max=0.6,
        y_max=0.6,
    )

    first = VisualAsset(
        visual_id="visual-001",
        source_reference=SourceReference(
            source_id="doc-001",
        ),
        visual_type=VisualType.TECHNICAL_DRAWING,
        width_px=500,
        height_px=500,
        parent_visual_id="visual-002",
        crop_region=region,
    )

    second = VisualAsset(
        visual_id="visual-002",
        source_reference=SourceReference(
            source_id="doc-001",
        ),
        visual_type=VisualType.TECHNICAL_DRAWING,
        width_px=500,
        height_px=500,
        parent_visual_id="visual-001",
        crop_region=region,
    )

    with pytest.raises(
        ValidationError,
        match="Cyclic visual parent relationship",
    ):
        Invention(
            invention_id="invention-001",
            sources=[source],
            visual_assets=[first, second],
        )


def test_invention_json_round_trip(
    source,
    elements,
    missing_information,
    visual_asset,
):
    invention = Invention(
        invention_id="invention-001",
        title="Example invention",
        sources=[source],
        elements=elements,
        visual_assets=[visual_asset],
        missing_information=[missing_information],
    )

    restored = Invention.model_validate_json(invention.model_dump_json())

    assert restored == invention
