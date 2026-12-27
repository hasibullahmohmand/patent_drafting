import pytest
from pydantic import ValidationError

from packages.domain.enums import (
    LocalizationStatus,
    RelationType,
    VisualType,
)
from packages.domain.sources import SourceReference
from packages.domain.visuals import (
    BoundingBox,
    VisualAsset,
    VisualEvidence,
    VisualRelationEvidence,
)


@pytest.fixture
def bounding_box() -> BoundingBox:
    return BoundingBox(
        x_min=0.2,
        y_min=0.3,
        x_max=0.6,
        y_max=0.7,
    )


@pytest.fixture
def visual_asset() -> VisualAsset:
    return VisualAsset(
        visual_id="visual-001",
        source_reference=SourceReference(
            source_id="doc-001",
            page_number=5,
            figure_number="2",
        ),
        visual_type=VisualType.TECHNICAL_DRAWING,
        width_px=1920,
        height_px=1080,
    )


def test_valid_bounding_box(bounding_box):
    assert bounding_box.x_min == 0.2
    assert bounding_box.y_max == 0.7


def test_bounding_box_dimensions(bounding_box):
    assert bounding_box.width == pytest.approx(0.4)
    assert bounding_box.height == pytest.approx(0.4)
    assert bounding_box.area == pytest.approx(0.16)


@pytest.mark.parametrize(
    "coordinates",
    [
        (-0.1, 0.2, 0.6, 0.7),
        (0.2, 0.3, 1.1, 0.7),
        (0.6, 0.3, 0.2, 0.7),
        (0.2, 0.7, 0.6, 0.3),
        (0.2, 0.3, 0.2, 0.7),
        (0.2, 0.3, 0.6, 0.3),
    ],
)
def test_invalid_bounding_box_coordinates(coordinates):
    with pytest.raises(ValidationError):
        BoundingBox(
            x_min=coordinates[0],
            y_min=coordinates[1],
            x_max=coordinates[2],
            y_max=coordinates[3],
        )


def test_full_image_bounding_box():
    box = BoundingBox(
        x_min=0.0,
        y_min=0.0,
        x_max=1.0,
        y_max=1.0,
    )

    assert box.area == 1.0


def test_valid_visual_asset(visual_asset):
    assert visual_asset.visual_id == "visual-001"
    assert visual_asset.width_px == 1920
    assert visual_asset.source_reference.page_number == 5


def test_invalid_image_dimensions():
    with pytest.raises(ValidationError):
        VisualAsset(
            visual_id="visual-001",
            source_reference=SourceReference(
                source_id="doc-001",
            ),
            visual_type=VisualType.TECHNICAL_DRAWING,
            width_px=0,
            height_px=1080,
        )


def test_valid_cropped_visual(visual_asset, bounding_box):
    cropped = VisualAsset(
        visual_id="visual-002",
        source_reference=visual_asset.source_reference,
        visual_type=visual_asset.visual_type,
        width_px=768,
        height_px=432,
        parent_visual_id=visual_asset.visual_id,
        crop_region=bounding_box,
    )

    assert cropped.parent_visual_id == "visual-001"
    assert cropped.crop_region == bounding_box


def test_crop_requires_parent():
    with pytest.raises(ValidationError):
        VisualAsset(
            visual_id="visual-002",
            source_reference=SourceReference(
                source_id="doc-001",
            ),
            visual_type=VisualType.TECHNICAL_DRAWING,
            width_px=500,
            height_px=500,
            crop_region=BoundingBox(
                x_min=0.1,
                y_min=0.1,
                x_max=0.5,
                y_max=0.5,
            ),
        )


def test_parent_requires_crop_region():
    with pytest.raises(ValidationError):
        VisualAsset(
            visual_id="visual-002",
            source_reference=SourceReference(
                source_id="doc-001",
            ),
            visual_type=VisualType.TECHNICAL_DRAWING,
            width_px=500,
            height_px=500,
            parent_visual_id="visual-001",
        )


def test_visual_cannot_be_its_own_parent(bounding_box):
    with pytest.raises(ValidationError):
        VisualAsset(
            visual_id="visual-001",
            source_reference=SourceReference(
                source_id="doc-001",
            ),
            visual_type=VisualType.TECHNICAL_DRAWING,
            width_px=500,
            height_px=500,
            parent_visual_id="visual-001",
            crop_region=bounding_box,
        )


def test_valid_visual_evidence(bounding_box):
    evidence = VisualEvidence(
        visual_evidence_id="ve-001",
        visual_id="visual-001",
        element_id="element-001",
        observed_reference_number="20",
        localization_status=LocalizationStatus.LOCALIZED,
        regions=[bounding_box],
        observation="Motor is visible.",
    )

    assert evidence.observed_reference_number == "20"
    assert len(evidence.regions) == 1


def test_multiple_candidate_regions(bounding_box):
    second_box = BoundingBox(
        x_min=0.7,
        y_min=0.2,
        x_max=0.9,
        y_max=0.4,
    )

    evidence = VisualEvidence(
        visual_evidence_id="ve-001",
        visual_id="visual-001",
        element_id="element-001",
        localization_status=LocalizationStatus.AMBIGUOUS,
        regions=[bounding_box, second_box],
        observation="Two possible regions were identified.",
    )

    assert len(evidence.regions) == 2


def test_localized_evidence_requires_region():
    with pytest.raises(ValidationError):
        VisualEvidence(
            visual_evidence_id="ve-001",
            visual_id="visual-001",
            element_id="element-001",
            localization_status=LocalizationStatus.LOCALIZED,
            observation="Motor is visible.",
        )


def test_ambiguous_evidence_without_region():
    evidence = VisualEvidence(
        visual_evidence_id="ve-001",
        visual_id="visual-001",
        element_id="element-001",
        localization_status=LocalizationStatus.AMBIGUOUS,
        observation="The element location is uncertain.",
    )

    assert evidence.regions == []


def test_not_localized_evidence():
    evidence = VisualEvidence(
        visual_evidence_id="ve-001",
        visual_id="visual-001",
        element_id="element-001",
        localization_status=LocalizationStatus.NOT_LOCALIZED,
        observation="The element could not be located.",
    )

    assert evidence.regions == []


def test_not_localized_evidence_rejects_regions(bounding_box):
    with pytest.raises(ValidationError):
        VisualEvidence(
            visual_evidence_id="ve-001",
            visual_id="visual-001",
            element_id="element-001",
            localization_status=LocalizationStatus.NOT_LOCALIZED,
            regions=[bounding_box],
            observation="The element could not be located.",
        )


def test_valid_visual_relation_evidence(bounding_box):
    evidence = VisualRelationEvidence(
        visual_relation_evidence_id="vre-001",
        visual_id="visual-001",
        source_element_id="element-001",
        target_element_id="element-002",
        relation_type=RelationType.CONNECTION,
        observation="The elements appear to be connected.",
        regions=[bounding_box],
    )

    assert evidence.relation_type is RelationType.CONNECTION
    assert len(evidence.regions) == 1


def test_visual_evidence_json_round_trip(bounding_box):
    evidence = VisualEvidence(
        visual_evidence_id="ve-001",
        visual_id="visual-001",
        element_id="element-001",
        localization_status=LocalizationStatus.LOCALIZED,
        regions=[bounding_box],
        observation="Motor is visible.",
    )

    restored = VisualEvidence.model_validate_json(evidence.model_dump_json())

    assert restored == evidence


def test_visual_evidence_cannot_set_verification_status():
    with pytest.raises(ValidationError):
        VisualEvidence(
            visual_evidence_id="ve-001",
            visual_id="visual-001",
            element_id="element-001",
            localization_status=LocalizationStatus.AMBIGUOUS,
            observation="The location is uncertain.",
            verification_status="verified",
        )
