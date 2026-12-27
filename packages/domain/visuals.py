"""Visual assets and evidence for multimodal invention analysis."""

from typing import Annotated, Self

from pydantic import Field, model_validator

from packages.domain.base import DomainModel
from packages.domain.enums import (
    LocalizationStatus,
    RelationType,
    VisualType,
)
from packages.domain.sources import (
    NonEmptyString,
    PositiveInteger,
    SourceReference,
)

NormalizedCoordinate = Annotated[float, Field(ge=0.0, le=1.0)]


class BoundingBox(DomainModel):
    """Normalized rectangular region within an image."""

    x_min: NormalizedCoordinate
    y_min: NormalizedCoordinate
    x_max: NormalizedCoordinate
    y_max: NormalizedCoordinate

    @model_validator(mode="after")
    def validate_coordinates(self) -> Self:
        """Ensure the region has positive width and height."""

        if self.x_max <= self.x_min:
            raise ValueError("x_max must be greater than x_min.")

        if self.y_max <= self.y_min:
            raise ValueError("y_max must be greater than y_min.")

        return self

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    @property
    def area(self) -> float:
        return self.width * self.height


class VisualAsset(DomainModel):
    """An image or technical drawing registered by the system."""

    visual_id: NonEmptyString = Field(
        description="Unique internal identifier of the visual asset.",
    )

    source_reference: SourceReference = Field(
        description="Original source location of the visual asset.",
    )

    visual_type: VisualType = Field(
        description="Type of image or technical drawing.",
    )

    width_px: PositiveInteger = Field(
        description="Image width in pixels.",
    )

    height_px: PositiveInteger = Field(
        description="Image height in pixels.",
    )

    parent_visual_id: NonEmptyString | None = Field(
        default=None,
        description="Parent visual identifier for a cropped image.",
    )

    crop_region: BoundingBox | None = Field(
        default=None,
        description="Crop region in the parent image coordinates.",
    )

    @model_validator(mode="after")
    def validate_crop_information(self) -> Self:
        """Require complete crop metadata for derived visuals."""

        if (self.parent_visual_id is None) != (self.crop_region is None):
            raise ValueError("parent_visual_id and crop_region must be provided together.")

        if self.parent_visual_id == self.visual_id:
            raise ValueError("A visual cannot be its own parent.")

        return self


class VisualEvidence(DomainModel):
    """Proposed visual localization of a technical element."""

    visual_evidence_id: NonEmptyString

    visual_id: NonEmptyString = Field(
        description="Identifier of the analyzed visual asset.",
    )

    element_id: NonEmptyString = Field(
        description="Identifier of the proposed matching element.",
    )

    observed_reference_number: NonEmptyString | None = Field(
        default=None,
        description="Reference label observed in the image, if visible.",
    )

    localization_status: LocalizationStatus

    regions: list[BoundingBox] = Field(
        default_factory=list,
        description="One or more candidate regions in the analyzed image.",
    )

    observation: NonEmptyString = Field(
        description="Description of the visible evidence or uncertainty.",
    )

    @model_validator(mode="after")
    def validate_localization(self) -> Self:
        """Ensure regions are consistent with localization status."""

        if self.localization_status == LocalizationStatus.LOCALIZED and not self.regions:
            raise ValueError("Localized evidence requires at least one region.")

        if self.localization_status == LocalizationStatus.NOT_LOCALIZED and self.regions:
            raise ValueError("Non-localized evidence cannot contain regions.")

        return self


class VisualRelationEvidence(DomainModel):
    """Proposed visual evidence of a relationship between elements."""

    visual_relation_evidence_id: NonEmptyString

    visual_id: NonEmptyString

    source_element_id: NonEmptyString

    target_element_id: NonEmptyString

    relation_type: RelationType

    observation: NonEmptyString = Field(
        description="Description of the visible technical relationship.",
    )

    regions: list[BoundingBox] = Field(
        default_factory=list,
        description="Image regions supporting the proposed relationship.",
    )
