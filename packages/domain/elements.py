"""Technical elements, facts and relationships of an invention."""

from pydantic import Field

from packages.domain.base import DomainModel
from packages.domain.enums import RelationType
from packages.domain.sources import Evidence, NonEmptyString


class TechnicalElement(DomainModel):
    """A technical component identified in an invention."""

    element_id: NonEmptyString = Field(
        description="Unique internal identifier of the element.",
    )

    name: NonEmptyString = Field(
        description="Technical name of the element.",
    )

    reference_number: NonEmptyString | None = Field(
        default=None,
        description="Reference number used in the current invention.",
    )

    aliases: list[NonEmptyString] = Field(
        default_factory=list,
        description="Alternative names for the same technical element.",
    )

    evidence: list[Evidence] = Field(
        min_length=1,
        description="Evidence supporting the identification of the element.",
    )


class TechnicalFact(DomainModel):
    """A technical statement extracted or inferred from invention sources."""

    fact_id: NonEmptyString = Field(
        description="Unique internal identifier of the technical fact.",
    )

    statement: NonEmptyString = Field(
        description="A single technical statement about the invention.",
    )

    element_ids: list[NonEmptyString] = Field(
        default_factory=list,
        description="Identifiers of elements associated with this fact.",
    )

    evidence: list[Evidence] = Field(
        min_length=1,
        description="Evidence supporting the technical statement.",
    )


class TechnicalRelation(DomainModel):
    """A technical relationship between two invention elements."""

    relation_id: NonEmptyString = Field(
        description="Unique internal identifier of the relationship.",
    )

    source_element_id: NonEmptyString = Field(
        description="Identifier of the element from which the relation starts.",
    )

    target_element_id: NonEmptyString = Field(
        description="Identifier of the element to which the relation points.",
    )

    relation_type: RelationType = Field(
        description="Category of the technical relationship.",
    )

    description: NonEmptyString = Field(
        description="Technical explanation of the relationship.",
    )

    evidence: list[Evidence] = Field(
        min_length=1,
        description="Evidence supporting the relationship.",
    )
