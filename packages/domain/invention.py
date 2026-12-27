"""Integrated invention models and cross-reference validation."""

from collections.abc import Iterable
from typing import Self

from pydantic import Field, model_validator

from packages.domain.base import DomainModel
from packages.domain.elements import (
    TechnicalElement,
    TechnicalFact,
    TechnicalRelation,
)
from packages.domain.enums import (
    ConflictType,
    InformationPriority,
    InformationStatus,
)
from packages.domain.sources import (
    Evidence,
    NonEmptyString,
    SourceDocument,
)
from packages.domain.visuals import (
    VisualAsset,
    VisualEvidence,
    VisualRelationEvidence,
)


def _unique_ids(
    values: Iterable[str],
    entity_name: str,
) -> set[str]:
    """Collect identifiers and reject duplicates."""

    seen: set[str] = set()

    for value in values:
        if value in seen:
            raise ValueError(f"Duplicate {entity_name} identifier: {value}")

        seen.add(value)

    return seen


def _require_known_ids(
    values: Iterable[str],
    known_ids: set[str],
    entity_name: str,
) -> None:
    """Reject references to unknown entities."""

    unknown_ids = set(values) - known_ids

    if unknown_ids:
        raise ValueError(f"Unknown {entity_name} identifiers: {', '.join(sorted(unknown_ids))}")


class MissingInformation(DomainModel):
    """A technical information gap requiring clarification."""

    information_id: NonEmptyString

    description: NonEmptyString = Field(
        description="Description of the missing technical information.",
    )

    question: NonEmptyString = Field(
        description="Targeted question to clarify the missing information.",
    )

    reason: NonEmptyString = Field(
        description="Explanation of why the information is needed.",
    )

    priority: InformationPriority

    related_element_ids: list[NonEmptyString] = Field(
        default_factory=list,
    )

    evidence: list[Evidence] = Field(
        default_factory=list,
        description="Available evidence related to the information gap.",
    )

    status: InformationStatus = InformationStatus.OPEN

    answer: NonEmptyString | None = None

    @model_validator(mode="after")
    def validate_answer(self) -> Self:
        """Require an answer for answered or resolved information."""

        if (
            self.status
            in {
                InformationStatus.ANSWERED,
                InformationStatus.RESOLVED,
            }
            and self.answer is None
        ):
            raise ValueError("Answered or resolved information requires an answer.")

        return self


class TechnicalConflict(DomainModel):
    """A detected inconsistency between technical findings."""

    conflict_id: NonEmptyString

    conflict_type: ConflictType

    description: NonEmptyString = Field(
        description="Explanation of the detected inconsistency.",
    )

    related_element_ids: list[NonEmptyString] = Field(
        default_factory=list,
    )

    evidence: list[Evidence] = Field(
        min_length=2,
        description="Evidence associated with the conflicting findings.",
    )

    priority: InformationPriority

    resolution_question: NonEmptyString | None = Field(
        default=None,
        description="Question that may help resolve the conflict.",
    )


class Invention(DomainModel):
    """Integrated technical context of a single invention."""

    invention_id: NonEmptyString

    title: NonEmptyString | None = None

    technical_field: NonEmptyString | None = None

    technical_problem: TechnicalFact | None = None

    technical_solution: TechnicalFact | None = None

    sources: list[SourceDocument] = Field(
        default_factory=list,
    )

    elements: list[TechnicalElement] = Field(
        default_factory=list,
    )

    facts: list[TechnicalFact] = Field(
        default_factory=list,
    )

    relations: list[TechnicalRelation] = Field(
        default_factory=list,
    )

    visual_assets: list[VisualAsset] = Field(
        default_factory=list,
    )

    visual_evidence: list[VisualEvidence] = Field(
        default_factory=list,
    )

    visual_relation_evidence: list[VisualRelationEvidence] = Field(
        default_factory=list,
    )

    missing_information: list[MissingInformation] = Field(
        default_factory=list,
    )

    conflicts: list[TechnicalConflict] = Field(
        default_factory=list,
    )

    def _iter_facts(self) -> Iterable[TechnicalFact]:
        """Iterate over all technical statements."""

        if self.technical_problem is not None:
            yield self.technical_problem

        if self.technical_solution is not None:
            yield self.technical_solution

        yield from self.facts

    def _iter_evidence(self) -> Iterable[Evidence]:
        """Iterate over all source-backed evidence."""

        for element in self.elements:
            yield from element.evidence

        for fact in self._iter_facts():
            yield from fact.evidence

        for relation in self.relations:
            yield from relation.evidence

        for information in self.missing_information:
            yield from information.evidence

        for conflict in self.conflicts:
            yield from conflict.evidence

    @model_validator(mode="after")
    def validate_identifiers(self) -> Self:
        """Ensure entity identifiers are unique within each category."""

        _unique_ids(
            (source.source_id for source in self.sources),
            "source",
        )

        _unique_ids(
            (element.element_id for element in self.elements),
            "element",
        )

        _unique_ids(
            (fact.fact_id for fact in self._iter_facts()),
            "fact",
        )

        _unique_ids(
            (relation.relation_id for relation in self.relations),
            "relation",
        )

        _unique_ids(
            (visual.visual_id for visual in self.visual_assets),
            "visual",
        )

        _unique_ids(
            (item.visual_evidence_id for item in self.visual_evidence),
            "visual evidence",
        )

        _unique_ids(
            (item.visual_relation_evidence_id for item in self.visual_relation_evidence),
            "visual relation evidence",
        )

        _unique_ids(
            (item.information_id for item in self.missing_information),
            "missing information",
        )

        _unique_ids(
            (item.conflict_id for item in self.conflicts),
            "conflict",
        )

        return self

    @model_validator(mode="after")
    def validate_source_references(self) -> Self:
        """Ensure evidence references registered sources."""

        source_ids = {source.source_id for source in self.sources}

        _require_known_ids(
            (evidence.source_reference.source_id for evidence in self._iter_evidence()),
            source_ids,
            "source",
        )

        _require_known_ids(
            (visual.source_reference.source_id for visual in self.visual_assets),
            source_ids,
            "source",
        )

        return self

    @model_validator(mode="after")
    def validate_element_references(self) -> Self:
        """Ensure technical findings reference registered elements."""

        element_ids = {element.element_id for element in self.elements}

        for fact in self._iter_facts():
            _require_known_ids(
                fact.element_ids,
                element_ids,
                "element",
            )

        for relation in self.relations:
            _require_known_ids(
                [
                    relation.source_element_id,
                    relation.target_element_id,
                ],
                element_ids,
                "element",
            )

        for evidence in self.visual_evidence:
            _require_known_ids(
                [evidence.element_id],
                element_ids,
                "element",
            )

        for evidence in self.visual_relation_evidence:
            _require_known_ids(
                [
                    evidence.source_element_id,
                    evidence.target_element_id,
                ],
                element_ids,
                "element",
            )

        for information in self.missing_information:
            _require_known_ids(
                information.related_element_ids,
                element_ids,
                "element",
            )

        for conflict in self.conflicts:
            _require_known_ids(
                conflict.related_element_ids,
                element_ids,
                "element",
            )

        return self

    @model_validator(mode="after")
    def validate_visual_references(self) -> Self:
        """Ensure visual evidence references registered visuals."""

        visual_ids = {visual.visual_id for visual in self.visual_assets}

        _require_known_ids(
            (item.visual_id for item in self.visual_evidence),
            visual_ids,
            "visual",
        )

        _require_known_ids(
            (item.visual_id for item in self.visual_relation_evidence),
            visual_ids,
            "visual",
        )

        parents = {visual.visual_id: visual.parent_visual_id for visual in self.visual_assets}

        _require_known_ids(
            (parent_id for parent_id in parents.values() if parent_id is not None),
            visual_ids,
            "parent visual",
        )

        for visual_id in visual_ids:
            visited: set[str] = set()
            current_id: str | None = visual_id

            while current_id is not None:
                if current_id in visited:
                    raise ValueError(f"Cyclic visual parent relationship: {visual_id}")

                visited.add(current_id)
                current_id = parents[current_id]

        return self

    @property
    def open_information(self) -> list[MissingInformation]:
        """Return information gaps that still need evaluation."""

        return [
            item
            for item in self.missing_information
            if item.status
            in {
                InformationStatus.OPEN,
                InformationStatus.ANSWERED,
            }
        ]

    @property
    def has_critical_missing_information(self) -> bool:
        """Check whether critical information remains unresolved."""

        return any(item.priority == InformationPriority.CRITICAL for item in self.open_information)
