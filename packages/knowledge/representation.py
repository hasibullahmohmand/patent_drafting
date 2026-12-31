"""Universal Element Model & Qualified Technical Propositions (Package D / DEV-023)."""

from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, model_validator

from packages.domain.base import DomainModel
from packages.domain.enums import EvidenceType, RelationType
from packages.domain.sources import Evidence, NonEmptyString, SourceReference


class KnowledgeBasis(StrEnum):
    CASE_SPECIFIC = "case_specific"
    COMMON_GENERAL_KNOWLEDGE = "common_general_knowledge"


class EpistemicStatus(StrEnum):
    VERIFIED = "verified"
    EXTRACTED_UNVERIFIED = "extracted_unverified"
    UNKNOWN = "unknown"
    NEGATED = "negated"
    CONFLICTING = "conflicting"


class ExpertDecisionStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EDITED = "edited"


class FreshnessStatus(StrEnum):
    CURRENT = "current"
    STALE = "stale"


class TechnicalQuantity(DomainModel):
    value: float | str
    unit: str | None = None
    min_value: float | None = None
    max_value: float | None = None
    comparator: Literal["=", "<", "<=", ">", ">=", "range", "approx"] = "="


class TypedProperty(DomainModel):
    property_id: NonEmptyString
    name: NonEmptyString
    property_type: Literal[
        "structural",
        "geometric",
        "material",
        "dimension",
        "functional",
        "electrical",
        "thermal",
        "control",
        "other",
    ] = "other"
    value: NonEmptyString
    quantity: TechnicalQuantity | None = None
    condition: str | None = None
    alternative_embodiment: str | None = None
    basis: KnowledgeBasis = KnowledgeBasis.CASE_SPECIFIC
    status: EpistemicStatus = EpistemicStatus.EXTRACTED_UNVERIFIED
    expert_decision: ExpertDecisionStatus = ExpertDecisionStatus.PENDING
    freshness: FreshnessStatus = FreshnessStatus.CURRENT
    evidence: tuple[Evidence, ...] = ()


class CategoryProfile(DomainModel):
    profile_id: NonEmptyString
    category_name: NonEmptyString
    expected_property_names: tuple[NonEmptyString, ...] = ()
    allowed_relation_types: tuple[RelationType, ...] = ()


class ControlledVocabulary(DomainModel):
    """Controlled vocabulary with explicit extension support for new categories."""

    vocabulary_version: NonEmptyString = "1"
    categories: tuple[CategoryProfile, ...] = ()
    allow_controlled_extension: bool = True

    def has_category(self, category_name: str) -> bool:
        return any(c.category_name == category_name for c in self.categories)

    def resolve_or_extend(self, category_name: str) -> tuple["ControlledVocabulary", bool]:
        """Validate category against vocabulary or add a controlled extension."""
        cleaned = category_name.strip().lower()
        if not cleaned:
            raise ValueError("Category name cannot be blank.")
        if self.has_category(cleaned):
            return self, False
        if not self.allow_controlled_extension:
            raise ValueError(f"Unknown category '{cleaned}' not in controlled vocabulary.")
        new_profile = CategoryProfile(
            profile_id=f"cat-ext-{cleaned}",
            category_name=cleaned,
        )
        extended = ControlledVocabulary.model_validate(
            {
                "vocabulary_version": self.vocabulary_version,
                "categories": (*self.categories, new_profile),
                "allow_controlled_extension": self.allow_controlled_extension,
            }
        )
        return extended, True


DEFAULT_CONTROLLED_VOCABULARY = ControlledVocabulary(
    vocabulary_version="2",
    categories=(
        CategoryProfile(
            profile_id="cat-general",
            category_name="general_component",
            expected_property_names=("material", "function"),
            allowed_relation_types=tuple(RelationType),
        ),
        CategoryProfile(
            profile_id="cat-sensor",
            category_name="sensor",
            expected_property_names=(
                "measured_quantity",
                "operating_range",
                "mounting",
                "output_signal",
            ),
            allowed_relation_types=(
                RelationType.POSITIONAL,
                RelationType.CONNECTION,
                RelationType.FUNCTIONAL,
            ),
        ),
        CategoryProfile(
            profile_id="cat-housing",
            category_name="housing",
            expected_property_names=("geometry", "material", "position", "connections"),
            allowed_relation_types=(
                RelationType.STRUCTURAL,
                RelationType.POSITIONAL,
                RelationType.GEOMETRIC,
            ),
        ),
        CategoryProfile(
            profile_id="cat-mechanical",
            category_name="mechanical_element",
            expected_property_names=("geometry", "material", "position", "connections"),
            allowed_relation_types=(
                RelationType.STRUCTURAL,
                RelationType.POSITIONAL,
                RelationType.GEOMETRIC,
                RelationType.CONNECTION,
            ),
        ),
        CategoryProfile(
            profile_id="cat-controller",
            category_name="controller",
            expected_property_names=(
                "input_signal",
                "decision_logic",
                "controlled_element",
                "output_action",
            ),
            allowed_relation_types=(
                RelationType.CONNECTION,
                RelationType.FUNCTIONAL,
            ),
        ),
        CategoryProfile(
            profile_id="cat-software",
            category_name="software_component",
            expected_property_names=(
                "input_data",
                "processing_logic",
                "output_data",
                "operating_condition",
            ),
            allowed_relation_types=(
                RelationType.FUNCTIONAL,
                RelationType.CONNECTION,
            ),
        ),
        CategoryProfile(
            profile_id="cat-method-step",
            category_name="method_step",
            expected_property_names=("precondition", "action", "result"),
            allowed_relation_types=(
                RelationType.FUNCTIONAL,
                RelationType.OTHER,
            ),
        ),
    ),
)


class GroundedTechnicalStatement(DomainModel):
    """Source-grounded, independently verifiable technical statement (problem/effect/principle)."""

    statement_id: NonEmptyString
    kind: Literal[
        "technical_problem",
        "technical_effect",
        "operating_principle",
        "process_step",
        "alternative_embodiment",
        "technical_function",
    ]
    text: NonEmptyString
    related_element_id: str | None = None
    basis: KnowledgeBasis = KnowledgeBasis.CASE_SPECIFIC
    status: EpistemicStatus = EpistemicStatus.EXTRACTED_UNVERIFIED
    expert_decision: ExpertDecisionStatus = ExpertDecisionStatus.PENDING
    freshness: FreshnessStatus = FreshnessStatus.CURRENT
    evidence: tuple[Evidence, ...] = Field(min_length=1)


def make_expert_statement_evidence(*, expert_id: str, statement: str) -> Evidence:
    """Create explicit user-statement evidence for expert-authored technical additions."""
    if not expert_id.strip() or not statement.strip():
        raise ValueError("expert_id and statement are required for expert evidence.")
    return Evidence(
        source_reference=SourceReference(
            source_id=f"expert-statement:{expert_id.strip()}",
            original_location=f"expert:{expert_id.strip()}",
        ),
        evidence_type=EvidenceType.USER_STATEMENT,
        excerpt=statement.strip(),
    )


class UniversalElement(DomainModel):
    """Stable-ID technical element independent of document reference numbers or renames."""

    element_id: NonEmptyString
    canonical_name: NonEmptyString
    category: NonEmptyString = "general_component"
    reference_numbers: tuple[NonEmptyString, ...] = ()
    aliases: tuple[NonEmptyString, ...] = ()
    # Other forms this same part may take in the invention.
    alternatives: tuple[NonEmptyString, ...] = ()
    technical_function: str | None = None
    # The element this one is part of; a missing or removed parent leaves it at the top level.
    parent_element_id: NonEmptyString | None = None
    properties: tuple[TypedProperty, ...] = ()
    basis: KnowledgeBasis = KnowledgeBasis.CASE_SPECIFIC
    status: EpistemicStatus = EpistemicStatus.EXTRACTED_UNVERIFIED
    expert_decision: ExpertDecisionStatus = ExpertDecisionStatus.PENDING
    freshness: FreshnessStatus = FreshnessStatus.CURRENT
    evidence: tuple[Evidence, ...] = Field(min_length=1)


def clean_hierarchy(elements: tuple[UniversalElement, ...]) -> tuple[UniversalElement, ...]:
    """Drop parents that are unknown, the element itself, or that would close a loop."""
    parents = {e.element_id: e.parent_element_id for e in elements}

    def _reaches_root(element_id: str) -> bool:
        seen: set[str] = set()
        current: str | None = element_id
        while current is not None:
            if current in seen:
                return False
            seen.add(current)
            current = parents.get(current)
        return True

    out: list[UniversalElement] = []
    for element in elements:
        parent = element.parent_element_id
        if parent is not None and (parent not in parents or not _reaches_root(element.element_id)):
            parents[element.element_id] = None
            element = element.model_copy(update={"parent_element_id": None})
        out.append(element)
    return tuple(out)


class QualifiedProposition(DomainModel):
    """Structured technical proposition with independent epistemic, decision, and freshness axes."""

    proposition_id: NonEmptyString
    subject_element_id: NonEmptyString
    predicate: NonEmptyString
    object_value: NonEmptyString
    target_element_id: NonEmptyString | None = None
    relation_type: RelationType | None = None
    unit: str | None = None
    condition: str | None = None
    alternative_embodiment: str | None = None
    technical_context: str | None = None
    basis: KnowledgeBasis = KnowledgeBasis.CASE_SPECIFIC
    status: EpistemicStatus = EpistemicStatus.EXTRACTED_UNVERIFIED
    expert_decision: ExpertDecisionStatus = ExpertDecisionStatus.PENDING
    freshness: FreshnessStatus = FreshnessStatus.CURRENT
    evidence: tuple[Evidence, ...] = Field(min_length=1)


class TechnicalKnowledgeSnapshot(DomainModel):
    """Versioned, referentially validated invention technical knowledge snapshot."""

    project_key: NonEmptyString
    version_number: int = Field(ge=1)
    title: NonEmptyString
    technical_field: str | None = None
    # Plain account of the whole invention, approved with the analysis; claims are written with it.
    summary: str | None = None
    technical_problem: str | None = None
    technical_effect: str | None = None
    operating_principle: str | None = None
    process_steps: tuple[NonEmptyString, ...] = ()
    alternatives: tuple[NonEmptyString, ...] = ()
    grounded_statements: tuple[GroundedTechnicalStatement, ...] = ()
    elements: tuple[UniversalElement, ...] = ()
    propositions: tuple[QualifiedProposition, ...] = ()
    approved_by: str | None = None

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        element_ids = {el.element_id for el in self.elements}
        if len(element_ids) != len(self.elements):
            raise ValueError("Duplicate element_id in knowledge snapshot.")

        prop_ids = set()
        for prop in self.propositions:
            if prop.proposition_id in prop_ids:
                raise ValueError(f"Duplicate proposition_id: {prop.proposition_id}")
            prop_ids.add(prop.proposition_id)

            if prop.subject_element_id not in element_ids:
                raise ValueError(
                    f"Proposition references unknown subject element: {prop.subject_element_id}"
                )
            if prop.target_element_id is not None and prop.target_element_id not in element_ids:
                raise ValueError(
                    f"Proposition references unknown target element: {prop.target_element_id}"
                )
        return self


def check_element_claim_eligibility(element: UniversalElement) -> tuple[str, ...]:
    """Return all eligibility violations preventing an element from entering a claim.

    Requires ALL of: VERIFIED status, CASE_SPECIFIC basis, APPROVED/EDITED expert
    decision, CURRENT freshness, and non-empty source evidence.
    """
    errors: list[str] = []
    if element.status != EpistemicStatus.VERIFIED:
        errors.append(
            f"Element '{element.element_id}' has status '{element.status.value}', not verified."
        )
    if element.basis != KnowledgeBasis.CASE_SPECIFIC:
        errors.append(
            f"Element '{element.element_id}' has basis '{element.basis.value}' "
            "(common general knowledge cannot be claimed as a verified invention fact)."
        )
    if element.expert_decision not in (
        ExpertDecisionStatus.APPROVED,
        ExpertDecisionStatus.EDITED,
    ):
        errors.append(
            f"Element '{element.element_id}' has expert_decision "
            f"'{element.expert_decision.value}', not approved."
        )
    if element.freshness != FreshnessStatus.CURRENT:
        errors.append(
            f"Element '{element.element_id}' is '{element.freshness.value}', not current."
        )
    if not element.evidence:
        errors.append(f"Element '{element.element_id}' lacks source evidence.")
    return tuple(errors)


def check_proposition_claim_eligibility(prop: QualifiedProposition) -> tuple[str, ...]:
    """Return all eligibility violations preventing a proposition from entering a claim."""
    errors: list[str] = []
    if prop.status != EpistemicStatus.VERIFIED:
        errors.append(
            f"Proposition '{prop.proposition_id}' has status '{prop.status.value}', not verified."
        )
    if prop.basis != KnowledgeBasis.CASE_SPECIFIC:
        errors.append(
            f"Proposition '{prop.proposition_id}' has basis '{prop.basis.value}', "
            "not case_specific."
        )
    if prop.expert_decision not in (
        ExpertDecisionStatus.APPROVED,
        ExpertDecisionStatus.EDITED,
    ):
        errors.append(
            f"Proposition '{prop.proposition_id}' has expert_decision "
            f"'{prop.expert_decision.value}', not approved."
        )
    if prop.freshness != FreshnessStatus.CURRENT:
        errors.append(
            f"Proposition '{prop.proposition_id}' is '{prop.freshness.value}', not current."
        )
    if not prop.evidence:
        errors.append(f"Proposition '{prop.proposition_id}' lacks source evidence.")
    return tuple(errors)
