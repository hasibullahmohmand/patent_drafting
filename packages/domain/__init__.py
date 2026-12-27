"""Shared domain models for the patent drafting system."""

from packages.domain.base import DomainModel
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
    VerificationStatus,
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
    VisualRelationEvidence,
)

__all__ = [
    "BoundingBox",
    "ConflictType",
    "DomainModel",
    "Evidence",
    "EvidenceType",
    "InformationPriority",
    "InformationStatus",
    "Invention",
    "LocalizationStatus",
    "MissingInformation",
    "RelationType",
    "SourceDocument",
    "SourceReference",
    "SourceType",
    "TechnicalConflict",
    "TechnicalElement",
    "TechnicalFact",
    "TechnicalRelation",
    "VerificationStatus",
    "VisualAsset",
    "VisualEvidence",
    "VisualRelationEvidence",
    "VisualType",
]
