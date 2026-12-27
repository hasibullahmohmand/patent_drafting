"""Shared domain models for the patent drafting system."""

from packages.domain.base import DomainModel, RawSourceModel
from packages.domain.corporate import (
    CorporateContextTerm,
    CorporateDefinition,
    CorporatePatentContext,
    SearchRepresentation,
)
from packages.domain.elements import (
    TechnicalElement,
    TechnicalFact,
    TechnicalRelation,
)
from packages.domain.enums import (
    ConflictType,
    DataQualityIssueType,
    DataQualitySeverity,
    EvidenceType,
    ImportStatus,
    InformationPriority,
    InformationStatus,
    LocalizationStatus,
    RelationType,
    SourceDatasetType,
    SourceType,
    VerificationStatus,
    VisualType,
)
from packages.domain.invention import (
    Invention,
    MissingInformation,
    TechnicalConflict,
)
from packages.domain.raw_sources import (
    DataQualityIssue,
    RawCell,
    SourceImport,
    SourceImportAttempt,
    SourceRow,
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
    "CorporateContextTerm",
    "CorporateDefinition",
    "CorporatePatentContext",
    "DomainModel",
    "Evidence",
    "EvidenceType",
    "InformationPriority",
    "InformationStatus",
    "Invention",
    "LocalizationStatus",
    "MissingInformation",
    "RelationType",
    "SearchRepresentation",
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
    "DataQualityIssue",
    "DataQualityIssueType",
    "DataQualitySeverity",
    "ImportStatus",
    "RawCell",
    "RawSourceModel",
    "SourceDatasetType",
    "SourceImport",
    "SourceImportAttempt",
    "SourceRow",
]
