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
from packages.domain.embedding_storage import (
    EmbeddingModelIdentity,
    EmbeddingRecord,
    RepresentationEmbedding,
    StoredEmbeddingModel,
    StoredEmbeddingRecord,
)
from packages.domain.enums import (
    BM25Method,
    ConflictType,
    DataQualityIssueType,
    DataQualitySeverity,
    EvidenceType,
    ImportStatus,
    InformationPriority,
    InformationStatus,
    LocalizationStatus,
    RelationType,
    RetrievalMethod,
    SearchRepresentationType,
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
from packages.domain.retrieval import (
    BM25Config,
    BM25IndexManifest,
    LexicalSearchHit,
    LexicalSearchResult,
    SearchQuery,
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
    "BM25Config",
    "BM25IndexManifest",
    "BM25Method",
    "BoundingBox",
    "ConflictType",
    "CorporateContextTerm",
    "CorporateDefinition",
    "CorporatePatentContext",
    "DomainModel",
    "EmbeddingModelIdentity",
    "EmbeddingRecord",
    "Evidence",
    "EvidenceType",
    "InformationPriority",
    "InformationStatus",
    "Invention",
    "LexicalSearchHit",
    "LexicalSearchResult",
    "LocalizationStatus",
    "MissingInformation",
    "RelationType",
    "RepresentationEmbedding",
    "RetrievalMethod",
    "SearchQuery",
    "SearchRepresentation",
    "SearchRepresentationType",
    "SourceDocument",
    "SourceReference",
    "SourceType",
    "StoredEmbeddingModel",
    "StoredEmbeddingRecord",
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
