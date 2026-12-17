"""Shared domain models for the patent drafting system."""

from packages.domain.base import DomainModel
from packages.domain.enums import (
    EvidenceType,
    InformationPriority,
    RelationType,
    SourceType,
    VerificationStatus,
)
from packages.domain.sources import (
    Evidence,
    SourceDocument,
    SourceReference,
)

__all__ = [
    "DomainModel",
    "Evidence",
    "EvidenceType",
    "InformationPriority",
    "RelationType",
    "SourceDocument",
    "SourceReference",
    "SourceType",
    "VerificationStatus",
]
