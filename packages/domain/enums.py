"""Shared enumerations for the patent drafting domain."""

from enum import StrEnum


class SourceType(StrEnum):
    """Type of source containing technical information."""

    DOCUMENT = "document"  # Buluş bildirim formu veya teknik doküman
    TECHNICAL_DRAWING = "technical_drawing"  # CAD çıktısı ve#ya teknik çizim
    IMAGE = "image"  # Buluşa ait fotoğraf
    USER_INPUT = "user_input"  # buluşçunun veridği cevap
    CORPORATE_RECORD = "corporate_record"  # TUSAŞ kurumsal patent veritabanı


class EvidenceType(StrEnum):
    """Method by which technical information was obtained."""

    EXPLICIT_TEXT = "explicit_text"
    VISUAL_OBSERVATION = "visual_observation"
    MODEL_INFERENCE = "model_inference"
    USER_STATEMENT = "user_statement"


class VerificationStatus(StrEnum):
    """Verification status of technical information."""

    UNVERIFIED = "unverified"
    VERIFIED = "verified"
    REJECTED = "rejected"


class RelationType(StrEnum):
    """Technical relationship between invention elements."""

    STRUCTURAL = "structural"
    GEOMETRIC = "geometric"
    POSITIONAL = "positional"
    CONNECTION = "connection"
    FUNCTIONAL = "functional"
    OTHER = "other"


class InformationPriority(StrEnum):
    """Importance of missing technical information."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class VisualType(StrEnum):
    """Type of visual asset used in invention analysis."""

    TECHNICAL_DRAWING = "technical_drawing"
    PHOTOGRAPH = "photograph"
    DIAGRAM = "diagram"
    OTHER = "other"


class LocalizationStatus(StrEnum):
    """Status of an element localization attempt."""

    LOCALIZED = "localized"
    AMBIGUOUS = "ambiguous"
    NOT_LOCALIZED = "not_localized"


class InformationStatus(StrEnum):
    """Resolution status of a missing information item."""

    OPEN = "open"
    ANSWERED = "answered"
    RESOLVED = "resolved"
    DISMISSED = "dismissed"


class ConflictType(StrEnum):
    """Type of inconsistency detected during invention analysis."""

    TEXT_CONTRADICTION = "text_contradiction"
    TEXT_VISUAL_MISMATCH = "text_visual_mismatch"
    REFERENCE_MISMATCH = "reference_mismatch"
    RELATION_MISMATCH = "relation_mismatch"
    TERMINOLOGY_MISMATCH = "terminology_mismatch"
    OTHER = "other"
