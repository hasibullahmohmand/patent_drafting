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


class SourceDatasetType(StrEnum):
    """Role of a dataset in the corporate knowledge pipeline."""

    PRIMARY = "primary"
    AUXILIARY = "auxiliary"


class ImportStatus(StrEnum):
    """Execution status of a source import attempt."""

    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


class DataQualityIssueType(StrEnum):
    """Types of quality issues found in source data."""

    EMPTY_ROW = "empty_row"
    MISSING_ELEMENT_NAME = "missing_element_name"
    MISSING_REFERENCE = "missing_reference"
    MISSING_DEFINITION = "missing_definition"
    MISSING_PATENT_CONTEXT = "missing_patent_context"
    EXACT_DUPLICATE = "exact_duplicate"
    INCONSISTENT_CONTEXT = "inconsistent_context"
    UNVERIFIED_POSITION = "unverified_position"
    INCONSISTENT_SEMANTIC_SPLIT = "inconsistent_semantic_split"


class DataQualitySeverity(StrEnum):
    """Severity of a source data quality issue."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class NormalizationStatus(StrEnum):
    ELIGIBLE = "eligible"
    EXCLUDED = "excluded"
    AUXILIARY_ONLY = "auxiliary_only"


class NormalizationExclusionReason(StrEnum):
    EMPTY_ROW = "empty_row"
    MISSING_ELEMENT_NAME = "missing_element_name"
    MISSING_DEFINITION = "missing_definition"
    INVALID_FIELD_TYPE = "invalid_field_type"
    QUALITY_ERROR = "quality_error"


class ContextTermSourceKind(StrEnum):
    """Origin of a corporate context term."""

    ELEMENT_NAME = "element_name"
    CONTEXT_LIST = "context_list"


class SearchRepresentationType(StrEnum):
    """Supported corporate search representations."""

    DEFINITION_ONLY = "A"
    NAME_DEFINITION = "B"
    CONTEXTUAL = "C"


class RetrievalMethod(StrEnum):
    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"


class BM25Method(StrEnum):
    LUCENE = "lucene"
