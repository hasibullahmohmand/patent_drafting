
"""Persistence errors for corporate source ingestion."""


class SourceRepositoryError(RuntimeError):
    """Base error for source repository operations."""


class DuplicateSourceImportError(SourceRepositoryError):
    """A source with the same file hash already exists."""


class SourceDataIntegrityError(SourceRepositoryError):
    """Stored or incoming source data failed integrity checks."""


class ImportAttemptStateError(SourceRepositoryError):
    """An import attempt has an invalid state transition."""
