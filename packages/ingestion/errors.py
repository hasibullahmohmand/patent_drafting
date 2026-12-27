
"""Persistence errors for corporate source ingestion."""


class SourceRepositoryError(RuntimeError):
    """Base error for source repository operations."""


class DuplicateSourceImportError(SourceRepositoryError):
    """A source with the same file hash already exists."""


class SourceDataIntegrityError(SourceRepositoryError):
    """Stored or incoming source data failed integrity checks."""


class ImportAttemptStateError(SourceRepositoryError):
    """An import attempt has an invalid state transition."""

class DatasetImportError(RuntimeError):
    """Base error for dataset import orchestration."""


class ImportPreflightError(DatasetImportError):
    """Import failed before a valid file hash was established."""

    def __init__(self, error_code: str, message: str):
        super().__init__(message)
        self.error_code = error_code


class DatasetTypeMismatchError(DatasetImportError):
    """An existing file belongs to a different dataset type."""


class SourceFileChangedError(DatasetImportError):
    """Source file changed during import preparation."""


class ImportAuditError(DatasetImportError):
    """Import attempt could not be recorded or finalized."""

class SourceDatabaseError(SourceRepositoryError):
    """A database operation failed during source persistence."""