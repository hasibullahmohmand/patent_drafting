"""Application-level errors for embedding persistence."""


class EmbeddingStorageError(Exception):
    """Base error for embedding persistence failures."""


class EmbeddingStorageValidationError(EmbeddingStorageError):
    """Invalid data at the embedding persistence boundary."""


class EmbeddingStorageConflictError(EmbeddingStorageError):
    """An existing immutable record conflicts with requested data."""


class EmbeddingStorageIntegrityError(EmbeddingStorageError):
    """Stored data violates an expected integrity invariant."""


class EmbeddingStorageDatabaseError(EmbeddingStorageError):
    """A database operation could not be completed."""


class EmbeddingStorageTransactionError(EmbeddingStorageError):
    """Invalid or failed embedding transaction operation."""
