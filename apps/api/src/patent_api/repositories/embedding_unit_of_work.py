"""PostgreSQL transaction boundaries for embedding persistence."""

from types import TracebackType
from typing import Self

from psycopg import Connection, IsolationLevel
from psycopg import Error as PsycopgError
from psycopg.pq import TransactionStatus
from psycopg.rows import DictRow

from packages.rag.embedding_errors import (
    EmbeddingStorageDatabaseError,
    EmbeddingStorageTransactionError,
)
from packages.rag.embedding_ports import (
    EmbeddingModelRepository,
    EmbeddingRecordRepository,
    RepresentationEmbeddingRepository,
)
from patent_api.config import DatabaseSettings
from patent_api.db.connection import connect_database
from patent_api.repositories.embedding_model_repository import (
    PostgresEmbeddingModelRepository,
)
from patent_api.repositories.embedding_repository import (
    PostgresEmbeddingRecordRepository,
    PostgresRepresentationEmbeddingRepository,
)


class PostgresEmbeddingUnitOfWork:
    """Manage an independent READ COMMITTED embedding persistence transaction."""

    def __init__(self, settings: DatabaseSettings) -> None:
        self._settings = settings
        self._connection: Connection[DictRow] | None = None
        self._model_repository: PostgresEmbeddingModelRepository | None = None
        self._embedding_repository: PostgresEmbeddingRecordRepository | None = None
        self._binding_repository: (
            PostgresRepresentationEmbeddingRepository | None
        ) = None
        self._completed = False
        self._rollback_only = False

    def _is_connection_aborted(self, connection: Connection[DictRow]) -> bool:
        info = getattr(connection, "info", None)
        status = getattr(info, "transaction_status", None)
        return status == TransactionStatus.INERROR

    def _require_active_connection(self) -> Connection[DictRow]:
        if self._connection is None or self._completed:
            raise EmbeddingStorageTransactionError(
                "Embedding unit of work has no active transaction."
            )

        if getattr(self._connection, "closed", False):
            self._rollback_only = True
            raise EmbeddingStorageTransactionError(
                "Embedding database connection is closed."
            )

        if self._rollback_only:
            raise EmbeddingStorageTransactionError(
                "Embedding transaction is marked rollback-only."
            )

        if self._is_connection_aborted(self._connection):
            self._rollback_only = True
            raise EmbeddingStorageTransactionError(
                "Embedding transaction is in an aborted state."
            )

        return self._connection

    def _mark_rollback_only(self) -> None:
        self._rollback_only = True

    @property
    def model_repository(self) -> EmbeddingModelRepository:
        self._require_active_connection()
        if self._model_repository is None:
            raise EmbeddingStorageTransactionError(
                "Embedding unit of work has no active transaction."
            )
        return self._model_repository

    @property
    def embedding_repository(self) -> EmbeddingRecordRepository:
        self._require_active_connection()
        if self._embedding_repository is None:
            raise EmbeddingStorageTransactionError(
                "Embedding unit of work has no active transaction."
            )
        return self._embedding_repository

    @property
    def binding_repository(self) -> RepresentationEmbeddingRepository:
        self._require_active_connection()
        if self._binding_repository is None:
            raise EmbeddingStorageTransactionError(
                "Embedding unit of work has no active transaction."
            )
        return self._binding_repository

    def __enter__(self) -> Self:
        if self._connection is not None:
            raise EmbeddingStorageTransactionError(
                "Embedding unit of work is already active."
            )

        if self._completed:
            raise EmbeddingStorageTransactionError(
                "Completed embedding unit of work cannot be reused."
            )

        try:
            connection = connect_database(
                self._settings,
                autocommit=False,
            )
        except PsycopgError:
            raise EmbeddingStorageDatabaseError(
                "Embedding database connection failed."
            ) from None

        try:
            # ON CONFLICT DO NOTHING + verified read-back requires READ COMMITTED
            # so concurrent commits that caused a conflict are visible immediately.
            connection.isolation_level = IsolationLevel.READ_COMMITTED
            model_repository = PostgresEmbeddingModelRepository(
                connection,
                connection_guard=self._require_active_connection,
                on_critical_error=self._mark_rollback_only,
            )
            embedding_repository = PostgresEmbeddingRecordRepository(
                connection,
                connection_guard=self._require_active_connection,
                on_critical_error=self._mark_rollback_only,
            )
            binding_repository = PostgresRepresentationEmbeddingRepository(
                connection,
                connection_guard=self._require_active_connection,
                on_critical_error=self._mark_rollback_only,
            )
        except BaseException:
            self._model_repository = None
            self._embedding_repository = None
            self._binding_repository = None
            connection.close()
            raise

        self._connection = connection
        self._model_repository = model_repository
        self._embedding_repository = embedding_repository
        self._binding_repository = binding_repository
        self._rollback_only = False

        return self

    def commit(self) -> None:
        if self._connection is None or self._completed:
            raise EmbeddingStorageTransactionError(
                "No active embedding transaction to commit."
            )

        if getattr(self._connection, "closed", False):
            self._rollback_only = True
            raise EmbeddingStorageTransactionError(
                "Cannot commit a closed embedding transaction."
            )

        if self._rollback_only:
            raise EmbeddingStorageTransactionError(
                "Cannot commit a rollback-only embedding transaction."
            )

        if self._is_connection_aborted(self._connection):
            self._rollback_only = True
            raise EmbeddingStorageTransactionError(
                "Cannot commit an aborted embedding transaction."
            )

        try:
            self._connection.commit()
        except PsycopgError:
            self._rollback_only = True
            raise EmbeddingStorageDatabaseError(
                "Embedding transaction commit failed."
            ) from None

        self._completed = True

    def rollback(self) -> None:
        if self._connection is None or self._completed:
            raise EmbeddingStorageTransactionError(
                "No active embedding transaction to roll back."
            )

        self._rollback_only = True
        try:
            self._connection.rollback()
        except PsycopgError:
            raise EmbeddingStorageDatabaseError(
                "Embedding transaction rollback failed."
            ) from None
        finally:
            self._completed = True

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        connection = self._connection

        if connection is None:
            return

        rollback_error: PsycopgError | None = None
        close_error: PsycopgError | None = None

        try:
            if not self._completed:
                try:
                    connection.rollback()
                except PsycopgError as exc:
                    rollback_error = exc
        finally:
            try:
                connection.close()
            except PsycopgError as exc:
                close_error = exc
            finally:
                self._connection = None
                self._model_repository = None
                self._embedding_repository = None
                self._binding_repository = None
                self._rollback_only = False
                self._completed = True

        if isinstance(exc_value, PsycopgError):
            raise EmbeddingStorageDatabaseError(
                "Embedding database operation failed."
            ) from None

        if exc_value is None and rollback_error is not None:
            raise EmbeddingStorageDatabaseError(
                "Embedding transaction rollback failed."
            ) from None

        if exc_value is None and close_error is not None:
            raise EmbeddingStorageDatabaseError(
                "Embedding database connection close failed."
            ) from None


class PostgresEmbeddingUnitOfWorkFactory:
    """Create a new embedding unit of work for each transaction."""

    def __init__(self, settings: DatabaseSettings) -> None:
        self._settings = settings

    def __call__(self) -> PostgresEmbeddingUnitOfWork:
        return PostgresEmbeddingUnitOfWork(self._settings)
