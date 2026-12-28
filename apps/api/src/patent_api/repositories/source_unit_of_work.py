
"""PostgreSQL transaction boundaries for source ingestion."""

from types import TracebackType
from typing import Self

from psycopg import Connection, IsolationLevel
from psycopg import Error as PsycopgError
from psycopg.rows import DictRow

from packages.ingestion.errors import SourceDatabaseError
from packages.ingestion.ports import SourceRepository
from patent_api.config import DatabaseSettings
from patent_api.db.connection import connect_database
from patent_api.repositories.corporate_repository import (
    PostgresCorporateKnowledgeRepository,
)
from patent_api.repositories.source_repository import (
    PostgresSourceRepository,
)


class PostgresSourceUnitOfWork:
    """Manage an independent source persistence transaction."""

    def __init__(self, settings: DatabaseSettings, *, snapshot: bool = False):
        self._settings = settings
        self._snapshot = snapshot
        self._connection: Connection[DictRow] | None = None
        self._repository: PostgresSourceRepository | None = None
        self._corporate_repository: (
            PostgresCorporateKnowledgeRepository | None
        ) = None
        self._completed = False

    @property
    def repository(self) -> SourceRepository:
        if self._repository is None or self._completed:
            raise RuntimeError(
                "Unit of work has no active transaction."
            )

        return self._repository

    @property
    def corporate_repository(
        self,
    ) -> PostgresCorporateKnowledgeRepository:
        if (
            self._corporate_repository is None
            or self._completed
        ):
            raise RuntimeError(
                "Corporate repository is not active."
            )

        return self._corporate_repository

    def __enter__(self) -> Self:
        if self._connection is not None:
            raise RuntimeError(
                "Unit of work is already active."
            )

        if self._completed:
            raise RuntimeError(
                "Completed unit of work cannot be reused."
            )
        try:
            connection = connect_database(
                self._settings,
                autocommit=False,
            )
        except PsycopgError as exc:
            raise SourceDatabaseError(
                "Source database connection failed."
            ) from exc
        try:
            if self._snapshot:
                connection.isolation_level = IsolationLevel.REPEATABLE_READ
            repository = PostgresSourceRepository(connection)
            corporate_repository = (
                PostgresCorporateKnowledgeRepository(
                    connection
                )
            )
        except BaseException:
            self._repository = None
            self._corporate_repository = None
            connection.close()
            raise

        self._connection = connection
        self._repository = repository
        self._corporate_repository = corporate_repository

        return self

    def commit(self) -> None:
        if self._connection is None or self._completed:
            raise RuntimeError(
                "No active transaction to commit."
            )

        self._connection.commit()
        self._completed = True

    def rollback(self) -> None:
        if self._connection is None or self._completed:
            raise RuntimeError(
                "No active transaction to roll back."
            )

        self._connection.rollback()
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

        try:
            if not self._completed:
                connection.rollback()
        finally:
            try:
                connection.close()
            finally:
                self._connection = None
                self._repository = None
                self._corporate_repository = None
                self._completed = True

        if isinstance(exc_value, PsycopgError):
            raise SourceDatabaseError(
                "Source database operation failed."
            ) from exc_value


class PostgresSourceUnitOfWorkFactory:
    """Create a new unit of work for each transaction."""

    def __init__(self, settings: DatabaseSettings):
        self._settings = settings

    def __call__(self) -> PostgresSourceUnitOfWork:
        return PostgresSourceUnitOfWork(self._settings)

    def snapshot(self) -> PostgresSourceUnitOfWork:
        """Create a transaction with a stable PostgreSQL read snapshot."""
        return PostgresSourceUnitOfWork(self._settings, snapshot=True)
