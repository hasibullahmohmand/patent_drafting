
"""Repository contracts for corporate source ingestion."""

from types import TracebackType
from typing import Protocol, Self
from uuid import UUID

from packages.domain.corporate import (
    CorporateContextTerm,
    CorporateDefinition,
    CorporatePatentContext,
    SearchRepresentation,
)
from packages.domain.enums import SearchRepresentationType
from packages.domain.raw_sources import (
    DataQualityIssue,
    SourceImport,
    SourceImportAttempt,
    SourceRow,
)
from packages.ingestion.models import NormalizedSourceRow


class SourceRepository(Protocol):
    """Persistence contract for original source datasets."""

    def find_import_by_hash(
        self,
        sha256: str,
    ) -> SourceImport | None:
        ...

    def get_import(
        self,
        import_id: int,
    ) -> SourceImport | None:
        ...

    def create_import(
        self,
        source: SourceImport,
    ) -> SourceImport:
        ...

    def insert_rows(
        self,
        rows: tuple[SourceRow, ...],
    ) -> int:
        ...

    def get_row(
        self,
        row_id: int,
    ) -> SourceRow | None:
        ...

    def list_rows(
        self,
        import_id: int,
        *,
        after_id: int = 0,
        limit: int = 1000,
    ) -> tuple[SourceRow, ...]:
        ...

    def count_rows(
        self,
        import_id: int,
    ) -> int:
        ...

    def create_attempt(
        self,
        attempt: SourceImportAttempt,
    ) -> SourceImportAttempt:
        ...

    def finish_attempt(
        self,
        attempt: SourceImportAttempt,
    ) -> SourceImportAttempt:
        ...

    def get_attempt(
        self,
        attempt_id: UUID,
    ) -> SourceImportAttempt | None:
        ...

    def insert_quality_issues(
        self,
        import_id: int,
        issues: tuple[DataQualityIssue, ...],
    ) -> int:
        """Persist quality issues and return newly inserted count."""
        ...
    def list_quality_issues(
        self,
        import_id: int,
        *,
        rule_version: str = "1",
    ) -> tuple[DataQualityIssue, ...]:
        """Return quality issues for a source import."""
        ...

    def insert_normalized_rows(
        self,
        import_id: int,
        rows: tuple[NormalizedSourceRow, ...],
    ) -> int:
        ...

    def list_normalized_rows(
        self,
        import_id: int,
        *,
        normalization_version: str = "1",
        quality_rule_version: str = "1",
        after_id: int = 0,
        limit: int = 1000,
    ) -> tuple[NormalizedSourceRow, ...]:
        ...

    def count_normalized_rows(
        self,
        import_id: int,
        *,
        normalization_version: str = "1",
        quality_rule_version: str = "1",
    ) -> int:
        ...


class CorporateKnowledgeRepository(Protocol):
    """Persistence contract for corporate knowledge."""

    def create_context(
        self,
        context: CorporatePatentContext,
    ) -> tuple[CorporatePatentContext, bool]:
        ...

    def get_context(
        self,
        context_id: int,
    ) -> CorporatePatentContext | None:
        ...

    def list_contexts(
        self,
        source_import_id: int,
        *,
        normalization_version: str = "1",
        quality_rule_version: str = "1",
        context_version: str = "1",
    ) -> tuple[CorporatePatentContext, ...]:
        ...

    def insert_definitions(
        self,
        context_id: int,
        definitions: tuple[CorporateDefinition, ...],
    ) -> int:
        ...

    def list_definitions(
        self,
        context_id: int,
    ) -> tuple[CorporateDefinition, ...]:
        ...

    def insert_context_terms(
        self,
        context_id: int,
        terms: tuple[CorporateContextTerm, ...],
    ) -> int:
        ...

    def list_context_terms(
        self,
        context_id: int,
    ) -> tuple[CorporateContextTerm, ...]:
        ...

    def insert_search_representations(
        self,
        context_id: int,
        representations: tuple[SearchRepresentation, ...],
    ) -> int:
        ...

    def get_search_representation(
        self,
        representation_id: int,
    ) -> SearchRepresentation | None:
        ...

    def list_search_representations(
        self,
        source_import_id: int,
        *,
        representation_type: SearchRepresentationType | None = None,
        representation_version: str = "1",
        normalization_version: str = "1",
        quality_rule_version: str = "1",
        context_version: str = "1",
        after_id: int = 0,
        limit: int = 1000,
    ) -> tuple[SearchRepresentation, ...]:
        ...

    def count_search_representations(
        self,
        source_import_id: int,
        *,
        representation_type: SearchRepresentationType | None = None,
        representation_version: str = "1",
        normalization_version: str = "1",
        quality_rule_version: str = "1",
        context_version: str = "1",
    ) -> int:
        ...


class SourceUnitOfWork(Protocol):
    """Transaction boundary for source persistence."""

    @property
    def repository(self) -> SourceRepository:
        ...

    @property
    def corporate_repository(
        self,
    ) -> CorporateKnowledgeRepository:
        ...

    def __enter__(self) -> Self:
        ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        ...

    def commit(self) -> None:
        ...

    def rollback(self) -> None:
        ...


class SourceUnitOfWorkFactory(Protocol):
    """Create an independent source transaction."""

    def __call__(self) -> SourceUnitOfWork:
        ...

    def snapshot(self) -> SourceUnitOfWork:
        """Create a transaction with a stable read snapshot."""
        ...
