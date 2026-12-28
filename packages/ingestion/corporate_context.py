"""Deterministic corporate patent context construction."""

import hashlib
import json
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import TypeVar

from packages.domain.corporate import (
    CorporateContextTerm,
    CorporateDefinition,
    CorporatePatentContext,
)
from packages.domain.enums import (
    ContextTermSourceKind,
    SourceDatasetType,
)
from packages.domain.raw_sources import RawSourceModel
from packages.ingestion.data_quality import (
    RULE_VERSION,
    DataQualityAnalyzer,
)
from packages.ingestion.errors import SourceDataIntegrityError
from packages.ingestion.models import NormalizedSourceRow
from packages.ingestion.normalization import (
    NORMALIZATION_VERSION,
    SourceNormalizer,
    normalize_search_key,
    normalize_text,
)
from packages.ingestion.ports import (
    CorporateKnowledgeRepository,
    SourceRepository,
    SourceUnitOfWorkFactory,
)

CONTEXT_VERSION = "1"


class ContextBuildIssueType(StrEnum):
    MISSING_SOURCE_FILE_NAME = "missing_source_file_name"
    CONFLICTING_PATENT_TITLES = "conflicting_patent_titles"


@dataclass(frozen=True, slots=True)
class ContextBuildIssue:
    issue_type: ContextBuildIssueType
    source_row_ids: tuple[int, ...]
    source_file_name: str | None = None


@dataclass(frozen=True, slots=True)
class ContextTermCandidate:
    term: str
    term_key: str
    source_kind: ContextTermSourceKind
    source_row_ids: tuple[int, ...]

    def to_domain(
        self,
        context_id: int,
    ) -> CorporateContextTerm:
        return CorporateContextTerm(
            context_id=context_id,
            term=self.term,
            term_key=self.term_key,
            source_kind=self.source_kind,
            source_row_ids=self.source_row_ids,
        )


@dataclass(frozen=True, slots=True)
class CorporateContextGroup:
    context: CorporatePatentContext
    definition_rows: tuple[NormalizedSourceRow, ...]
    terms: tuple[ContextTermCandidate, ...]

    def build_definitions(
        self,
        context_id: int,
    ) -> tuple[CorporateDefinition, ...]:
        definitions = []

        for row in self.definition_rows:
            if (
                row.id is None
                or row.element_name is None
                or row.element_name_key is None
                or row.definition is None
                or row.content_hash is None
            ):
                raise SourceDataIntegrityError(
                    "Incomplete corporate definition source."
                )

            definitions.append(
                CorporateDefinition(
                    context_id=context_id,
                    source_row_id=row.source_row_id,
                    normalized_source_row_id=row.id,
                    reference=row.reference,
                    element_name=row.element_name,
                    element_name_key=row.element_name_key,
                    definition=row.definition,
                    position_text=row.position_text,
                    content_hash=row.content_hash,
                    normalization_version=(
                        row.normalization_version
                    ),
                    quality_rule_version=(
                        row.quality_rule_version
                    ),
                    context_version=CONTEXT_VERSION,
                    duplicate_of_source_row_id=(
                        row.duplicate_of_source_row_id
                    ),
                )
            )

        return tuple(definitions)

    def build_terms(
        self,
        context_id: int,
    ) -> tuple[CorporateContextTerm, ...]:
        return tuple(
            term.to_domain(context_id)
            for term in self.terms
        )


@dataclass(frozen=True, slots=True)
class CorporateContextBuildResult:
    source_import_id: int
    groups: tuple[CorporateContextGroup, ...]
    issues: tuple[ContextBuildIssue, ...]
    input_row_count: int
    skipped_row_count: int

    @property
    def context_count(self) -> int:
        return len(self.groups)

    @property
    def definition_count(self) -> int:
        return sum(
            len(group.definition_rows)
            for group in self.groups
        )

    @property
    def term_count(self) -> int:
        return sum(
            len(group.terms)
            for group in self.groups
        )

    @property
    def duplicate_count(self) -> int:
        return sum(
            row.is_duplicate
            for group in self.groups
            for row in group.definition_rows
        )

    @property
    def unresolved_row_count(self) -> int:
        return len({
            row_id
            for issue in self.issues
            for row_id in issue.source_row_ids
        })

    @property
    def issue_count(self) -> int:
        return len(self.issues)


def extract_context_terms(
    rows: tuple[NormalizedSourceRow, ...],
) -> tuple[ContextTermCandidate, ...]:
    """Extract source-backed co-occurrence terms."""

    evidence = defaultdict(set)
    labels = {}

    def add_term(
        value: str,
        source_kind: ContextTermSourceKind,
        source_row_id: int,
    ) -> None:
        term = normalize_text(value)
        term_key = normalize_search_key(term)

        if term is None or term_key is None:
            return

        identity = (term_key, source_kind)

        evidence[identity].add(source_row_id)

        if identity not in labels:
            labels[identity] = term
        else:
            labels[identity] = min(
                labels[identity],
                term,
            )

    for row in rows:
        if row.element_name is not None:
            add_term(
                row.element_name,
                ContextTermSourceKind.ELEMENT_NAME,
                row.source_row_id,
            )

        if row.context_elements_text is not None:
            for value in row.context_elements_text.split(","):
                add_term(
                    value,
                    ContextTermSourceKind.CONTEXT_LIST,
                    row.source_row_id,
                )

    return tuple(
        ContextTermCandidate(
            term=labels[identity],
            term_key=identity[0],
            source_kind=identity[1],
            source_row_ids=tuple(
                sorted(evidence[identity])
            ),
        )
        for identity in sorted(
            evidence,
            key=lambda item: (
                item[0],
                item[1].value,
            ),
        )
    )


def calculate_context_hash(
    *,
    source_import_id: int,
    source_file_name: str,
    patent_title: str | None,
    rows: tuple[NormalizedSourceRow, ...],
    terms: tuple[ContextTermCandidate, ...],
) -> str:
    """Fingerprint the complete source-scoped context."""

    payload = {
        "context_version": CONTEXT_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "quality_rule_version": RULE_VERSION,
        "source_import_id": source_import_id,
        "source_file_name": source_file_name,
        "patent_title": patent_title,
        "definitions": [
            row.model_dump(
                mode="json",
                exclude={"id"},
            )
            for row in sorted(
                rows,
                key=lambda item: item.source_row_id,
            )
        ],
        "terms": [
            {
                "term": term.term,
                "term_key": term.term_key,
                "source_kind": term.source_kind.value,
                "source_row_ids": term.source_row_ids,
            }
            for term in sorted(
                terms,
                key=lambda item: (
                    item.term_key,
                    item.source_kind.value,
                ),
            )
        ],
    }

    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


class CorporateContextBuilder:
    """Build corporate knowledge without database access."""

    def build(
        self,
        source_import_id: int,
        dataset_type: SourceDatasetType,
        rows: Iterable[NormalizedSourceRow],
    ) -> CorporateContextBuildResult:
        if source_import_id < 1:
            raise ValueError(
                "Source import ID must be positive."
            )

        if dataset_type != SourceDatasetType.PRIMARY:
            raise ValueError(
                "Corporate context requires a primary dataset."
            )

        ordered_rows = tuple(
            sorted(
                rows,
                key=lambda row: row.source_row_id,
            )
        )

        self._validate_rows(ordered_rows)

        grouped = defaultdict(list)
        issues = []
        skipped_count = 0

        for row in ordered_rows:
            if not row.is_eligible:
                skipped_count += 1
                continue

            if row.source_file_name is None:
                issues.append(
                    ContextBuildIssue(
                        issue_type=(
                            ContextBuildIssueType
                            .MISSING_SOURCE_FILE_NAME
                        ),
                        source_row_ids=(
                            row.source_row_id,
                        ),
                    )
                )

                continue

            grouped[row.source_file_name].append(row)

        groups = []

        for file_name in sorted(grouped):
            group_rows = tuple(grouped[file_name])

            title_keys = {
                row.patent_title_key
                for row in group_rows
                if row.patent_title_key is not None
            }

            if len(title_keys) > 1:
                issues.append(
                    ContextBuildIssue(
                        issue_type=(
                            ContextBuildIssueType
                            .CONFLICTING_PATENT_TITLES
                        ),
                        source_file_name=file_name,
                        source_row_ids=tuple(
                            row.source_row_id
                            for row in group_rows
                        ),
                    )
                )

                continue

            titles = sorted({
                row.patent_title
                for row in group_rows
                if row.patent_title is not None
            })

            patent_title = (
                titles[0] if titles else None
            )

            terms = extract_context_terms(group_rows)

            context_hash = calculate_context_hash(
                source_import_id=source_import_id,
                source_file_name=file_name,
                patent_title=patent_title,
                rows=group_rows,
                terms=terms,
            )

            context = CorporatePatentContext(
                source_import_id=source_import_id,
                source_file_name=file_name,
                patent_title=patent_title,
                patent_title_key=normalize_search_key(
                    patent_title
                ),
                normalization_version=(
                    NORMALIZATION_VERSION
                ),
                quality_rule_version=RULE_VERSION,
                context_version=CONTEXT_VERSION,
                context_hash=context_hash,
            )

            groups.append(
                CorporateContextGroup(
                    context=context,
                    definition_rows=group_rows,
                    terms=terms,
                )
            )

        result = CorporateContextBuildResult(
            source_import_id=source_import_id,
            groups=tuple(groups),
            issues=tuple(issues),
            input_row_count=len(ordered_rows),
            skipped_row_count=skipped_count,
        )

        accounted_rows = (
            result.definition_count
            + result.skipped_row_count
            + result.unresolved_row_count
        )

        if accounted_rows != result.input_row_count:
            raise SourceDataIntegrityError(
                "Corporate context row accounting mismatch."
            )

        return result

    @staticmethod
    def _validate_rows(
        rows: tuple[NormalizedSourceRow, ...],
    ) -> None:
        source_ids = set()
        normalized_ids = set()

        for row in rows:
            if row.id is None:
                raise SourceDataIntegrityError(
                    "Corporate context requires persisted "
                    "normalized rows."
                )

            if row.dataset_type != SourceDatasetType.PRIMARY:
                raise SourceDataIntegrityError(
                    "Unexpected dataset type."
                )

            if row.normalization_version != NORMALIZATION_VERSION:
                raise SourceDataIntegrityError(
                    "Unexpected normalization version."
                )

            if row.quality_rule_version != RULE_VERSION:
                raise SourceDataIntegrityError(
                    "Unexpected quality rule version."
                )

            if row.source_row_id in source_ids:
                raise SourceDataIntegrityError(
                    "Duplicate source row identity."
                )

            if row.id in normalized_ids:
                raise SourceDataIntegrityError(
                    "Duplicate normalized row identity."
                )

            source_ids.add(row.source_row_id)
            normalized_ids.add(row.id)

        rows_by_source_id = {
            row.source_row_id: row
            for row in rows
        }

        for row in rows:
            original_id = row.duplicate_of_source_row_id

            if original_id is None:
                continue

            original = rows_by_source_id.get(
                original_id
            )

            if original is None:
                raise SourceDataIntegrityError(
                    "Missing original duplicate source."
                )

            if original.is_duplicate:
                raise SourceDataIntegrityError(
                    "Duplicate must reference a canonical row."
                )

            if (
                original.source_file_name
                != row.source_file_name
                or original.content_hash != row.content_hash
                or original.status != row.status
            ):
                raise SourceDataIntegrityError(
                    "Inconsistent duplicate context."
                )


@dataclass(frozen=True, slots=True)
class CorporateKnowledgePersistenceResult:
    """Result of a corporate knowledge build operation."""

    build: CorporateContextBuildResult

    inserted_context_count: int = 0
    inserted_definition_count: int = 0
    inserted_term_count: int = 0

    persisted: bool = False

    def __post_init__(self) -> None:
        counts = (
            (
                self.inserted_context_count,
                self.build.context_count,
            ),
            (
                self.inserted_definition_count,
                self.build.definition_count,
            ),
            (
                self.inserted_term_count,
                self.build.term_count,
            ),
        )

        for inserted, total in counts:
            if not 0 <= inserted <= total:
                raise ValueError(
                    "Invalid corporate insertion count."
                )

        if not self.persisted and any(
            inserted for inserted, _ in counts
        ):
            raise ValueError(
                "Dry run cannot contain inserted records."
            )

        if self.persisted and self.build.issue_count:
            raise ValueError(
                "Cannot persist unresolved corporate context."
            )

    @property
    def existing_context_count(self) -> int | None:
        if not self.persisted:
            return None

        return (
            self.build.context_count
            - self.inserted_context_count
        )

    @property
    def existing_definition_count(self) -> int | None:
        if not self.persisted:
            return None

        return (
            self.build.definition_count
            - self.inserted_definition_count
        )

    @property
    def existing_term_count(self) -> int | None:
        if not self.persisted:
            return None

        return (
            self.build.term_count
            - self.inserted_term_count
        )


CorporateModel = TypeVar(
    "CorporateModel",
    bound=RawSourceModel,
)


class CorporateKnowledgeService:
    """Build and persist source-backed corporate knowledge."""

    def __init__(
        self,
        unit_of_work_factory: SourceUnitOfWorkFactory,
    ) -> None:
        self._factory = unit_of_work_factory
        self._builder = CorporateContextBuilder()
        self._quality_analyzer = DataQualityAnalyzer()
        self._normalizer = SourceNormalizer()

    def build_import(
        self,
        import_id: int,
        *,
        persist: bool = False,
    ) -> CorporateKnowledgePersistenceResult:
        if import_id < 1:
            raise ValueError(
                "Source import ID must be positive."
            )

        with self._factory() as uow:
            source_repo = uow.repository

            source = source_repo.get_import(import_id)

            if source is None:
                raise SourceDataIntegrityError(
                    "Source import does not exist."
                )

            if source.dataset_type != SourceDatasetType.PRIMARY:
                raise SourceDataIntegrityError(
                    "Corporate knowledge requires "
                    "a primary source import."
                )

            rows = self._load_normalized_rows(
                source_repo,
                import_id,
            )

            self._verify_normalized_sources(
                source_repo,
                import_id,
                rows,
            )

            build = self._builder.build(
                source_import_id=import_id,
                dataset_type=source.dataset_type,
                rows=rows,
            )

            if not persist:
                return CorporateKnowledgePersistenceResult(
                    build=build,
                )

            if build.issue_count:
                raise SourceDataIntegrityError(
                    "Corporate build contains unresolved "
                    "context issues. Run a dry run first."
                )

            corporate_repo = uow.corporate_repository

            result = self._persist_build(
                corporate_repo,
                build,
            )

            self._verify_persisted_build(
                corporate_repo,
                build,
            )

            uow.commit()

            return result

    def verify_existing(
        self,
        *,
        source_repository: SourceRepository,
        corporate_repository: CorporateKnowledgeRepository,
        import_id: int,
    ) -> None:
        """Reconstruct and verify the persisted knowledge in the caller's transaction."""
        rows = self._load_normalized_rows(source_repository, import_id)
        self._verify_normalized_sources(source_repository, import_id, rows)
        build = self._builder.build(
            source_import_id=import_id,
            dataset_type=SourceDatasetType.PRIMARY,
            rows=rows,
        )
        if build.issue_count:
            raise SourceDataIntegrityError("Corporate build contains unresolved context issues.")
        self._verify_persisted_build(corporate_repository, build)

    @staticmethod
    def _load_normalized_rows(
        repository: SourceRepository,
        import_id: int,
    ) -> tuple[NormalizedSourceRow, ...]:
        raw_count = repository.count_rows(import_id)

        normalized_count = (
            repository.count_normalized_rows(
                import_id,
                normalization_version=NORMALIZATION_VERSION,
                quality_rule_version=RULE_VERSION,
            )
        )

        if raw_count == 0:
            raise SourceDataIntegrityError(
                "Source import contains no rows."
            )

        if normalized_count != raw_count:
            raise SourceDataIntegrityError(
                "Source normalization is incomplete."
            )

        rows = []
        after_id = 0

        while True:
            batch = repository.list_normalized_rows(
                import_id,
                normalization_version=NORMALIZATION_VERSION,
                quality_rule_version=RULE_VERSION,
                after_id=after_id,
                limit=1000,
            )

            if not batch:
                break

            for row in batch:
                if row.id is None or row.id <= after_id:
                    raise SourceDataIntegrityError(
                        "Invalid normalized row pagination."
                    )

                rows.append(row)
                after_id = row.id

        final_count = (
            repository.count_normalized_rows(
                import_id,
                normalization_version=NORMALIZATION_VERSION,
                quality_rule_version=RULE_VERSION,
            )
        )

        if (
            len(rows) != normalized_count
            or final_count != normalized_count
            or repository.count_rows(import_id) != raw_count
        ):
            raise SourceDataIntegrityError(
                "Normalized source count changed "
                "during loading."
            )

        return tuple(rows)

    def _verify_normalized_sources(
        self,
        repository: SourceRepository,
        import_id: int,
        normalized_rows: tuple[NormalizedSourceRow, ...],
    ) -> None:
        raw_rows = []
        after_id = 0

        while True:
            batch = repository.list_rows(
                import_id,
                after_id=after_id,
                limit=1000,
            )

            if not batch:
                break

            for row in batch:
                if (
                    row.id is None
                    or row.id <= after_id
                    or row.import_id != import_id
                ):
                    raise SourceDataIntegrityError(
                        "Invalid raw source membership."
                    )

                raw_rows.append(row)
                after_id = row.id

        if len(raw_rows) != len(normalized_rows):
            raise SourceDataIntegrityError(
                "Raw and normalized source count mismatch."
            )

        quality = self._quality_analyzer.analyze(
            import_id,
            raw_rows,
        )

        stored_issues = repository.list_quality_issues(
            import_id,
            rule_version=RULE_VERSION,
        )

        self._assert_same_records(
            quality.issues,
            stored_issues,
            identity=lambda issue: (
                issue.source_row_id,
                issue.issue_type,
                issue.rule_version,
            ),
            label="Quality issues",
        )

        expected = self._normalizer.normalize(
            import_id=import_id,
            dataset_type=SourceDatasetType.PRIMARY,
            rows=raw_rows,
            quality_issues=quality.issues,
        )

        self._assert_same_records(
            expected.rows,
            normalized_rows,
            identity=lambda row: row.source_row_id,
            label="Normalized source rows",
        )

    @staticmethod
    def _persist_build(
        repository: CorporateKnowledgeRepository,
        build: CorporateContextBuildResult,
    ) -> CorporateKnowledgePersistenceResult:
        inserted_contexts = 0
        inserted_definitions = 0
        inserted_terms = 0

        for group in build.groups:
            context, created = repository.create_context(
                group.context
            )

            if context.id is None:
                raise SourceDataIntegrityError(
                    "Persisted context has no identity."
                )

            if created:
                inserted_contexts += 1

            definitions = group.build_definitions(
                context.id
            )

            terms = group.build_terms(
                context.id
            )

            definition_count = (
                repository.insert_definitions(
                    context.id,
                    definitions,
                )
            )

            term_count = (
                repository.insert_context_terms(
                    context.id,
                    terms,
                )
            )

            if not 0 <= definition_count <= len(definitions):
                raise SourceDataIntegrityError(
                    "Invalid definition insertion count."
                )

            if not 0 <= term_count <= len(terms):
                raise SourceDataIntegrityError(
                    "Invalid context term insertion count."
                )

            inserted_definitions += definition_count
            inserted_terms += term_count

        return CorporateKnowledgePersistenceResult(
            build=build,
            inserted_context_count=inserted_contexts,
            inserted_definition_count=inserted_definitions,
            inserted_term_count=inserted_terms,
            persisted=True,
        )

    @staticmethod
    def _assert_same_records(
        expected: tuple[CorporateModel, ...],
        actual: tuple[CorporateModel, ...],
        *,
        identity: Callable[[CorporateModel], Hashable],
        label: str,
    ) -> None:
        expected_map = {
            identity(record):
                record.model_dump(exclude={"id"})
            for record in expected
        }

        actual_map = {
            identity(record):
                record.model_dump(exclude={"id"})
            for record in actual
        }

        if (
            len(expected_map) != len(expected)
            or len(actual_map) != len(actual)
        ):
            raise SourceDataIntegrityError(
                f"{label}: duplicate record identity."
            )

        if expected_map != actual_map:
            raise SourceDataIntegrityError(
                f"{label}: persisted content mismatch."
            )

    def _verify_persisted_build(
        self,
        repository: CorporateKnowledgeRepository,
        build: CorporateContextBuildResult,
    ) -> None:
        stored_contexts = repository.list_contexts(
            build.source_import_id,
            normalization_version=NORMALIZATION_VERSION,
            quality_rule_version=RULE_VERSION,
            context_version=CONTEXT_VERSION,
        )

        expected_contexts = tuple(
            group.context
            for group in build.groups
        )

        self._assert_same_records(
            expected_contexts,
            stored_contexts,
            identity=lambda context: (
                context.source_file_name
            ),
            label="Corporate patent contexts",
        )

        contexts_by_file = {
            context.source_file_name: context
            for context in stored_contexts
        }

        for group in build.groups:
            stored_context = contexts_by_file[
                group.context.source_file_name
            ]

            if stored_context.id is None:
                raise SourceDataIntegrityError(
                    "Stored context has no identity."
                )

            expected_definitions = (
                group.build_definitions(
                    stored_context.id
                )
            )

            stored_definitions = (
                repository.list_definitions(
                    stored_context.id
                )
            )

            self._assert_same_records(
                expected_definitions,
                stored_definitions,
                identity=lambda definition: (
                    definition.normalized_source_row_id
                ),
                label="Corporate definitions",
            )

            expected_terms = group.build_terms(
                stored_context.id
            )

            stored_terms = repository.list_context_terms(
                stored_context.id
            )

            self._assert_same_records(
                expected_terms,
                stored_terms,
                identity=lambda term: (
                    term.term_key,
                    term.source_kind,
                ),
                label="Corporate context terms",
            )
