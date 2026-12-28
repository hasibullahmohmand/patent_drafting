"""Deterministic search representations for corporate retrieval."""

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass

from packages.domain.corporate import (
    CorporateContextTerm,
    CorporateDefinition,
    CorporatePatentContext,
    SearchRepresentation,
)
from packages.domain.enums import (
    NormalizationStatus,
    SearchRepresentationType,
    SourceDatasetType,
)
from packages.ingestion.corporate_context import (
    CONTEXT_VERSION,
    CorporateKnowledgeService,
)
from packages.ingestion.data_quality import RULE_VERSION
from packages.ingestion.errors import SourceDataIntegrityError
from packages.ingestion.normalization import (
    NORMALIZATION_VERSION,
    normalize_search_key,
    normalize_text,
)
from packages.ingestion.ports import (
    CorporateKnowledgeRepository,
    SourceRepository,
    SourceUnitOfWorkFactory,
)

REPRESENTATION_VERSION = "1"

DEFAULT_REPRESENTATION_TYPE = (
    SearchRepresentationType.NAME_DEFINITION
)

SUPPORTED_REPRESENTATION_TYPES = (
    SearchRepresentationType.DEFINITION_ONLY,
    SearchRepresentationType.NAME_DEFINITION,
    SearchRepresentationType.CONTEXTUAL,
)


def calculate_representation_hash(
    *,
    representation_type: SearchRepresentationType,
    representation_version: str,
    search_text: str,
) -> str:
    """Calculate a deterministic representation fingerprint."""

    payload = {
        "representation_type": representation_type.value,
        "representation_version": representation_version,
        "search_text": search_text,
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


def prepare_context_terms(
    terms: Iterable[CorporateContextTerm],
) -> tuple[tuple[str, str], ...]:
    """Merge context terms by their normalized search keys."""

    labels_by_key: dict[str, set[str]] = {}

    for term in terms:
        if normalize_text(term.term) != term.term:
            raise SourceDataIntegrityError(
                "Context term is not normalized."
            )

        if normalize_search_key(term.term) != term.term_key:
            raise SourceDataIntegrityError(
                "Context term key mismatch."
            )

        labels_by_key.setdefault(
            term.term_key,
            set(),
        ).add(term.term)

    return tuple(
        (key, min(labels_by_key[key]))
        for key in sorted(labels_by_key)
    )


def build_search_text(
    *,
    definition: CorporateDefinition,
    context: CorporatePatentContext,
    context_terms: tuple[tuple[str, str], ...],
    representation_type: SearchRepresentationType,
) -> str:
    """Build search text using a versioned text format."""

    if representation_type == (
        SearchRepresentationType.DEFINITION_ONLY
    ):
        return definition.definition

    lines = [
        f"Unsur: {definition.element_name}",
        f"Tanım: {definition.definition}",
    ]

    if representation_type == (
        SearchRepresentationType.NAME_DEFINITION
    ):
        return "\n".join(lines)

    if representation_type != (
        SearchRepresentationType.CONTEXTUAL
    ):
        raise ValueError(
            "Unsupported representation type."
        )

    if context.patent_title is not None:
        lines.append(
            f"Patent başlığı: {context.patent_title}"
        )

    related_terms = [
        label
        for key, label in context_terms
        if key != definition.element_name_key
    ]

    if related_terms:
        lines.append(
            "Bağlam unsurları: "
            + ", ".join(related_terms)
        )

    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class SearchRepresentationBuildResult:
    """Result of search representation construction."""

    context_id: int

    representations: tuple[SearchRepresentation, ...]

    input_definition_count: int

    skipped_duplicate_count: int

    representation_version: str = REPRESENTATION_VERSION

    @property
    def representation_count(self) -> int:
        return len(self.representations)

    @property
    def indexed_definition_count(self) -> int:
        return (
            self.input_definition_count
            - self.skipped_duplicate_count
        )

    @property
    def counts_by_type(self) -> dict[str, int]:
        return {
            representation_type.value: sum(
                item.representation_type == representation_type
                for item in self.representations
            )
            for representation_type
            in SUPPORTED_REPRESENTATION_TYPES
        }

    @property
    def unique_hash_count(self) -> int:
        return len({
            item.representation_hash
            for item in self.representations
        })

    @property
    def max_character_count(self) -> int:
        return max(
            (
                item.character_count
                for item in self.representations
            ),
            default=0,
        )


class SearchRepresentationBuilder:
    """Construct deterministic corporate search representations."""

    def build(
        self,
        *,
        context: CorporatePatentContext,
        definitions: Iterable[CorporateDefinition],
        terms: Iterable[CorporateContextTerm],
    ) -> SearchRepresentationBuildResult:
        if context.id is None:
            raise SourceDataIntegrityError(
                "Corporate context must be persisted."
            )

        definition_rows = tuple(
            sorted(
                definitions,
                key=lambda item: (
                    item.source_row_id,
                    item.id or 0,
                ),
            )
        )

        term_rows = tuple(terms)

        self._validate_definitions(
            context,
            definition_rows,
        )

        self._validate_terms(
            context,
            definition_rows,
            term_rows,
        )

        context_terms = prepare_context_terms(
            term_rows
        )

        representations = []
        skipped_duplicates = 0

        for definition in definition_rows:
            if definition.is_duplicate:
                skipped_duplicates += 1
                continue

            for representation_type in (
                SUPPORTED_REPRESENTATION_TYPES
            ):
                representation = self._build_representation(
                    context=context,
                    definition=definition,
                    context_terms=context_terms,
                    representation_type=representation_type,
                )

                representations.append(representation)

        result = SearchRepresentationBuildResult(
            context_id=context.id,
            representations=tuple(representations),
            input_definition_count=len(definition_rows),
            skipped_duplicate_count=skipped_duplicates,
        )

        expected_count = (
            result.indexed_definition_count
            * len(SUPPORTED_REPRESENTATION_TYPES)
        )

        if result.representation_count != expected_count:
            raise SourceDataIntegrityError(
                "Unexpected search representation count."
            )

        return result

    @staticmethod
    def _validate_definitions(
        context: CorporatePatentContext,
        definitions: tuple[CorporateDefinition, ...],
    ) -> None:
        if not definitions:
            raise SourceDataIntegrityError(
                "Corporate context contains no definitions."
            )

        definition_ids = set()
        definitions_by_source = {}

        for definition in definitions:
            if definition.id is None:
                raise SourceDataIntegrityError(
                    "Corporate definition must be persisted."
                )

            if definition.context_id != context.id:
                raise SourceDataIntegrityError(
                    "Definition belongs to another context."
                )

            if definition.id in definition_ids:
                raise SourceDataIntegrityError(
                    "Duplicate corporate definition identity."
                )

            if definition.source_row_id in definitions_by_source:
                raise SourceDataIntegrityError(
                    "Duplicate source row identity."
                )

            if (
                definition.normalization_version
                != context.normalization_version
                or definition.quality_rule_version
                != context.quality_rule_version
                or definition.context_version
                != context.context_version
            ):
                raise SourceDataIntegrityError(
                    "Corporate processing version mismatch."
                )

            if (
                normalize_search_key(definition.element_name)
                != definition.element_name_key
            ):
                raise SourceDataIntegrityError(
                    "Definition element name key mismatch."
                )

            if (
                normalize_text(definition.definition)
                != definition.definition
                or normalize_text(definition.element_name)
                != definition.element_name
            ):
                raise SourceDataIntegrityError(
                    "Corporate definition is not normalized."
                )

            definition_ids.add(definition.id)

            definitions_by_source[
                definition.source_row_id
            ] = definition

        for definition in definitions:
            if not definition.is_duplicate:
                continue

            original = definitions_by_source.get(
                definition.duplicate_of_source_row_id
            )

            if original is None:
                raise SourceDataIntegrityError(
                    "Duplicate definition original is missing."
                )

            if original.is_duplicate:
                raise SourceDataIntegrityError(
                    "Duplicate definition chain detected."
                )

            if (
                original.content_hash
                != definition.content_hash
            ):
                raise SourceDataIntegrityError(
                    "Duplicate definition content mismatch."
                )

            copied_fields = (
                "element_name",
                "element_name_key",
                "definition",
                "reference",
                "position_text",
            )

            if any(
                getattr(original, field)
                != getattr(definition, field)
                for field in copied_fields
            ):
                raise SourceDataIntegrityError(
                    "Duplicate definition fields mismatch."
                )

    @staticmethod
    def _validate_terms(
        context: CorporatePatentContext,
        definitions: tuple[CorporateDefinition, ...],
        terms: tuple[CorporateContextTerm, ...],
    ) -> None:
        term_ids = set()
        term_identities = set()

        source_ids = {
            definition.source_row_id
            for definition in definitions
        }

        for term in terms:
            if term.id is None:
                raise SourceDataIntegrityError(
                    "Corporate context term must be persisted."
                )

            if term.context_id != context.id:
                raise SourceDataIntegrityError(
                    "Term belongs to another context."
                )

            if term.id in term_ids:
                raise SourceDataIntegrityError(
                    "Duplicate corporate term identity."
                )

            identity = (
                term.term_key,
                term.source_kind,
            )

            if identity in term_identities:
                raise SourceDataIntegrityError(
                    "Duplicate context term source identity."
                )

            if not set(term.source_row_ids).issubset(
                source_ids
            ):
                raise SourceDataIntegrityError(
                    "Context term contains foreign source rows."
                )

            term_ids.add(term.id)
            term_identities.add(identity)

    @staticmethod
    def _build_representation(
        *,
        context: CorporatePatentContext,
        definition: CorporateDefinition,
        context_terms: tuple[tuple[str, str], ...],
        representation_type: SearchRepresentationType,
    ) -> SearchRepresentation:
        if definition.id is None:
            raise SourceDataIntegrityError(
                "Definition identity is missing."
            )

        search_text = build_search_text(
            definition=definition,
            context=context,
            context_terms=context_terms,
            representation_type=representation_type,
        )

        representation_hash = (
            calculate_representation_hash(
                representation_type=representation_type,
                representation_version=REPRESENTATION_VERSION,
                search_text=search_text,
            )
        )

        return SearchRepresentation(
            definition_id=definition.id,
            representation_type=representation_type,
            representation_version=REPRESENTATION_VERSION,
            search_text=search_text,
            representation_hash=representation_hash,
        )


@dataclass(frozen=True, slots=True)
class SearchCorpusBuildResult:
    """Search representation build result for a source import."""

    source_import_id: int

    groups: tuple[SearchRepresentationBuildResult, ...]

    representation_version: str = REPRESENTATION_VERSION

    normalization_version: str = NORMALIZATION_VERSION

    quality_rule_version: str = RULE_VERSION

    context_version: str = CONTEXT_VERSION

    @property
    def context_count(self) -> int:
        return len(self.groups)

    @property
    def input_definition_count(self) -> int:
        return sum(
            group.input_definition_count
            for group in self.groups
        )

    @property
    def skipped_duplicate_count(self) -> int:
        return sum(
            group.skipped_duplicate_count
            for group in self.groups
        )

    @property
    def indexed_definition_count(self) -> int:
        return sum(
            group.indexed_definition_count
            for group in self.groups
        )

    @property
    def representation_count(self) -> int:
        return sum(
            group.representation_count
            for group in self.groups
        )

    @property
    def representations(
        self,
    ) -> tuple[SearchRepresentation, ...]:
        return tuple(
            representation
            for group in self.groups
            for representation in group.representations
        )

    @property
    def counts_by_type(self) -> dict[str, int]:
        counts = {
            kind.value: 0
            for kind in SUPPORTED_REPRESENTATION_TYPES
        }

        for group in self.groups:
            for kind, count in group.counts_by_type.items():
                counts[kind] += count

        return counts

    @property
    def unique_hash_count(self) -> int:
        return len({
            item.representation_hash
            for item in self.representations
        })

    @property
    def max_character_count(self) -> int:
        return max(
            (
                group.max_character_count
                for group in self.groups
            ),
            default=0,
        )


@dataclass(frozen=True, slots=True)
class SearchRepresentationPersistenceResult:
    """Result of building and optionally persisting a corpus."""

    build: SearchCorpusBuildResult

    inserted_count: int = 0

    persisted: bool = False

    def __post_init__(self) -> None:
        if not (
            0 <= self.inserted_count
            <= self.build.representation_count
        ):
            raise ValueError(
                "Invalid inserted representation count."
            )

        if not self.persisted and self.inserted_count != 0:
            raise ValueError(
                "Dry run cannot insert representations."
            )

    @property
    def existing_count(self) -> int | None:
        if not self.persisted:
            return None

        return (
            self.build.representation_count
            - self.inserted_count
        )


class SearchRepresentationService:
    """Build and persist versioned corporate search representations."""

    def __init__(
        self,
        unit_of_work_factory: SourceUnitOfWorkFactory,
    ) -> None:
        self._unit_of_work_factory = unit_of_work_factory
        self._builder = SearchRepresentationBuilder()

    def build_import(
        self,
        source_import_id: int,
        *,
        persist: bool = False,
    ) -> SearchRepresentationPersistenceResult:
        if source_import_id <= 0:
            raise ValueError(
                "Source import ID must be positive."
            )

        with self._unit_of_work_factory.snapshot() as uow:
            source_repository = uow.repository
            corporate_repository = uow.corporate_repository

            source = source_repository.get_import(
                source_import_id
            )

            if source is None:
                raise SourceDataIntegrityError(
                    "Source import does not exist."
                )

            if source.dataset_type != SourceDatasetType.PRIMARY:
                raise SourceDataIntegrityError(
                    "Only primary datasets can produce "
                    "corporate search representations."
                )

            build = self._build_corpus(
                corporate_repository,
                source_import_id,
            )

            self._verify_source_coverage(
                source_repository=source_repository,
                corporate_repository=corporate_repository,
                build=build,
            )

            CorporateKnowledgeService(self._unit_of_work_factory).verify_existing(
                source_repository=source_repository,
                corporate_repository=corporate_repository,
                import_id=source_import_id,
            )

            if not persist:
                return SearchRepresentationPersistenceResult(
                    build=build,
                )

            inserted_count = self._persist_corpus(
                corporate_repository,
                build,
            )

            self._verify_persisted_corpus(
                corporate_repository,
                build,
            )

            result = SearchRepresentationPersistenceResult(
                build=build,
                inserted_count=inserted_count,
                persisted=True,
            )

            uow.commit()

            return result

    def _build_corpus(
        self,
        repository: CorporateKnowledgeRepository,
        source_import_id: int,
    ) -> SearchCorpusBuildResult:
        contexts = repository.list_contexts(
            source_import_id,
            normalization_version=NORMALIZATION_VERSION,
            quality_rule_version=RULE_VERSION,
            context_version=CONTEXT_VERSION,
        )

        if not contexts:
            raise SourceDataIntegrityError(
                "Corporate knowledge base is missing."
            )

        groups = []
        context_ids = set()
        definition_ids = set()

        for context in sorted(
            contexts,
            key=lambda item: (
                item.source_file_name,
                item.id or 0,
            ),
        ):
            if context.id is None:
                raise SourceDataIntegrityError(
                    "Corporate context identity is missing."
                )

            if context.id in context_ids:
                raise SourceDataIntegrityError(
                    "Duplicate corporate context identity."
                )

            if context.source_import_id != source_import_id:
                raise SourceDataIntegrityError(
                    "Corporate context belongs to another import."
                )

            if (
                context.normalization_version
                != NORMALIZATION_VERSION
                or context.quality_rule_version
                != RULE_VERSION
                or context.context_version
                != CONTEXT_VERSION
            ):
                raise SourceDataIntegrityError(
                    "Corporate context version mismatch."
                )

            context_ids.add(context.id)

            definitions = repository.list_definitions(
                context.id
            )

            terms = repository.list_context_terms(
                context.id
            )

            for definition in definitions:
                if definition.id is None:
                    raise SourceDataIntegrityError(
                        "Corporate definition identity is missing."
                    )

                if definition.id in definition_ids:
                    raise SourceDataIntegrityError(
                        "Duplicate definition across contexts."
                    )

                definition_ids.add(definition.id)

            group = self._builder.build(
                context=context,
                definitions=definitions,
                terms=terms,
            )

            groups.append(group)

        result = SearchCorpusBuildResult(
            source_import_id=source_import_id,
            groups=tuple(groups),
        )

        if result.representation_count == 0:
            raise SourceDataIntegrityError(
                "Search representation corpus is empty."
            )

        expected_count = (
            result.indexed_definition_count
            * len(SUPPORTED_REPRESENTATION_TYPES)
        )

        if result.representation_count != expected_count:
            raise SourceDataIntegrityError(
                "Unexpected corpus representation count."
            )

        for count in result.counts_by_type.values():
            if count != result.indexed_definition_count:
                raise SourceDataIntegrityError(
                    "Incomplete representation type coverage."
                )

        identities = {
            item.identity
            for item in result.representations
        }

        if len(identities) != result.representation_count:
            raise SourceDataIntegrityError(
                "Duplicate search representation identity."
            )

        return result

    @staticmethod
    def _verify_source_coverage(
        *,
        source_repository: SourceRepository,
        corporate_repository: CorporateKnowledgeRepository,
        build: SearchCorpusBuildResult,
    ) -> None:
        expected = {}
        cursor = 0
        loaded_count = 0

        normalized_count = (
            source_repository.count_normalized_rows(
                build.source_import_id,
                normalization_version=build.normalization_version,
                quality_rule_version=build.quality_rule_version,
            )
        )

        raw_count = source_repository.count_rows(
            build.source_import_id
        )

        if raw_count == 0 or normalized_count != raw_count:
            raise SourceDataIntegrityError(
                "Source normalization is incomplete."
            )

        while True:
            page = source_repository.list_normalized_rows(
                build.source_import_id,
                normalization_version=build.normalization_version,
                quality_rule_version=build.quality_rule_version,
                after_id=cursor,
                limit=1000,
            )

            if not page:
                break

            for row in page:
                if row.id is None or row.id <= cursor:
                    raise SourceDataIntegrityError(
                        "Invalid normalized row pagination."
                    )

                cursor = row.id
                loaded_count += 1

                if row.dataset_type != SourceDatasetType.PRIMARY:
                    raise SourceDataIntegrityError(
                        "Unexpected normalized dataset type."
                    )

                if row.status != NormalizationStatus.ELIGIBLE:
                    continue

                if row.id in expected:
                    raise SourceDataIntegrityError(
                        "Duplicate normalized source identity."
                    )

                expected[row.id] = row

        if (
            loaded_count != normalized_count
            or source_repository.count_normalized_rows(
                build.source_import_id,
                normalization_version=build.normalization_version,
                quality_rule_version=build.quality_rule_version,
            ) != normalized_count
        ):
            raise SourceDataIntegrityError(
                "Normalized source count changed during build."
            )

        if len(expected) != build.input_definition_count:
            raise SourceDataIntegrityError(
                "Corporate definition coverage mismatch."
            )

        copied_fields = (
            "source_row_id",
            "reference",
            "element_name",
            "element_name_key",
            "definition",
            "position_text",
            "content_hash",
            "duplicate_of_source_row_id",
            "normalization_version",
            "quality_rule_version",
        )

        for group in build.groups:
            context = corporate_repository.get_context(
                group.context_id
            )

            if context is None:
                raise SourceDataIntegrityError(
                    "Corporate context disappeared during build."
                )

            definitions = corporate_repository.list_definitions(
                group.context_id
            )

            if len(definitions) != group.input_definition_count:
                raise SourceDataIntegrityError(
                    "Corporate definition count changed."
                )

            for definition in definitions:
                normalized = expected.pop(
                    definition.normalized_source_row_id,
                    None,
                )

                if normalized is None:
                    raise SourceDataIntegrityError(
                        "Unexpected corporate definition source."
                    )

                if (
                    normalized.source_file_name
                    != context.source_file_name
                ):
                    raise SourceDataIntegrityError(
                        "Corporate source file mismatch."
                    )

                if (
                    normalized.patent_title_key is not None
                    and normalized.patent_title_key
                    != context.patent_title_key
                ):
                    raise SourceDataIntegrityError(
                        "Corporate patent title mismatch."
                    )

                if any(
                    getattr(definition, field)
                    != getattr(normalized, field)
                    for field in copied_fields
                ):
                    raise SourceDataIntegrityError(
                        "Corporate definition content mismatch."
                    )

        if expected:
            raise SourceDataIntegrityError(
                "Eligible normalized definitions are missing "
                "from the corporate knowledge base."
            )

    @staticmethod
    def _persist_corpus(
        repository: CorporateKnowledgeRepository,
        build: SearchCorpusBuildResult,
    ) -> int:
        inserted_count = 0

        for group in build.groups:
            inserted = repository.insert_search_representations(
                group.context_id,
                group.representations,
            )

            if not 0 <= inserted <= group.representation_count:
                raise SourceDataIntegrityError(
                    "Invalid repository insertion count."
                )

            inserted_count += inserted

        return inserted_count

    @staticmethod
    def _verify_persisted_corpus(
        repository: CorporateKnowledgeRepository,
        build: SearchCorpusBuildResult,
    ) -> None:
        filters = {
            "representation_version": build.representation_version,
            "normalization_version": build.normalization_version,
            "quality_rule_version": build.quality_rule_version,
            "context_version": build.context_version,
        }

        expected_count = build.representation_count

        stored_count = repository.count_search_representations(
            build.source_import_id,
            **filters,
        )

        if stored_count != expected_count:
            raise SourceDataIntegrityError(
                "Persisted search representation count mismatch."
            )

        expected = {
            item.identity: item
            for item in build.representations
        }

        cursor = 0
        verified_count = 0

        while True:
            page = repository.list_search_representations(
                build.source_import_id,
                after_id=cursor,
                limit=1000,
                **filters,
            )

            if not page:
                break

            for stored in page:
                if stored.id is None or stored.id <= cursor:
                    raise SourceDataIntegrityError(
                        "Invalid search representation pagination."
                    )

                cursor = stored.id

                original = expected.pop(
                    stored.identity,
                    None,
                )

                if original is None:
                    raise SourceDataIntegrityError(
                        "Unexpected persisted representation."
                    )

                if (
                    stored.model_dump(exclude={"id"})
                    != original.model_dump(exclude={"id"})
                ):
                    raise SourceDataIntegrityError(
                        "Persisted search representation "
                        "content mismatch."
                    )

                verified_count += 1

        if expected or verified_count != expected_count:
            raise SourceDataIntegrityError(
                "Persisted search representation coverage mismatch."
            )

        for kind in SUPPORTED_REPRESENTATION_TYPES:
            count = repository.count_search_representations(
                build.source_import_id,
                representation_type=kind,
                **filters,
            )

            if count != build.counts_by_type[kind.value]:
                raise SourceDataIntegrityError(
                    "Persisted representation type count mismatch."
                )

        final_count = repository.count_search_representations(
            build.source_import_id,
            **filters,
        )

        if final_count != expected_count:
            raise SourceDataIntegrityError(
                "Persisted corpus count changed during verification."
            )
