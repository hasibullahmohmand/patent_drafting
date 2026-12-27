"""Integration tests for PostgreSQL corporate search representations."""

from pathlib import Path

import pytest
from openpyxl import Workbook
from patent_api.db.connection import connect_database
from patent_api.db.migrations import (
    discover_migrations,
    run_migrations,
)
from patent_api.repositories.corporate_repository import (
    PostgresCorporateKnowledgeRepository,
)
from patent_api.repositories.source_unit_of_work import (
    PostgresSourceUnitOfWorkFactory,
)

from packages.domain.enums import (
    SearchRepresentationType,
    SourceDatasetType,
)
from packages.ingestion.corporate_context import (
    CorporateKnowledgeService,
)
from packages.ingestion.data_quality import DataQualityService
from packages.ingestion.errors import SourceDataIntegrityError
from packages.ingestion.excel_parser import (
    AUXILIARY_HEADERS,
    PRIMARY_HEADERS,
)
from packages.ingestion.import_service import ImportService
from packages.ingestion.models import ImportRequest
from packages.ingestion.normalization import NormalizationService
from packages.rag.representations import (
    SearchRepresentationBuilder,
    SearchRepresentationService,
    calculate_representation_hash,
)


@pytest.fixture
def representation_environment(
    isolated_database_settings,
    tmp_path,
):
    settings = isolated_database_settings

    with connect_database(
        settings,
        autocommit=True,
    ) as connection:
        run_migrations(
            connection,
            discover_migrations(
                Path("deploy/migrations")
            ),
        )

    factory = PostgresSourceUnitOfWorkFactory(settings)

    workbook = Workbook()
    sheet = workbook.active

    sheet.append(list(PRIMARY_HEADERS))

    sensor = [
        "10",
        "Sensör",
        "Sıcaklığı ölçen sensör.",
        "Gövde",
        "Bir ölçüm sistemi",
        "P0001.xlsx",
        "Sensör, Gövde",
    ]

    sheet.append(sensor)
    sheet.append(sensor)

    sheet.append([
        "20",
        "Gövde",
        "Unsurları taşıyan gövde.",
        None,
        "Bir ölçüm sistemi",
        "P0001.xlsx",
        "Sensör, Gövde",
    ])

    sheet.append([
        "30",
        "İşlemci",
        "Verileri işleyen işlemci.",
        None,
        "Bir kontrol sistemi",
        "P0002.xlsx",
        "İşlemci, Bağlayıcı",
    ])

    sheet.append([
        "40",
        "Bağlayıcı",
        None,
        None,
        "Bir kontrol sistemi",
        "P0002.xlsx",
        "İşlemci, Bağlayıcı",
    ])

    path = tmp_path / "primary.xlsx"

    workbook.save(path)
    workbook.close()

    imported = ImportService(factory).import_file(
        ImportRequest(
            file_path=path,
            dataset_type=SourceDatasetType.PRIMARY,
        )
    )

    assert imported.succeeded
    assert imported.source is not None
    assert imported.source.id is not None

    import_id = imported.source.id

    DataQualityService(factory).analyze_import(
        import_id,
        persist=True,
    )

    NormalizationService(factory).normalize_import(
        import_id,
        persist=True,
    )

    CorporateKnowledgeService(factory).build_import(
        import_id,
        persist=True,
    )

    return factory, import_id


def representation_count(factory, import_id):
    with factory() as uow:
        return (
            uow.corporate_repository
            .count_search_representations(import_id)
        )


def first_group(repository, import_id):
    context = repository.list_contexts(import_id)[0]

    result = SearchRepresentationBuilder().build(
        context=context,
        definitions=repository.list_definitions(
            context.id
        ),
        terms=repository.list_context_terms(
            context.id
        ),
    )

    return context, result


def test_service_dry_run(representation_environment):
    factory, import_id = representation_environment

    result = SearchRepresentationService(
        factory
    ).build_import(import_id)

    assert not result.persisted
    assert result.inserted_count == 0

    assert result.build.context_count == 2
    assert result.build.input_definition_count == 4
    assert result.build.skipped_duplicate_count == 1
    assert result.build.indexed_definition_count == 3
    assert result.build.representation_count == 9

    assert representation_count(
        factory,
        import_id,
    ) == 0


def test_service_persists_complete_corpus(
    representation_environment,
):
    factory, import_id = representation_environment

    result = SearchRepresentationService(
        factory
    ).build_import(
        import_id,
        persist=True,
    )

    assert result.persisted
    assert result.inserted_count == 9
    assert result.existing_count == 0

    assert representation_count(
        factory,
        import_id,
    ) == 9


def test_service_is_idempotent(
    representation_environment,
):
    factory, import_id = representation_environment

    service = SearchRepresentationService(factory)

    first = service.build_import(
        import_id,
        persist=True,
    )

    second = service.build_import(
        import_id,
        persist=True,
    )

    assert first.build == second.build
    assert first.inserted_count == 9
    assert second.inserted_count == 0
    assert second.existing_count == 9


def test_service_dry_run_is_deterministic(
    representation_environment,
):
    factory, import_id = representation_environment

    service = SearchRepresentationService(factory)

    assert service.build_import(import_id) == (
        service.build_import(import_id)
    )


def test_dry_run_matches_persisted_build(
    representation_environment,
):
    factory, import_id = representation_environment

    service = SearchRepresentationService(factory)

    preview = service.build_import(import_id)

    persisted = service.build_import(
        import_id,
        persist=True,
    )

    assert preview.build == persisted.build


def test_unknown_import_rejected(
    representation_environment,
):
    factory, _ = representation_environment

    with pytest.raises(SourceDataIntegrityError):
        SearchRepresentationService(
            factory
        ).build_import(999999)


@pytest.mark.parametrize("import_id", [0, -1])
def test_invalid_import_id_rejected(
    representation_environment,
    import_id,
):
    factory, _ = representation_environment

    with pytest.raises(ValueError):
        SearchRepresentationService(
            factory
        ).build_import(import_id)


def test_repository_roundtrip(
    representation_environment,
):
    factory, import_id = representation_environment

    result = SearchRepresentationService(
        factory
    ).build_import(
        import_id,
        persist=True,
    )

    with factory() as uow:
        repository = uow.corporate_repository

        stored = repository.list_search_representations(
            import_id
        )

        assert len(stored) == 9

        expected = {
            item.identity: item.model_dump(exclude={"id"})
            for item in result.build.representations
        }

        actual = {
            item.identity: item.model_dump(exclude={"id"})
            for item in stored
        }

        assert actual == expected

        for item in stored:
            assert item.id is not None

            assert repository.get_search_representation(
                item.id
            ) == item


@pytest.mark.parametrize(
    "kind",
    list(SearchRepresentationType),
)
def test_representation_type_filter(
    representation_environment,
    kind,
):
    factory, import_id = representation_environment

    SearchRepresentationService(factory).build_import(
        import_id,
        persist=True,
    )

    with factory() as uow:
        repository = uow.corporate_repository

        rows = repository.list_search_representations(
            import_id,
            representation_type=kind,
        )

        count = repository.count_search_representations(
            import_id,
            representation_type=kind,
        )

        assert len(rows) == count == 3

        assert all(
            item.representation_type == kind
            for item in rows
        )


def test_repository_pagination(
    representation_environment,
):
    factory, import_id = representation_environment

    SearchRepresentationService(factory).build_import(
        import_id,
        persist=True,
    )

    with factory() as uow:
        repository = uow.corporate_repository

        expected = repository.list_search_representations(
            import_id
        )

        collected = []
        cursor = 0

        while True:
            page = repository.list_search_representations(
                import_id,
                after_id=cursor,
                limit=2,
            )

            if not page:
                break

            for item in page:
                assert item.id is not None
                assert item.id > cursor

                cursor = item.id
                collected.append(item)

        assert tuple(collected) == expected


def test_repository_version_filter(
    representation_environment,
):
    factory, import_id = representation_environment

    SearchRepresentationService(factory).build_import(
        import_id,
        persist=True,
    )

    with factory() as uow:
        repository = uow.corporate_repository

        assert repository.list_search_representations(
            import_id,
            representation_version="2",
        ) == ()

        assert repository.count_search_representations(
            import_id,
            representation_version="2",
        ) == 0


@pytest.mark.parametrize(
    "updates",
    [
        {"id": 999},
        {"definition_id": 999999},
        {"representation_version": "2"},
        {"representation_hash": "f" * 64},
    ],
)
def test_repository_rejects_invalid_representation(
    representation_environment,
    updates,
):
    factory, import_id = representation_environment

    with factory() as uow:
        repository = uow.corporate_repository

        context, result = first_group(
            repository,
            import_id,
        )

        invalid = result.representations[0].model_copy(
            update=updates,
        )

        with pytest.raises(SourceDataIntegrityError):
            repository.insert_search_representations(
                context.id,
                (invalid,),
            )


def test_repository_rejects_modified_text_with_valid_hash(
    representation_environment,
):
    factory, import_id = representation_environment

    with factory() as uow:
        repository = uow.corporate_repository

        context, result = first_group(
            repository,
            import_id,
        )

        original = result.representations[0]

        changed_text = "Kaynakta bulunmayan teknik tanım."

        changed_hash = calculate_representation_hash(
            representation_type=original.representation_type,
            representation_version=original.representation_version,
            search_text=changed_text,
        )

        modified = original.model_copy(
            update={
                "search_text": changed_text,
                "representation_hash": changed_hash,
            },
        )

        with pytest.raises(SourceDataIntegrityError):
            repository.insert_search_representations(
                context.id,
                (modified,),
            )


def test_repository_rejects_duplicate_definition(
    representation_environment,
):
    factory, import_id = representation_environment

    with factory() as uow:
        repository = uow.corporate_repository

        context, result = first_group(
            repository,
            import_id,
        )

        definitions = repository.list_definitions(
            context.id
        )

        duplicate = next(
            item
            for item in definitions
            if item.is_duplicate
        )

        representation = result.representations[0]

        invalid = representation.model_copy(
            update={"definition_id": duplicate.id},
        )

        with pytest.raises(SourceDataIntegrityError):
            repository.insert_search_representations(
                context.id,
                (invalid,),
            )


def test_repository_rejects_foreign_context(
    representation_environment,
):
    factory, import_id = representation_environment

    with factory() as uow:
        repository = uow.corporate_repository

        contexts = repository.list_contexts(import_id)

        _, result = first_group(
            repository,
            import_id,
        )

        with pytest.raises(SourceDataIntegrityError):
            repository.insert_search_representations(
                contexts[1].id,
                result.representations,
            )


def test_repository_rejects_repeated_input_identity(
    representation_environment,
):
    factory, import_id = representation_environment

    with factory() as uow:
        repository = uow.corporate_repository

        context, result = first_group(
            repository,
            import_id,
        )

        representation = result.representations[0]

        with pytest.raises(SourceDataIntegrityError):
            repository.insert_search_representations(
                context.id,
                (representation, representation),
            )


def test_service_rolls_back_after_insert_failure(
    representation_environment,
    monkeypatch,
):
    factory, import_id = representation_environment

    original = (
        PostgresCorporateKnowledgeRepository
        .insert_search_representations
    )

    calls = 0

    def failing_insert(self, context_id, representations):
        nonlocal calls

        calls += 1

        if calls == 2:
            raise RuntimeError("Simulated insert failure")

        return original(
            self,
            context_id,
            representations,
        )

    monkeypatch.setattr(
        PostgresCorporateKnowledgeRepository,
        "insert_search_representations",
        failing_insert,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated insert failure",
    ):
        SearchRepresentationService(factory).build_import(
            import_id,
            persist=True,
        )

    assert calls == 2

    assert representation_count(
        factory,
        import_id,
    ) == 0


def test_service_rolls_back_after_readback_failure(
    representation_environment,
    monkeypatch,
):
    factory, import_id = representation_environment

    def missing_rows(self, *args, **kwargs):
        return ()

    monkeypatch.setattr(
        PostgresCorporateKnowledgeRepository,
        "list_search_representations",
        missing_rows,
    )

    with pytest.raises(SourceDataIntegrityError):
        SearchRepresentationService(factory).build_import(
            import_id,
            persist=True,
        )

    assert representation_count(
        factory,
        import_id,
    ) == 0


def test_service_detects_modified_readback_content(
    representation_environment,
    monkeypatch,
):
    factory, import_id = representation_environment

    original = (
        PostgresCorporateKnowledgeRepository
        .list_search_representations
    )

    def modified_rows(self, *args, **kwargs):
        rows = original(self, *args, **kwargs)

        if not rows:
            return rows

        first = rows[0].model_copy(
            update={"search_text": "Değiştirilmiş metin."},
        )

        return (first, *rows[1:])

    monkeypatch.setattr(
        PostgresCorporateKnowledgeRepository,
        "list_search_representations",
        modified_rows,
    )

    with pytest.raises(SourceDataIntegrityError):
        SearchRepresentationService(factory).build_import(
            import_id,
            persist=True,
        )

    assert representation_count(
        factory,
        import_id,
    ) == 0


def test_service_rejects_missing_corporate_definition(
    representation_environment,
    monkeypatch,
):
    factory, import_id = representation_environment

    original = (
        PostgresCorporateKnowledgeRepository
        .list_definitions
    )

    def incomplete_definitions(self, context_id):
        rows = original(self, context_id)

        return tuple(
            item
            for item in rows
            if not item.is_duplicate
        )

    monkeypatch.setattr(
        PostgresCorporateKnowledgeRepository,
        "list_definitions",
        incomplete_definitions,
    )

    with pytest.raises(SourceDataIntegrityError):
        SearchRepresentationService(factory).build_import(
            import_id,
            persist=True,
        )

    assert representation_count(
        factory,
        import_id,
    ) == 0


def test_service_rejects_modified_corporate_definition(
    representation_environment,
    monkeypatch,
):
    factory, import_id = representation_environment

    original = (
        PostgresCorporateKnowledgeRepository
        .list_definitions
    )

    def modified_definitions(self, context_id):
        rows = original(self, context_id)

        return tuple(
            item.model_copy(
                update={
                    "definition": "Değiştirilmiş işlemci tanımı."
                },
            )
            if item.element_name == "İşlemci"
            else item
            for item in rows
        )

    monkeypatch.setattr(
        PostgresCorporateKnowledgeRepository,
        "list_definitions",
        modified_definitions,
    )

    with pytest.raises(
        SourceDataIntegrityError,
        match="Corporate definition content mismatch",
    ):
        SearchRepresentationService(factory).build_import(
            import_id,
            persist=True,
        )

    assert representation_count(
        factory,
        import_id,
    ) == 0


def read_source_state(factory, import_id):
    with factory() as uow:
        source = uow.repository
        corporate = uow.corporate_repository

        contexts = corporate.list_contexts(import_id)

        return (
            source.list_rows(import_id),
            source.list_quality_issues(import_id),
            source.list_normalized_rows(import_id),
            contexts,
            tuple(
                (
                    corporate.list_definitions(context.id),
                    corporate.list_context_terms(context.id),
                )
                for context in contexts
            ),
        )


def test_service_does_not_modify_source_data(
    representation_environment,
):
    factory, import_id = representation_environment

    before = read_source_state(
        factory,
        import_id,
    )

    SearchRepresentationService(factory).build_import(
        import_id,
        persist=True,
    )

    after = read_source_state(
        factory,
        import_id,
    )

    assert before == after


def test_auxiliary_dataset_rejected(
    representation_environment,
    tmp_path,
):
    factory, _ = representation_environment

    workbook = Workbook()
    sheet = workbook.active

    sheet.append(list(AUXILIARY_HEADERS))

    sheet.append([
        "10",
        "Sensör",
        "Ölçüm yapan sensör.",
        None,
        "Bir ölçüm sistemi",
        "AUX001.xlsx",
        "Sensör",
        "Fiziksel büyüklükleri algılayan unsur.",
        None,
    ])

    path = tmp_path / "auxiliary.xlsx"

    workbook.save(path)
    workbook.close()

    imported = ImportService(factory).import_file(
        ImportRequest(
            file_path=path,
            dataset_type=SourceDatasetType.AUXILIARY,
        )
    )

    assert imported.succeeded
    assert imported.source is not None

    with pytest.raises(
        SourceDataIntegrityError,
        match="Only primary datasets",
    ):
        SearchRepresentationService(factory).build_import(
            imported.source.id,
            persist=True,
        )
