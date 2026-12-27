"""Integration tests for PostgreSQL corporate knowledge."""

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

from packages.domain.enums import SourceDatasetType
from packages.ingestion.corporate_context import (
    CorporateKnowledgeService,
)
from packages.ingestion.data_quality import DataQualityService
from packages.ingestion.errors import SourceDataIntegrityError
from packages.ingestion.excel_parser import PRIMARY_HEADERS
from packages.ingestion.import_service import ImportService
from packages.ingestion.models import ImportRequest
from packages.ingestion.normalization import NormalizationService


def write_workbook(path, rows):
    workbook = Workbook()
    sheet = workbook.active

    sheet.append(list(PRIMARY_HEADERS))

    for row in rows:
        sheet.append(row)

    workbook.save(path)
    workbook.close()


def import_and_normalize(factory, path):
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

    return import_id


@pytest.fixture
def corporate_environment(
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
            discover_migrations(Path("deploy/migrations")),
        )

    factory = PostgresSourceUnitOfWorkFactory(settings)

    sensor = (
        10,
        "Sensör",
        "Sıcaklığı ölçen sensör.",
        "Gövde",
        "Bir ölçüm sistemi",
        "P0001.xlsx",
        "sensör, gövde",
    )

    rows = [
        sensor,
        sensor,
        (
            20,
            "Gövde",
            "Sensörü taşıyan gövde.",
            None,
            "Bir ölçüm sistemi",
            "P0001.xlsx",
            "sensör, gövde",
        ),
        (
            30,
            "İşlemci",
            "Verileri işleyen işlemci.",
            None,
            "Bir kontrol sistemi",
            "P0002.xlsx",
            "işlemci",
        ),
        (
            40,
            "Bağlayıcı",
            None,
            None,
            "Bir kontrol sistemi",
            "P0002.xlsx",
            "bağlayıcı",
        ),
    ]

    path = tmp_path / "corporate_primary.xlsx"

    write_workbook(path, rows)

    import_id = import_and_normalize(factory, path)

    return factory, import_id


def corporate_counts(factory, import_id):
    with factory() as uow:
        repository = uow.corporate_repository

        contexts = repository.list_contexts(import_id)

        definitions = sum(
            len(repository.list_definitions(context.id))
            for context in contexts
        )

        terms = sum(
            len(repository.list_context_terms(context.id))
            for context in contexts
        )

        return len(contexts), definitions, terms


def test_corporate_dry_run(corporate_environment):
    factory, import_id = corporate_environment

    result = CorporateKnowledgeService(factory).build_import(
        import_id,
        persist=False,
    )

    assert not result.persisted
    assert result.build.context_count == 2
    assert result.build.definition_count == 4
    assert result.build.duplicate_count == 1
    assert result.build.skipped_row_count == 1
    assert result.build.term_count == 6
    assert result.build.issue_count == 0

    assert corporate_counts(factory, import_id) == (0, 0, 0)


def test_persist_corporate_knowledge(corporate_environment):
    factory, import_id = corporate_environment

    result = CorporateKnowledgeService(factory).build_import(
        import_id,
        persist=True,
    )

    assert result.persisted
    assert result.inserted_context_count == 2
    assert result.inserted_definition_count == 4
    assert result.inserted_term_count == 6

    assert corporate_counts(factory, import_id) == (2, 4, 6)


def test_corporate_idempotency(corporate_environment):
    factory, import_id = corporate_environment

    service = CorporateKnowledgeService(factory)

    first = service.build_import(import_id, persist=True)
    second = service.build_import(import_id, persist=True)

    assert first.build == second.build

    assert second.inserted_context_count == 0
    assert second.inserted_definition_count == 0
    assert second.inserted_term_count == 0

    assert second.existing_context_count == 2
    assert second.existing_definition_count == 4
    assert second.existing_term_count == 6

    assert corporate_counts(factory, import_id) == (2, 4, 6)


def test_corporate_roundtrip(corporate_environment):
    factory, import_id = corporate_environment

    service = CorporateKnowledgeService(factory)

    result = service.build_import(import_id, persist=True)

    with factory() as uow:
        repository = uow.corporate_repository

        contexts = {
            context.source_file_name: context
            for context in repository.list_contexts(import_id)
        }

        for group in result.build.groups:
            context = contexts[group.context.source_file_name]

            assert context.model_dump(exclude={"id"}) == (
                group.context.model_dump(exclude={"id"})
            )

            expected = group.build_definitions(context.id)
            actual = repository.list_definitions(context.id)

            assert [
                item.model_dump(exclude={"id"})
                for item in expected
            ] == [
                item.model_dump(exclude={"id"})
                for item in actual
            ]

            expected_terms = group.build_terms(context.id)
            actual_terms = repository.list_context_terms(context.id)

            assert {
                (term.term_key, term.source_kind):
                    term.model_dump(exclude={"id"})
                for term in expected_terms
            } == {
                (term.term_key, term.source_kind):
                    term.model_dump(exclude={"id"})
                for term in actual_terms
            }


def test_source_data_remains_unchanged(corporate_environment):
    factory, import_id = corporate_environment

    with factory() as uow:
        repository = uow.repository

        raw_before = repository.list_rows(import_id)
        quality_before = repository.list_quality_issues(import_id)
        normalized_before = repository.list_normalized_rows(import_id)

    CorporateKnowledgeService(factory).build_import(
        import_id,
        persist=True,
    )

    with factory() as uow:
        repository = uow.repository

        assert repository.list_rows(import_id) == raw_before
        assert repository.list_quality_issues(import_id) == quality_before

        assert repository.list_normalized_rows(import_id) == (
            normalized_before
        )


def test_reject_unknown_import(corporate_environment):
    factory, _ = corporate_environment

    with pytest.raises(SourceDataIntegrityError):
        CorporateKnowledgeService(factory).build_import(999999)


def test_reject_invalid_import_id(corporate_environment):
    factory, _ = corporate_environment

    with pytest.raises(ValueError):
        CorporateKnowledgeService(factory).build_import(0)


def test_rollback_on_second_context_failure(
    corporate_environment,
    monkeypatch,
):
    factory, import_id = corporate_environment

    original = PostgresCorporateKnowledgeRepository.insert_definitions

    calls = 0

    def failing_insert(self, context_id, definitions):
        nonlocal calls
        calls += 1

        if calls == 2:
            raise RuntimeError("Simulated insertion failure.")

        return original(self, context_id, definitions)

    monkeypatch.setattr(
        PostgresCorporateKnowledgeRepository,
        "insert_definitions",
        failing_insert,
    )

    with pytest.raises(RuntimeError, match="Simulated insertion failure"):
        CorporateKnowledgeService(factory).build_import(
            import_id,
            persist=True,
        )

    assert calls == 2
    assert corporate_counts(factory, import_id) == (0, 0, 0)


def test_rollback_on_readback_mismatch(
    corporate_environment,
    monkeypatch,
):
    factory, import_id = corporate_environment

    original = PostgresCorporateKnowledgeRepository.list_definitions

    def incomplete_read(self, context_id):
        definitions = original(self, context_id)

        return definitions[:-1]

    monkeypatch.setattr(
        PostgresCorporateKnowledgeRepository,
        "list_definitions",
        incomplete_read,
    )

    with pytest.raises(SourceDataIntegrityError):
        CorporateKnowledgeService(factory).build_import(
            import_id,
            persist=True,
        )

    monkeypatch.undo()

    assert corporate_counts(factory, import_id) == (0, 0, 0)


def test_rollback_on_same_count_content_mismatch(
    corporate_environment,
    monkeypatch,
):
    factory, import_id = corporate_environment

    original = PostgresCorporateKnowledgeRepository.list_definitions

    def changed_read(self, context_id):
        definitions = original(self, context_id)

        if not definitions:
            return definitions

        changed = definitions[0].model_copy(
            update={"definition": "Değiştirilmiş tanım."}
        )

        return (changed, *definitions[1:])

    monkeypatch.setattr(
        PostgresCorporateKnowledgeRepository,
        "list_definitions",
        changed_read,
    )

    with pytest.raises(SourceDataIntegrityError):
        CorporateKnowledgeService(factory).build_import(
            import_id,
            persist=True,
        )

    monkeypatch.undo()

    assert corporate_counts(factory, import_id) == (0, 0, 0)


def test_retry_after_failure(
    corporate_environment,
    monkeypatch,
):
    factory, import_id = corporate_environment

    def failing_insert(self, context_id, terms):
        raise RuntimeError("Simulated term failure.")

    with monkeypatch.context() as patch:
        patch.setattr(
            PostgresCorporateKnowledgeRepository,
            "insert_context_terms",
            failing_insert,
        )

        with pytest.raises(RuntimeError):
            CorporateKnowledgeService(factory).build_import(
                import_id,
                persist=True,
            )

    assert corporate_counts(factory, import_id) == (0, 0, 0)

    result = CorporateKnowledgeService(factory).build_import(
        import_id,
        persist=True,
    )

    assert result.persisted
    assert corporate_counts(factory, import_id) == (2, 4, 6)


def test_reject_definition_from_another_context(
    corporate_environment,
):
    factory, import_id = corporate_environment

    result = CorporateKnowledgeService(factory).build_import(import_id)

    first, second = result.build.groups

    with factory() as uow:
        repository = uow.corporate_repository

        context, _ = repository.create_context(first.context)

        definitions = second.build_definitions(context.id)

        with pytest.raises(SourceDataIntegrityError):
            repository.insert_definitions(
                context.id,
                definitions,
            )


def test_reject_modified_definition(
    corporate_environment,
):
    factory, import_id = corporate_environment

    result = CorporateKnowledgeService(factory).build_import(import_id)

    group = result.build.groups[0]

    with factory() as uow:
        repository = uow.corporate_repository

        context, _ = repository.create_context(group.context)

        definition = group.build_definitions(context.id)[0]

        modified = definition.model_copy(
            update={"definition": "Kaynakta bulunmayan tanım."}
        )

        with pytest.raises(SourceDataIntegrityError):
            repository.insert_definitions(
                context.id,
                (modified,),
            )


def test_reject_unknown_normalized_source(
    corporate_environment,
):
    factory, import_id = corporate_environment

    result = CorporateKnowledgeService(factory).build_import(import_id)

    group = result.build.groups[0]

    with factory() as uow:
        repository = uow.corporate_repository

        context, _ = repository.create_context(group.context)

        definition = group.build_definitions(context.id)[0]

        modified = definition.model_copy(
            update={"normalized_source_row_id": 999999}
        )

        with pytest.raises(SourceDataIntegrityError):
            repository.insert_definitions(
                context.id,
                (modified,),
            )


def test_reject_unsupported_context_term(
    corporate_environment,
):
    factory, import_id = corporate_environment

    result = CorporateKnowledgeService(factory).build_import(import_id)

    group = result.build.groups[0]

    with factory() as uow:
        repository = uow.corporate_repository

        context, _ = repository.create_context(group.context)

        term = group.build_terms(context.id)[0]

        modified = term.model_copy(
            update={
                "term": "Pompa",
                "term_key": "pompa",
            }
        )

        with pytest.raises(SourceDataIntegrityError):
            repository.insert_context_terms(
                context.id,
                (modified,),
            )


def test_reject_term_from_another_context(
    corporate_environment,
):
    factory, import_id = corporate_environment

    result = CorporateKnowledgeService(factory).build_import(import_id)

    first, second = result.build.groups

    with factory() as uow:
        repository = uow.corporate_repository

        context, _ = repository.create_context(first.context)

        terms = second.build_terms(context.id)

        with pytest.raises(SourceDataIntegrityError):
            repository.insert_context_terms(
                context.id,
                terms,
            )


def test_reject_changed_context_same_version(
    corporate_environment,
):
    factory, import_id = corporate_environment

    result = CorporateKnowledgeService(factory).build_import(import_id)

    group = result.build.groups[0]

    with factory() as uow:
        repository = uow.corporate_repository

        repository.create_context(group.context)

        replacement_hash = (
            "a" * 64
            if group.context.context_hash != "a" * 64
            else "b" * 64
        )

        modified = group.context.model_copy(
            update={"context_hash": replacement_hash}
        )

        with pytest.raises(SourceDataIntegrityError):
            repository.create_context(modified)


def test_unresolved_context_blocks_persistence(
    corporate_environment,
    tmp_path,
):
    factory, _ = corporate_environment

    path = tmp_path / "conflicting_titles.xlsx"

    write_workbook(
        path,
        [
            (
                10,
                "Sensör",
                "Sıcaklığı ölçen sensör.",
                None,
                "Bir ölçüm sistemi",
                "P0099.xlsx",
                "sensör",
            ),
            (
                20,
                "Gövde",
                "Sensörü taşıyan gövde.",
                None,
                "Farklı bir sistem",
                "P0099.xlsx",
                "gövde",
            ),
        ],
    )

    import_id = import_and_normalize(factory, path)

    service = CorporateKnowledgeService(factory)

    preview = service.build_import(import_id)

    assert preview.build.issue_count == 1
    assert preview.build.unresolved_row_count == 2

    with pytest.raises(SourceDataIntegrityError):
        service.build_import(import_id, persist=True)

    assert corporate_counts(factory, import_id) == (0, 0, 0)


def test_missing_normalization_blocks_build(
    corporate_environment,
    tmp_path,
):
    factory, _ = corporate_environment

    path = tmp_path / "not_normalized.xlsx"

    write_workbook(
        path,
        [
            (
                10,
                "Sensör",
                "Sıcaklığı ölçen sensör.",
                None,
                "Bir ölçüm sistemi",
                "P0100.xlsx",
                "sensör",
            ),
        ],
    )

    imported = ImportService(factory).import_file(
        ImportRequest(
            file_path=path,
            dataset_type=SourceDatasetType.PRIMARY,
        )
    )

    assert imported.succeeded
    assert imported.source is not None

    with pytest.raises(SourceDataIntegrityError):
        CorporateKnowledgeService(factory).build_import(
            imported.source.id,
        )
