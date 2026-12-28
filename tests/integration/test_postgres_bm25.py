"""PostgreSQL integration tests for BM25 retrieval."""

import pytest

from packages.domain.enums import SearchRepresentationType
from packages.domain.retrieval import SearchQuery
from packages.ingestion.errors import SourceDataIntegrityError
from packages.rag.bm25 import (
    BM25IndexBuilder,
    BM25IndexStore,
    LexicalRetrievalService,
    validate_index_against_corpus,
)
from packages.rag.representations import SearchRepresentationService

A = SearchRepresentationType.DEFINITION_ONLY
B = SearchRepresentationType.NAME_DEFINITION
C = SearchRepresentationType.CONTEXTUAL


@pytest.fixture
def persisted_representation_environment(
    representation_environment,
):
    factory, import_id = representation_environment

    SearchRepresentationService(factory).build_import(
        import_id,
        persist=True,
    )

    return factory, import_id


@pytest.mark.parametrize("kind", [A, B, C])
def test_build_from_postgres(
    persisted_representation_environment,
    kind,
):
    factory, import_id = persisted_representation_environment

    with factory() as uow:
        repository = uow.corporate_repository

        index = BM25IndexBuilder().build(
            repository,
            import_id,
            kind,
        )

        expected_count = (
            repository.count_search_representations(
                import_id,
                representation_type=kind,
            )
        )

    assert index.manifest.document_count == expected_count
    assert expected_count > 0
    assert index.manifest.representation_type == kind


def test_load_validated_postgres_index(
    persisted_representation_environment,
    tmp_path,
):
    factory, import_id = persisted_representation_environment

    with factory() as uow:
        index = BM25IndexBuilder().build(
            uow.corporate_repository,
            import_id,
            B,
        )

    store = BM25IndexStore(tmp_path)

    store.save(index)

    service = LexicalRetrievalService.from_store(
        factory,
        store,
        index.manifest,
    )

    assert service.manifest == index.manifest


def test_retrieval_source_traceability(
    persisted_representation_environment,
):
    factory, import_id = persisted_representation_environment

    with factory() as uow:
        index = BM25IndexBuilder().build(
            uow.corporate_repository,
            import_id,
            B,
        )

    service = LexicalRetrievalService(index)

    query = SearchQuery(
        element_name="Sensör",
        technical_description="Sıcaklığı ölçen sensör.",
    )

    result = service.search(query)

    assert result.has_hits

    with factory() as uow:
        repository = uow.corporate_repository

        for hit in result.hits:
            representation = (
                repository.get_search_representation(
                    hit.representation_id
                )
            )

            assert representation is not None

            assert (
                representation.definition_id
                == hit.definition_id
            )

            assert (
                representation.representation_type
                == B
            )

            document = next(
                item
                for item in index.documents
                if item.representation_id
                == hit.representation_id
            )

            assert (
                representation.representation_hash
                == document.representation_hash
            )


def test_retrieval_is_read_only(
    persisted_representation_environment,
):
    factory, import_id = persisted_representation_environment

    with factory() as uow:
        repository = uow.corporate_repository

        before = repository.list_search_representations(
            import_id,
            representation_type=B,
        )

        index = BM25IndexBuilder().build(
            repository,
            import_id,
            B,
        )

    service = LexicalRetrievalService(index)

    service.search(
        SearchQuery(
            element_name="Sensör",
            technical_description="Ölçüm yapan sensör.",
        )
    )

    with factory() as uow:
        after = (
            uow.corporate_repository
            .list_search_representations(
                import_id,
                representation_type=B,
            )
        )

    assert before == after


def test_unknown_import_rejected(
    persisted_representation_environment,
):
    factory, _ = persisted_representation_environment

    with factory() as uow:
        with pytest.raises(SourceDataIntegrityError):
            BM25IndexBuilder().build(
                uow.corporate_repository,
                999999999,
                B,
            )


def test_postgres_index_rebuild_deterministic(
    persisted_representation_environment,
):
    factory, import_id = persisted_representation_environment

    with factory() as uow:
        first = BM25IndexBuilder().build(
            uow.corporate_repository,
            import_id,
            B,
        )

    with factory() as uow:
        second = BM25IndexBuilder().build(
            uow.corporate_repository,
            import_id,
            B,
        )

    assert first.manifest == second.manifest
    assert first.documents == second.documents

    query = SearchQuery(
        element_name="Sensör",
        technical_description="Sıcaklığı ölçen sensör.",
    )

    assert (
        LexicalRetrievalService(first).search(query)
        == LexicalRetrievalService(second).search(query)
    )


def test_postgres_corpus_validation(
    persisted_representation_environment,
):
    factory, import_id = persisted_representation_environment

    with factory() as uow:
        repository = uow.corporate_repository

        index = BM25IndexBuilder().build(
            repository,
            import_id,
            B,
        )

        validate_index_against_corpus(
            repository,
            index,
        )


def test_snapshot_preserves_corpus_view(persisted_representation_environment, database_connection):
    factory, import_id = persisted_representation_environment
    with factory.snapshot() as uow:
        repository = uow.corporate_repository
        index = BM25IndexBuilder().build(repository, import_id, B)
        document = index.documents[0]
        database_connection.execute(
            "DELETE FROM corporate.search_representations WHERE id = %s",
            (document.representation_id,),
        )
        validate_index_against_corpus(repository, index)

    with pytest.raises(SourceDataIntegrityError):
        LexicalRetrievalService(index).validate_current(factory)
