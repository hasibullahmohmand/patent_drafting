"""Integration tests for DEV-013.5 CorpusEmbeddingService."""

import json
import os
from pathlib import Path

import pytest
from patent_api.db.connection import connect_database
from patent_api.repositories.embedding_cache import PostgresEmbeddingCache
from patent_api.repositories.embedding_unit_of_work import (
    PostgresEmbeddingUnitOfWorkFactory,
)

from packages.domain.embedding_storage import (
    EmbeddingModelIdentity,
    EmbeddingRecord,
)
from packages.domain.enums import SearchRepresentationType
from packages.models.batch_service import EmbeddingBatchService
from packages.models.batching import BatchPlanner, create_default_batch_policy
from packages.models.gateway import ModelGateway
from packages.models.providers.mock_embedding import MockEmbeddingProvider
from packages.models.registry import ModelRegistry
from packages.rag.bm25 import BM25IndexBuilder
from packages.rag.corpus_embedding import (
    CorpusEmbeddingProgress,
    CorpusEmbeddingService,
    CorpusSelection,
    exact_input_sha256,
)
from packages.rag.representations import SearchRepresentationService


class CountingMockProvider(MockEmbeddingProvider):
    def __init__(self, dimension: int = 8) -> None:
        super().__init__(dimension=dimension)
        self.embed_calls = 0

    def embed_documents(self, texts: tuple[str, ...]):
        self.embed_calls += 1
        return super().embed_documents(texts)


@pytest.fixture
def corpus_env(representation_environment, isolated_database_settings):
    source_factory, import_id = representation_environment
    SearchRepresentationService(source_factory).build_import(
        import_id,
        persist=True,
    )
    embedding_factory = PostgresEmbeddingUnitOfWorkFactory(
        isolated_database_settings
    )
    return isolated_database_settings, source_factory, embedding_factory, import_id


def _build_service(source_factory, embedding_factory, provider):
    identity = EmbeddingModelIdentity.from_config(
        provider.config,
        provider.artifact_fingerprint,
    )
    registry = ModelRegistry()
    key = registry.register(provider)
    gateway = ModelGateway(registry, max_batch_size=32)
    cache = PostgresEmbeddingCache(embedding_factory, identity)
    batch_service = EmbeddingBatchService(
        gateway,
        BatchPlanner(create_default_batch_policy()),
        cache=cache,
    )
    service = CorpusEmbeddingService(
        source_uow_factory=source_factory,
        embedding_uow_factory=embedding_factory,
        gateway=gateway,
        batch_service=batch_service,
    )
    return service, key, identity


def test_corpus_embedding_dry_run_matches_bm25_fingerprint_and_writes_nothing(
    corpus_env,
):
    settings, source_factory, embedding_factory, import_id = corpus_env
    provider = CountingMockProvider(dimension=8)
    service, key, _ = _build_service(source_factory, embedding_factory, provider)

    selection = CorpusSelection(
        source_import_id=import_id,
        representation_type=SearchRepresentationType.NAME_DEFINITION,
    )
    report = service.run(selection, key, dry_run=True, page_size=2)

    # Corpus fingerprint must match BM25IndexBuilder exactly
    with source_factory.snapshot() as uow:
        bm25_index = BM25IndexBuilder().build(
            uow.corporate_repository,
            import_id,
            SearchRepresentationType.NAME_DEFINITION,
        )

    assert report.dry_run is True
    assert report.corpus_fingerprint == bm25_index.manifest.corpus_fingerprint
    assert report.total_representations == bm25_index.manifest.document_count
    assert report.generated_vector_count == 0
    assert report.created_binding_count == 0
    assert report.max_token_count is not None and report.max_token_count > 0
    assert provider.embed_calls == 0

    # JSON serialization round-trip
    parsed = json.loads(report.to_json())
    assert parsed["corpus_fingerprint"] == report.corpus_fingerprint

    # Dry-run writes zero rows to embedding tables
    with connect_database(settings, autocommit=True) as conn:
        for table in (
            "corporate.embedding_models",
            "corporate.embedding_records",
            "corporate.representation_embeddings",
        ):
            assert conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"] == 0


def test_corpus_embedding_execute_and_idempotent_rerun(corpus_env):
    _, source_factory, embedding_factory, import_id = corpus_env
    provider = CountingMockProvider(dimension=8)
    service, key, _ = _build_service(source_factory, embedding_factory, provider)

    selection = CorpusSelection(
        source_import_id=import_id,
        representation_type=SearchRepresentationType.CONTEXTUAL,
    )

    progress_events: list[CorpusEmbeddingProgress] = []
    first = service.run(
        selection,
        key,
        dry_run=False,
        page_size=2,
        progress_callback=progress_events.append,
    )

    assert first.dry_run is False
    assert first.coverage_ratio == 1.0
    assert first.verified_bound_count == first.total_representations
    assert first.generated_vector_count == first.unique_input_count
    assert first.created_binding_count == first.total_representations
    assert len(progress_events) == first.page_count
    calls_after_first = provider.embed_calls
    assert calls_after_first > 0

    # Re-run must be 100% idempotent with zero new inference and zero new bindings
    second = service.run(selection, key, dry_run=False, page_size=2)
    assert second.already_bound_count == second.total_representations
    assert second.missing_vector_count == 0
    assert second.missing_binding_count == 0
    assert second.generated_vector_count == 0
    assert second.created_binding_count == 0
    assert second.coverage_ratio == 1.0
    assert provider.embed_calls == calls_after_first


def test_corpus_embedding_resumes_from_unbound_cached_vectors(corpus_env):
    settings, source_factory, embedding_factory, import_id = corpus_env
    provider = CountingMockProvider(dimension=8)
    service, key, identity = _build_service(
        source_factory,
        embedding_factory,
        provider,
    )

    # Pre-populate model + vectors for ALL A representations WITHOUT bindings
    # (simulates crash between cache commit and binding commit).
    with connect_database(settings, autocommit=True) as conn:
        rows = conn.execute(
            """
            SELECT id, search_text
            FROM corporate.search_representations
            WHERE representation_type = 'A'
            ORDER BY id
            """
        ).fetchall()
    assert rows

    texts = tuple(row["search_text"] for row in rows)
    vectors = provider.embed_documents(texts)
    provider.embed_calls = 0

    with embedding_factory() as uow:
        model, _ = uow.model_repository.get_or_create(identity)
        records = tuple(
            EmbeddingRecord(
                embedding_model_id=model.id,
                dimension=model.config.dimension,
                normalized=model.config.normalized,
                purpose="document",
                input_sha256=exact_input_sha256(text),
                vector=vec,
            )
            for text, vec in zip(texts, vectors, strict=True)
        )
        uow.embedding_repository.get_or_create_many(records)
        uow.commit()

    selection = CorpusSelection(
        source_import_id=import_id,
        representation_type=SearchRepresentationType.DEFINITION_ONLY,
    )

    # Dry-run must recognize existing vectors but 0 bindings
    dry = service.run(selection, key, dry_run=True, page_size=2)
    assert dry.existing_vector_count == dry.unique_input_count
    assert dry.missing_vector_count == 0
    assert dry.already_bound_count == 0
    assert dry.missing_binding_count == dry.total_representations

    # Execute must create all missing bindings with ZERO new inference calls!
    resumed = service.run(selection, key, dry_run=False, page_size=2)
    assert resumed.generated_vector_count == 0
    assert resumed.created_binding_count == resumed.total_representations
    assert resumed.coverage_ratio == 1.0
    assert provider.embed_calls == 0


@pytest.mark.skipif(
    os.getenv("RUN_EMBEDDING_TESTS") != "1",
    reason="Real BGE-M3 corpus embedding test is opt-in.",
)
def test_corpus_embedding_with_real_bge_m3_synthetic_corpus(corpus_env):
    from packages.models.providers.bge_m3 import (
        BgeM3EmbeddingProvider,
        create_bge_config,
    )

    _, source_factory, embedding_factory, import_id = corpus_env
    root = Path(__file__).resolve().parents[2]
    artifact_path = (
        root
        / "storage/models/bge-m3"
        / "5617a9f61b028005a4858fdac845db406aefb181"
        / "runtime"
    )

    provider = BgeM3EmbeddingProvider(
        create_bge_config(max_tokens=768),
        artifact_path,
        max_batch_size=8,
    )
    service, key, _ = _build_service(source_factory, embedding_factory, provider)
    selection = CorpusSelection(
        source_import_id=import_id,
        representation_type=SearchRepresentationType.NAME_DEFINITION,
    )

    dry = service.run(selection, key, dry_run=True, page_size=2)
    assert dry.dry_run is True
    assert dry.max_tokens == 768

    executed = service.run(selection, key, dry_run=False, page_size=2)
    assert executed.coverage_ratio == 1.0
    assert executed.dimension == 1024
    assert executed.generated_vector_count == executed.unique_input_count

    rerun = service.run(selection, key, dry_run=False, page_size=2)
    assert rerun.generated_vector_count == 0
    assert rerun.created_binding_count == 0
    assert rerun.coverage_ratio == 1.0
