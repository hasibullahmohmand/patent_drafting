"""PostgreSQL integration tests for DEV-014 dense retrieval and DEV-015 hybrid retrieval."""

from contextlib import contextmanager

import pytest
from patent_api.db.connection import connect_database
from patent_api.repositories.dense_retrieval_repository import (
    PostgresDenseRetrievalRepository,
)
from patent_api.repositories.embedding_cache import PostgresEmbeddingCache
from patent_api.repositories.embedding_unit_of_work import (
    PostgresEmbeddingUnitOfWorkFactory,
)
from patent_api.services.corporate_retrieval import CorporateRetrievalRuntime, InventionScope

from packages.domain.embedding_storage import EmbeddingModelIdentity
from packages.domain.enums import RetrievalMethod, SearchRepresentationType
from packages.domain.retrieval import SearchQuery
from packages.ingestion.errors import SourceDataIntegrityError
from packages.models.batch_service import EmbeddingBatchService
from packages.models.batching import BatchPlanner, create_default_batch_policy
from packages.models.gateway import ModelGateway
from packages.models.providers.mock_embedding import MockEmbeddingProvider
from packages.models.registry import ModelRegistry
from packages.rag.bm25 import BM25IndexBuilder, LexicalRetrievalService
from packages.rag.corpus_embedding import CorpusEmbeddingService, CorpusSelection
from packages.rag.dense_retrieval import DenseRetrievalService
from packages.rag.hybrid_retrieval import HybridConfig, HybridRetrievalService
from packages.rag.model_selection import EmbeddingSelectionError
from packages.rag.patent_selection import SelectedPatent
from packages.rag.representations import SearchRepresentationService
from packages.rag.suitability import SuitabilityRerankingService, TargetElementContext


@pytest.fixture
def retrieval_env(representation_environment, isolated_database_settings):
    source_factory, import_id = representation_environment
    SearchRepresentationService(source_factory).build_import(
        import_id,
        persist=True,
    )
    embedding_factory = PostgresEmbeddingUnitOfWorkFactory(
        isolated_database_settings
    )
    provider = MockEmbeddingProvider(dimension=8)
    identity = EmbeddingModelIdentity.from_config(
        provider.config,
        provider.artifact_fingerprint,
    )
    registry = ModelRegistry()
    model_key = registry.register(provider)
    gateway = ModelGateway(registry, max_batch_size=32)
    cache = PostgresEmbeddingCache(embedding_factory, identity)
    batch_service = EmbeddingBatchService(
        gateway,
        BatchPlanner(create_default_batch_policy()),
        cache=cache,
    )
    corpus_service = CorpusEmbeddingService(
        source_uow_factory=source_factory,
        embedding_uow_factory=embedding_factory,
        gateway=gateway,
        batch_service=batch_service,
    )
    for rep_type in (
        SearchRepresentationType.DEFINITION_ONLY,
        SearchRepresentationType.NAME_DEFINITION,
        SearchRepresentationType.CONTEXTUAL,
    ):
        corpus_service.run(
            CorpusSelection(
                source_import_id=import_id,
                representation_type=rep_type,
            ),
            model_key,
            dry_run=False,
            page_size=2,
        )

    @contextmanager
    def search_executor_factory():
        with connect_database(isolated_database_settings, autocommit=False) as conn:
            yield PostgresDenseRetrievalRepository(conn)

    return (
        isolated_database_settings,
        source_factory,
        embedding_factory,
        search_executor_factory,
        gateway,
        model_key,
        import_id,
    )


def test_dense_retrieval_exact_cosine_and_snapshot_freshness(retrieval_env):
    (
        _,
        source_factory,
        embedding_factory,
        search_executor_factory,
        gateway,
        model_key,
        import_id,
    ) = retrieval_env

    snapshot = DenseRetrievalService.build_snapshot(
        source_uow_factory=source_factory,
        embedding_uow_factory=embedding_factory,
        search_executor_factory=search_executor_factory,
        gateway=gateway,
        model_key=model_key,
        source_import_id=import_id,
        representation_type=SearchRepresentationType.NAME_DEFINITION,
    )

    dense_service = DenseRetrievalService(
        snapshot=snapshot,
        gateway=gateway,
        model_key=model_key,
        search_executor_factory=search_executor_factory,
    )
    dense_service.validate_current(
        source_uow_factory=source_factory,
        embedding_uow_factory=embedding_factory,
    )

    query = SearchQuery(
        element_name="Sensör",
        technical_description="Sıcaklığı ölçen sensör.",
        representation_type=SearchRepresentationType.NAME_DEFINITION,
        top_k=3,
    )
    result = dense_service.search(query)
    assert result.has_hits
    assert result.hits[0].rank == 1
    assert result.hits[0].retrieval_method == RetrievalMethod.DENSE
    assert result.hits[0].cosine_similarity == pytest.approx(1.0, abs=1e-3)


def test_hybrid_retrieval_rrf_alignment_and_mismatch_rejection(retrieval_env):
    (
        _,
        source_factory,
        embedding_factory,
        search_executor_factory,
        gateway,
        model_key,
        import_id,
    ) = retrieval_env

    with source_factory.snapshot() as uow:
        bm25_b = BM25IndexBuilder().build(
            uow.corporate_repository,
            import_id,
            SearchRepresentationType.NAME_DEFINITION,
        )
        bm25_a = BM25IndexBuilder().build(
            uow.corporate_repository,
            import_id,
            SearchRepresentationType.DEFINITION_ONLY,
        )

    snapshot_b = DenseRetrievalService.build_snapshot(
        source_uow_factory=source_factory,
        embedding_uow_factory=embedding_factory,
        search_executor_factory=search_executor_factory,
        gateway=gateway,
        model_key=model_key,
        source_import_id=import_id,
        representation_type=SearchRepresentationType.NAME_DEFINITION,
    )

    dense_b = DenseRetrievalService(
        snapshot=snapshot_b,
        gateway=gateway,
        model_key=model_key,
        search_executor_factory=search_executor_factory,
    )

    # Mismatched A vs B snapshots must be rejected
    with pytest.raises(SourceDataIntegrityError):
        HybridRetrievalService(
            lexical_service=LexicalRetrievalService(bm25_a),
            dense_service=dense_b,
        )

    hybrid = HybridRetrievalService(
        lexical_service=LexicalRetrievalService(bm25_b),
        dense_service=dense_b,
        config=HybridConfig(rrf_k=60, candidate_pool_size=10),
    )

    query = SearchQuery(
        element_name="Sensör",
        technical_description="Sıcaklığı ölçen sensör.",
        representation_type=SearchRepresentationType.NAME_DEFINITION,
        top_k=3,
    )
    res = hybrid.search(query)
    assert res.has_hits
    assert res.hits[0].rank == 1
    assert res.hits[0].lexical_rank == 1
    assert res.hits[0].dense_rank == 1
    assert res.hits[0].retrieval_method == RetrievalMethod.HYBRID


def test_workspace_search_is_model_isolated_and_survives_a_second_call(retrieval_env):
    settings, _source, _embedding, _executor, gateway, model_key, _import_id = retrieval_env
    runtime_owner = CorporateRetrievalRuntime(
        settings,
        suitability=SuitabilityRerankingService(),
        embedding_gateway=gateway,
        embedding_model_key=model_key,
    )
    query = SearchQuery(
        element_name="Sensör",
        technical_description="Sıcaklığı ölçer",
        representation_type=SearchRepresentationType.NAME_DEFINITION,
        top_k=5,
    )
    promotions = [
        {
            "id": 1,
            "promotion_key": "k",
            "version_number": 1,
            "canonical_term": "Sensör",
            "definition_text": "Sıcaklığı ölçen onaylı kurumsal sensör.",
            "aliases": [],
        }
    ]

    def _search():
        runtime = runtime_owner.get(SearchRepresentationType.NAME_DEFINITION)
        assert runtime[2]["embedding_model_name"] == gateway.describe(model_key)[0].model_id
        return runtime_owner.search(
            query=query,
            target=TargetElementContext(
                element_name="Sensör", category="sensor", technical_function="Sıcaklığı ölçer"
            ),
            aliases=(),
            runtime=runtime,
            promotions=promotions,
            top_k=5,
        )

    first, second = _search(), _search()
    assert first.assessments == second.assessments
    assert first.term_status == "corporate_exact"
    kinds = {m["match_kind"] for m in first.metadata_by_definition.values()}
    assert {"exact_name", "corporate_memory"} <= kinds

    assert first.metadata_by_definition[first.assessments[0].candidate.definition_id][
        "match_kind"
    ] == "exact_name"

    # A hidden patent stays hidden, and "chosen" never leaves the ticked patents.
    runtime = runtime_owner.get(SearchRepresentationType.NAME_DEFINITION)
    file_name = first.assessments[0].candidate.source_file_name
    target = TargetElementContext(element_name="Sensör", technical_function="Sıcaklığı ölçer")

    def _files(scope):
        found = runtime_owner.search(
            query=query, target=target, aliases=(), runtime=runtime, promotions=[], top_k=5,
            scope=scope,
        )
        return {a.candidate.source_file_name for a in found.assessments}, found.widened

    assert file_name not in _files(InventionScope(excluded=frozenset({file_name})))[0]
    chosen = InventionScope((SelectedPatent(file_name, "", 1, 1.0),), search_scope="chosen")
    assert _files(chosen)[0] == {file_name}
    elsewhere = InventionScope((SelectedPatent("yok.xlsx", "", 1, 1.0),), search_scope="nearest")
    files, widened = _files(elsewhere)
    assert files and widened

    # A provider of another embedding space is refused instead of being mixed in.
    other_registry = ModelRegistry()
    other_key = other_registry.register(MockEmbeddingProvider(dimension=16))
    other = CorporateRetrievalRuntime(
        settings,
        suitability=SuitabilityRerankingService(),
        embedding_gateway=ModelGateway(other_registry),
        embedding_model_key=other_key,
    )
    with pytest.raises(EmbeddingSelectionError):
        other.get(SearchRepresentationType.NAME_DEFINITION)
