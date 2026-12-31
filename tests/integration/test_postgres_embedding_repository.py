"""PostgreSQL integration tests for DEV-013.4.2 through DEV-013.4.8."""

import hashlib
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from patent_api.db.connection import connect_database
from patent_api.repositories.embedding_cache import PostgresEmbeddingCache
from patent_api.repositories.embedding_unit_of_work import (
    PostgresEmbeddingUnitOfWorkFactory,
)
from psycopg import errors
from psycopg.types.json import Jsonb

from packages.domain.embedding_storage import (
    EmbeddingModelIdentity,
    EmbeddingRecord,
    RepresentationEmbedding,
    to_float32_vector,
)
from packages.domain.embeddings import EmbeddingConfig
from packages.models.batch_service import EmbeddingBatchService
from packages.models.batching import BatchPlanner, create_default_batch_policy
from packages.models.cache import EmbeddingCacheKey, InMemoryEmbeddingCache
from packages.models.errors import ModelError
from packages.models.gateway import ModelGateway
from packages.models.providers.mock_embedding import MockEmbeddingProvider
from packages.models.registry import ModelRegistry
from packages.rag.embedding_errors import (
    EmbeddingStorageConflictError,
    EmbeddingStorageIntegrityError,
    EmbeddingStorageTransactionError,
)
from packages.rag.representations import SearchRepresentationService


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_config(**overrides) -> EmbeddingConfig:
    data = {
        "model_id": "test-embedding",
        "revision": "rev-1",
        "provider_id": "mock-local",
        "implementation_version": "1",
        "dimension": 3,
        "pooling": "cls",
        "normalized": True,
        "max_tokens": 512,
        "preprocessing_version": "1",
        "precision": "float32",
        "device": "cpu",
    }
    data.update(overrides)
    return EmbeddingConfig(**data)


def make_identity(
    *,
    artifact_seed: str = "artifact-v1",
    **config_overrides,
) -> EmbeddingModelIdentity:
    return EmbeddingModelIdentity.from_config(
        make_config(**config_overrides),
        digest(artifact_seed),
    )


class CountingMockProvider(MockEmbeddingProvider):
    def __init__(
        self,
        *,
        dimension: int = 8,
        revision: str = "1",
        artifact_seed: str = "mock-artifact-v1",
    ) -> None:
        super().__init__(dimension=dimension)
        self._config = EmbeddingConfig(
            model_id="mock",
            revision=revision,
            provider_id="mock-local",
            implementation_version="1",
            dimension=dimension,
            pooling="synthetic",
            max_tokens=512,
            preprocessing_version="1",
        )
        self._artifact_fingerprint = digest(artifact_seed)
        self.embed_calls: list[tuple[str, tuple[str, ...]]] = []
        self.token_calls = 0
        self.fail_on_call: int | None = None

    @property
    def artifact_fingerprint(self) -> str:
        return self._artifact_fingerprint

    def count_tokens(self, texts, *, purpose):
        self.token_calls += 1
        return super().count_tokens(texts, purpose=purpose)

    def embed_documents(self, texts):
        self.embed_calls.append(("document", texts))
        if self.fail_on_call == len(self.embed_calls):
            raise RuntimeError("Simulated GPU failure.")
        return super().embed_documents(texts)

    def embed_queries(self, texts):
        self.embed_calls.append(("query", texts))
        if self.fail_on_call == len(self.embed_calls):
            raise RuntimeError("Simulated GPU failure.")
        return super().embed_queries(texts)


@pytest.fixture
def embedding_env(
    representation_environment,
    isolated_database_settings,
):
    source_factory, import_id = representation_environment

    SearchRepresentationService(source_factory).build_import(
        import_id,
        persist=True,
    )

    uow_factory = PostgresEmbeddingUnitOfWorkFactory(isolated_database_settings)
    return isolated_database_settings, uow_factory, source_factory, import_id


def fetch_representations(settings, *, limit: int = 10) -> list[dict]:
    with connect_database(settings, autocommit=True) as conn:
        return conn.execute(
            """
            SELECT id, definition_id, representation_type, search_text, input_sha256
            FROM corporate.search_representations
            ORDER BY id
            LIMIT %s
            """,
            (limit,),
        ).fetchall()


# ---------------------------------------------------------------------------
# DEV-013.4.2: EmbeddingModelRepository
# ---------------------------------------------------------------------------


def test_model_repository_get_or_create_and_readback(embedding_env):
    _, uow_factory, _, _ = embedding_env
    identity = make_identity()

    with uow_factory() as uow:
        model, created = uow.model_repository.get_or_create(identity)
        assert created is True
        assert model.id > 0
        assert model.config == identity.config
        assert model.config_fingerprint == identity.config_fingerprint
        assert model.artifact_fingerprint == identity.artifact_fingerprint

        same, created_again = uow.model_repository.get_or_create(identity)
        assert created_again is False
        assert same == model
        uow.commit()

    with uow_factory() as uow:
        by_id = uow.model_repository.get_by_id(model.id)
        by_identity = uow.model_repository.get_by_identity(
            config_fingerprint=identity.config_fingerprint,
            artifact_fingerprint=identity.artifact_fingerprint,
        )
        assert by_id == model
        assert by_identity == model
        assert uow.model_repository.get_by_id(999999) is None
        assert (
            uow.model_repository.get_by_identity(
                config_fingerprint=digest("missing"),
                artifact_fingerprint=identity.artifact_fingerprint,
            )
            is None
        )


def test_model_repository_isolates_config_and_artifact_identities(embedding_env):
    _, uow_factory, _, _ = embedding_env
    base = make_identity(artifact_seed="artifact-1", revision="rev-1")
    diff_artifact = make_identity(artifact_seed="artifact-2", revision="rev-1")
    diff_config = make_identity(artifact_seed="artifact-1", revision="rev-2")

    with uow_factory() as uow:
        m1, c1 = uow.model_repository.get_or_create(base)
        m2, c2 = uow.model_repository.get_or_create(diff_artifact)
        m3, c3 = uow.model_repository.get_or_create(diff_config)
        uow.commit()

    assert (c1, c2, c3) == (True, True, True)
    assert len({m1.id, m2.id, m3.id}) == 3


def test_model_repository_rejects_corrupt_configuration_on_readback(embedding_env):
    settings, uow_factory, _, _ = embedding_env
    config_fp = digest("corrupt-config-fp")
    artifact_fp = digest("corrupt-artifact-fp")

    # Insert a row that satisfies SQL CHECK but is missing full EmbeddingConfig fields
    # and whose config_fingerprint does not match the JSONB config hash.
    with connect_database(settings, autocommit=True) as conn:
        row = conn.execute(
            """
            INSERT INTO corporate.embedding_models (
                model_id,
                model_revision,
                config_fingerprint,
                artifact_fingerprint,
                dimension,
                normalized,
                configuration
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                "corrupt-model",
                "rev-1",
                config_fp,
                artifact_fp,
                3,
                True,
                Jsonb(
                    {
                        "model_id": "corrupt-model",
                        "revision": "rev-1",
                        "dimension": 3,
                        "normalized": True,
                    }
                ),
            ),
        ).fetchone()
        corrupt_id = row["id"]

    with uow_factory() as uow:
        with pytest.raises(EmbeddingStorageIntegrityError):
            uow.model_repository.get_by_id(corrupt_id)

        with pytest.raises(EmbeddingStorageIntegrityError):
            uow.model_repository.get_by_identity(
                config_fingerprint=config_fp,
                artifact_fingerprint=artifact_fp,
            )


# ---------------------------------------------------------------------------
# DEV-013.4.3: EmbeddingRecordRepository
# ---------------------------------------------------------------------------


def test_embedding_record_float32_round_trip_and_queries(embedding_env):
    _, uow_factory, _, _ = embedding_env
    identity = make_identity()

    raw_vec = (0.3, 0.4, math.sqrt(1.0 - 0.09 - 0.16))
    expected_f32 = to_float32_vector(raw_vec)

    with uow_factory() as uow:
        model, _ = uow.model_repository.get_or_create(identity)
        rec = EmbeddingRecord(
            embedding_model_id=model.id,
            dimension=3,
            normalized=True,
            purpose="document",
            input_sha256=digest("greenhouse sensor"),
            vector=raw_vec,
        )
        stored, created = uow.embedding_repository.get_or_create(rec)
        assert created is True
        assert stored.vector == expected_f32

        same, created_again = uow.embedding_repository.get_or_create(rec)
        assert created_again is False
        assert same == stored
        uow.commit()

    with uow_factory() as uow:
        by_id = uow.embedding_repository.get_by_id(stored.id)
        by_key = uow.embedding_repository.get_by_key(
            embedding_model_id=model.id,
            purpose="document",
            input_sha256=rec.input_sha256,
        )
        assert by_id == stored
        assert by_key == stored
        assert by_key.vector == expected_f32


def test_embedding_record_conflict_rejected_without_overwrite(embedding_env):
    _, uow_factory, _, _ = embedding_env
    identity = make_identity()
    input_hash = digest("immutable-vector-text")

    with uow_factory() as uow:
        model, _ = uow.model_repository.get_or_create(identity)
        original = EmbeddingRecord(
            embedding_model_id=model.id,
            dimension=3,
            normalized=True,
            purpose="document",
            input_sha256=input_hash,
            vector=(1.0, 0.0, 0.0),
        )
        stored, created = uow.embedding_repository.get_or_create(original)
        assert created is True
        uow.commit()

    conflicting = EmbeddingRecord(
        embedding_model_id=model.id,
        dimension=3,
        normalized=True,
        purpose="document",
        input_sha256=input_hash,
        vector=(0.0, 1.0, 0.0),
    )

    with uow_factory() as uow:
        with pytest.raises(EmbeddingStorageConflictError):
            uow.embedding_repository.get_or_create(conflicting)

    # Original vector must remain untouched
    with uow_factory() as uow:
        persisted = uow.embedding_repository.get_by_id(stored.id)
        assert persisted == stored
        assert persisted.vector == (1.0, 0.0, 0.0)


def test_embedding_record_bulk_order_duplicates_and_separation(embedding_env):
    _, uow_factory, _, _ = embedding_env
    identity = make_identity()
    h1, h2, h3 = digest("first"), digest("second"), digest("third")

    with uow_factory() as uow:
        model, _ = uow.model_repository.get_or_create(identity)
        r1 = EmbeddingRecord(
            embedding_model_id=model.id,
            dimension=3,
            normalized=True,
            purpose="document",
            input_sha256=h1,
            vector=(1.0, 0.0, 0.0),
        )
        r2 = EmbeddingRecord(
            embedding_model_id=model.id,
            dimension=3,
            normalized=True,
            purpose="document",
            input_sha256=h2,
            vector=(0.0, 1.0, 0.0),
        )
        q1 = EmbeddingRecord(
            embedding_model_id=model.id,
            dimension=3,
            normalized=True,
            purpose="query",
            input_sha256=h1,
            vector=(0.0, 0.0, 1.0),
        )

        # Duplicate identical r1 in same batch + document/query separation
        results = uow.embedding_repository.get_or_create_many((r2, r1, r1, q1))
        assert len(results) == 4
        assert results[0][0].input_sha256 == h2 and results[0][1] is True
        assert results[1][0].input_sha256 == h1 and results[1][1] is True
        assert results[2][0] == results[1][0] and results[2][1] is False
        assert results[3][0].purpose == "query" and results[3][1] is True
        assert results[3][0].id != results[1][0].id

        found = uow.embedding_repository.get_many_by_keys(
            embedding_model_id=model.id,
            purpose="document",
            input_hashes=(h3, h2, h1, h2),
        )
        assert list(found.keys()) == [h2, h1]
        assert found[h1] == results[1][0]
        assert found[h2] == results[0][0]
        uow.commit()

    # Conflicting duplicate within same batch rejected
    with uow_factory() as uow:
        conflict_r1 = EmbeddingRecord(
            embedding_model_id=model.id,
            dimension=3,
            normalized=True,
            purpose="document",
            input_sha256=h3,
            vector=(1.0, 0.0, 0.0),
        )
        conflict_r2 = EmbeddingRecord(
            embedding_model_id=model.id,
            dimension=3,
            normalized=True,
            purpose="document",
            input_sha256=h3,
            vector=(0.0, 1.0, 0.0),
        )
        with pytest.raises(EmbeddingStorageConflictError):
            uow.embedding_repository.get_or_create_many((conflict_r1, conflict_r2))


def test_embedding_record_rejects_unknown_or_incompatible_model(embedding_env):
    _, uow_factory, _, _ = embedding_env

    with uow_factory() as uow:
        orphan = EmbeddingRecord(
            embedding_model_id=999999,
            dimension=3,
            normalized=True,
            purpose="document",
            input_sha256=digest("orphan"),
            vector=(1.0, 0.0, 0.0),
        )
        with pytest.raises(EmbeddingStorageIntegrityError):
            uow.embedding_repository.get_or_create(orphan)


# ---------------------------------------------------------------------------
# DEV-013.4.4: RepresentationEmbeddingRepository
# ---------------------------------------------------------------------------


def test_representation_bindings_share_vectors_and_preserve_traceability(
    embedding_env,
):
    settings, uow_factory, _, _ = embedding_env
    reps = fetch_representations(settings, limit=5)
    assert len(reps) >= 2

    # Create a second search representation row with identical search_text to reps[0]
    # to verify vector sharing across distinct sources while preserving traceability.
    with connect_database(settings, autocommit=True) as conn:
        other_def = conn.execute(
            """
            SELECT id
            FROM corporate.definitions
            WHERE id <> %s
            ORDER BY id
            LIMIT 1
            """,
            (reps[0]["definition_id"],),
        ).fetchone()
        assert other_def is not None
        shared_rep = conn.execute(
            """
            INSERT INTO corporate.search_representations (
                definition_id,
                representation_type,
                representation_version,
                search_text,
                representation_hash
            )
            VALUES (%s, %s, %s, %s, %s)
            RETURNING id, search_text, input_sha256
            """,
            (
                other_def["id"],
                "A",
                "shared-test",
                reps[0]["search_text"],
                digest("shared-rep-hash"),
            ),
        ).fetchone()

    assert shared_rep["input_sha256"] == reps[0]["input_sha256"]
    assert shared_rep["id"] != reps[0]["id"]

    model_a_id_spec = make_identity(revision="model-a")
    model_b_id_spec = make_identity(revision="model-b")

    with uow_factory() as uow:
        model_a, _ = uow.model_repository.get_or_create(model_a_id_spec)
        model_b, _ = uow.model_repository.get_or_create(model_b_id_spec)

        rec_a, _ = uow.embedding_repository.get_or_create(
            EmbeddingRecord(
                embedding_model_id=model_a.id,
                dimension=3,
                normalized=True,
                purpose="document",
                input_sha256=reps[0]["input_sha256"],
                vector=(1.0, 0.0, 0.0),
            )
        )
        rec_b, _ = uow.embedding_repository.get_or_create(
            EmbeddingRecord(
                embedding_model_id=model_b.id,
                dimension=3,
                normalized=True,
                purpose="document",
                input_sha256=reps[0]["input_sha256"],
                vector=(0.0, 1.0, 0.0),
            )
        )

        b1 = RepresentationEmbedding.from_record(
            search_representation_id=reps[0]["id"],
            input_sha256=reps[0]["input_sha256"],
            record=rec_a,
        )
        b2 = RepresentationEmbedding.from_record(
            search_representation_id=shared_rep["id"],
            input_sha256=shared_rep["input_sha256"],
            record=rec_a,
        )
        b3 = RepresentationEmbedding.from_record(
            search_representation_id=reps[0]["id"],
            input_sha256=reps[0]["input_sha256"],
            record=rec_b,
        )

        results = uow.binding_repository.get_or_create_many((b1, b2, b1, b3))
        assert [flag for _, flag in results] == [True, True, False, True]
        assert results[0][0].embedding_record_id == results[1][0].embedding_record_id
        assert (
            results[0][0].search_representation_id
            != results[1][0].search_representation_id
        )
        uow.commit()

    with uow_factory() as uow:
        found_a = uow.binding_repository.get_many(
            search_representation_ids=(shared_rep["id"], reps[0]["id"], 999999),
            embedding_model_id=model_a.id,
        )
        assert list(found_a.keys()) == [shared_rep["id"], reps[0]["id"]]
        assert found_a[reps[0]["id"]] == b1
        assert found_a[shared_rep["id"]] == b2

        found_b = uow.binding_repository.get(
            search_representation_id=reps[0]["id"],
            embedding_model_id=model_b.id,
        )
        assert found_b == b3


def test_representation_binding_rejects_invalid_source_hash_or_query(embedding_env):
    settings, uow_factory, _, _ = embedding_env
    rep = fetch_representations(settings, limit=1)[0]
    identity = make_identity()

    with uow_factory() as uow:
        model, _ = uow.model_repository.get_or_create(identity)
        query_rec, _ = uow.embedding_repository.get_or_create(
            EmbeddingRecord(
                embedding_model_id=model.id,
                dimension=3,
                normalized=True,
                purpose="query",
                input_sha256=rep["input_sha256"],
                vector=(1.0, 0.0, 0.0),
            )
        )
        wrong_hash_rec, _ = uow.embedding_repository.get_or_create(
            EmbeddingRecord(
                embedding_model_id=model.id,
                dimension=3,
                normalized=True,
                purpose="document",
                input_sha256=digest("unrelated text"),
                vector=(0.0, 1.0, 0.0),
            )
        )
        uow.commit()

    # Query record disguised as document binding rejected by DB FK
    with uow_factory() as uow:
        bad_query_binding = RepresentationEmbedding(
            search_representation_id=rep["id"],
            embedding_model_id=model.id,
            embedding_record_id=query_rec.id,
            input_sha256=rep["input_sha256"],
            purpose="document",
        )
        with pytest.raises(EmbeddingStorageIntegrityError):
            uow.binding_repository.get_or_create(bad_query_binding)

    # Wrong source hash rejected by DB FK
    with uow_factory() as uow:
        bad_hash_binding = RepresentationEmbedding.from_record(
            search_representation_id=rep["id"],
            input_sha256=wrong_hash_rec.input_sha256,
            record=wrong_hash_rec,
        )
        with pytest.raises(EmbeddingStorageIntegrityError):
            uow.binding_repository.get_or_create(bad_hash_binding)


# ---------------------------------------------------------------------------
# DEV-013.4.5: Embedding Unit of Work
# ---------------------------------------------------------------------------


def test_uow_atomic_commit_and_rollback(embedding_env):
    settings, uow_factory, _, _ = embedding_env
    rep = fetch_representations(settings, limit=1)[0]
    identity = make_identity(revision="uow-test")

    # Uncommitted exit rolls back everything
    with uow_factory() as uow:
        model, _ = uow.model_repository.get_or_create(identity)
        rec, _ = uow.embedding_repository.get_or_create(
            EmbeddingRecord(
                embedding_model_id=model.id,
                dimension=3,
                normalized=True,
                purpose="document",
                input_sha256=rep["input_sha256"],
                vector=(1.0, 0.0, 0.0),
            )
        )
        uow.binding_repository.get_or_create(
            RepresentationEmbedding.from_record(
                search_representation_id=rep["id"],
                input_sha256=rep["input_sha256"],
                record=rec,
            )
        )
        # No commit()

    with uow_factory() as uow:
        assert (
            uow.model_repository.get_by_identity(
                config_fingerprint=identity.config_fingerprint,
                artifact_fingerprint=identity.artifact_fingerprint,
            )
            is None
        )

    # Exception rolls back everything
    with pytest.raises(RuntimeError, match="abort"):
        with uow_factory() as uow:
            uow.model_repository.get_or_create(identity)
            raise RuntimeError("abort")

    with uow_factory() as uow:
        assert (
            uow.model_repository.get_by_identity(
                config_fingerprint=identity.config_fingerprint,
                artifact_fingerprint=identity.artifact_fingerprint,
            )
            is None
        )

    # Explicit rollback works and prevents reuse
    uow = uow_factory()
    with uow:
        uow.model_repository.get_or_create(identity)
        uow.rollback()
        with pytest.raises(EmbeddingStorageTransactionError):
            _ = uow.model_repository

    with pytest.raises(EmbeddingStorageTransactionError):
        with uow:
            pass


# ---------------------------------------------------------------------------
# DEV-013.4.6: Persistent Embedding Cache Adapter
# ---------------------------------------------------------------------------


def test_persistent_cache_with_batch_service_and_restart_simulation(embedding_env):
    settings, uow_factory, _, _ = embedding_env
    provider = CountingMockProvider(dimension=8, revision="1", artifact_seed="art-1")
    identity = EmbeddingModelIdentity.from_config(
        provider.config,
        provider.artifact_fingerprint,
    )

    registry = ModelRegistry()
    key = registry.register(provider)
    gateway = ModelGateway(registry, max_batch_size=16)

    query_mem_cache = InMemoryEmbeddingCache(max_entries=32)
    cache = PostgresEmbeddingCache(
        uow_factory,
        identity,
        persist_queries=False,
        query_cache=query_mem_cache,
    )

    service = EmbeddingBatchService(
        gateway,
        BatchPlanner(create_default_batch_policy()),
        cache=cache,
    )

    texts = ("Sıcaklık sensörü.", "Gövde unsuru.", "Sıcaklık sensörü.")
    cold = service.embed(key, texts, purpose="document")
    assert cold.stats.unique_count == 2
    assert cold.stats.duplicate_count == 1
    assert cold.stats.cache_hits == 0
    assert cold.stats.generated_count == 2
    assert len(provider.embed_calls) == 1

    # Simulate full process restart: brand new provider, registry, service, and cache!
    restarted_provider = CountingMockProvider(
        dimension=8,
        revision="1",
        artifact_seed="art-1",
    )
    restarted_registry = ModelRegistry()
    restarted_key = restarted_registry.register(restarted_provider)
    restarted_cache = PostgresEmbeddingCache(uow_factory, identity)
    restarted_service = EmbeddingBatchService(
        ModelGateway(restarted_registry, max_batch_size=16),
        BatchPlanner(create_default_batch_policy()),
        cache=restarted_cache,
    )

    warm = restarted_service.embed(restarted_key, texts, purpose="document")
    assert warm.stats.cache_hits == 2
    assert warm.stats.generated_count == 0
    assert warm.stats.batch_count == 0
    assert restarted_provider.embed_calls == []
    assert restarted_provider.token_calls == 0

    # Float32 vectors match
    for expected, actual in zip(cold.batch.vectors, warm.batch.vectors, strict=True):
        assert actual == to_float32_vector(expected)

    # Different artifact must NOT share cache
    other_provider = CountingMockProvider(
        dimension=8,
        revision="1",
        artifact_seed="art-2",
    )
    other_identity = EmbeddingModelIdentity.from_config(
        other_provider.config,
        other_provider.artifact_fingerprint,
    )
    other_registry = ModelRegistry()
    other_key = other_registry.register(other_provider)
    other_service = EmbeddingBatchService(
        ModelGateway(other_registry, max_batch_size=16),
        BatchPlanner(create_default_batch_policy()),
        cache=PostgresEmbeddingCache(uow_factory, other_identity),
    )
    other_res = other_service.embed(other_key, ("Sıcaklık sensörü.",), purpose="document")
    assert other_res.stats.cache_hits == 0
    assert other_res.stats.generated_count == 1

    # Query embeddings are NOT persisted to PostgreSQL by default
    q_cold = service.embed(key, ("Sıcaklık sensörü.",), purpose="query")
    assert q_cold.stats.generated_count == 1
    with connect_database(settings, autocommit=True) as conn:
        q_count = conn.execute(
            """
            SELECT COUNT(*) AS total
            FROM corporate.embedding_records
            WHERE purpose = 'query'
            """
        ).fetchone()["total"]
    assert q_count == 0

    # Opt-in persistent query caching works and stays isolated from documents
    persistent_query_cache = PostgresEmbeddingCache(
        uow_factory,
        identity,
        persist_queries=True,
    )
    pq_service = EmbeddingBatchService(
        gateway,
        BatchPlanner(create_default_batch_policy()),
        cache=persistent_query_cache,
    )
    pq1 = pq_service.embed(key, ("Sıcaklık sensörü.",), purpose="query")
    assert pq1.stats.cache_hits == 0
    pq2 = pq_service.embed(key, ("Sıcaklık sensörü.",), purpose="query")
    assert pq2.stats.cache_hits == 1
    assert pq2.stats.generated_count == 0


def test_persistent_cache_does_not_write_on_inference_failure(embedding_env):
    settings, uow_factory, _, _ = embedding_env
    provider = CountingMockProvider(dimension=8, revision="fail-test")
    provider.fail_on_call = 1
    identity = EmbeddingModelIdentity.from_config(
        provider.config,
        provider.artifact_fingerprint,
    )
    registry = ModelRegistry()
    key = registry.register(provider)

    service = EmbeddingBatchService(
        ModelGateway(registry, max_batch_size=16),
        BatchPlanner(create_default_batch_policy()),
        cache=PostgresEmbeddingCache(uow_factory, identity),
    )

    with pytest.raises(ModelError):
        service.embed(key, ("Sıcaklık sensörü.",), purpose="document")

    with connect_database(settings, autocommit=True) as conn:
        total = conn.execute(
            "SELECT COUNT(*) AS total FROM corporate.embedding_records"
        ).fetchone()["total"]
    assert total == 0


# ---------------------------------------------------------------------------
# DEV-013.4.7: Idempotency & Real PostgreSQL Concurrency
# ---------------------------------------------------------------------------


def test_concurrent_model_and_record_inserts_are_idempotent(embedding_env):
    _, uow_factory, _, _ = embedding_env
    identity = make_identity(revision="conc-same")
    input_hash = digest("concurrent-same-input")

    # 1. Concurrent model registration
    model_barrier = threading.Barrier(2, timeout=10)

    def register_model():
        with uow_factory() as uow:
            model_barrier.wait()
            model, created = uow.model_repository.get_or_create(identity)
            uow.commit()
            return model, created

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(register_model)
        f2 = pool.submit(register_model)
        (m1, c1), (m2, c2) = f1.result(timeout=15), f2.result(timeout=15)

    assert m1 == m2
    assert sorted((c1, c2)) == [False, True]

    # 2. Concurrent identical embedding record inserts
    rec_barrier = threading.Barrier(2, timeout=10)
    record = EmbeddingRecord(
        embedding_model_id=m1.id,
        dimension=3,
        normalized=True,
        purpose="document",
        input_sha256=input_hash,
        vector=(0.6, 0.8, 0.0),
    )

    def insert_record():
        with uow_factory() as uow:
            rec_barrier.wait()
            stored, created = uow.embedding_repository.get_or_create(record)
            uow.commit()
            return stored, created

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(insert_record)
        f2 = pool.submit(insert_record)
        (r1, rc1), (r2, rc2) = f1.result(timeout=15), f2.result(timeout=15)

    assert r1 == r2
    assert sorted((rc1, rc2)) == [False, True]


def test_concurrent_binding_inserts_are_idempotent(embedding_env):
    settings, uow_factory, _, _ = embedding_env
    rep = fetch_representations(settings, limit=1)[0]
    identity = make_identity(revision="conc-binding")

    with uow_factory() as uow:
        model, _ = uow.model_repository.get_or_create(identity)
        record, _ = uow.embedding_repository.get_or_create(
            EmbeddingRecord(
                embedding_model_id=model.id,
                dimension=3,
                normalized=True,
                purpose="document",
                input_sha256=rep["input_sha256"],
                vector=(1.0, 0.0, 0.0),
            )
        )
        uow.commit()

    binding = RepresentationEmbedding.from_record(
        search_representation_id=rep["id"],
        input_sha256=rep["input_sha256"],
        record=record,
    )
    barrier = threading.Barrier(2, timeout=10)

    def insert_binding():
        with uow_factory() as uow:
            barrier.wait()
            stored, created = uow.binding_repository.get_or_create(binding)
            uow.commit()
            return stored, created

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(insert_binding)
        f2 = pool.submit(insert_binding)
        (b1, c1), (b2, c2) = f1.result(timeout=15), f2.result(timeout=15)

    assert b1 == b2 == binding
    assert sorted((c1, c2)) == [False, True]


def test_concurrent_conflicting_vectors_never_overwrite(embedding_env):
    _, uow_factory, _, _ = embedding_env
    identity = make_identity(revision="conc-conflict")
    input_hash = digest("concurrent-conflict-input")

    with uow_factory() as uow:
        model, _ = uow.model_repository.get_or_create(identity)
        uow.commit()

    rec_a = EmbeddingRecord(
        embedding_model_id=model.id,
        dimension=3,
        normalized=True,
        purpose="document",
        input_sha256=input_hash,
        vector=(1.0, 0.0, 0.0),
    )
    rec_b = EmbeddingRecord(
        embedding_model_id=model.id,
        dimension=3,
        normalized=True,
        purpose="document",
        input_sha256=input_hash,
        vector=(0.0, 1.0, 0.0),
    )
    barrier = threading.Barrier(2, timeout=10)

    def worker(rec: EmbeddingRecord):
        with uow_factory() as uow:
            barrier.wait()
            try:
                stored, created = uow.embedding_repository.get_or_create(rec)
                uow.commit()
                return ("ok", stored, created)
            except EmbeddingStorageConflictError:
                return ("conflict", None, False)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(worker, rec_a)
        f2 = pool.submit(worker, rec_b)
        outcomes = [f1.result(timeout=15), f2.result(timeout=15)]

    statuses = sorted(item[0] for item in outcomes)
    assert statuses == ["conflict", "ok"]

    winner = next(item[1] for item in outcomes if item[0] == "ok")
    with uow_factory() as uow:
        persisted = uow.embedding_repository.get_by_id(winner.id)
        assert persisted == winner


def test_concurrent_commit_and_rollback_preserves_winner(embedding_env):
    _, uow_factory, _, _ = embedding_env
    identity = make_identity(revision="conc-rb")
    input_hash = digest("commit-vs-rollback")

    with uow_factory() as uow:
        model, _ = uow.model_repository.get_or_create(identity)
        uow.commit()

    rec_rollback = EmbeddingRecord(
        embedding_model_id=model.id,
        dimension=3,
        normalized=True,
        purpose="document",
        input_sha256=input_hash,
        vector=(1.0, 0.0, 0.0),
    )
    rec_commit = EmbeddingRecord(
        embedding_model_id=model.id,
        dimension=3,
        normalized=True,
        purpose="document",
        input_sha256=input_hash,
        vector=(0.0, 1.0, 0.0),
    )

    first_inserted = threading.Event()
    second_started = threading.Event()

    def tx_rollback():
        with uow_factory() as uow:
            uow.embedding_repository.get_or_create(rec_rollback)
            first_inserted.set()
            assert second_started.wait(timeout=10)
            uow.rollback()

    def tx_commit():
        assert first_inserted.wait(timeout=10)
        with uow_factory() as uow:
            second_started.set()
            stored, created = uow.embedding_repository.get_or_create(rec_commit)
            uow.commit()
            return stored, created

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_rb = pool.submit(tx_rollback)
        f_cm = pool.submit(tx_commit)
        f_rb.result(timeout=15)
        stored, created = f_cm.result(timeout=15)

    assert created is True
    assert stored.vector == (0.0, 1.0, 0.0)

    with uow_factory() as uow:
        persisted = uow.embedding_repository.get_by_key(
            embedding_model_id=model.id,
            purpose="document",
            input_sha256=input_hash,
        )
        assert persisted == stored


def test_immutability_triggers_reject_updates_on_all_tables(embedding_env):
    settings, uow_factory, _, _ = embedding_env
    rep = fetch_representations(settings, limit=1)[0]
    identity = make_identity(revision="immutable-check")

    with uow_factory() as uow:
        model, _ = uow.model_repository.get_or_create(identity)
        record, _ = uow.embedding_repository.get_or_create(
            EmbeddingRecord(
                embedding_model_id=model.id,
                dimension=3,
                normalized=True,
                purpose="document",
                input_sha256=rep["input_sha256"],
                vector=(1.0, 0.0, 0.0),
            )
        )
        uow.binding_repository.get_or_create(
            RepresentationEmbedding.from_record(
                search_representation_id=rep["id"],
                input_sha256=rep["input_sha256"],
                record=record,
            )
        )
        uow.commit()

    with connect_database(settings, autocommit=True) as conn:
        with pytest.raises(errors.ObjectNotInPrerequisiteState):
            conn.execute(
                """
                UPDATE corporate.embedding_models
                SET model_revision = 'tampered'
                WHERE id = %s
                """,
                (model.id,),
            )

        with pytest.raises(errors.ObjectNotInPrerequisiteState):
            conn.execute(
                """
                UPDATE corporate.embedding_records
                SET embedding = '[0,1,0]'::public.vector
                WHERE id = %s
                """,
                (record.id,),
            )

        with pytest.raises(errors.ObjectNotInPrerequisiteState):
            conn.execute(
                """
                UPDATE corporate.representation_embeddings
                SET input_sha256 = %s
                WHERE search_representation_id = %s
                  AND embedding_model_id = %s
                """,
                (digest("tampered"), rep["id"], model.id),
            )


# ---------------------------------------------------------------------------
# DEV-013.4.8: End-to-End Round-Trip (Mock & Opt-In Real BGE-M3)
# ---------------------------------------------------------------------------


def test_end_to_end_round_trip_with_mock_provider(embedding_env):
    settings, uow_factory, _, _ = embedding_env
    reps = fetch_representations(settings, limit=4)
    assert len(reps) >= 2

    provider = CountingMockProvider(dimension=16, revision="e2e-1")
    identity = EmbeddingModelIdentity.from_config(
        provider.config,
        provider.artifact_fingerprint,
    )
    registry = ModelRegistry()
    key = registry.register(provider)
    gateway = ModelGateway(registry, max_batch_size=16)

    service = EmbeddingBatchService(
        gateway,
        BatchPlanner(create_default_batch_policy()),
    )

    texts = tuple(row["search_text"] for row in reps)
    execution = service.embed(key, texts, purpose="document")

    with uow_factory() as uow:
        model, model_created = uow.model_repository.get_or_create(identity)
        assert model_created is True

        records = tuple(
            EmbeddingRecord.from_batch(
                model,
                execution.batch,
                artifact_fingerprint=execution.artifact_fingerprint,
                index=idx,
            )
            for idx in range(len(reps))
        )
        stored_records = uow.embedding_repository.get_or_create_many(records)

        bindings = tuple(
            RepresentationEmbedding.from_record(
                search_representation_id=rep["id"],
                input_sha256=rep["input_sha256"],
                record=stored_record,
            )
            for rep, (stored_record, _) in zip(reps, stored_records, strict=True)
        )
        stored_bindings = uow.binding_repository.get_or_create_many(bindings)
        assert all(created for _, created in stored_bindings)
        uow.commit()

    # Fresh connection read-back & domain validation
    with uow_factory() as uow:
        read_model = uow.model_repository.get_by_id(model.id)
        assert read_model == model

        read_bindings = uow.binding_repository.get_many(
            search_representation_ids=tuple(rep["id"] for rep in reps),
            embedding_model_id=model.id,
        )
        assert len(read_bindings) == len(reps)

        for idx, rep in enumerate(reps):
            binding = read_bindings[rep["id"]]
            stored_rec = uow.embedding_repository.get_by_id(
                binding.embedding_record_id
            )
            assert stored_rec is not None
            assert stored_rec.input_sha256 == rep["input_sha256"]
            assert stored_rec.vector == to_float32_vector(
                execution.batch.vectors[idx]
            )

    # Persistent cache hit on a fresh service & cache instance (0 provider calls)
    fresh_provider = CountingMockProvider(dimension=16, revision="e2e-1")
    fresh_registry = ModelRegistry()
    fresh_key = fresh_registry.register(fresh_provider)
    fresh_cache = PostgresEmbeddingCache(uow_factory, identity)
    fresh_service = EmbeddingBatchService(
        ModelGateway(fresh_registry, max_batch_size=16),
        BatchPlanner(create_default_batch_policy()),
        cache=fresh_cache,
    )

    cached = fresh_service.embed(fresh_key, texts, purpose="document")
    assert cached.stats.cache_hits == cached.stats.unique_count
    assert cached.stats.generated_count == 0
    assert fresh_provider.embed_calls == []
    assert fresh_provider.token_calls == 0

    # Verify direct cache key lookup
    first_key = EmbeddingCacheKey(
        config_fingerprint=identity.config_fingerprint,
        artifact_fingerprint=identity.artifact_fingerprint,
        purpose="document",
        input_sha256=reps[0]["input_sha256"],
    )
    assert fresh_cache.get(first_key) == to_float32_vector(
        execution.batch.vectors[0]
    )


@pytest.mark.skipif(
    os.getenv("RUN_EMBEDDING_TESTS") != "1",
    reason="Real BGE-M3 embedding persistence tests are opt-in.",
)
def test_end_to_end_round_trip_with_real_bge_m3(embedding_env):
    from packages.models.providers.bge_m3 import (
        BgeM3EmbeddingProvider,
        create_bge_config,
    )

    settings, uow_factory, _, _ = embedding_env
    reps = fetch_representations(settings, limit=3)
    assert len(reps) >= 2

    root = Path(__file__).resolve().parents[2]
    artifact_path = (
        root
        / "storage/models/bge-m3"
        / "5617a9f61b028005a4858fdac845db406aefb181"
        / "runtime"
    )

    provider = BgeM3EmbeddingProvider(
        create_bge_config(),
        artifact_path,
        max_batch_size=8,
    )
    identity = EmbeddingModelIdentity.from_config(
        provider.config,
        provider.artifact_fingerprint,
    )

    registry = ModelRegistry()
    key = registry.register(provider)
    gateway = ModelGateway(registry, max_batch_size=8)

    cache = PostgresEmbeddingCache(uow_factory, identity)
    service = EmbeddingBatchService(
        gateway,
        BatchPlanner(create_default_batch_policy()),
        cache=cache,
    )

    texts = tuple(row["search_text"] for row in reps)
    cold = service.embed(key, texts, purpose="document")

    assert cold.stats.generated_count == cold.stats.unique_count
    assert len(cold.batch.vectors) == len(reps)

    for vector in cold.batch.vectors:
        assert len(vector) == 1024
        assert all(math.isfinite(value) for value in vector)
        assert math.isclose(math.hypot(*vector), 1.0, abs_tol=1e-3)

    # Bind persisted vectors to search_representations in one transaction
    with uow_factory() as uow:
        model = uow.model_repository.get_by_identity(
            config_fingerprint=identity.config_fingerprint,
            artifact_fingerprint=identity.artifact_fingerprint,
        )
        assert model is not None
        assert model.config.dimension == 1024

        records_by_hash = uow.embedding_repository.get_many_by_keys(
            embedding_model_id=model.id,
            purpose="document",
            input_hashes=tuple(row["input_sha256"] for row in reps),
        )
        bindings = tuple(
            RepresentationEmbedding.from_record(
                search_representation_id=row["id"],
                input_sha256=row["input_sha256"],
                record=records_by_hash[row["input_sha256"]],
            )
            for row in reps
        )
        uow.binding_repository.get_or_create_many(bindings)
        uow.commit()

    # Read back on new connection and verify exact float32 round-trip
    with uow_factory() as uow:
        for idx, row in enumerate(reps):
            stored = uow.embedding_repository.get_by_key(
                embedding_model_id=model.id,
                purpose="document",
                input_sha256=row["input_sha256"],
            )
            assert stored is not None
            assert len(stored.vector) == 1024
            assert stored.vector == to_float32_vector(cold.batch.vectors[idx])
            assert math.isclose(math.hypot(*stored.vector), 1.0, abs_tol=1e-3)

    # Fresh cache instance hits PostgreSQL without invoking GPU
    warm_cache = PostgresEmbeddingCache(uow_factory, identity)
    warm_service = EmbeddingBatchService(
        gateway,
        BatchPlanner(create_default_batch_policy()),
        cache=warm_cache,
    )
    warm = warm_service.embed(key, texts, purpose="document")
    assert warm.stats.cache_hits == warm.stats.unique_count
    assert warm.stats.generated_count == 0
    assert warm.stats.batch_count == 0
    for cold_vec, warm_vec in zip(
        cold.batch.vectors,
        warm.batch.vectors,
        strict=True,
    ):
        assert warm_vec == to_float32_vector(cold_vec)


# ---------------------------------------------------------------------------
# DEV-013.4-CLOSE: Lifecycle, Rollback-Only, Bulk Concurrency Hardening
# ---------------------------------------------------------------------------


def test_stale_repository_references_rejected_after_commit_rollback_exit(
    embedding_env,
):
    _, uow_factory, _, _ = embedding_env
    identity = make_identity(revision="stale-ref")

    # 1. After commit
    with uow_factory() as uow:
        model_repo = uow.model_repository
        rec_repo = uow.embedding_repository
        bind_repo = uow.binding_repository
        model, _ = model_repo.get_or_create(identity)
        uow.commit()

        with pytest.raises(EmbeddingStorageTransactionError):
            model_repo.get_by_id(model.id)
        with pytest.raises(EmbeddingStorageTransactionError):
            rec_repo.get_by_id(1)
        with pytest.raises(EmbeddingStorageTransactionError):
            bind_repo.get(search_representation_id=1, embedding_model_id=model.id)

    # 2. After rollback
    with uow_factory() as uow:
        rec_repo = uow.embedding_repository
        uow.rollback()
        with pytest.raises(EmbeddingStorageTransactionError):
            rec_repo.get_by_id(1)

    # 3. After context exit
    with uow_factory() as uow:
        model_repo = uow.model_repository
    with pytest.raises(EmbeddingStorageTransactionError):
        model_repo.get_by_id(model.id)


def test_aborted_postgres_transaction_cannot_commit(embedding_env):
    _, uow_factory, _, _ = embedding_env
    identity = make_identity(revision="aborted-tx")

    with uow_factory() as uow:
        uow.model_repository.get_or_create(identity)
        # Trigger a PostgreSQL FK violation -> puts PG connection in INERROR
        orphan = EmbeddingRecord(
            embedding_model_id=999999,
            dimension=3,
            normalized=True,
            purpose="document",
            input_sha256=digest("aborted-orphan"),
            vector=(1.0, 0.0, 0.0),
        )
        with pytest.raises(EmbeddingStorageIntegrityError):
            uow.embedding_repository.get_or_create(orphan)

        with pytest.raises(EmbeddingStorageTransactionError):
            uow.commit()

    # Model created before the error must NOT have been committed
    with uow_factory() as uow:
        assert (
            uow.model_repository.get_by_identity(
                config_fingerprint=identity.config_fingerprint,
                artifact_fingerprint=identity.artifact_fingerprint,
            )
            is None
        )


def test_caught_bulk_record_conflict_cannot_partially_commit(embedding_env):
    _, uow_factory, _, _ = embedding_env
    identity = make_identity(revision="bulk-rollback-only")
    existing_hash = digest("existing-record-hash")
    new_hash = digest("new-record-hash")

    with uow_factory() as uow:
        model, _ = uow.model_repository.get_or_create(identity)
        original = EmbeddingRecord(
            embedding_model_id=model.id,
            dimension=3,
            normalized=True,
            purpose="document",
            input_sha256=existing_hash,
            vector=(1.0, 0.0, 0.0),
        )
        stored_original, _ = uow.embedding_repository.get_or_create(original)
        uow.commit()

    new_record = EmbeddingRecord(
        embedding_model_id=model.id,
        dimension=3,
        normalized=True,
        purpose="document",
        input_sha256=new_hash,
        vector=(0.0, 0.0, 1.0),
    )
    conflicting_record = EmbeddingRecord(
        embedding_model_id=model.id,
        dimension=3,
        normalized=True,
        purpose="document",
        input_sha256=existing_hash,
        vector=(0.0, 1.0, 0.0),
    )

    with uow_factory() as uow:
        with pytest.raises(EmbeddingStorageConflictError):
            uow.embedding_repository.get_or_create_many(
                (new_record, conflicting_record)
            )
        # Even if caller catches the conflict, commit MUST be rejected
        with pytest.raises(EmbeddingStorageTransactionError):
            uow.commit()

    # Verify atomicity: new_record was NOT persisted and original is unchanged
    with uow_factory() as uow:
        assert (
            uow.embedding_repository.get_by_key(
                embedding_model_id=model.id,
                purpose="document",
                input_sha256=new_hash,
            )
            is None
        )
        persisted = uow.embedding_repository.get_by_id(stored_original.id)
        assert persisted == stored_original


def test_caught_binding_batch_conflict_cannot_partially_commit(embedding_env):
    settings, uow_factory, _, _ = embedding_env
    reps = fetch_representations(settings, limit=2)
    assert len(reps) == 2

    identity = make_identity(revision="binding-rollback-only")

    with uow_factory() as uow:
        model, _ = uow.model_repository.get_or_create(identity)
        rec0, _ = uow.embedding_repository.get_or_create(
            EmbeddingRecord(
                embedding_model_id=model.id,
                dimension=3,
                normalized=True,
                purpose="document",
                input_sha256=reps[0]["input_sha256"],
                vector=(1.0, 0.0, 0.0),
            )
        )
        rec1, _ = uow.embedding_repository.get_or_create(
            EmbeddingRecord(
                embedding_model_id=model.id,
                dimension=3,
                normalized=True,
                purpose="document",
                input_sha256=reps[1]["input_sha256"],
                vector=(0.0, 1.0, 0.0),
            )
        )
        # Pre-existing binding for reps[0]
        original_binding = RepresentationEmbedding.from_record(
            search_representation_id=reps[0]["id"],
            input_sha256=reps[0]["input_sha256"],
            record=rec0,
        )
        uow.binding_repository.get_or_create(original_binding)
        uow.commit()

    # Batch has a valid new binding for reps[1] AND a conflicting binding for reps[0]
    # (same PK (reps[0].id, model.id) but pointing to rec1 instead of rec0).
    new_binding = RepresentationEmbedding.from_record(
        search_representation_id=reps[1]["id"],
        input_sha256=reps[1]["input_sha256"],
        record=rec1,
    )
    conflicting_binding = RepresentationEmbedding(
        search_representation_id=reps[0]["id"],
        embedding_model_id=model.id,
        embedding_record_id=rec1.id,
        input_sha256=reps[0]["input_sha256"],
        purpose="document",
    )

    with uow_factory() as uow:
        # Either DB FK or read-back conflict raises a critical persistence error
        with pytest.raises(
            (EmbeddingStorageConflictError, EmbeddingStorageIntegrityError)
        ):
            uow.binding_repository.get_or_create_many(
                (new_binding, conflicting_binding)
            )
        with pytest.raises(EmbeddingStorageTransactionError):
            uow.commit()

    # Verify reps[1] binding was NOT partially committed and reps[0] is unchanged
    with uow_factory() as uow:
        assert (
            uow.binding_repository.get(
                search_representation_id=reps[1]["id"],
                embedding_model_id=model.id,
            )
            is None
        )
        assert (
            uow.binding_repository.get(
                search_representation_id=reps[0]["id"],
                embedding_model_id=model.id,
            )
            == original_binding
        )


def test_concurrent_reversed_order_embedding_batches(embedding_env):
    _, uow_factory, _, _ = embedding_env
    identity = make_identity(revision="conc-bulk-rec")

    with uow_factory() as uow:
        model, _ = uow.model_repository.get_or_create(identity)
        uow.commit()

    records_forward = tuple(
        EmbeddingRecord(
            embedding_model_id=model.id,
            dimension=3,
            normalized=True,
            purpose="document",
            input_sha256=digest(f"bulk-item-{idx}"),
            vector=(1.0, 0.0, 0.0) if idx % 2 == 0 else (0.0, 1.0, 0.0),
        )
        for idx in range(6)
    )
    records_reversed = tuple(reversed(records_forward))
    barrier = threading.Barrier(2, timeout=10)

    def run_batch(batch):
        with uow_factory() as uow:
            uow._connection.execute("SET LOCAL lock_timeout = '5s'")
            uow._connection.execute("SET LOCAL statement_timeout = '10s'")
            barrier.wait()
            results = uow.embedding_repository.get_or_create_many(batch)
            uow.commit()
            return results

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(run_batch, records_forward)
        f2 = pool.submit(run_batch, records_reversed)
        res_fwd = f1.result(timeout=15)
        res_rev = f2.result(timeout=15)

    # Both batches preserve their own input order and reference the exact same IDs
    assert [r.input_sha256 for r, _ in res_fwd] == [
        r.input_sha256 for r in records_forward
    ]
    assert [r.input_sha256 for r, _ in res_rev] == [
        r.input_sha256 for r in records_reversed
    ]
    assert [r.id for r, _ in res_fwd] == list(reversed([r.id for r, _ in res_rev]))


def test_concurrent_reversed_order_binding_batches(embedding_env):
    settings, uow_factory, _, _ = embedding_env
    reps = fetch_representations(settings, limit=4)
    assert len(reps) >= 3

    identity = make_identity(revision="conc-bulk-bind")

    with uow_factory() as uow:
        model, _ = uow.model_repository.get_or_create(identity)
        records = tuple(
            EmbeddingRecord(
                embedding_model_id=model.id,
                dimension=3,
                normalized=True,
                purpose="document",
                input_sha256=rep["input_sha256"],
                vector=(1.0, 0.0, 0.0),
            )
            for rep in reps
        )
        stored = uow.embedding_repository.get_or_create_many(records)
        uow.commit()

    bindings_forward = tuple(
        RepresentationEmbedding.from_record(
            search_representation_id=rep["id"],
            input_sha256=rep["input_sha256"],
            record=stored_rec,
        )
        for rep, (stored_rec, _) in zip(reps, stored, strict=True)
    )
    bindings_reversed = tuple(reversed(bindings_forward))
    barrier = threading.Barrier(2, timeout=10)

    def run_batch(batch):
        with uow_factory() as uow:
            uow._connection.execute("SET LOCAL lock_timeout = '5s'")
            uow._connection.execute("SET LOCAL statement_timeout = '10s'")
            barrier.wait()
            results = uow.binding_repository.get_or_create_many(batch)
            uow.commit()
            return results

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(run_batch, bindings_forward)
        f2 = pool.submit(run_batch, bindings_reversed)
        res_fwd = f1.result(timeout=15)
        res_rev = f2.result(timeout=15)

    assert [b for b, _ in res_fwd] == list(bindings_forward)
    assert [b for b, _ in res_rev] == list(bindings_reversed)


def test_concurrent_reversed_order_cache_model_groups(embedding_env):
    _, uow_factory, _, _ = embedding_env
    id_a = make_identity(revision="cache-group-a", artifact_seed="art-a")
    id_b = make_identity(revision="cache-group-b", artifact_seed="art-b")

    key_a = EmbeddingCacheKey(
        config_fingerprint=id_a.config_fingerprint,
        artifact_fingerprint=id_a.artifact_fingerprint,
        purpose="document",
        input_sha256=digest("shared-group-text"),
    )
    key_b = EmbeddingCacheKey(
        config_fingerprint=id_b.config_fingerprint,
        artifact_fingerprint=id_b.artifact_fingerprint,
        purpose="document",
        input_sha256=digest("shared-group-text"),
    )

    vec_a = (1.0, 0.0, 0.0)
    vec_b = (0.0, 1.0, 0.0)

    cache_1 = PostgresEmbeddingCache(uow_factory, (id_a, id_b))
    cache_2 = PostgresEmbeddingCache(uow_factory, (id_b, id_a))
    barrier = threading.Barrier(2, timeout=10)

    def write_entries(cache, entries):
        barrier.wait()
        cache.put_many(entries)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(write_entries, cache_1, ((key_a, vec_a), (key_b, vec_b)))
        f2 = pool.submit(write_entries, cache_2, ((key_b, vec_b), (key_a, vec_a)))
        f1.result(timeout=15)
        f2.result(timeout=15)

    fresh_cache = PostgresEmbeddingCache(uow_factory, (id_a, id_b))
    fetched = fresh_cache.get_many((key_a, key_b))
    assert fetched[key_a] == vec_a
    assert fetched[key_b] == vec_b


def test_persistent_cache_multi_batch_failure_persists_nothing(embedding_env):
    settings, uow_factory, _, _ = embedding_env
    provider = CountingMockProvider(dimension=8, revision="multi-batch-fail")
    provider.fail_on_call = 2  # First batch succeeds, second batch fails!
    identity = EmbeddingModelIdentity.from_config(
        provider.config,
        provider.artifact_fingerprint,
    )
    registry = ModelRegistry()
    key = registry.register(provider)
    # max_batch_size=1 forces 2 separate gateway.embed() calls for 2 unique texts
    gateway = ModelGateway(registry, max_batch_size=1)

    service = EmbeddingBatchService(
        gateway,
        BatchPlanner(create_default_batch_policy()),
        cache=PostgresEmbeddingCache(uow_factory, identity),
    )

    with pytest.raises(ModelError):
        service.embed(
            key,
            ("Birinci teknik unsur.", "İkinci teknik unsur."),
            purpose="document",
        )

    assert len(provider.embed_calls) == 2

    with connect_database(settings, autocommit=True) as conn:
        total = conn.execute(
            "SELECT COUNT(*) AS total FROM corporate.embedding_records"
        ).fetchone()["total"]
    assert total == 0

