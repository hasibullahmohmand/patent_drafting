"""Unit tests for PostgreSQL embedding persistence repositories, UoW, and cache."""

import hashlib
import math
from types import SimpleNamespace

import psycopg
import pytest
from patent_api.config import DatabaseSettings
from patent_api.repositories.embedding_cache import PostgresEmbeddingCache
from patent_api.repositories.embedding_model_repository import (
    PostgresEmbeddingModelRepository,
)
from patent_api.repositories.embedding_repository import (
    PostgresEmbeddingRecordRepository,
    PostgresRepresentationEmbeddingRepository,
    format_pgvector,
    parse_pgvector,
)
from patent_api.repositories.embedding_unit_of_work import (
    PostgresEmbeddingUnitOfWork,
)
from psycopg.pq import TransactionStatus

from packages.domain.embedding_storage import (
    EmbeddingModelIdentity,
    StoredEmbeddingModel,
    StoredEmbeddingRecord,
    to_float32_vector,
)
from packages.domain.embeddings import EmbeddingConfig
from packages.models.batch_service import EmbeddingBatchService
from packages.models.batching import BatchPlanner, create_default_batch_policy
from packages.models.cache import EmbeddingCacheKey, InMemoryEmbeddingCache
from packages.models.gateway import ModelGateway
from packages.models.providers.mock_embedding import MockEmbeddingProvider
from packages.models.registry import ModelRegistry
from packages.rag.embedding_errors import (
    EmbeddingStorageDatabaseError,
    EmbeddingStorageIntegrityError,
    EmbeddingStorageTransactionError,
    EmbeddingStorageValidationError,
)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_config(**overrides) -> EmbeddingConfig:
    data = {
        "model_id": "test-model",
        "revision": "rev-1",
        "provider_id": "test-provider",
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


def make_identity(**overrides) -> EmbeddingModelIdentity:
    config = make_config(**overrides)
    return EmbeddingModelIdentity.from_config(
        config,
        digest("artifact-v1"),
    )


class FakeConnection:
    def __init__(
        self,
        *,
        autocommit: bool = False,
        transaction_status: TransactionStatus = TransactionStatus.INTRANS,
    ) -> None:
        self.autocommit = autocommit
        self.committed = False
        self.rolled_back = False
        self.closed = False
        self.isolation_level = None
        self.info = SimpleNamespace(transaction_status=transaction_status)

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True

    def close(self) -> None:
        self.closed = True


# Vector serialization / deserialization


def test_pgvector_round_trip_preserves_float32():
    vector = (0.6, 0.8, 0.0)
    formatted = format_pgvector(vector)
    parsed = parse_pgvector(formatted)
    assert parsed == to_float32_vector(vector)


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "",
        "[]",
        "1,2,3",
        "[1,nan,0]",
        "[1,inf,0]",
        "[1,abc,0]",
        123,
    ],
)
def test_parse_pgvector_rejects_corrupt_values(raw):
    with pytest.raises(EmbeddingStorageIntegrityError):
        parse_pgvector(raw)


# Transactional boundary enforcement


def test_repositories_reject_autocommit_connection():
    conn = FakeConnection(autocommit=True)

    with pytest.raises(EmbeddingStorageTransactionError):
        PostgresEmbeddingModelRepository(conn)

    with pytest.raises(EmbeddingStorageTransactionError):
        PostgresEmbeddingRecordRepository(conn)

    with pytest.raises(EmbeddingStorageTransactionError):
        PostgresRepresentationEmbeddingRepository(conn)


# Input validation on repositories


def test_model_repository_validates_inputs():
    repo = PostgresEmbeddingModelRepository(FakeConnection())

    for bad_id in (0, -1, True, "1"):
        with pytest.raises(EmbeddingStorageValidationError):
            repo.get_by_id(bad_id)

    with pytest.raises(EmbeddingStorageValidationError):
        repo.get_by_identity(
            config_fingerprint="not-a-hash",
            artifact_fingerprint=digest("a"),
        )

    with pytest.raises(EmbeddingStorageValidationError):
        repo.get_or_create("not-an-identity")  # type: ignore[arg-type]


def test_model_repository_map_detects_corrupt_rows():
    config = make_config()
    valid_row = {
        "id": 1,
        "model_id": config.model_id,
        "model_revision": config.revision,
        "config_fingerprint": config.fingerprint,
        "artifact_fingerprint": digest("artifact"),
        "dimension": config.dimension,
        "normalized": config.normalized,
        "configuration": config.model_dump(mode="json"),
    }

    mapped = PostgresEmbeddingModelRepository._map_model(valid_row)
    assert mapped.id == 1
    assert mapped.config == config

    # Non-dict configuration
    with pytest.raises(EmbeddingStorageIntegrityError):
        PostgresEmbeddingModelRepository._map_model(
            {**valid_row, "configuration": "invalid"}
        )

    # Fingerprint mismatch
    with pytest.raises(EmbeddingStorageIntegrityError):
        PostgresEmbeddingModelRepository._map_model(
            {**valid_row, "config_fingerprint": digest("other")}
        )

    # Dimension column mismatch
    with pytest.raises(EmbeddingStorageIntegrityError):
        PostgresEmbeddingModelRepository._map_model(
            {**valid_row, "dimension": 99}
        )


def test_record_repository_validates_inputs():
    repo = PostgresEmbeddingRecordRepository(FakeConnection())

    with pytest.raises(EmbeddingStorageValidationError):
        repo.get_by_id(0)

    with pytest.raises(EmbeddingStorageValidationError):
        repo.get_by_key(
            embedding_model_id=1,
            purpose="invalid",  # type: ignore[arg-type]
            input_sha256=digest("x"),
        )

    with pytest.raises(EmbeddingStorageValidationError):
        repo.get_many_by_keys(
            embedding_model_id=1,
            purpose="document",
            input_hashes=[digest("x")],  # type: ignore[arg-type]
        )

    assert (
        repo.get_many_by_keys(
            embedding_model_id=1,
            purpose="document",
            input_hashes=(),
        )
        == {}
    )
    assert repo.get_or_create_many(()) == ()


def test_binding_repository_validates_inputs():
    repo = PostgresRepresentationEmbeddingRepository(FakeConnection())

    with pytest.raises(EmbeddingStorageValidationError):
        repo.get(search_representation_id=0, embedding_model_id=1)

    with pytest.raises(EmbeddingStorageValidationError):
        repo.get_many(
            search_representation_ids=[1],  # type: ignore[arg-type]
            embedding_model_id=1,
        )

    assert (
        repo.get_many(
            search_representation_ids=(),
            embedding_model_id=1,
        )
        == {}
    )
    assert repo.get_or_create_many(()) == ()


# Unit of Work lifecycle unit tests


def test_uow_lifecycle_and_error_handling(monkeypatch):
    fake_conn = FakeConnection()
    monkeypatch.setattr(
        "patent_api.repositories.embedding_unit_of_work.connect_database",
        lambda settings, autocommit=False: fake_conn,
    )

    settings = DatabaseSettings(
        host="127.0.0.1",
        port=5432,
        database="test_db",
        user="test_user",
        password="super-secret-password",
    )

    uow = PostgresEmbeddingUnitOfWork(settings)

    # Inactive access rejected
    with pytest.raises(EmbeddingStorageTransactionError):
        _ = uow.model_repository
    with pytest.raises(EmbeddingStorageTransactionError):
        uow.commit()

    with uow as active:
        assert active.model_repository is not None
        assert active.embedding_repository is not None
        assert active.binding_repository is not None

        # Re-entering active UoW rejected
        with pytest.raises(EmbeddingStorageTransactionError):
            uow.__enter__()

        active.commit()
        assert fake_conn.committed is True

        # Accessing repository after commit rejected
        with pytest.raises(EmbeddingStorageTransactionError):
            _ = active.embedding_repository

    assert fake_conn.closed is True
    assert fake_conn.rolled_back is False

    # Reuse of completed UoW rejected
    with pytest.raises(EmbeddingStorageTransactionError):
        with uow:
            pass


def test_uow_rolls_back_on_uncommitted_exit(monkeypatch):
    fake_conn = FakeConnection()
    monkeypatch.setattr(
        "patent_api.repositories.embedding_unit_of_work.connect_database",
        lambda settings, autocommit=False: fake_conn,
    )
    settings = DatabaseSettings(
        host="127.0.0.1",
        port=5432,
        database="test_db",
        user="test_user",
        password="super-secret-password",
    )

    with PostgresEmbeddingUnitOfWork(settings):
        pass

    assert fake_conn.rolled_back is True
    assert fake_conn.closed is True


def test_uow_masks_connection_secrets_on_failure(monkeypatch):
    def fail_connect(settings, autocommit=False):
        raise psycopg.OperationalError(
            "connection failed for password=super-secret-password"
        )

    monkeypatch.setattr(
        "patent_api.repositories.embedding_unit_of_work.connect_database",
        fail_connect,
    )
    settings = DatabaseSettings(
        host="127.0.0.1",
        port=5432,
        database="test_db",
        user="test_user",
        password="super-secret-password",
    )

    with pytest.raises(EmbeddingStorageDatabaseError) as exc:
        with PostgresEmbeddingUnitOfWork(settings):
            pass

    assert "super-secret-password" not in str(exc.value)
    assert exc.value.__cause__ is None


# Persistent cache adapter unit tests (using in-memory fake UoW)


class FakeModelRepo:
    def __init__(self, store):
        self._store = store

    def get_by_identity(self, *, config_fingerprint, artifact_fingerprint):
        return self._store.models.get((config_fingerprint, artifact_fingerprint))

    def get_or_create(self, identity):
        pair = (identity.config_fingerprint, identity.artifact_fingerprint)
        existing = self._store.models.get(pair)
        if existing is not None:
            return existing, False
        model_id = len(self._store.models) + 1
        stored = StoredEmbeddingModel(
            id=model_id,
            config=identity.config,
            config_fingerprint=identity.config_fingerprint,
            artifact_fingerprint=identity.artifact_fingerprint,
        )
        self._store.models[pair] = stored
        return stored, True


class FakeRecordRepo:
    def __init__(self, store):
        self._store = store

    def get_many_by_keys(self, *, embedding_model_id, purpose, input_hashes):
        result = {}
        for h in input_hashes:
            rec = self._store.records.get((embedding_model_id, purpose, h))
            if rec is not None:
                result[h] = rec
        return result

    def get_or_create_many(self, records):
        out = []
        for rec in records:
            key = (rec.embedding_model_id, rec.purpose, rec.input_sha256)
            existing = self._store.records.get(key)
            if existing is not None:
                out.append((existing, False))
            else:
                stored = StoredEmbeddingRecord(
                    id=len(self._store.records) + 1,
                    **rec.model_dump(),
                )
                self._store.records[key] = stored
                out.append((stored, True))
        return tuple(out)


class FakeUoW:
    def __init__(self, store):
        self._store = store
        self.model_repository = FakeModelRepo(store)
        self.embedding_repository = FakeRecordRepo(store)
        self.binding_repository = None

    def __enter__(self):
        self._store.tx_count += 1
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return None

    def commit(self):
        self._store.commit_count += 1

    def rollback(self):
        pass


def test_persistent_cache_query_policy_and_batch_service():
    store = SimpleNamespace(models={}, records={}, tx_count=0, commit_count=0)
    provider = MockEmbeddingProvider(dimension=8)
    identity = EmbeddingModelIdentity.from_config(
        provider.config,
        provider.artifact_fingerprint,
    )
    query_cache = InMemoryEmbeddingCache(max_entries=16)

    cache = PostgresEmbeddingCache(
        lambda: FakeUoW(store),
        identity,
        persist_queries=False,
        query_cache=query_cache,
    )

    registry = ModelRegistry()
    key = registry.register(provider)
    service = EmbeddingBatchService(
        ModelGateway(registry, max_batch_size=16),
        BatchPlanner(create_default_batch_policy()),
        cache=cache,
    )

    # Document embeddings persist in one read tx + one atomic write tx
    doc_res = service.embed(key, ("sensor", "valve"), purpose="document")
    assert doc_res.stats.generated_count == 2
    assert len(store.records) == 2
    assert store.commit_count == 1

    # Query embeddings do NOT persist to DB, but use in-memory query_cache
    q1 = service.embed(key, ("sensor",), purpose="query")
    assert q1.stats.generated_count == 1
    assert len(store.records) == 2
    assert len(query_cache) == 1

    q2 = service.embed(key, ("sensor",), purpose="query")
    assert q2.stats.cache_hits == 1
    assert q2.stats.generated_count == 0
    assert len(store.records) == 2


def test_persistent_cache_rejects_unregistered_identity_and_invalid_vector():
    store = SimpleNamespace(models={}, records={}, tx_count=0, commit_count=0)
    identity = make_identity()
    cache = PostgresEmbeddingCache(lambda: FakeUoW(store), identity)

    unknown_key = EmbeddingCacheKey(
        config_fingerprint=digest("unknown-config"),
        artifact_fingerprint=identity.artifact_fingerprint,
        purpose="document",
        input_sha256=digest("text"),
    )
    with pytest.raises(EmbeddingStorageValidationError):
        cache.get(unknown_key)

    with pytest.raises(EmbeddingStorageValidationError):
        cache.put(unknown_key, (1.0, 0.0, 0.0))

    valid_key = EmbeddingCacheKey(
        config_fingerprint=identity.config_fingerprint,
        artifact_fingerprint=identity.artifact_fingerprint,
        purpose="document",
        input_sha256=digest("text"),
    )
    with pytest.raises(EmbeddingStorageValidationError):
        cache.put(valid_key, (0.0, 0.0, 0.0))

    with pytest.raises(EmbeddingStorageValidationError):
        cache.put(valid_key, (math.nan, 0.0, 0.0))


def test_repository_references_invalidated_after_commit_rollback_and_exit(monkeypatch):
    settings = DatabaseSettings(
        host="127.0.0.1",
        port=5432,
        database="test_db",
        user="test_user",
        password="secret",
    )

    # 1. After commit
    conn1 = FakeConnection()
    monkeypatch.setattr(
        "patent_api.repositories.embedding_unit_of_work.connect_database",
        lambda s, autocommit=False: conn1,
    )
    with PostgresEmbeddingUnitOfWork(settings) as uow:
        model_repo = uow.model_repository
        rec_repo = uow.embedding_repository
        bind_repo = uow.binding_repository
        uow.commit()

        with pytest.raises(EmbeddingStorageTransactionError):
            model_repo.get_by_id(1)
        with pytest.raises(EmbeddingStorageTransactionError):
            rec_repo.get_by_id(1)
        with pytest.raises(EmbeddingStorageTransactionError):
            bind_repo.get(search_representation_id=1, embedding_model_id=1)

    # 2. After rollback
    conn2 = FakeConnection()
    monkeypatch.setattr(
        "patent_api.repositories.embedding_unit_of_work.connect_database",
        lambda s, autocommit=False: conn2,
    )
    with PostgresEmbeddingUnitOfWork(settings) as uow:
        rec_repo = uow.embedding_repository
        uow.rollback()
        with pytest.raises(EmbeddingStorageTransactionError):
            rec_repo.get_by_id(1)

    # 3. After context exit
    conn3 = FakeConnection()
    monkeypatch.setattr(
        "patent_api.repositories.embedding_unit_of_work.connect_database",
        lambda s, autocommit=False: conn3,
    )
    with PostgresEmbeddingUnitOfWork(settings) as uow:
        model_repo = uow.model_repository
    with pytest.raises(EmbeddingStorageTransactionError):
        model_repo.get_by_id(1)


def test_aborted_transaction_commit_rejected_unit(monkeypatch):
    conn = FakeConnection()
    monkeypatch.setattr(
        "patent_api.repositories.embedding_unit_of_work.connect_database",
        lambda s, autocommit=False: conn,
    )
    settings = DatabaseSettings(
        host="127.0.0.1",
        port=5432,
        database="test_db",
        user="test_user",
        password="secret",
    )

    with PostgresEmbeddingUnitOfWork(settings) as uow:
        conn.info.transaction_status = TransactionStatus.INERROR
        with pytest.raises(EmbeddingStorageTransactionError):
            uow.commit()

    assert conn.committed is False
    assert conn.rolled_back is True
    assert conn.closed is True


def test_bigint_bounds_and_unhashable_bulk_inputs_rejected():
    conn = FakeConnection()
    model_repo = PostgresEmbeddingModelRepository(conn)
    rec_repo = PostgresEmbeddingRecordRepository(conn)
    bind_repo = PostgresRepresentationEmbeddingRepository(conn)

    too_large = 1 << 63  # 2^63 exceeds PostgreSQL BIGINT max (2^63 - 1)

    with pytest.raises(EmbeddingStorageValidationError):
        model_repo.get_by_id(too_large)

    with pytest.raises(EmbeddingStorageValidationError):
        rec_repo.get_by_id(too_large)

    with pytest.raises(EmbeddingStorageValidationError):
        rec_repo.get_by_key(
            embedding_model_id=too_large,
            purpose="document",
            input_sha256=digest("x"),
        )

    with pytest.raises(EmbeddingStorageValidationError):
        bind_repo.get(search_representation_id=too_large, embedding_model_id=1)

    # Unhashable items in bulk inputs must raise EmbeddingStorageValidationError, not TypeError
    with pytest.raises(EmbeddingStorageValidationError):
        rec_repo.get_many_by_keys(
            embedding_model_id=1,
            purpose="document",
            input_hashes=(["not-hashable"],),  # type: ignore[arg-type]
        )

    with pytest.raises(EmbeddingStorageValidationError):
        bind_repo.get_many(
            search_representation_ids=([1],),  # type: ignore[arg-type]
            embedding_model_id=1,
        )

    store = SimpleNamespace(models={}, records={}, tx_count=0, commit_count=0)
    cache = PostgresEmbeddingCache(lambda: FakeUoW(store), make_identity())
    with pytest.raises(EmbeddingStorageValidationError):
        cache.get_many((["unhashable"],))  # type: ignore[arg-type]
    with pytest.raises(EmbeddingStorageValidationError):
        cache.put_many((("bad-entry",),))  # type: ignore[arg-type]


def test_validation_errors_mask_vectors_and_configuration():
    secret_marker = "confidential-model-name-xyz"
    secret_vector_value = 0.123456789

    # Model repository corrupt configuration must not leak raw JSONB contents
    with pytest.raises(EmbeddingStorageIntegrityError) as model_exc:
        PostgresEmbeddingModelRepository._map_model(
            {
                "id": 1,
                "model_id": secret_marker,
                "model_revision": "rev-1",
                "config_fingerprint": digest("fp"),
                "artifact_fingerprint": digest("art"),
                "dimension": 3,
                "normalized": True,
                "configuration": {"model_id": secret_marker, "dimension": "bad"},
            }
        )
    assert secret_marker not in str(model_exc.value)
    assert model_exc.value.__cause__ is None

    # Cache invalid vector must not leak raw vector numbers
    store = SimpleNamespace(models={}, records={}, tx_count=0, commit_count=0)
    identity = make_identity()
    cache = PostgresEmbeddingCache(lambda: FakeUoW(store), identity)
    valid_key = EmbeddingCacheKey(
        config_fingerprint=identity.config_fingerprint,
        artifact_fingerprint=identity.artifact_fingerprint,
        purpose="document",
        input_sha256=digest("text"),
    )
    with pytest.raises(EmbeddingStorageValidationError) as vec_exc:
        cache.put(valid_key, (secret_vector_value, 99.0, 0.0))
    assert str(secret_vector_value) not in str(vec_exc.value)
    assert vec_exc.value.__cause__ is None
