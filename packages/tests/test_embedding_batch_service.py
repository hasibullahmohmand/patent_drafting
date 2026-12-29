"""Tests for embedding cache and batch execution."""

import hashlib

import pytest

from packages.models.batch_service import EmbeddingBatchService
from packages.models.batching import (
    BatchPlanner,
    create_default_batch_policy,
)
from packages.models.cache import (
    EmbeddingCacheKey,
    InMemoryEmbeddingCache,
)
from packages.models.errors import ModelError
from packages.models.gateway import ModelGateway
from packages.models.providers.mock_embedding import MockEmbeddingProvider
from packages.models.registry import ModelRegistry


class CountingProvider(MockEmbeddingProvider):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.token_calls = 0
        self.fail_at = None
        self.artifact = "a" * 64

    @property
    def artifact_fingerprint(self):
        return self.artifact

    def count_tokens(self, texts, *, purpose):
        self.token_calls += 1
        return super().count_tokens(texts, purpose=purpose)

    def embed_documents(self, texts):
        self.calls.append(("document", texts))

        if self.fail_at == len(self.calls):
            raise RuntimeError("Synthetic inference failure.")

        return super().embed_documents(texts)

    def embed_queries(self, texts):
        self.calls.append(("query", texts))
        return super().embed_queries(texts)


@pytest.fixture
def runtime():
    provider = CountingProvider()

    registry = ModelRegistry()
    key = registry.register(provider)

    gateway = ModelGateway(
        registry,
        max_batch_size=32,
    )

    cache = InMemoryEmbeddingCache(max_entries=100)

    service = EmbeddingBatchService(
        gateway,
        BatchPlanner(create_default_batch_policy()),
        cache=cache,
    )

    return provider, key, cache, service


def make_cache_key(provider, text, purpose="document"):
    return EmbeddingCacheKey(
        config_fingerprint=provider.config.fingerprint,
        artifact_fingerprint=provider.artifact_fingerprint,
        purpose=purpose,
        input_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def test_cache_key_deterministic(runtime):
    provider, _, _, _ = runtime

    assert make_cache_key(provider, "sensor") == make_cache_key(provider, "sensor")


@pytest.mark.parametrize(
    "field,value",
    [
        ("config_fingerprint", "invalid"),
        ("artifact_fingerprint", "invalid"),
        ("input_sha256", "invalid"),
        ("purpose", "unknown"),
    ],
)
def test_invalid_cache_key(field, value):
    values = {
        "config_fingerprint": "a" * 64,
        "artifact_fingerprint": "b" * 64,
        "purpose": "document",
        "input_sha256": "c" * 64,
    }

    values[field] = value

    with pytest.raises(ModelError):
        EmbeddingCacheKey(**values)


def test_duplicate_inputs_processed_once(runtime):
    provider, key, _, service = runtime

    result = service.embed(
        key,
        ("sensor", "valve", "sensor", "valve"),
        purpose="document",
    )

    assert result.stats.input_count == 4
    assert result.stats.unique_count == 2
    assert result.stats.duplicate_count == 2
    assert result.stats.generated_count == 2

    assert result.batch.vectors[0] == result.batch.vectors[2]
    assert result.batch.vectors[1] == result.batch.vectors[3]

    assert sum(len(texts) for _, texts in provider.calls) == 2


def test_warm_cache_skips_inference_and_tokenization(runtime):
    provider, key, cache, service = runtime

    texts = ("sensor", "valve")

    first = service.embed(key, texts, purpose="document")

    calls = len(provider.calls)
    token_calls = provider.token_calls

    second = service.embed(key, texts, purpose="document")

    assert first.batch == second.batch
    assert second.stats.cache_hits == 2
    assert second.stats.generated_count == 0
    assert second.stats.batch_count == 0

    assert len(provider.calls) == calls
    assert provider.token_calls == token_calls
    assert len(cache) == 2


def test_partial_cache_hit(runtime):
    _, key, _, service = runtime

    service.embed(
        key,
        ("sensor",),
        purpose="document",
    )

    result = service.embed(
        key,
        ("sensor", "valve"),
        purpose="document",
    )

    assert result.stats.cache_hits == 1
    assert result.stats.cache_misses == 1
    assert result.stats.generated_count == 1


def test_purpose_separation(runtime):
    _, key, cache, service = runtime

    service.embed(
        key,
        ("sensor",),
        purpose="document",
    )

    result = service.embed(
        key,
        ("sensor",),
        purpose="query",
    )

    assert result.stats.cache_hits == 0
    assert result.stats.generated_count == 1
    assert len(cache) == 2


def test_artifact_separation(runtime):
    provider, key, cache, service = runtime

    service.embed(
        key,
        ("sensor",),
        purpose="document",
    )

    provider.artifact = "b" * 64

    result = service.embed(
        key,
        ("sensor",),
        purpose="document",
    )

    assert result.stats.cache_hits == 0
    assert result.artifact_fingerprint == "b" * 64
    assert len(cache) == 2


def test_config_separation(runtime):
    provider, key, cache, service = runtime

    service.embed(
        key,
        ("sensor",),
        purpose="document",
    )

    other = MockEmbeddingProvider(dimension=16)

    registry = ModelRegistry()
    other_key = registry.register(other)

    other_service = EmbeddingBatchService(
        ModelGateway(registry),
        BatchPlanner(create_default_batch_policy()),
        cache=cache,
    )

    result = other_service.embed(
        other_key,
        ("sensor",),
        purpose="document",
    )

    assert result.stats.cache_hits == 0
    assert len(result.batch.vectors[0]) == 16
    assert provider.config.dimension == 8
    assert len(cache) == 2


def test_original_order_restored(runtime):
    provider, key, _, service = runtime

    texts = (
        "temperature " * 200,
        "sensor",
        "valve " * 60,
        "measurement",
    )

    result = service.embed(
        key,
        texts,
        purpose="document",
    )

    expected = tuple(provider._embed((text,))[0] for text in texts)

    assert result.batch.vectors == expected
    assert result.stats.batch_count >= 3


@pytest.mark.parametrize(
    "vector",
    [
        (1.0,),
        (0.0,) * 8,
        (float("nan"),) * 8,
        (float("inf"),) * 8,
        (1.0,) * 8,
    ],
)
def test_invalid_cached_vector(runtime, vector):
    provider, key, cache, service = runtime

    cache.put(
        make_cache_key(provider, "sensor"),
        vector,
    )

    with pytest.raises(ModelError, match="Invalid cached embedding"):
        service.embed(
            key,
            ("sensor",),
            purpose="document",
        )

    assert provider.calls == []


def test_failed_batch_does_not_publish_cache(runtime):
    provider, key, cache, service = runtime

    provider.fail_at = 2

    with pytest.raises(ModelError):
        service.embed(
            key,
            ("sensor", "temperature " * 200),
            purpose="document",
        )

    assert len(provider.calls) == 2
    assert len(cache) == 0


def test_overlong_input_rejected_before_inference(runtime):
    provider, key, cache, service = runtime

    with pytest.raises(ModelError):
        service.embed(
            key,
            ("sensor", "temperature " * 600),
            purpose="document",
        )

    assert provider.calls == []
    assert len(cache) == 0


def test_lru_eviction(runtime):
    provider, _, _, _ = runtime

    cache = InMemoryEmbeddingCache(max_entries=2)

    first = make_cache_key(provider, "first")
    second = make_cache_key(provider, "second")
    third = make_cache_key(provider, "third")

    cache.put(first, (1.0,))
    cache.put(second, (2.0,))

    assert cache.get(first) == (1.0,)

    cache.put(third, (3.0,))

    assert cache.get(second) is None
    assert cache.get(first) == (1.0,)
    assert cache.get(third) == (3.0,)
    assert len(cache) == 2

    cache.clear()

    assert len(cache) == 0


def test_cache_disabled_still_deduplicates(runtime):
    provider, key, _, _ = runtime

    registry = ModelRegistry()
    registry.register(provider)

    service = EmbeddingBatchService(
        ModelGateway(registry),
        BatchPlanner(create_default_batch_policy()),
    )

    result = service.embed(
        key,
        ("sensor", "sensor"),
        purpose="document",
    )

    assert result.stats.generated_count == 1
    assert result.stats.duplicate_count == 1
    assert result.stats.cache_hits == 0


@pytest.mark.parametrize(
    "texts",
    [(), ("",), ("   ",), ("sensor", None)],
)
def test_invalid_inputs(runtime, texts):
    _, key, _, service = runtime

    with pytest.raises(ModelError):
        service.embed(
            key,
            texts,
            purpose="document",
        )
