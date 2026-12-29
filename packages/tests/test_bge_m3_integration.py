"""Opt-in integration tests for the real local BGE-M3 runtime."""

import hashlib
import math
import os
from pathlib import Path

import pytest

from packages.models.errors import ModelError
from packages.models.gateway import ModelGateway
from packages.models.providers.bge_m3 import (
    BgeM3EmbeddingProvider,
    create_bge_config,
)
from packages.models.registry import ModelRegistry

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_EMBEDDING_TESTS") != "1",
    reason="Real embedding runtime tests are opt-in.",
)

ROOT = Path(__file__).resolve().parents[2]

ARTIFACT_PATH = (
    ROOT / "storage/models/bge-m3" / "5617a9f61b028005a4858fdac845db406aefb181" / "runtime"
)


@pytest.fixture(scope="module")
def provider():
    return BgeM3EmbeddingProvider(
        create_bge_config(),
        ARTIFACT_PATH,
        max_batch_size=8,
    )


def cosine(first, second):
    return math.fsum(a * b for a, b in zip(first, second, strict=True))


def test_real_embedding_shape_and_norm(provider):
    vectors = provider.embed_documents(
        (
            "Greenhouse temperature sensor.",
            "Soil moisture measurement unit.",
        )
    )

    assert len(vectors) == 2

    for vector in vectors:
        assert len(vector) == 1024
        assert all(math.isfinite(value) for value in vector)
        assert math.isclose(
            math.hypot(*vector),
            1.0,
            abs_tol=1e-3,
        )


def test_query_document_consistency(provider):
    text = "Greenhouse irrigation control unit."

    document = provider.embed_documents((text,))[0]
    query = provider.embed_queries((text,))[0]

    assert math.isclose(
        cosine(document, query),
        1.0,
        abs_tol=1e-3,
    )


def test_repeatability(provider):
    texts = ("Temperature measurement unit.",)

    first = provider.embed_documents(texts)[0]
    second = provider.embed_documents(texts)[0]

    assert math.isclose(
        cosine(first, second),
        1.0,
        abs_tol=1e-3,
    )


def test_batch_order_preserved(provider):
    texts = (
        "Greenhouse temperature sensor.",
        "Musical concert schedule.",
    )

    batch = provider.embed_documents(texts)

    for index, text in enumerate(texts):
        single = provider.embed_documents((text,))[0]

        assert math.isclose(
            cosine(batch[index], single),
            1.0,
            abs_tol=1e-3,
        )


@pytest.mark.parametrize(
    "texts",
    [
        (),
        ("",),
        ("   ",),
        ("valid", ""),
        ("text",) * 9,
    ],
)
def test_invalid_provider_inputs(provider, texts):
    with pytest.raises(ModelError):
        provider.embed_documents(texts)


def test_token_limit_rejected(provider):
    text = "Greenhouse temperature sensor. " * 1024

    with pytest.raises(
        ModelError,
        match="Embedding token limit exceeded",
    ):
        provider.embed_documents((text,))


def test_real_gateway_integration(provider):
    registry = ModelRegistry()
    registry.register(provider)

    gateway = ModelGateway(registry)

    texts = (
        "Greenhouse temperature sensor.",
        "Soil moisture measurement unit.",
    )

    result = gateway.embed(
        provider.config.fingerprint,
        texts,
        purpose="document",
    )

    assert result.config == provider.config
    assert result.purpose == "document"
    assert len(result.vectors) == 2

    assert result.input_hashes == tuple(
        hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts
    )


def test_real_token_count(provider):
    texts = (
        "Greenhouse temperature sensor.",
        "Greenhouse temperature sensor. " * 100,
    )

    counts = provider.count_tokens(
        texts,
        purpose="document",
    )

    assert len(counts) == 2
    assert counts[0] > 0
    assert counts[1] > counts[0]


def test_token_count_does_not_truncate(provider):
    text = "Greenhouse temperature sensor. " * 1024

    counts = provider.count_tokens(
        (text,),
        purpose="document",
    )

    assert counts[0] > provider.config.max_tokens


def test_token_count_query_document_consistency(provider):
    texts = ("Soil moisture measurement unit.",)

    assert provider.count_tokens(
        texts,
        purpose="document",
    ) == provider.count_tokens(
        texts,
        purpose="query",
    )


def test_provider_runtime_identity(provider):
    from packages.models.artifacts import (
        BGE_APPROVED_ARTIFACT_SHA256,
    )

    assert provider.artifact_fingerprint == BGE_APPROVED_ARTIFACT_SHA256

    assert provider.max_batch_size == 8


def test_real_batch_service_and_cache(provider):
    from time import perf_counter

    from packages.models.batch_service import EmbeddingBatchService
    from packages.models.batching import (
        BatchPlanner,
        create_default_batch_policy,
    )
    from packages.models.cache import InMemoryEmbeddingCache

    registry = ModelRegistry()
    key = registry.register(provider)

    cache = InMemoryEmbeddingCache(max_entries=128)

    service = EmbeddingBatchService(
        ModelGateway(registry, max_batch_size=32),
        BatchPlanner(create_default_batch_policy()),
        cache=cache,
    )

    texts = (
        "Greenhouse temperature sensor. " * 40,
        "Soil moisture sensor.",
        "Water circulation unit. " * 15,
        "Soil moisture sensor.",
        "Greenhouse ventilation system.",
    )

    started = perf_counter()

    cold = service.embed(key, texts, purpose="document")

    cold_seconds = perf_counter() - started

    started = perf_counter()

    warm = service.embed(key, texts, purpose="document")

    warm_seconds = perf_counter() - started

    assert cold.stats.input_count == 5
    assert cold.stats.unique_count == 4
    assert cold.stats.duplicate_count == 1
    assert cold.stats.generated_count == 4

    assert warm.stats.cache_hits == 4
    assert warm.stats.generated_count == 0
    assert warm.stats.batch_count == 0

    assert cold.batch == warm.batch
    assert cold.batch.vectors[1] == cold.batch.vectors[3]

    assert len(cache) == 4

    print(f"\nCold cache: {cold_seconds:.6f}s")
    print(f"Warm cache: {warm_seconds:.6f}s")
    print(f"Speedup: {cold_seconds / warm_seconds:.2f}x")


def test_real_batch_service_order(provider):
    from packages.models.batch_service import EmbeddingBatchService
    from packages.models.batching import (
        BatchPlanner,
        create_default_batch_policy,
    )

    registry = ModelRegistry()
    key = registry.register(provider)

    service = EmbeddingBatchService(
        ModelGateway(registry),
        BatchPlanner(create_default_batch_policy()),
    )

    texts = (
        "Temperature measurement unit. " * 30,
        "Humidity sensor.",
        "Water circulation system. " * 10,
    )

    result = service.embed(key, texts, purpose="document")

    for text, vector in zip(texts, result.batch.vectors, strict=True):
        expected = provider.embed_documents((text,))[0]

        cosine = sum(a * b for a, b in zip(vector, expected, strict=True))

        assert cosine == pytest.approx(1.0, abs=1e-3)


def test_real_extended_token_limit():
    from pathlib import Path

    from packages.models.batch_service import EmbeddingBatchService
    from packages.models.batching import (
        BatchPlanner,
        create_default_batch_policy,
    )

    root = Path(__file__).resolve().parents[2]

    artifact_path = (
        root / "storage/models/bge-m3" / "5617a9f61b028005a4858fdac845db406aefb181" / "runtime"
    )

    config = create_bge_config(max_tokens=768)

    extended = BgeM3EmbeddingProvider(
        config,
        artifact_path,
        max_batch_size=32,
    )

    registry = ModelRegistry()
    key = registry.register(extended)

    service = EmbeddingBatchService(
        ModelGateway(registry, max_batch_size=32),
        BatchPlanner(create_default_batch_policy()),
    )

    sentence = "Greenhouse temperature measurement sensor. "

    text = sentence

    while True:
        count = extended.count_tokens((text,), purpose="document")[0]

        if count > 512:
            break

        text += sentence

    assert 512 < count <= 768

    result = service.embed(key, (text,), purpose="document")

    assert len(result.batch.vectors) == 1
    assert len(result.batch.vectors[0]) == 1024
    assert result.stats.generated_count == 1
    assert result.stats.padded_tokens == count

    print(f"\nExtended input: {count} tokens")
