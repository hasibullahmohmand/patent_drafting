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
