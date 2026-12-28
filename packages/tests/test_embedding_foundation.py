import hashlib
import math

import pytest
from pydantic import ValidationError

from packages.domain.embeddings import EmbeddingBatch
from packages.models.errors import ModelError
from packages.models.gateway import ModelGateway
from packages.models.providers.mock_embedding import MockEmbeddingProvider
from packages.models.registry import ModelRegistry


def setup_gateway():
    registry = ModelRegistry()
    provider = MockEmbeddingProvider()
    key = registry.register(provider)
    return registry, provider, key, ModelGateway(registry)


def test_deterministic_order_and_hashes():
    _, provider, key, gateway = setup_gateway()
    texts = ("soil sensor", "water valve", "soil sensor")
    result = gateway.embed(key, texts, purpose="document")
    assert result == gateway.embed(key, texts, purpose="document")
    assert result.vectors[0] == result.vectors[2]
    assert result.vectors[0] != result.vectors[1]
    assert result.input_hashes[0] == hashlib.sha256(texts[0].encode()).hexdigest()
    assert math.hypot(*result.vectors[0]) == pytest.approx(1)
    assert result.config == provider.config
    assert gateway.embed(key, texts, purpose="query").purpose == "query"


@pytest.mark.parametrize("texts", [(), (" ",), ("x",) * 9])
def test_invalid_request(texts):
    _, _, key, gateway = setup_gateway()
    with pytest.raises(ModelError):
        gateway.embed(key, texts, purpose="document")


def test_registry_rejects_duplicate_and_unknown():
    registry, provider, _, gateway = setup_gateway()
    with pytest.raises(ModelError):
        registry.register(provider)
    with pytest.raises(ModelError):
        gateway.embed("missing", ("x",), purpose="query")


@pytest.mark.parametrize("vector", [(1.0,), (0.0,) * 8, (float("nan"),) * 8, (1.0,) * 8])
def test_invalid_vectors(vector):
    _, provider, _, _ = setup_gateway()
    with pytest.raises(ValidationError):
        EmbeddingBatch(config=provider.config, purpose="query", input_hashes=("a" * 64,),
                       vectors=(vector,))


def test_fingerprint_changes_with_dimension():
    assert (
        MockEmbeddingProvider(8).config.fingerprint
        != MockEmbeddingProvider(9).config.fingerprint
    )


def test_provider_failure_is_sanitized(monkeypatch):
    _, provider, key, gateway = setup_gateway()

    def fail(texts):
        raise RuntimeError("private input")

    monkeypatch.setattr(provider, "embed_documents", fail)
    with pytest.raises(ModelError, match="^Embedding execution or validation failed.$"):
        gateway.embed(key, ("x",), purpose="document")
