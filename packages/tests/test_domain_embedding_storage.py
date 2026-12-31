"""Unit tests for persistent embedding domain contracts."""

import hashlib
import math

import pytest
from pydantic import ValidationError

from packages.domain.embedding_storage import (
    EmbeddingModelIdentity,
    EmbeddingRecord,
    RepresentationEmbedding,
    StoredEmbeddingModel,
    StoredEmbeddingRecord,
    to_float32_vector,
)
from packages.domain.embeddings import EmbeddingBatch, EmbeddingConfig


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


ARTIFACT_HASH = digest("test-artifact")
INPUT_HASH = digest("greenhouse sensor")


def make_config(**overrides):
    data = {
        "model_id": "test-model",
        "revision": "test-revision",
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


def make_model(**overrides):
    config = make_config(**overrides)

    return StoredEmbeddingModel(
        id=1,
        config=config,
        config_fingerprint=config.fingerprint,
        artifact_fingerprint=ARTIFACT_HASH,
    )


def make_record(**overrides):
    data = {
        "embedding_model_id": 1,
        "dimension": 3,
        "normalized": True,
        "purpose": "document",
        "input_sha256": INPUT_HASH,
        "vector": (1.0, 0.0, 0.0),
    }

    data.update(overrides)

    return EmbeddingRecord(**data)


def make_stored_record(**overrides):
    record = make_record(**overrides)

    return StoredEmbeddingRecord(
        id=10,
        **record.model_dump(),
    )


def make_batch(**overrides):
    data = {
        "config": make_config(),
        "purpose": "document",
        "input_hashes": (
            INPUT_HASH,
            digest("soil sensor"),
        ),
        "vectors": (
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
        ),
    }

    data.update(overrides)

    return EmbeddingBatch(**data)


# Model identity


def test_identity_from_config():
    config = make_config()

    identity = EmbeddingModelIdentity.from_config(
        config,
        ARTIFACT_HASH,
    )

    assert identity.config == config
    assert identity.config_fingerprint == config.fingerprint
    assert identity.artifact_fingerprint == ARTIFACT_HASH


def test_configuration_fingerprint_mismatch():
    with pytest.raises(
        ValidationError,
        match="configuration fingerprint mismatch",
    ):
        EmbeddingModelIdentity(
            config=make_config(),
            config_fingerprint=digest("wrong-config"),
            artifact_fingerprint=ARTIFACT_HASH,
        )


@pytest.mark.parametrize(
    "value",
    [
        "",
        "a" * 63,
        "a" * 65,
        "A" * 64,
        "g" * 64,
        " " + ARTIFACT_HASH,
        ARTIFACT_HASH + " ",
        ARTIFACT_HASH + "\n",
        123,
    ],
)
def test_invalid_artifact_fingerprint(value):
    with pytest.raises(ValidationError):
        EmbeddingModelIdentity.from_config(
            make_config(),
            value,
        )


def test_maximum_storage_dimension_accepted():
    model = make_model(dimension=16000)

    assert model.config.dimension == 16000


def test_storage_dimension_limit():
    with pytest.raises(
        ValidationError,
        match="dimension exceeds storage limit",
    ):
        make_model(dimension=16001)


@pytest.mark.parametrize("value", [0, -1, True, "1", 1.5])
def test_invalid_stored_model_id(value):
    model = make_model()

    with pytest.raises(ValidationError):
        StoredEmbeddingModel(
            **{
                **model.model_dump(),
                "config": model.config,
                "id": value,
            }
        )


# Vector validation


def test_valid_record():
    record = make_record()

    assert record.dimension == 3
    assert record.vector == (1.0, 0.0, 0.0)
    assert record.purpose == "document"
    assert record.input_sha256 == INPUT_HASH


def test_non_normalized_record():
    record = make_record(
        normalized=False,
        vector=(3.0, 4.0, 0.0),
    )

    assert math.hypot(*record.vector) == 5.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"dimension": 0},
        {"dimension": 16001},
        {"dimension": 2},
        {"vector": ()},
        {"vector": (1.0, 0.0)},
        {"vector": (0.0, 0.0, 0.0)},
        {"vector": (3.0, 4.0, 0.0)},
        {"vector": (math.nan, 0.0, 0.0)},
        {"vector": (math.inf, 0.0, 0.0)},
        {"vector": (-math.inf, 0.0, 0.0)},
        {"vector": ["1.0", "0.0", "0.0"]},
        {"vector": (1.0, "0.0", 0.0)},
        {"vector": (True, 0.0, 0.0)},
        {"embedding_model_id": 0},
        {"embedding_model_id": True},
        {"embedding_model_id": "1"},
        {"normalized": "true"},
        {"purpose": "invalid"},
        {"input_sha256": "invalid"},
        {"input_sha256": "A" * 64},
        {"input_sha256": INPUT_HASH + " "},
        {"unexpected_field": "invalid"},
    ],
)
def test_invalid_record(overrides):
    with pytest.raises(ValidationError):
        make_record(**overrides)


def test_normalization_within_tolerance():
    record = make_record(
        vector=(1.0005, 0.0, 0.0),
    )

    assert abs(math.hypot(*record.vector) - 1.0) <= 1e-3


def test_normalization_outside_tolerance():
    with pytest.raises(
        ValidationError,
        match="not normalized",
    ):
        make_record(
            vector=(1.002, 0.0, 0.0),
        )


# Float32 storage


def test_float32_conversion():
    result = to_float32_vector(
        (0.1, 0.2, 0.3),
    )

    assert result == (
        0.10000000149011612,
        0.20000000298023224,
        0.30000001192092896,
    )


def test_record_contains_float32_values():
    record = make_record(
        normalized=False,
        vector=(0.1, 0.2, 0.3),
    )

    assert record.vector == to_float32_vector(
        (0.1, 0.2, 0.3),
    )


def test_float32_conversion_is_idempotent():
    vector = to_float32_vector(
        (0.1, 0.2, 0.3),
    )

    assert to_float32_vector(vector) == vector


@pytest.mark.parametrize(
    "value",
    [1e40, -1e40],
)
def test_float32_overflow_rejected(value):
    with pytest.raises(
        ValidationError,
        match="float32 storage limits",
    ):
        make_record(
            normalized=False,
            vector=(value, 0.0, 0.0),
        )


def test_float32_total_underflow_rejected():
    with pytest.raises(
        ValidationError,
        match="Invalid float32 embedding norm",
    ):
        make_record(
            normalized=False,
            vector=(1e-100, 0.0, 0.0),
        )


def test_float32_partial_underflow_allowed():
    record = make_record(
        vector=(1.0, 1e-100, 0.0),
    )

    assert record.vector == (1.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "value",
    [math.nan, math.inf, -math.inf],
)
def test_non_finite_float32_conversion_rejected(value):
    with pytest.raises(ValueError):
        to_float32_vector((value,))


# Batch conversion


def test_record_from_batch():
    record = EmbeddingRecord.from_batch(
        make_model(),
        make_batch(),
        artifact_fingerprint=ARTIFACT_HASH,
        index=1,
    )

    assert record.embedding_model_id == 1
    assert record.dimension == 3
    assert record.normalized is True
    assert record.purpose == "document"
    assert record.input_sha256 == digest("soil sensor")
    assert record.vector == (0.0, 1.0, 0.0)


def test_query_record_from_batch():
    record = EmbeddingRecord.from_batch(
        make_model(),
        make_batch(purpose="query"),
        artifact_fingerprint=ARTIFACT_HASH,
        index=0,
    )

    assert record.purpose == "query"


@pytest.mark.parametrize(
    "index",
    [-1, 2, 100, True, 0.0, "0"],
)
def test_invalid_batch_index(index):
    with pytest.raises(ValueError, match="index"):
        EmbeddingRecord.from_batch(
            make_model(),
            make_batch(),
            artifact_fingerprint=ARTIFACT_HASH,
            index=index,
        )


def test_batch_configuration_mismatch():
    with pytest.raises(
        ValueError,
        match="configuration mismatch",
    ):
        EmbeddingRecord.from_batch(
            make_model(revision="different-revision"),
            make_batch(),
            artifact_fingerprint=ARTIFACT_HASH,
            index=0,
        )


def test_batch_artifact_mismatch():
    with pytest.raises(
        ValueError,
        match="artifact mismatch",
    ):
        EmbeddingRecord.from_batch(
            make_model(),
            make_batch(),
            artifact_fingerprint=digest("wrong-artifact"),
            index=0,
        )


# Representation binding


def test_valid_representation_binding():
    record = make_stored_record()

    binding = RepresentationEmbedding.from_record(
        search_representation_id=20,
        input_sha256=INPUT_HASH,
        record=record,
    )

    assert binding.search_representation_id == 20
    assert binding.embedding_model_id == 1
    assert binding.embedding_record_id == 10
    assert binding.input_sha256 == INPUT_HASH
    assert binding.purpose == "document"


def test_query_binding_rejected():
    with pytest.raises(
        ValueError,
        match="Query embeddings cannot be bound",
    ):
        RepresentationEmbedding.from_record(
            search_representation_id=20,
            input_sha256=INPUT_HASH,
            record=make_stored_record(purpose="query"),
        )


def test_binding_hash_mismatch():
    with pytest.raises(
        ValueError,
        match="input hash mismatch",
    ):
        RepresentationEmbedding.from_record(
            search_representation_id=20,
            input_sha256=digest("wrong-input"),
            record=make_stored_record(),
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"search_representation_id": 0},
        {"embedding_model_id": -1},
        {"embedding_record_id": True},
        {"embedding_record_id": "10"},
        {"purpose": "query"},
        {"input_sha256": "invalid"},
        {"input_sha256": " " + INPUT_HASH},
        {"unexpected_field": "invalid"},
    ],
)
def test_invalid_binding(overrides):
    data = {
        "search_representation_id": 20,
        "embedding_model_id": 1,
        "embedding_record_id": 10,
        "input_sha256": INPUT_HASH,
        "purpose": "document",
    }

    data.update(overrides)

    with pytest.raises(ValidationError):
        RepresentationEmbedding(**data)


# Immutability


def test_model_is_frozen():
    model = make_model()

    with pytest.raises(ValidationError, match="frozen"):
        model.id = 2


def test_record_is_frozen():
    record = make_record()

    with pytest.raises(ValidationError, match="frozen"):
        record.vector = (0.0, 1.0, 0.0)


def test_binding_is_frozen():
    binding = RepresentationEmbedding.from_record(
        search_representation_id=20,
        input_sha256=INPUT_HASH,
        record=make_stored_record(),
    )

    with pytest.raises(ValidationError, match="frozen"):
        binding.embedding_record_id = 11


def test_nested_configuration_is_frozen():
    model = make_model()

    with pytest.raises(ValidationError, match="frozen"):
        model.config.dimension = 4
