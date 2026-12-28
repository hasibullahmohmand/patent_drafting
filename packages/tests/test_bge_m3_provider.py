"""BGE-M3 configuration and runtime boundary tests."""

from types import SimpleNamespace

import pytest

from packages.models.device import resolve_torch_dtype
from packages.models.errors import ModelError
from packages.models.providers.bge_m3 import (
    create_bge_config,
    validate_config,
)


def test_default_config():
    config = create_bge_config()

    validate_config(config)

    assert config.dimension == 1024
    assert config.pooling == "cls"
    assert config.normalized is True
    assert config.max_tokens == 512
    assert config.device == "cuda"
    assert config.precision == "float16"


@pytest.mark.parametrize(
    "updates",
    [
        {"dimension": 768},
        {"pooling": "mean"},
        {"normalized": False},
        {"max_tokens": 8193},
        {"max_tokens": 1},
        {"revision": "main"},
        {"query_prefix": "query: "},
        {"document_prefix": "passage: "},
        {"provider_id": "unknown"},
        {"implementation_version": "2"},
        {"preprocessing_version": "2"},
    ],
)
def test_reject_unsupported_config(updates):
    config = create_bge_config().model_copy(update=updates)

    with pytest.raises(ModelError):
        validate_config(config)


def fake_torch(*, cuda_available=True, bf16_supported=True):
    return SimpleNamespace(
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
        cuda=SimpleNamespace(
            is_available=lambda: cuda_available,
            is_bf16_supported=lambda: bf16_supported,
        ),
    )


def test_cpu_float32():
    config = create_bge_config(device="cpu", precision="float32")

    assert resolve_torch_dtype(config, fake_torch()) == "float32"


def test_reject_cpu_float16():
    config = create_bge_config(device="cpu", precision="float16")

    with pytest.raises(ModelError):
        resolve_torch_dtype(config, fake_torch())


def test_cuda_float16():
    config = create_bge_config()

    assert resolve_torch_dtype(config, fake_torch()) == "float16"


def test_no_silent_cpu_fallback():
    config = create_bge_config()

    with pytest.raises(ModelError):
        resolve_torch_dtype(
            config,
            fake_torch(cuda_available=False),
        )


def test_reject_unsupported_bfloat16():
    config = create_bge_config(precision="bfloat16")

    with pytest.raises(ModelError):
        resolve_torch_dtype(
            config,
            fake_torch(bf16_supported=False),
        )


def test_config_fingerprint_changes_with_token_limit():
    first = create_bge_config(max_tokens=512)
    second = create_bge_config(max_tokens=1024)

    assert first.fingerprint != second.fingerprint
