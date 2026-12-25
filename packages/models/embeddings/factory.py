"""Model registry and factory for open-weight embedding models."""

from __future__ import annotations

from packages.models.embeddings.base import BaseEmbedder, EmbeddingModelSpec
from packages.models.embeddings.embeddinggemma import (
    EMBEDDINGGEMMA_2_HF,
    EMBEDDINGGEMMA_2_HF_FP32,
    EMBEDDINGGEMMA_2_OLLAMA,
    EmbeddingGemmaOllamaEmbedder,
    EmbeddingGemmaSentenceTransformersEmbedder,
)
from packages.models.embeddings.patentsberta import (
    PATENTSBERTA_FP16_HF,
    PATENTSBERTA_HF,
    PatentSBERTaEmbedder,
)
from packages.models.embeddings.qwen import (
    QWEN3_EMBEDDING_0_6B_HF,
    QWEN3_EMBEDDING_0_6B_HF_FP16,
    QWEN3_EMBEDDING_0_6B_OLLAMA,
    Qwen3OllamaEmbedder,
    Qwen3SentenceTransformersEmbedder,
)

MODEL_REGISTRY: dict[str, EmbeddingModelSpec] = {
    spec.key: spec
    for spec in (
        QWEN3_EMBEDDING_0_6B_OLLAMA,
        QWEN3_EMBEDDING_0_6B_HF,
        QWEN3_EMBEDDING_0_6B_HF_FP16,
        EMBEDDINGGEMMA_2_OLLAMA,
        EMBEDDINGGEMMA_2_HF,
        EMBEDDINGGEMMA_2_HF_FP32,
        PATENTSBERTA_HF,
        PATENTSBERTA_FP16_HF,
    )
}

DEFAULT_COMPARISON_MODEL_KEYS: tuple[str, ...] = (
    "qwen3-embedding-0.6b",
    "embeddinggemma-2",
    "patentsberta",
)

# Active HuggingFace models backing all existing definition_embeddings (Variant A).
DEFAULT_PATENT_MODEL_KEYS: tuple[str, ...] = (
    "qwen3-embedding-0.6b-hf-fp16",
    "patentsberta-fp16",
    "embeddinggemma-2-hf-fp32",
)


def get_model_spec(model_key: str) -> EmbeddingModelSpec:
    """Return the registered ``EmbeddingModelSpec`` for ``model_key``."""
    if model_key not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise KeyError(
            f"Unknown embedding model key {model_key!r}. Available keys: {available}"
        )
    return MODEL_REGISTRY[model_key]


def find_model_spec_by_identity(
    *,
    name: str,
    version: str,
    quantization: str,
    dimensions: int,
    runtime: str,
) -> EmbeddingModelSpec | None:
    """Resolve a registered ``EmbeddingModelSpec`` matching a DB ``embedding_models`` row."""
    target = (str(name), str(version), str(quantization), int(dimensions), str(runtime))
    for spec in MODEL_REGISTRY.values():
        candidate = (
            spec.name,
            spec.version,
            spec.quantization,
            spec.dimensions,
            spec.runtime,
        )
        if candidate == target:
            return spec
    return None


def list_model_specs(*, comparison_only: bool = False) -> list[EmbeddingModelSpec]:
    """List registered embedding model specifications."""
    if comparison_only:
        return [MODEL_REGISTRY[k] for k in DEFAULT_COMPARISON_MODEL_KEYS]
    return list(MODEL_REGISTRY.values())


def create_embedder(
    model_key: str,
    *,
    base_url: str | None = None,
    device: str | None = None,
    timeout_seconds: float = 120.0,
    token: str | None = None,
) -> BaseEmbedder:
    """Instantiate the concrete embedder for a registered ``model_key``."""
    spec = get_model_spec(model_key)

    if model_key == "qwen3-embedding-0.6b":
        return Qwen3OllamaEmbedder(spec, base_url=base_url, timeout_seconds=timeout_seconds)
    if model_key in {"qwen3-embedding-0.6b-hf", "qwen3-embedding-0.6b-hf-fp16"}:
        return Qwen3SentenceTransformersEmbedder(spec, device=device, token=token)
    if model_key == "embeddinggemma-2":
        return EmbeddingGemmaOllamaEmbedder(
            spec, base_url=base_url, timeout_seconds=timeout_seconds
        )
    if model_key in {"embeddinggemma-2-hf", "embeddinggemma-2-hf-fp32"}:
        return EmbeddingGemmaSentenceTransformersEmbedder(spec, device=device, token=token)
    if model_key in {"patentsberta", "patentsberta-fp16"}:
        return PatentSBERTaEmbedder(spec, device=device, token=token)

    raise KeyError(f"No embedder factory mapping defined for {model_key!r}")
