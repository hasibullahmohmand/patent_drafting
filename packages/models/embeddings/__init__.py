"""Open-weight local embedding models and registry."""

from packages.models.embeddings.base import (
    BaseEmbedder,
    EmbeddingModelSpec,
    OllamaEmbedder,
    SentenceTransformersEmbedder,
    l2_normalize,
    validate_vectors,
)
from packages.models.embeddings.embeddinggemma import (
    EMBEDDINGGEMMA_2_HF,
    EMBEDDINGGEMMA_2_HF_FP32,
    EMBEDDINGGEMMA_2_OLLAMA,
    EmbeddingGemmaOllamaEmbedder,
    EmbeddingGemmaSentenceTransformersEmbedder,
)
from packages.models.embeddings.factory import (
    DEFAULT_COMPARISON_MODEL_KEYS,
    DEFAULT_PATENT_MODEL_KEYS,
    MODEL_REGISTRY,
    create_embedder,
    find_model_spec_by_identity,
    get_model_spec,
    list_model_specs,
)
from packages.models.embeddings.patentsberta import (
    PATENTSBERTA_FP16_HF,
    PATENTSBERTA_HF,
    PatentSBERTaEmbedder,
)
from packages.models.embeddings.qwen import (
    DEFAULT_QWEN_PATENT_QUERY_INSTRUCTION,
    DEFAULT_QWEN_QUERY_INSTRUCTION,
    QWEN3_EMBEDDING_0_6B_HF,
    QWEN3_EMBEDDING_0_6B_HF_FP16,
    QWEN3_EMBEDDING_0_6B_OLLAMA,
    Qwen3OllamaEmbedder,
    Qwen3SentenceTransformersEmbedder,
)

__all__ = [
    "BaseEmbedder",
    "DEFAULT_COMPARISON_MODEL_KEYS",
    "DEFAULT_PATENT_MODEL_KEYS",
    "DEFAULT_QWEN_PATENT_QUERY_INSTRUCTION",
    "DEFAULT_QWEN_QUERY_INSTRUCTION",
    "EMBEDDINGGEMMA_2_HF",
    "EMBEDDINGGEMMA_2_HF_FP32",
    "EMBEDDINGGEMMA_2_OLLAMA",
    "EmbeddingGemmaOllamaEmbedder",
    "EmbeddingGemmaSentenceTransformersEmbedder",
    "EmbeddingModelSpec",
    "MODEL_REGISTRY",
    "OllamaEmbedder",
    "PATENTSBERTA_FP16_HF",
    "PATENTSBERTA_HF",
    "PatentSBERTaEmbedder",
    "QWEN3_EMBEDDING_0_6B_HF",
    "QWEN3_EMBEDDING_0_6B_HF_FP16",
    "QWEN3_EMBEDDING_0_6B_OLLAMA",
    "Qwen3OllamaEmbedder",
    "Qwen3SentenceTransformersEmbedder",
    "SentenceTransformersEmbedder",
    "create_embedder",
    "find_model_spec_by_identity",
    "get_model_spec",
    "l2_normalize",
    "list_model_specs",
    "validate_vectors",
]
