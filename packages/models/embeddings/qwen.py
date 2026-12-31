"""Qwen3-Embedding-0.6B configurations and asymmetric prompt formatting."""

from __future__ import annotations

from packages.models.embeddings.base import (
    EmbeddingModelSpec,
    OllamaEmbedder,
    SentenceTransformersEmbedder,
)

DEFAULT_QWEN_QUERY_INSTRUCTION = (
    "Given a patent technical element query in Turkish, retrieve relevant "
    "corporate patent element definitions"
)

DEFAULT_QWEN_PATENT_QUERY_INSTRUCTION = (
    "Given a patent title and technical element list in Turkish, retrieve "
    "historical patents with a similar technical context"
)

QWEN3_EMBEDDING_0_6B_OLLAMA = EmbeddingModelSpec(
    key="qwen3-embedding-0.6b",
    name="Qwen3-Embedding-0.6B",
    version="qwen3-embedding:0.6b",
    quantization="q8_0",
    dimensions=1024,
    runtime="ollama",
    description=(
        "Qwen3-Embedding-0.6B multilingual 1024d embedding model via local Ollama "
        "(Q8_0, asymmetric query instruction; raw text for documents)."
    ),
    model_id="qwen3-embedding:0.6b",
    max_tokens=32768,
    normalize=True,
    default_batch_size=32,
)

QWEN3_EMBEDDING_0_6B_HF = EmbeddingModelSpec(
    key="qwen3-embedding-0.6b-hf",
    name="Qwen3-Embedding-0.6B",
    version="Qwen/Qwen3-Embedding-0.6B",
    quantization="bf16",
    dimensions=1024,
    runtime="sentence_transformers",
    description=(
        "Qwen3-Embedding-0.6B multilingual 1024d embedding model via "
        "sentence-transformers (bf16, asymmetric query instruction)."
    ),
    model_id="Qwen/Qwen3-Embedding-0.6B",
    max_tokens=32768,
    normalize=True,
    default_batch_size=32,
)

QWEN3_EMBEDDING_0_6B_HF_FP16 = EmbeddingModelSpec(
    key="qwen3-embedding-0.6b-hf-fp16",
    name="Qwen3-Embedding-0.6B",
    version="Qwen/Qwen3-Embedding-0.6B",
    quantization="fp16",
    dimensions=1024,
    runtime="sentence_transformers",
    description=(
        "Qwen3-Embedding-0.6B multilingual 1024d embedding model via "
        "sentence-transformers (fp16 for T4/Colab GPU, asymmetric query instruction)."
    ),
    model_id="Qwen/Qwen3-Embedding-0.6B",
    max_tokens=32768,
    normalize=True,
    default_batch_size=64,
)


def _format_qwen_query(query: str, instruction: str | None = None) -> str:
    task = (instruction or DEFAULT_QWEN_QUERY_INSTRUCTION).strip()
    return f"Instruct: {task}\nQuery: {query}"


class Qwen3OllamaEmbedder(OllamaEmbedder):
    """Qwen3-Embedding-0.6B running on local Ollama."""

    def format_document(self, text: str) -> str:
        # Qwen3-Embedding expects raw document text without an Instruct prefix.
        return text

    def format_query(self, query: str, instruction: str | None = None) -> str:
        return _format_qwen_query(query, instruction=instruction)


class Qwen3SentenceTransformersEmbedder(SentenceTransformersEmbedder):
    """Qwen3-Embedding-0.6B running via sentence-transformers."""

    def format_document(self, text: str) -> str:
        return text

    def format_query(self, query: str, instruction: str | None = None) -> str:
        return _format_qwen_query(query, instruction=instruction)
