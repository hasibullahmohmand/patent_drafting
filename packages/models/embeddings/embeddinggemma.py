"""EmbeddingGemma 2 configurations and task-steered prompt formatting."""

from __future__ import annotations

from typing import Any

from packages.models.embeddings.base import (
    EmbeddingModelSpec,
    OllamaEmbedder,
    SentenceTransformersEmbedder,
)

EMBEDDINGGEMMA_2_OLLAMA = EmbeddingModelSpec(
    key="embeddinggemma-2",
    name="EmbeddingGemma-2",
    version="embeddinggemma-2",
    quantization="q8_0",
    dimensions=768,
    runtime="ollama",
    description=(
        "EmbeddingGemma 2 multilingual 768d embedding model via local Ollama "
        "(Q8_0, task-steered document/query prefixes)."
    ),
    model_id="embeddinggemma-2",
    max_tokens=2048,
    normalize=True,
    default_batch_size=32,
)

EMBEDDINGGEMMA_2_HF = EmbeddingModelSpec(
    key="embeddinggemma-2-hf",
    name="EmbeddingGemma-2",
    version="google/embeddinggemma-2",
    quantization="bf16",
    dimensions=768,
    runtime="sentence_transformers",
    description=(
        "EmbeddingGemma 2 multilingual 768d embedding model via "
        "sentence-transformers (bf16, task-steered document/query prefixes)."
    ),
    model_id="google/embeddinggemma-2",
    max_tokens=2048,
    normalize=True,
    default_batch_size=32,
)

EMBEDDINGGEMMA_2_HF_FP32 = EmbeddingModelSpec(
    key="embeddinggemma-2-hf-fp32",
    name="EmbeddingGemma-2",
    version="google/embeddinggemma-2",
    quantization="fp32",
    dimensions=768,
    runtime="sentence_transformers",
    description=(
        "EmbeddingGemma 2 multilingual 768d embedding model via "
        "sentence-transformers (fp32 for T4/Colab GPU, task-steered document/query prefixes)."
    ),
    model_id="google/embeddinggemma-2",
    max_tokens=2048,
    normalize=True,
    default_batch_size=32,
)


def _format_gemma_document(text: str) -> str:
    if text.startswith("title:"):
        return text
    return f"title: none | text: {text}"


def _format_gemma_query(query: str, instruction: str | None = None) -> str:
    del instruction
    return f"task: search result | query: {query}"


class EmbeddingGemmaOllamaEmbedder(OllamaEmbedder):
    """EmbeddingGemma 2 running on local Ollama."""

    def format_document(self, text: str) -> str:
        return _format_gemma_document(text)

    def format_query(self, query: str, instruction: str | None = None) -> str:
        return _format_gemma_query(query, instruction=instruction)


class EmbeddingGemmaSentenceTransformersEmbedder(SentenceTransformersEmbedder):
    """EmbeddingGemma 2 running via sentence-transformers (text-only backbone)."""

    def __init__(
        self,
        spec: EmbeddingModelSpec,
        *,
        device: str | None = None,
        config_kwargs: dict[str, Any] | None = None,
        token: str | None = None,
    ) -> None:
        resolved_config = (
            {"vision_config": None, "audio_config": None}
            if config_kwargs is None
            else config_kwargs
        )
        super().__init__(spec, device=device, config_kwargs=resolved_config, token=token)

    def format_document(self, text: str) -> str:
        return _format_gemma_document(text)

    def format_query(self, query: str, instruction: str | None = None) -> str:
        return _format_gemma_query(query, instruction=instruction)
