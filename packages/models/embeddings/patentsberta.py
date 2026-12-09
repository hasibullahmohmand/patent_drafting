"""PatentSBERTa configurations for symmetric patent-domain embeddings."""

from __future__ import annotations

from packages.models.embeddings.base import (
    EmbeddingModelSpec,
    SentenceTransformersEmbedder,
)

PATENTSBERTA_HF = EmbeddingModelSpec(
    key="patentsberta",
    name="PatentSBERTa",
    version="AI-Growth-Lab/PatentSBERTa",
    quantization="fp32",
    dimensions=768,
    runtime="sentence_transformers",
    description=(
        "AI-Growth-Lab/PatentSBERTa 768d patent-domain sentence-transformers "
        "baseline (fp32, symmetric encoding)."
    ),
    model_id="AI-Growth-Lab/PatentSBERTa",
    max_tokens=512,
    normalize=True,
    default_batch_size=32,
)

PATENTSBERTA_FP16_HF = EmbeddingModelSpec(
    key="patentsberta-fp16",
    name="PatentSBERTa",
    version="AI-Growth-Lab/PatentSBERTa",
    quantization="fp16",
    dimensions=768,
    runtime="sentence_transformers",
    description=(
        "AI-Growth-Lab/PatentSBERTa 768d patent-domain sentence-transformers "
        "baseline (fp16, symmetric encoding)."
    ),
    model_id="AI-Growth-Lab/PatentSBERTa",
    max_tokens=512,
    normalize=True,
    default_batch_size=32,
)


class PatentSBERTaEmbedder(SentenceTransformersEmbedder):
    """Symmetric PatentSBERTa embedder via sentence-transformers."""
