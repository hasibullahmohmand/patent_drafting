"""Turn text into vectors, so that texts with a similar meaning can be found."""

import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np
from langchain_ollama import OllamaEmbeddings

GEMMA = "embeddinggemma-2:270m-q8_0-text"  # text-only version, 304 MB
BATCH_SIZE = 64


class Embedder(Protocol):
    """Anything that can turn text into vectors (the real model or a test double)."""

    name: str

    def documents(self, texts: list[str]) -> np.ndarray: ...

    def query(self, text: str) -> np.ndarray: ...


class GemmaEmbedder:
    """EmbeddingGemma 2 in Ollama. Nothing leaves this computer."""

    name = GEMMA

    def __init__(self, client=None):
        self._client = client or OllamaEmbeddings(model=GEMMA)

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for start in range(0, len(texts), BATCH_SIZE):
            vectors.extend(self._client.embed_documents(texts[start : start + BATCH_SIZE]))
            if len(texts) > BATCH_SIZE:
                print(f"\rVectors: {len(vectors)}/{len(texts)}", end="", flush=True)
        if len(texts) > BATCH_SIZE:
            print()
        matrix = np.asarray(vectors, dtype=np.float32)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)  # length 1: dot product = cosine

    # The model was trained with these two prefixes; without them the search gets worse.
    def documents(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"title: none | text: {text}" for text in texts])

    def query(self, text: str) -> np.ndarray:
        return self._encode([f"task: search result | query: {text}"])[0]


def cached_vectors(embedder: Embedder, texts: list[str], path: Path) -> np.ndarray:
    """Vectors of all texts. They are calculated again only if a text or the model changed."""
    fingerprint = hashlib.sha256("\n".join([embedder.name, *texts]).encode()).hexdigest()
    if path.exists():
        with np.load(path) as saved:
            if str(saved["fingerprint"]) == fingerprint:
                return saved["vectors"]
    vectors = embedder.documents(texts)
    np.savez(path, vectors=vectors, fingerprint=fingerprint)
    return vectors
