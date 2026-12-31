"""Turn text into vectors, so that texts with a similar meaning can be found."""

import hashlib
import re
from pathlib import Path
from typing import Protocol

import numpy as np
from langchain_ollama import OllamaEmbeddings

GEMMA = "embeddinggemma-2:270m-q8_0-text"  # text-only version, 304 MB
QWEN_TASK = "Instruct: Given a description of a machine part, retrieve the definition of that part\nQuery: "
DIMENSIONS = 768  # the size of the database column
BATCH_SIZE = 64


class Embedder(Protocol):
    """Anything that can turn text into vectors (the real model or a test double)."""

    name: str

    def documents(self, texts: list[str]) -> np.ndarray: ...

    def query(self, text: str) -> np.ndarray: ...


class GemmaEmbedder:
    """EmbeddingGemma 2 in Ollama. Nothing leaves this computer."""

    name = GEMMA
    min_similarity = 0.65  # below this two texts are not about the same thing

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


class QwenEmbedder(GemmaEmbedder):
    """Qwen3 Embedding in Ollama. Nothing leaves this computer.

    Its vectors are longer (4b: 2560 numbers). The model was trained so that the first numbers work alone too,
    so only the first 768 are kept and the database stays as it is.
    """

    min_similarity = 0.38  # its own scale: lets the same share of the table pass as 0.65 of Gemma

    def __init__(self, model: str = "qwen3-embedding:4b", client=None):
        self.name = model
        self._client = client or OllamaEmbeddings(model=model)
        # One question is short, so the processor is enough. On the graphics card (6 GB) this model
        # and the language model would push each other out at every part.
        self._query_client = client or OllamaEmbeddings(model=model, num_gpu=0)
        self._known: dict[str, np.ndarray] = {}  # the same part is searched several times

    def _encode(self, texts: list[str]) -> np.ndarray:
        short = super()._encode(texts)[:, :DIMENSIONS]
        return short / np.linalg.norm(short, axis=1, keepdims=True)

    def documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def query(self, text: str) -> np.ndarray:
        if text not in self._known:
            if len(self._known) > 2000:
                self._known.clear()
            vector = np.asarray(self._query_client.embed_documents([QWEN_TASK + text])[0][:DIMENSIONS], dtype=np.float32)
            self._known[text] = vector / np.linalg.norm(vector)
        return self._known[text]


def get_embedder(model: str) -> Embedder:
    return GemmaEmbedder() if model == GEMMA else QwenEmbedder(model)


def vector_file(clean_table: str | Path, embedder: Embedder) -> Path:
    """One file per model, so that trying a new model does not throw away the old vectors."""
    if embedder.name == GEMMA:
        return Path(clean_table).with_suffix(".vectors.npz")
    return Path(clean_table).with_suffix(f".{re.sub(r'[^A-Za-z0-9.]+', '-', embedder.name)}.vectors.npz")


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
