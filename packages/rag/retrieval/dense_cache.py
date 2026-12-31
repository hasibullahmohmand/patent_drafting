"""Cached BGE-M3 dense search for the production workflow (corpus and query vectors on disk).

Loading BGE-M3 on CPU takes about a minute, so the encoder is loaded lazily: only when the corpus
embeddings or a query vector are not already cached. Corpus vectors use
``dense.load_or_build_embeddings`` (keyed by model and corpus fingerprint); query vectors are cached
per query text in ``queries.npz``. Everything stays under ``data/cache/`` (ignored).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from models.env import REPO_ROOT
from rag.retrieval.corpus import CorpusEntry
from rag.retrieval.dense import ENCODER_SPECS, DenseEncoder, DenseRetriever, EncoderSpec, load_or_build_embeddings

DEFAULT_DIR = REPO_ROOT / "data" / "cache" / "embeddings"


class LazyEncoder:
    """Has the ``DenseEncoder`` interface; loads the model on first ``encode``/``device`` access."""

    def __init__(self, spec: EncoderSpec, *, device: str = "cpu", batch_size: int = 8, factory: Callable | None = None):
        self.spec = spec
        self._device, self._batch, self._factory = device, batch_size, factory
        self._enc = None
        self.loads = 0

    def _get(self):
        if self._enc is None:
            self._enc = (self._factory or (lambda: DenseEncoder(self.spec, device=self._device, batch_size=self._batch)))()
            self.loads += 1
        return self._enc

    @property
    def device(self):
        return self._get().device

    @property
    def fp16(self):
        return self._get().fp16

    def encode(self, texts: Sequence[str], *, is_query: bool) -> np.ndarray:
        return self._get().encode(texts, is_query=is_query)


class DenseQueryCache:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.vectors: dict[str, np.ndarray] = {}
        if self.path.exists():
            with np.load(self.path) as data:
                self.vectors = {k: data[k] for k in data.files}

    @staticmethod
    def key(model_id: str, text: str) -> str:
        return "q_" + hashlib.sha256(f"{model_id}\x1f{text}".encode("utf-8")).hexdigest()[:24]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.path, **self.vectors)


def build_dense_search(corpus: Sequence[CorpusEntry], *, model_id: str = "BAAI/bge-m3", cache_dir: Path = DEFAULT_DIR,
                       encoder: LazyEncoder | None = None) -> tuple[Callable, dict]:
    """Return ``dense_search(query, depth, allowed)`` for ``KnowledgeBaseIndex`` plus embedding metadata."""
    encoder = encoder or LazyEncoder(ENCODER_SPECS[model_id])
    vectors, meta = load_or_build_embeddings(encoder, [e.index_text for e in corpus], Path(cache_dir))
    retriever = DenseRetriever(vectors, [e.definition_id for e in corpus])
    qcache = DenseQueryCache(Path(cache_dir) / f"{model_id.replace('/', '__')}__queries.npz")
    stats = {"query_cache_hits": 0, "query_encodes": 0}

    def dense_search(query: str, depth: int, allowed):
        k = DenseQueryCache.key(model_id, query)
        if k in qcache.vectors:
            stats["query_cache_hits"] += 1
        else:
            qcache.vectors[k] = encoder.encode([query], is_query=True)[0]
            qcache.save()
            stats["query_encodes"] += 1
        return retriever.search_vector(qcache.vectors[k], depth, allowed)

    return dense_search, {**meta, "stats": stats, "encoder": encoder}
