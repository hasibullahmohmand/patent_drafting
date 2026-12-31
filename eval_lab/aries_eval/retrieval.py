"""Two-stage corporate search: first the nearest patents, then definitions inside them."""

import hashlib
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .corpus import Corpus, Definition, Patent
from .text import name_similarity, stem, strip_numerals, words

QUERY_TASK = (
    "Instruct: Given a technical invention description, retrieve corporate patents "
    "and element definitions with similar technical content\nQuery: "
)


class Bm25:
    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.docs = [Counter(stem(w) for w in words(t)) for t in texts]
        self.sizes = np.array([max(1, sum(d.values())) for d in self.docs], dtype=float)
        self.k1, self.b = k1, b
        seen = Counter(term for doc in self.docs for term in doc)
        n = len(texts)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in seen.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.docs))
        norm = self.k1 * (1 - self.b + self.b * self.sizes / self.sizes.mean())
        for term in {stem(w) for w in words(query)}:
            if term in self.idf:
                tf = np.array([d.get(term, 0) for d in self.docs], dtype=float)
                out += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return out


class Embedder(Protocol):
    name: str
    query_prefix: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


class Reranker(Protocol):
    name: str

    def scores(self, query: str, texts: list[str]) -> np.ndarray: ...


class CachedEmbedder:
    """Every distinct text is embedded once and kept on disk."""

    def __init__(self, inner: Embedder, folder: Path) -> None:
        self.inner, self.name, self.query_prefix = inner, inner.name, inner.query_prefix
        self.file = folder / f"emb-{inner.name.replace('/', '_')}.npz"
        self.known: dict[str, np.ndarray] = {}
        if self.file.exists():
            data = np.load(self.file)
            self.known = dict(zip(data["keys"].tolist(), data["vectors"], strict=True))

    def encode(self, texts: list[str]) -> np.ndarray:
        keys = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
        todo = {k: t for k, t in zip(keys, texts, strict=True) if k not in self.known}
        if todo:
            fresh = self.inner.encode(list(todo.values()))
            self.known |= dict(zip(todo, fresh.astype(np.float32), strict=True))
            self.file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                self.file, keys=np.array(list(self.known)), vectors=np.stack([*self.known.values()])
            )
        return np.stack([self.known[k] for k in keys])


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: combine rankings, not incomparable raw scores."""
    total: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            total[item] = total.get(item, 0.0) + 1 / (k + rank)
    return sorted(total, key=lambda i: (-total[i], i))


def top(scores: np.ndarray, n: int, *, positive: bool = False) -> list[int]:
    order = np.argsort(-scores, kind="stable")[:n].tolist()
    return [i for i in order if scores[i] > 0] if positive else order


def same_element(a: str, b: str) -> bool:
    return name_similarity(a, b) >= 0.8


@dataclass(frozen=True)
class RetrievalConfig:
    patent_method: str = "hybrid"  # bm25 | dense | hybrid
    definition_method: str = "hybrid"
    rerank: bool = False
    patents: int = 5
    definitions: int = 5
    pool: int = 30
    fallback: bool = True  # search the whole corpus when the top patents lack the element


class Retriever:
    def __init__(
        self,
        corpus: Corpus,
        config: RetrievalConfig,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        needs_dense = {"dense", "hybrid"} & {config.patent_method, config.definition_method}
        if needs_dense and embedder is None:
            raise SystemExit(
                "Anlamsal arama için model gerekli: --embedding verin veya bm25 seçin."
            )
        if config.rerank and reranker is None:
            raise SystemExit("Cross-encoder için --reranker verin.")
        self.corpus, self.config = corpus, config
        self.embedder, self.reranker = embedder, reranker
        self.patent_docs = [p.document() for p in corpus.patents]
        self.patent_bm25 = Bm25(self.patent_docs)

    def _rank(self, method: str, query: str, texts: list[str], bm25: Bm25, n: int) -> list[int]:
        rankings = []
        if method in ("bm25", "hybrid"):
            rankings.append(top(bm25.scores(query), n, positive=True))
        if method in ("dense", "hybrid"):
            assert self.embedder is not None
            vectors = self.embedder.encode(texts)
            asked = self.embedder.encode([self.embedder.query_prefix + query])[0]
            rankings.append(top(vectors @ asked, n))
        return rrf(rankings)[:n]

    def select_patents(self, description: str) -> list[Patent]:
        """Stage 1: the corporate patents closest to the whole invention."""
        c = self.config
        order = self._rank(c.patent_method, description, self.patent_docs, self.patent_bm25, c.pool)
        return [self.corpus.patents[i] for i in order[: c.patents]]

    def definitions_for(self, name: str, function: str, patents: list[Patent]) -> list[Definition]:
        """Stage 2: definitions of one element, one per patent, best first."""
        found = self._search(name, function, [d for p in patents for d in p.definitions])
        if self.config.fallback and not any(same_element(name, d.name) for d in found):
            chosen = {p.file for p in patents}
            rest = [
                d
                for p in self.corpus.patents
                if p.file not in chosen
                for d in p.definitions
                if same_element(name, d.name)
            ]
            found = [*self._search(name, function, rest), *found][: self.config.definitions]
        return found

    def _search(self, name: str, function: str, pool: list[Definition]) -> list[Definition]:
        if not pool:
            return []
        c = self.config
        texts = [f"{d.name}: {strip_numerals(d.text)}" for d in pool]
        order = self._rank(c.definition_method, f"{name}: {function}", texts, Bm25(texts), c.pool)
        if c.rerank and order:
            assert self.reranker is not None
            scores = self.reranker.scores(f"{name}: {function}", [texts[i] for i in order])
            order = [order[i] for i in np.argsort(-scores, kind="stable")]
        best: dict[tuple[str, str], Definition] = {}
        for i in order:
            best.setdefault((pool[i].patent, pool[i].name), pool[i])
        return list(best.values())[: c.definitions]
