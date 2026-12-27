"""R1 exact normalized element-name matching and R2 BM25 lexical retrieval.

Why this module exists
----------------------
These are the transparent, CPU-only baselines that every learned method must beat.

* **R1** returns definitions whose normalized element name equals the query's normalized name.
  It has no notion of ranking among matches; ties are broken deterministically by definition id,
  which is effectively arbitrary order. It is a useful *signal*, not a retrieval restriction.
* **R2** is Okapi BM25 (k1=1.2, b=0.75) over the shared indexed content, implemented with an
  inverted index (no external dependency) so scores are fully reproducible.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence

from domain.normalization import normalize_element_name
from rag.retrieval.corpus import CorpusEntry
from rag.retrieval.text import tokenize

Ranked = list[tuple[int, float]]  # (corpus index, score), best first
Allowed = Callable[[int], bool]


class ExactNameRetriever:
    name = "R1_exact_name"

    def __init__(self, corpus: Sequence[CorpusEntry]):
        self.corpus = corpus
        self.by_name: dict[str, list[int]] = defaultdict(list)
        for i, entry in enumerate(corpus):
            self.by_name[entry.element_name_normalized].append(i)
        for ids in self.by_name.values():
            ids.sort(key=lambda i: corpus[i].definition_id)

    def search(self, element_name: str, k: int, allowed: Allowed | None = None) -> Ranked:
        hits = self.by_name.get(normalize_element_name(element_name), [])
        return [(i, 1.0) for i in hits if allowed is None or allowed(i)][:k]


class BM25Retriever:
    name = "R2_bm25"

    def __init__(self, corpus: Sequence[CorpusEntry], *, k1: float = 1.2, b: float = 0.75, stem: str = "f5"):
        self.corpus, self.k1, self.b, self.stem = corpus, k1, b, stem
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len: list[int] = []
        for i, entry in enumerate(corpus):
            counts = Counter(tokenize(entry.index_text, stem=stem))
            self.doc_len.append(sum(counts.values()))
            for term, tf in counts.items():
                self.postings[term].append((i, tf))
        n = len(corpus)
        self.avgdl = sum(self.doc_len) / max(n, 1)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def scores(self, query: str) -> dict[int, float]:
        scores: dict[int, float] = defaultdict(float)
        for term, qtf in Counter(tokenize(query, stem=self.stem)).items():
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf[term]
            for i, tf in postings:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                scores[i] += qtf * idf * tf * (self.k1 + 1) / (tf + norm)
        return scores

    def search(self, query: str, k: int, allowed: Allowed | None = None) -> Ranked:
        scored = [(i, s) for i, s in self.scores(query).items() if allowed is None or allowed(i)]
        scored.sort(key=lambda x: (-x[1], self.corpus[x[0]].definition_id))
        return scored[:k]


def reciprocal_rank_fusion(runs: Sequence[Ranked], k: int, rrf_k: int = 60) -> Ranked:
    """RRF (Cormack et al., 2009): score = sum over runs of 1 / (rrf_k + rank)."""
    fused: dict[int, float] = defaultdict(float)
    for run in runs:
        for rank, (i, _) in enumerate(run, start=1):
            fused[i] += 1.0 / (rrf_k + rank)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:k]
