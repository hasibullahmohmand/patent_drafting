"""LangChain retriever over the knowledge-base corpus, bound to one case's leakage context.

Why this module exists
----------------------
The graph's ``contextual_rag`` node must (1) use the Phase 2 retrieval methods unchanged, (2) apply
the leakage filter of the *current* case (its own patent family and exact-duplicate held-out texts are
never returned), and (3) appear in local traces. Wrapping the retrievers as a LangChain
``BaseRetriever`` gives retriever callbacks (spans) for free. Methods:

``R1_exact_name``, ``R2_bm25``, ``R5_lexical_fusion`` (RRF of R1 and R2; the locally available
fusion) and, when corpus embeddings and an encoder are supplied, ``R3_dense``, ``R4_hybrid_rrf``
(R2 + R3) and ``R5_context_fusion`` (R1 + R2 + R3). Each document carries the definition ID, score,
family key and the general-vs-specific markers used by the definition agent.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from rag.retrieval.corpus import CorpusEntry
from rag.retrieval.lexical import BM25Retriever, ExactNameRetriever, reciprocal_rank_fusion
from rag.retrieval.specificity import specificity_flags

LEXICAL_METHODS = ("R1_exact_name", "R2_bm25", "R5_lexical_fusion")
DENSE_METHODS = ("R3_dense", "R4_hybrid_rrf", "R5_context_fusion")


class LeakageViolation(RuntimeError):
    pass


@dataclass
class KnowledgeBaseIndex:
    """Corpus plus lexical indexes, built once and shared by all cases of a run."""

    corpus: Sequence[CorpusEntry]
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    rrf_k: int = 60
    dense_search: Callable[[str, int, Callable[[int], bool]], list[tuple[int, float]]] | None = None
    r1: ExactNameRetriever = field(init=False)
    r2: BM25Retriever = field(init=False)

    def __post_init__(self):
        self.r1 = ExactNameRetriever(self.corpus)
        self.r2 = BM25Retriever(self.corpus, k1=self.bm25_k1, b=self.bm25_b)

    def search(self, method: str, name: str, query_text: str, k: int, allowed: Callable[[int], bool]) -> list[tuple[int, float]]:
        depth = max(k, 100)
        if method == "R1_exact_name":
            return self.r1.search(name, k, allowed)
        if method == "R2_bm25":
            return self.r2.search(query_text, k, allowed)
        if method == "R5_lexical_fusion":
            return reciprocal_rank_fusion([self.r1.search(name, depth, allowed), self.r2.search(query_text, depth, allowed)], k, self.rrf_k)
        if method in DENSE_METHODS:
            if self.dense_search is None:
                raise ValueError(f"{method} needs corpus embeddings and an encoder (not available in this run)")
            dense = self.dense_search(query_text, depth, allowed)
            if method == "R3_dense":
                return dense[:k]
            bm25 = self.r2.search(query_text, depth, allowed)
            if method == "R4_hybrid_rrf":
                return reciprocal_rank_fusion([bm25, dense], k, self.rrf_k)
            return reciprocal_rank_fusion([self.r1.search(name, depth, allowed), bm25, dense], k, self.rrf_k)
        raise ValueError(f"unknown retrieval method {method!r}")


class CaseBoundRetriever(BaseRetriever):
    """Retriever for one case: excludes the case's family and exact duplicates of its own texts."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: KnowledgeBaseIndex
    method: str = "R5_lexical_fusion"
    k: int = 10
    family_key: str | None = None
    held_out_texts: frozenset = frozenset()
    element_name: str = ""
    excluded_families: frozenset = frozenset()  # held-out (test) families of the split
    excluded_definition_ids: frozenset = frozenset()  # identified near-duplicates of protected texts

    def _allowed(self, i: int) -> bool:
        entry = self.index.corpus[i]
        if self.family_key is not None and entry.family_key == self.family_key:
            return False
        if entry.family_key in self.excluded_families or entry.definition_id in self.excluded_definition_ids:
            return False
        return entry.definition_text_normalized not in self.held_out_texts

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        hits = self.index.search(self.method, self.element_name or query, query, self.k, self._allowed)
        docs = []
        for rank, (i, score) in enumerate(hits, start=1):
            entry = self.index.corpus[i]
            if (self.family_key is not None and entry.family_key == self.family_key) or entry.family_key in self.excluded_families:
                raise LeakageViolation(f"definition {entry.definition_id} belongs to an excluded family")
            if entry.definition_id in self.excluded_definition_ids:
                raise LeakageViolation(f"definition {entry.definition_id} is an identified near-duplicate")
            flags = specificity_flags(entry.definition_text)
            docs.append(Document(
                page_content=entry.definition_text,
                metadata={"definition_id": entry.definition_id, "element_name": entry.element_name, "patent_title": entry.patent_title,
                          "family_key": entry.family_key, "score": round(float(score), 6), "rank": rank, "method": self.method,
                          "specificity_markers": flags["specificity_markers"], "potentially_reusable_general": flags["potentially_reusable_general"]},
            ))
        return docs
