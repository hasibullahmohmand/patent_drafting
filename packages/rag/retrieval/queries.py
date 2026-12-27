"""Retrieval queries, query-context ablation variants (A–E) and leakage controls.

Why this module exists
----------------------
A query describes an element of a *current* invention. Context is added in controlled steps:

    A  element name
    B  element name + invention title
    C  element name + technical explanation of the current invention
    D  element name + technical explanation + invention title
    E  D + related elements of the current invention

"Related elements" are the other elements of the current invention (in historical data: the
co-occurring element list). They indicate co-occurrence in one document, *not* an established
technical relationship.

Leakage control: for every query the corpus excludes all definitions of the query's own patent
family (``family_key``: base project code, so ``P9224A2_1`` and ``P9224A2_2`` share ``P9224``)
and any definition whose normalized text is identical to one of the query's own held-out texts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from rag.retrieval.corpus import CorpusEntry

VARIANTS = ("A", "B", "C", "D", "E")
MAX_RELATED = 15
MAX_EXPLANATION_CHARS = 1200


@dataclass(frozen=True)
class RetrievalQuery:
    query_id: str
    benchmark: str
    family_key: str | None
    element_name: str
    invention_title: str | None = None
    technical_explanation: str | None = None
    related_elements: tuple[str, ...] = ()
    held_out_texts: frozenset[str] = field(default_factory=frozenset)
    metadata: dict = field(default_factory=dict)


def build_query_text(q: RetrievalQuery, variant: str) -> str:
    parts = [q.element_name]
    explanation = (q.technical_explanation or "")[:MAX_EXPLANATION_CHARS]
    if variant in ("C", "D", "E") and explanation:
        parts.append(explanation)
    if variant in ("B", "D", "E") and q.invention_title:
        parts.append(q.invention_title)
    if variant == "E" and q.related_elements:
        parts.append("İlgili unsurlar: " + ", ".join(q.related_elements[:MAX_RELATED]))
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    return " | ".join(parts)


def missing_context(q: RetrievalQuery, variant: str) -> list[str]:
    """Fields a variant asks for but the query lacks (the variant then degrades towards A)."""
    missing = []
    if variant in ("B", "D", "E") and not q.invention_title:
        missing.append("invention_title")
    if variant in ("C", "D", "E") and not q.technical_explanation:
        missing.append("technical_explanation")
    if variant == "E" and not q.related_elements:
        missing.append("related_elements")
    return missing


class LeakageFilter:
    """Per-query candidate filter and duplicate accounting."""

    def __init__(self, corpus: Sequence[CorpusEntry]):
        self.corpus = corpus

    def allowed_fn(self, q: RetrievalQuery):
        corpus, family, held = self.corpus, q.family_key, q.held_out_texts

        def allowed(i: int) -> bool:
            entry = corpus[i]
            if family is not None and entry.family_key == family:
                return False
            return entry.definition_text_normalized not in held

        return allowed

    def audit(self, q: RetrievalQuery) -> dict:
        same_family = sum(1 for e in self.corpus if q.family_key is not None and e.family_key == q.family_key)
        duplicates = sum(
            1
            for e in self.corpus
            if e.definition_text_normalized in q.held_out_texts and (q.family_key is None or e.family_key != q.family_key)
        )
        return {"excluded_same_family": same_family, "excluded_cross_partition_exact_duplicates": duplicates}
