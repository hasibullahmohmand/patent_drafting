"""Automatic weak-label retrieval benchmark (a preliminary diagnostic, NOT semantic ground truth).

Why this module exists
----------------------
Human relevance labels do not exist yet. To compare retrieval methods and query variants
reproducibly in the meantime, queries are simulated from held-out historical elements:

* query element  = a historical element whose normalized name also occurs in at least one *other*
  patent family (so a cross-family answer can exist);
* technical explanation = one held-out definition of that element (stands in for the current
  invention's description of the element); invention title = its patent title;
  related elements = its patent's co-occurring element list (co-occurrence, not relationships);
* weak relevance: grade 2 = same normalized element name in another family; grade 1 = same head
  word (last token, length >= 3) but a different name.

Known biases: labels are name-based, so R1 (exact-name match) is favoured by construction, and
semantically relevant definitions under different names count as irrelevant. Results must be
reported as proxy diagnostics only, separately from human-annotated evaluation.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence

from rag.retrieval.corpus import CorpusEntry
from rag.retrieval.queries import MAX_RELATED, RetrievalQuery

BENCHMARK_NAME = "weak_label_cross_family_name_match.v1"


def _head(name: str) -> str | None:
    tokens = name.split()
    return tokens[-1] if tokens and len(tokens[-1]) >= 3 else None


def build_weak_benchmark(corpus: Sequence[CorpusEntry], *, n_queries: int = 300, seed: int = 42):
    by_element: dict[str, list[int]] = defaultdict(list)
    families_by_name: dict[str, set[str]] = defaultdict(set)
    idx_by_name: dict[str, list[int]] = defaultdict(list)
    idx_by_head: dict[str, list[int]] = defaultdict(list)
    for i, e in enumerate(corpus):
        by_element[e.element_id].append(i)
        families_by_name[e.element_name_normalized].add(e.family_key or e.document_id)
        idx_by_name[e.element_name_normalized].append(i)
        head = _head(e.element_name_normalized)
        if head:
            idx_by_head[head].append(i)

    eligible = sorted(
        eid for eid, idxs in by_element.items() if len(families_by_name[corpus[idxs[0]].element_name_normalized]) >= 2
    )
    rng = random.Random(seed)
    sampled = sorted(rng.sample(eligible, min(n_queries, len(eligible))))

    queries, qrels = [], {}
    for n, eid in enumerate(sampled):
        idxs = sorted(by_element[eid], key=lambda i: corpus[i].definition_id)
        held = corpus[rng.choice(idxs)]
        name = held.element_name_normalized
        related = tuple(c for c in held.cooccurring_elements if c.casefold() != held.element_name.casefold())[:MAX_RELATED]
        qid = f"weak_{n:04d}"
        queries.append(
            RetrievalQuery(
                query_id=qid,
                benchmark=BENCHMARK_NAME,
                family_key=held.family_key,
                element_name=held.element_name,
                invention_title=held.patent_title,
                technical_explanation=held.definition_text,
                related_elements=related,
                held_out_texts=frozenset(corpus[i].definition_text_normalized for i in idxs),
                metadata={"element_id": eid, "held_out_definition_id": held.definition_id},
            )
        )
        grades: dict[str, int] = {}
        held_texts = queries[-1].held_out_texts
        head = _head(name)
        for i in idx_by_head.get(head, []) if head else []:
            if corpus[i].family_key != held.family_key and corpus[i].definition_text_normalized not in held_texts:
                grades[corpus[i].definition_id] = 1
        for i in idx_by_name[name]:
            if corpus[i].family_key != held.family_key and corpus[i].definition_text_normalized not in held_texts:
                grades[corpus[i].definition_id] = 2
        qrels[qid] = grades
    stats = {
        "benchmark": BENCHMARK_NAME,
        "label_type": "automatic_weak_labels_not_ground_truth",
        "seed": seed,
        "eligible_elements": len(eligible),
        "queries": len(queries),
        "mean_grade2_relevant_per_query": round(sum(sum(g == 2 for g in r.values()) for r in qrels.values()) / max(len(qrels), 1), 2),
        "mean_grade1_relevant_per_query": round(sum(sum(g == 1 for g in r.values()) for r in qrels.values()) / max(len(qrels), 1), 2),
    }
    return queries, qrels, stats
