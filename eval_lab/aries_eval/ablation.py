"""Retrieval ablation with known answers. Needs no language model and no API key."""

from dataclasses import replace

import numpy as np

from .cases import Case
from .corpus import Corpus
from .retrieval import RetrievalConfig, Retriever, same_element


def queries(case: Case, corpus: Corpus) -> dict[str, str]:
    names = ", ".join(corpus.gold(case.case_id))
    return {
        "başlık": case.title,
        "rapor metni": case.text[:1500],
        "unsurlar + metin": f"{case.title}. Unsurlar: {names}. {case.text[:1500]}",
    }


def _covered(names: list[str], patents) -> int:
    pool = {n for p in patents for n in p.element_names}
    return sum(any(same_element(n, c) for c in pool) for n in names)


def _best_possible(names: list[str], corpus: Corpus, k: int) -> int:
    """Greedy upper bound: what k patents could cover if chosen knowing the answer."""
    left, count = set(names), 0
    table = [
        {n for n in names if any(same_element(n, c) for c in p.element_names)}
        for p in corpus.patents
    ]
    for _ in range(k):
        gain = max(table, key=lambda s: len(s & left)) & left
        left -= gain
        count += len(gain)
    return count


def patent_selection(cases: list[Case], corpus: Corpus, embedder=None, ks=(3, 5, 10, 20)):
    """Share of the filed patent's elements that the chosen patents also contain."""
    methods = ["bm25"] + (["dense", "hybrid"] if embedder else [])
    rows, rng = [], np.random.default_rng(0)
    prepared = []
    for case in cases:
        rest = corpus.without(case.case_id)
        everything = {n for p in rest.patents for n in p.element_names}
        names = [
            n for n in corpus.gold(case.case_id) if any(same_element(n, c) for c in everything)
        ]
        base = Retriever(rest, RetrievalConfig("bm25", "bm25", patents=max(ks), pool=60))
        prepared.append((case, rest, names, base))
    total = sum(len(names) for _, _, names, _ in prepared)
    for method in methods:
        for query in ("başlık", "rapor metni", "unsurlar + metin"):
            hits = dict.fromkeys(ks, 0)
            for case, _, names, base in prepared:
                base.config = replace(base.config, patent_method=method)
                base.embedder = embedder
                chosen = base.select_patents(queries(case, corpus)[query])
                for k in ks:
                    hits[k] += _covered(names, chosen[:k])
            rows.append([method, query, *(hits[k] / total for k in ks)])
    chance, best = dict.fromkeys(ks, 0.0), dict.fromkeys(ks, 0)
    for _, rest, names, _ in prepared:
        for k in ks:
            draws = [rng.choice(len(rest.patents), k, replace=False) for _ in range(20)]
            chance[k] += np.mean([_covered(names, [rest.patents[i] for i in d]) for d in draws])
            best[k] += _best_possible(names, rest, k)
    rows.append(["rastgele", "-", *(chance[k] / total for k in ks)])
    rows.append(["üst sınır", "cevabı bilerek", *(best[k] / total for k in ks)])
    return ["Yöntem", "Sorgu", *(f"İlk {k}" for k in ks)], rows, total
