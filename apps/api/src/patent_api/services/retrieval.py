"""Retrieval explorer over the synthetic historical knowledge base (shared with live sessions).

The index is built once per process. BGE-M3 is loaded lazily (about a minute on CPU) the first time
a semantic query is not in the on-disk query cache; corpus vectors come from the embedding cache.
"""

from __future__ import annotations

import threading
import time

from evaluation.benchmarks import synthetic_cases as SC
from evaluation.experiments.agent_experiment import synthetic_environment
from patent_api.config import dense_enabled
from rag.retrieval.corpus import family_key
from rag.retrieval.langchain_retriever import CaseBoundRetriever, KnowledgeBaseIndex
from rag.retrieval.specificity import specificity_flags

METHODS = {"R1_exact_name": "Exact name", "R2_bm25": "BM25 (lexical)", "R3_dense": "BGE-M3 semantic",
           "R4_hybrid_rrf": "Hybrid BM25 + semantic (RRF)", "R5_context_fusion": "Context fusion: exact + BM25 + semantic"}
_lock = threading.Lock()
_state: dict = {}


def environment():
    with _lock:
        if "corpus" not in _state:
            corpus, source = synthetic_environment()
            _state.update(corpus=corpus, source=source, dense_meta=None, encoder=None, index=KnowledgeBaseIndex(corpus))
            if dense_enabled():
                from rag.retrieval.dense_cache import build_dense_search

                t = time.perf_counter()
                search, meta = build_dense_search(corpus)
                _state["index"] = KnowledgeBaseIndex(corpus, dense_search=search)
                _state["encoder"] = meta.pop("encoder")
                _state["dense_meta"] = {**{k: v for k, v in meta.items() if k != "stats"}, "index_seconds": round(time.perf_counter() - t, 2)}
                _state["dense_stats"] = meta["stats"]
        return _state


def status() -> dict:
    st = environment()
    enc = st.get("encoder")
    return {"corpus_size": len(st["corpus"]), "dense_available": st.get("dense_meta") is not None, "dense": st.get("dense_meta"),
            "encoder_loaded": bool(enc and enc.loads), "query_cache": st.get("dense_stats"),
            "knowledge_base": "synthetic_pilot_v1 historical definitions (synthetic, no corporate content)"}


def patents() -> list[dict]:
    st = environment()
    by = {}
    for e in st["corpus"]:
        p = by.setdefault(e.family_key, {"family_key": e.family_key, "patent_title": e.patent_title, "elements": []})
        p["elements"].append({"definition_id": e.definition_id, "element_name": e.element_name, "definition": e.definition_text,
                              "specificity_markers": specificity_flags(e.definition_text)["specificity_markers"]})
    return sorted(by.values(), key=lambda p: p["family_key"] or "")


def search(query: str, element_name: str | None, case_id: str | None, k: int, methods: list[str]) -> dict:
    st = environment()
    fam = family_key(case_id.split(":", 1)[1]) if case_id and ":" in case_id else None
    held = st["source"].load(case_id).held_out_texts if case_id and case_id in getattr(st["source"], "cases", {}) else frozenset()
    qrels = SC.qrels_for(element_name) if element_name else {}
    out = {}
    for m in methods:
        if m in ("R3_dense", "R4_hybrid_rrf", "R5_context_fusion") and st.get("dense_meta") is None:
            out[m] = {"label": METHODS[m], "error": "semantic retrieval disabled or unavailable"}
            continue
        t = time.perf_counter()
        r = CaseBoundRetriever(index=st["index"], method=m, k=k, family_key=fam, held_out_texts=held, element_name=element_name or query)
        docs = r.invoke(query)
        out[m] = {"label": METHODS[m], "seconds": round(time.perf_counter() - t, 3),
                  "results": [{"rank": d.metadata["rank"], "definition_id": d.metadata["definition_id"], "element_name": d.metadata["element_name"],
                               "patent_title": d.metadata["patent_title"], "family_key": d.metadata["family_key"], "score": d.metadata["score"],
                               "text": d.page_content, "specificity_markers": d.metadata["specificity_markers"],
                               "synthetic_relevance": qrels.get(d.metadata["definition_id"])} for d in docs]}
    return {"query": query, "element_name": element_name, "case_id": case_id, "excluded_family": fam, "k": k, "methods": out,
            "relevance_note": "synthetic_relevance = developer-written synthetic qrels (0/1/2), not expert labels" if qrels else None}
