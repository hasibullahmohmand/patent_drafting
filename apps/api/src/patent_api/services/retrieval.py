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


# ------------------------------------------------------------------ real historical knowledge base (local only)
# The 9,034-definition corpus from Phase 1 (data/processed/definitions.jsonl, ignored by git). Kept apart from the
# synthetic mode: it is searched locally and its content is never sent to an external model (live generation
# sessions use the synthetic knowledge base). Leakage protection excludes all six frozen benchmark families
# (development + held-out of davinci_split_v1, by project-code family), exact duplicates of their texts, and confirmed
# near-duplicates (none confirmed yet: candidates are listed for review, not excluded silently). Patent-family
# mappings beyond the project-code family are not invented.
# Dense retrieval over this corpus needs its BGE-M3 embeddings, which are not stored locally (the Colab cache was not
# retained and the CPU re-encoding is not repeated by decision), so only exact-name and BM25 methods are offered.
REAL_METHODS = {"R1_exact_name": "Exact name", "R2_bm25": "BM25 (lexical)", "R5_lexical_fusion": "Exact name + BM25 (RRF)"}
_real: dict = {}


def _real_paths():
    from patent_api.config import DATA, EXPERIMENTS

    return DATA / "processed" / "definitions.jsonl", EXPERIMENTS / "splits" / "davinci_split_v1.json", DATA / "experiments" / "retrieval"


def real_environment() -> dict:
    with _lock:
        if "corpus" in _real:
            return _real
        import json as _json

        from rag.retrieval.corpus import load_corpus
        from rag.retrieval.leakage import build_policy

        defs, split_file, ret_dir = _real_paths()
        if not defs.exists():
            _real.update(corpus=None, error="real knowledge base not found under data/processed")
            return _real
        t = time.perf_counter()
        corpus = load_corpus(defs)
        split = _json.loads(split_file.read_text(encoding="utf-8")) if split_file.exists() else {}
        families = {family_key(c) for c in (split.get("development") or []) + (split.get("held_out_test") or [])} - {None}
        confirmed_file = ret_dir / "confirmed_near_duplicates.json"
        confirmed = _json.loads(confirmed_file.read_text(encoding="utf-8")) if confirmed_file.exists() else []
        policy = build_policy(corpus, None, families, confirmed_near_duplicates=confirmed)
        index = KnowledgeBaseIndex(corpus)
        audit = dict(policy.audit)
        cands = audit.pop("near_duplicate_candidates", {})
        _real.update(corpus=corpus, index=index, policy=policy, error=None,
                     status={"corpus_size": len(corpus), "mode": "real_local_only", "split_id": split.get("split_id"),
                             "excluded_benchmark_families": len(families), "audit": audit,
                             "near_duplicate_candidates_for_review": len(cands), "confirmed_near_duplicates": len(confirmed),
                             "methods": REAL_METHODS, "dense_available": False,
                             "dense_note": "BGE-M3 embeddings of the 9,034 definitions are not stored locally (Colab cache not retained; CPU "
                                           "re-encoding not repeated by decision). Imported Colab metrics are shown under Evaluation.",
                             "external_models": "never: real corpus content stays on this machine",
                             "index_seconds": round(time.perf_counter() - t, 2)})
        return _real


def real_status() -> dict:
    env = real_environment()
    return env["status"] if env.get("corpus") else {"error": env.get("error"), "mode": "real_local_only"}


def real_search(query: str, element_name: str | None, k: int, methods: list[str]) -> dict:
    env = real_environment()
    if not env.get("corpus"):
        return {"error": env.get("error")}
    pol = env["policy"]
    out = {}
    for m in methods:
        if m not in REAL_METHODS:
            out[m] = {"label": m, "error": "not available for the real corpus (no stored dense embeddings)"}
            continue
        t = time.perf_counter()
        r = CaseBoundRetriever(index=env["index"], method=m, k=k, family_key=None, held_out_texts=pol.protected_texts,
                               excluded_families=pol.held_out_families, excluded_definition_ids=pol.near_duplicate_ids,
                               element_name=element_name or query)
        docs = r.invoke(query)
        out[m] = {"label": REAL_METHODS[m], "seconds": round(time.perf_counter() - t, 3),
                  "results": [{"rank": d.metadata["rank"], "definition_id": d.metadata["definition_id"], "element_name": d.metadata["element_name"],
                               "patent_title": d.metadata["patent_title"], "score": d.metadata["score"], "text": d.page_content,
                               "specificity_markers": d.metadata["specificity_markers"]} for d in docs]}
    return {"query": query, "element_name": element_name, "k": k, "mode": "real_local_only", "methods": out,
            "leakage": {"excluded_benchmark_families": len(pol.held_out_families), "excluded_exact_duplicates": pol.audit.get("excluded_exact_duplicates"),
                        "excluded_confirmed_near_duplicates": len(pol.near_duplicate_ids)},
            "relevance_note": "no relevance labels for the real corpus in this view (expert labels not available)"}


def colab_artifacts() -> list[dict]:
    """Completed Colab retrieval runs (imported files), read only."""
    import json as _json

    _, _, ret_dir = _real_paths()
    rows = []
    for d in sorted((ret_dir / "colab").glob("*")) if (ret_dir / "colab").exists() else []:
        m = d / "proxy" / "metrics.json"
        rows.append({"run": d.name, "config": _json.loads((d / "config.json").read_text(encoding="utf-8")) if (d / "config.json").exists() else None,
                     "wallclock": _json.loads((d / "colab_wallclock.json").read_text(encoding="utf-8")) if (d / "colab_wallclock.json").exists() else None,
                     "comparison_table": (d / "proxy" / "comparison_table.md").read_text(encoding="utf-8") if (d / "proxy" / "comparison_table.md").exists() else None,
                     "has_metrics": m.exists(), "label": "weak automatic labels (cross-family name match), not ground truth"})
    return rows
