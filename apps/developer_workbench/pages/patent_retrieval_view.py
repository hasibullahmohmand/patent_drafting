"""Stages 6–7 — Patent-Level Retrieval Playground & Historical Patent Selection."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from apps.developer_workbench.components.metric_help import metric_tooltip_text
from apps.developer_workbench.components.ranking_tables import render_five_tab_rankings
from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.registry_service import (
    load_cached_system_status,
    resolve_corpus_snapshot_hash,
)
from apps.developer_workbench.services.retrieval_service import (
    PatentRetrievalParams,
    WorkbenchRetrievalService,
)
from apps.developer_workbench.services.anti_leakage import SourceIdentityResolution
from apps.developer_workbench.state.session_state import WorkbenchSession, hash_signature
from packages.models.embeddings.factory import DEFAULT_PATENT_MODEL_KEYS
from packages.rag.search.semantic import format_patent_query_text


def _resolution_from_dict(data: dict | None) -> SourceIdentityResolution | None:
    if not data:
        return None
    return SourceIdentityResolution(
        source_patent_code=data.get("source_patent_code"),
        source_title=data.get("source_title"),
        source_file_name=data.get("source_file_name"),
        is_completed_case=bool(data.get("is_completed_case")),
        excluded_db_patent_ids=tuple(int(x) for x in data.get("excluded_db_patent_ids") or []),
        excluded_duplicate_identities=tuple(data.get("excluded_duplicate_identities") or []),
        total_corpus_patents=int(data.get("total_corpus_patents") or 0),
        eligible_patents_count=int(data.get("eligible_patents_count") or 0),
        total_corpus_elements=int(data.get("total_corpus_elements") or 0),
        eligible_elements_count=int(data.get("eligible_elements_count") or 0),
        validation_status=data.get("validation_status") or "BLOCKED",
        blocker_reason=data.get("blocker_reason"),
        notes=tuple(data.get("notes") or []),
    )


def render_patent_retrieval_page(session: WorkbenchSession) -> None:
    st.markdown("### Stages 4–5 — Patent-Level Retrieval & Selection")

    approved_names = session.approved_element_names()
    if not approved_names:
        st.warning("No approved Unsurlar available. Approve selected Unsurlar in **Stage 3 (Unsur Extraction & Review)** first.")
        return

    resolution = _resolution_from_dict(session.leakage_resolution)
    if resolution is None:
        st.error("Anti-leakage identity is not initialized. Visit **Stage 1 — Document Intake** first.")
        return

    title = session.invention_title
    cache = WorkbenchCacheStore()
    sys_status = load_cached_system_status() or {}
    corpus_hash, corpus_verified = resolve_corpus_snapshot_hash()
    if not corpus_verified:
        cached_hash = (sys_status.get("postgres") or {}).get("corpus_snapshot_hash")
        if cached_hash:
            corpus_hash = cached_hash
    emb_fp = (sys_status.get("embedding_service") or {}).get("instance_fingerprint")

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        q_form_label = c1.selectbox(
            "Query Formulation",
            ["Tüm Unsurlar (all_elements)", "Başlık + Tüm Unsurlar (title_all_elements)"],
            index=0,
            key="pat_q_form",
        )
        q_form = "title_all_elements" if q_form_label.startswith("Başlık") else "all_elements"
        cand_rep = c2.selectbox("Candidate Representation", ["all_elements", "title_all_elements"], index=0, key="pat_c_rep")
        strategy = c3.selectbox("Retrieval Strategy", ["hybrid_rrf", "semantic", "bm25"], index=0, key="pat_strategy")

        c4, c5, c6 = st.columns(3)
        model_key = c4.selectbox(
            "Embedding Model",
            list(DEFAULT_PATENT_MODEL_KEYS),
            index=2,
            disabled=(strategy == "bm25"),
            key="pat_model",
        )
        sem_depth = c5.number_input("Semantic Depth", min_value=5, max_value=200, value=50, step=5, disabled=(strategy == "bm25"), help=metric_tooltip_text("candidate_depth"), key="pat_sem_depth")
        top_k = c6.number_input("Final Top-K", min_value=1, max_value=100, value=20, step=5, help=metric_tooltip_text("top_k"), key="pat_top_k")

        with st.expander("BM25, RRF & BGE Cross-Encoder Settings", expanded=False):
            b1, b2, b3, b4 = st.columns(4)
            lex_rep = b1.selectbox("BM25 Representation", ["all_elements", "title_all_elements"], index=0, key="pat_lex_rep")
            bm25_depth = b2.number_input("BM25 Depth", min_value=5, max_value=200, value=50, step=5, key="pat_bm25_depth")
            bm25_k1 = b3.number_input("BM25 k1", min_value=0.1, max_value=5.0, value=1.5, step=0.1, help=metric_tooltip_text("bm25"), key="pat_k1")
            bm25_b = b4.number_input("BM25 b", min_value=0.0, max_value=1.0, value=0.75, step=0.05, key="pat_b")

            r1, r2, r3 = st.columns(3)
            rrf_k = r1.number_input("RRF k_rrf", min_value=1, max_value=200, value=60, step=5, help=metric_tooltip_text("rrf"), key="pat_rrf_k")
            w_sem = r2.number_input("Semantic Weight", min_value=0.0, max_value=5.0, value=1.0, step=0.1, key="pat_w_sem")
            w_bm25 = r3.number_input("BM25 Weight", min_value=0.0, max_value=5.0, value=1.0, step=0.1, key="pat_w_bm25")

            g1, g2, g3, g4, g5 = st.columns(5)
            enable_bge = g1.checkbox("Enable BGE Reranker", value=False, key="pat_bge_en")
            rerank_depth = g2.selectbox("Rerank Depth", [10, 20, 30, 50], index=1, disabled=not enable_bge, help=metric_tooltip_text("reranking_depth"), key="pat_rer_depth")
            rer_cand_rep = g3.selectbox("BGE Candidate Text", ["all_elements", "title_all_elements"], index=0, disabled=not enable_bge, key="pat_rer_crep")
            rer_bs = g4.number_input("Batch Size", min_value=1, max_value=64, value=16, disabled=not enable_bge, key="pat_rer_bs")
            rer_ml = g5.number_input("Max Seq Len", min_value=128, max_value=4096, value=1024, step=128, disabled=not enable_bge, key="pat_rer_ml")

    params = PatentRetrievalParams(
        query_formulation=q_form,
        candidate_representation=cand_rep,
        retrieval_strategy=strategy,
        model_key=model_key,
        semantic_depth=int(sem_depth),
        lexical_representation=lex_rep,
        bm25_depth=int(bm25_depth),
        bm25_k1=float(bm25_k1),
        bm25_b=float(bm25_b),
        rrf_k=int(rrf_k),
        rrf_semantic_weight=float(w_sem),
        rrf_bm25_weight=float(w_bm25),
        enable_reranker=bool(enable_bge),
        rerank_depth=int(rerank_depth),
        rerank_query_representation=q_form,
        rerank_candidate_representation=rer_cand_rep,
        rerank_batch_size=int(rer_bs),
        rerank_max_length=int(rer_ml),
        top_k=int(top_k),
    )

    if q_form == "title_all_elements" and not title:
        st.warning("No invention title set — formatting falls back to `Unsurlar: ...` only.")
    exact_q = format_patent_query_text(approved_names, representation_name=q_form, title=title)
    st.caption("Exact Query Preview (sent to retriever — zero Tanım included):")
    st.code(exact_q, language="text")

    svc = WorkbenchRetrievalService(cache=cache, corpus_snapshot_hash=corpus_hash)
    est = svc.estimate_patent_remote_calls(approved_names, title, params, resolution)
    st.caption(
        f"**Cache status:** Result=`{est['stage_cache_status']}` · Query Vector=`{est['query_vector_cache_status']}` · "
        f"Est. embedding calls=`{est['estimated_embedding_calls']}` · Est. BGE pairs (max)=`{est['estimated_bge_pairs_max']}`"
    )

    b1, b2, b3 = st.columns(3)
    run_btn = b1.button("▶ Run Patent Retrieval", type="primary", width="stretch", key="pat_run_btn")
    load_btn = b2.button("📂 Load Saved Result", width="stretch", key="pat_load_btn")
    force_btn = b3.button("⟳ Force Recompute", width="stretch", key="pat_force_btn")

    if run_btn or load_btn or force_btn:
        if load_btn and est["stage_cache_status"] != "HIT":
            st.warning("No cached result matches this exact configuration.")
        else:
            recorder = session.get_recorder()
            with st.spinner("Executing Patent-Level Retrieval..."):
                try:
                    res = svc.run_patent_retrieval(
                        approved_names,
                        title=title,
                        params=params,
                        resolution=resolution,
                        recorder=recorder,
                        force_recompute=bool(force_btn),
                        instance_fingerprint=emb_fp,
                    )
                    session.patent_retrieval_config = params.to_dict()
                    session.patent_retrieval_result = res
                    session.patent_retrieval_signature = hash_signature(approved_names)
                    session.sync_recorder(recorder)
                    st.success("Patent retrieval finished." + (" (Cache HIT)" if res.get("cache_hit") else ""))
                    st.rerun()
                except Exception as exc:
                    session.sync_recorder(recorder)
                    st.error(f"Patent retrieval failed: {type(exc).__name__}: {exc}")

    # Results & Stage 7 Selection
    res = session.patent_retrieval_result
    if not res:
        return

    st.divider()
    if res.get("cache_hit"):
        st.info(f"Loaded from cache (saved `{res.get('cache_saved_at')}`).")
    lat = res.get("latencies") or {}
    st.caption(
        f"Latencies (s) — Embedding: `{lat.get('embedding')}` · Semantic DB: `{lat.get('semantic_db')}` · "
        f"BM25: `{lat.get('bm25')}` · RRF: `{lat.get('rrf')}` · BGE: `{lat.get('bge')}` · Total: `{lat.get('total')}`"
    )
    render_five_tab_rankings(res, scope="patent", key_prefix="pat")

    st.divider()
    st.markdown("#### Stage 5 — Manual Historical Patent Selection (for Element-Level Scopes)")
    final_rows = list(res.get("final_ranking") or [])
    sel_defaults = set(session.selected_patent_ids)
    sel_df = pd.DataFrame(
        [
            {
                "Select": int(r["patent_id"]) in sel_defaults,
                "Rank": r.get("final_rank") or r.get("rank"),
                "patent_id": int(r["patent_id"]),
                "Code": r.get("patent_code"),
                "Title": r.get("title") or "",
                "Provenance": r.get("retrieval_provenance") or r.get("provenance") or "",
            }
            for r in final_rows
        ]
    )
    edited = st.data_editor(
        sel_df,
        hide_index=True,
        disabled=["Rank", "patent_id", "Code", "Title", "Provenance"],
        width="stretch",
        key="stage7_selector_df",
    )
    q1, q2 = st.columns(2)
    if q1.button("Select Top-5 Patents", key="sel_top5_btn", width="stretch"):
        chosen = [int(r["patent_id"]) for r in final_rows[:5]]
        session.selected_patent_ids = chosen
        session.selected_patents_meta = [r for r in final_rows[:5]]
        session.selected_patents_signature = hash_signature([r.get("patent_id") for r in final_rows])
        st.rerun()
    if q2.button("Save Checked Patent Selection", type="primary", key="save_stage7_btn", width="stretch"):
        chosen_ids = [int(r["patent_id"]) for _, r in edited.iterrows() if r["Select"]]
        session.selected_patent_ids = chosen_ids
        session.selected_patents_meta = [r for r in final_rows if int(r["patent_id"]) in chosen_ids]
        session.selected_patents_signature = hash_signature([r.get("patent_id") for r in final_rows])
        st.success(f"Saved {len(chosen_ids)} selected historical patent(s) for Stage 8.")
        st.rerun()
