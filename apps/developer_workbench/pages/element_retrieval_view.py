"""Stages 8–9 — Element-Level Retrieval Playground & Historical Tanım Selection."""

from __future__ import annotations

import streamlit as st

from apps.developer_workbench.components.metric_help import metric_tooltip_text
from apps.developer_workbench.components.ranking_tables import render_five_tab_rankings
from apps.developer_workbench.pages.patent_retrieval_view import _resolution_from_dict
from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.registry_service import load_cached_system_status
from apps.developer_workbench.services.retrieval_service import (
    ElementRetrievalParams,
    WorkbenchRetrievalService,
    resolve_element_scope_patent_ids,
)
from apps.developer_workbench.state.session_state import WorkbenchSession, hash_signature
from packages.models.embeddings.factory import DEFAULT_PATENT_MODEL_KEYS
from packages.rag.search.semantic import format_element_query_for_formulation

DEF_REPS = [
    "name_only",
    "name_definition",
    "name_definition_title",
    "name_definition_elements",
    "full_context",
]


def render_element_retrieval_page(session: WorkbenchSession) -> None:
    st.markdown("### Stages 6–7 — Element-Level Retrieval & Historical Tanım Selection")

    approved_names = session.approved_element_names()
    if not approved_names:
        st.warning("Approve selected Unsurlar in **Stage 3 (Unsur Extraction & Review)** first.")
        return

    resolution = _resolution_from_dict(session.leakage_resolution)
    if resolution is None:
        st.error("Anti-leakage identity missing. Load a case or new invention in **Stage 1**.")
        return

    stage6_ranking = (session.patent_retrieval_result or {}).get("final_ranking") or []
    cache = WorkbenchCacheStore()
    sys_status = load_cached_system_status() or {}
    corpus_hash = (sys_status.get("postgres") or {}).get("corpus_snapshot_hash", "unknown")
    emb_fp = (sys_status.get("embedding_service") or {}).get("instance_fingerprint")

    with st.container(border=True):
        targets = st.multiselect(
            "Target Approved Unsurlar (1, multiple, or all)",
            approved_names,
            default=approved_names[: min(3, len(approved_names))],
            key="elem_targets",
        )
        c1, c2, c3 = st.columns(3)
        scope_mode = c1.selectbox(
            "Search Scope (applied pre-Top-K)",
            ["entire_corpus", "top_n_patents", "all_retrieved_patents", "manual_patents"],
            index=0,
            key="elem_scope_mode",
        )
        top_n = c2.number_input("Top-N Patents (if scope=top_n_patents)", min_value=1, max_value=50, value=10, disabled=(scope_mode != "top_n_patents"), key="elem_top_n")
        q_form = c3.selectbox(
            "Query Formulation (no target Tanım!)",
            ["element_name_only", "element_plus_all_elements"],
            index=0,
            key="elem_q_form",
        )

        c4, c5, c6 = st.columns(3)
        cand_rep = c4.selectbox("Semantic Candidate Rep", DEF_REPS, index=0, key="elem_c_rep")
        lex_rep = c5.selectbox("BM25 Lexical Rep", DEF_REPS, index=0, key="elem_lex_rep")
        strategy = c6.selectbox("Retrieval Strategy", ["hybrid_rrf", "semantic", "bm25"], index=0, key="elem_strategy")

        c7, c8, c9 = st.columns(3)
        model_key = c7.selectbox("Embedding Model", list(DEFAULT_PATENT_MODEL_KEYS), index=0, disabled=(strategy == "bm25"), key="elem_model")
        sem_depth = c8.number_input("Semantic Depth", min_value=5, max_value=200, value=50, step=5, disabled=(strategy == "bm25"), key="elem_sem_depth")
        top_k = c9.number_input("Final Top-K", min_value=1, max_value=100, value=15, step=5, key="elem_top_k")

        with st.expander("BM25, RRF & BGE Cross-Encoder Settings", expanded=False):
            b1, b2, b3 = st.columns(3)
            bm25_depth = b1.number_input("BM25 Depth", min_value=5, max_value=200, value=50, step=5, key="elem_bm25_depth")
            bm25_k1 = b2.number_input("BM25 k1", min_value=0.1, max_value=5.0, value=1.5, step=0.1, key="elem_k1")
            bm25_b = b3.number_input("BM25 b", min_value=0.0, max_value=1.0, value=0.75, step=0.05, key="elem_b")

            r1, r2, r3 = st.columns(3)
            rrf_k = r1.number_input("RRF k_rrf", min_value=1, max_value=200, value=60, step=5, help=metric_tooltip_text("rrf"), key="elem_rrf_k")
            w_sem = r2.number_input("Semantic Weight", min_value=0.0, max_value=5.0, value=1.0, step=0.1, key="elem_w_sem")
            w_bm25 = r3.number_input("BM25 Weight", min_value=0.0, max_value=5.0, value=1.0, step=0.1, key="elem_w_bm25")

            g1, g2, g3, g4, g5 = st.columns(5)
            enable_bge = g1.checkbox("Enable BGE Reranker", value=False, key="elem_bge_en")
            rer_depth = g2.selectbox("Rerank Depth", [10, 20, 30, 50], index=1, disabled=not enable_bge, key="elem_rer_depth")
            rer_crep = g3.selectbox("BGE Candidate Rep", DEF_REPS, index=0, disabled=not enable_bge, key="elem_rer_crep")
            rer_bs = g4.number_input("Batch Size", min_value=1, max_value=64, value=16, disabled=not enable_bge, key="elem_rer_bs")
            rer_ml = g5.number_input("Max Seq Len", min_value=128, max_value=4096, value=1024, step=128, disabled=not enable_bge, key="elem_rer_ml")

    params = ElementRetrievalParams(
        scope_mode=scope_mode,
        top_n_patents=int(top_n),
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
        rerank_depth=int(rer_depth),
        rerank_query_representation=q_form,
        rerank_candidate_representation=rer_crep,
        rerank_batch_size=int(rer_bs),
        rerank_max_length=int(rer_ml),
        top_k=int(top_k),
    )

    _, scope_desc = resolve_element_scope_patent_ids(
        params,
        stage6_ranking=stage6_ranking,
        stage7_selected_ids=session.selected_patent_ids,
    )
    st.caption(f"**Effective Scope:** {scope_desc} · Source exclusion always active: `{list(resolution.excluded_db_patent_ids)}`")

    if targets:
        sample_q = format_element_query_for_formulation(
            targets[0],
            query_formulation=q_form,
            patent_elements=approved_names,
        )
        st.caption(f"Exact Query Preview for `{targets[0]}`:")
        st.code(sample_q, language="text")

    b1, b2 = st.columns(2)
    run_btn = b1.button("▶ Run Element Retrieval", type="primary", width="stretch", disabled=not targets, key="elem_run_btn")
    force_btn = b2.button("⟳ Force Recompute", width="stretch", disabled=not targets, key="elem_force_btn")

    if run_btn or force_btn:
        svc = WorkbenchRetrievalService(cache=cache, corpus_snapshot_hash=corpus_hash)
        recorder = session.get_recorder()
        with st.spinner("Running Element-Level Retrieval..."):
            try:
                res = svc.run_element_retrieval(
                    targets,
                    all_invention_elements=approved_names,
                    params=params,
                    resolution=resolution,
                    stage6_ranking=stage6_ranking,
                    stage7_selected_ids=session.selected_patent_ids,
                    recorder=recorder,
                    force_recompute=bool(force_btn),
                    instance_fingerprint=emb_fp,
                )
                session.element_retrieval_config = params.to_dict()
                session.element_retrieval_result = res
                session.element_retrieval_signature = hash_signature(approved_names)
                session.sync_recorder(recorder)
                st.success("Element retrieval complete." + (" (Cache HIT)" if res.get("cache_hit") else ""))
                st.rerun()
            except Exception as exc:
                session.sync_recorder(recorder)
                st.error(f"Element retrieval failed: {type(exc).__name__}: {exc}")

    res = session.element_retrieval_result
    if not res:
        return

    st.divider()
    per_elem = res.get("per_element") or {}
    if not per_elem:
        st.info("No element results.")
        return

    chosen_target = st.selectbox("Inspect Target Unsur Results", list(per_elem.keys()), key="elem_inspect_target")
    t_res = per_elem[chosen_target]
    st.caption(f"Scope: `{t_res.get('scope_label')}` · Query: `{t_res.get('formatted_semantic_query')}`")
    render_five_tab_rankings(t_res, scope="element", key_prefix=f"elem_{chosen_target}")

    # Stage 9 — Historical Tanım Selection
    st.divider()
    st.markdown("#### Stage 7 — Historical Tanım Selection (Evidence Only — No Generation)")
    st.caption("Select one or multiple historical `definition_id` entries as structured evidence for future Knowledge Aggregation.")
    final_items = list(t_res.get("final_ranking") or [])
    options_map: dict[str, dict] = {}
    for c in final_items:
        for d in c.get("definitions") or []:
            did = d.get("definition_id")
            key_lbl = f"def_id={did} | elem={c.get('element_name')} (elem_id={c.get('element_id')}) | {c.get('patent_code')} — {str(d.get('definition') or '')[:90]}..."
            options_map[key_lbl] = {
                "target_element": chosen_target,
                "definition_id": did,
                "element_id": c.get("element_id"),
                "element_name": c.get("element_name"),
                "patent_id": c.get("patent_id"),
                "patent_code": c.get("patent_code"),
                "patent_title": c.get("title"),
                "definition": d.get("definition"),
                "other_patent_elements": c.get("all_elements") or [],
            }

    if options_map:
        existing_ids = {x.get("definition_id") for x in session.selected_historical_definitions.get(chosen_target, [])}
        defaults = [lbl for lbl, obj in options_map.items() if obj["definition_id"] in existing_ids]
        picked_labels = st.multiselect(
            f"Historical Tanımlar for `{chosen_target}`",
            list(options_map.keys()),
            default=defaults,
            key=f"stage9_pick_{chosen_target}",
        )
        if st.button(f"Save Selected Evidence for `{chosen_target}`", type="primary", key=f"stage9_save_{chosen_target}"):
            session.selected_historical_definitions[chosen_target] = [options_map[lbl] for lbl in picked_labels]
            st.success(f"Saved {len(picked_labels)} historical Tanım evidence item(s) for `{chosen_target}`.")
    else:
        st.caption("Full definition rows appear when results come from PostgreSQL (`element_definitions`).")

    if any(session.selected_historical_definitions.values()):
        with st.expander("View Complete Saved Stage 9 Evidence Bundle", expanded=False):
            st.json(session.selected_historical_definitions, expanded=False)
