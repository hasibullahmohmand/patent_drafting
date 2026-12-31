"""Stages 8–9 — Independent Per-Unsur Retrieval & Historical Tanım Selection (v2)."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from apps.developer_workbench.components.metric_help import metric_tooltip_text
from apps.developer_workbench.components.ranking_tables import render_five_tab_rankings
from apps.developer_workbench.pages.patent_retrieval_view import _resolution_from_dict
from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.registry_service import (
    load_cached_system_status,
    resolve_corpus_snapshot_hash,
)
from apps.developer_workbench.services.retrieval_service import (
    ElementRetrievalParams,
    WorkbenchRetrievalService,
    resolve_element_scope_patent_ids,
)
from apps.developer_workbench.services.session_store import (
    load_session_retrieval_records,
    load_session_selections,
    save_target_retrieval_record,
    save_target_selections,
    validate_selections_anti_leakage,
)
from apps.developer_workbench.state.session_state import WorkbenchSession
from packages.domain.retrieval import (
    SelectedHistoricalDefinitionRecord,
    assemble_knowledge_aggregation_input,
)
from packages.models.embeddings.factory import DEFAULT_PATENT_MODEL_KEYS
from packages.rag.search.bm25 import (
    DEFAULT_BM25_CONTEXT_WEIGHT,
    DEFAULT_BM25_REQUIRE_TARGET_MATCH,
    DEFAULT_BM25_TARGET_WEIGHT,
    format_element_lexical_query_preview,
)
from packages.rag.search.semantic import format_element_query_for_formulation

DEF_REPS = [
    "name_only",
    "name_definition",
    "name_definition_title",
    "name_definition_elements",
    "full_context",
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _recover_persisted_session_state(session: WorkbenchSession) -> None:
    """Recover incrementally persisted per-Unsur records & selections without inference."""
    if not session.element_retrieval_results_by_id:
        disk_recs = load_session_retrieval_records(session.session_id)
        if disk_recs:
            session.merge_element_retrieval_results(disk_recs)
    if not session.selected_historical_definitions_by_id:
        disk_sels = load_session_selections(session.session_id)
        if disk_sels:
            for tid, recs in disk_sels.items():
                session.set_target_selections(tid, recs)


def _build_selection_records_from_candidates(
    *,
    session: WorkbenchSession,
    target_id: str,
    target_name: str,
    target_rec: dict,
    picked_items: list[dict],
    selection_method: str,
) -> list[dict]:
    now = _utc_now_iso()
    records: list[dict] = []
    for item in picked_items:
        d = item["def_row"]
        c = item["cand"]
        rec = SelectedHistoricalDefinitionRecord(
            invention_scope_id=session.session_id,
            target_element_id=target_id,
            target_element_name=target_name,
            historical_definition_id=int(d["definition_id"]),
            historical_element_id=int(c.get("historical_element_id", c.get("element_id", 0))),
            historical_element_name=str(c.get("historical_element_name") or c.get("element_name") or ""),
            historical_patent_id=int(c.get("historical_patent_id", c.get("patent_id", 0))),
            historical_patent_code=str(c.get("historical_patent_code") or c.get("patent_code") or ""),
            historical_patent_title=c.get("historical_patent_title") or c.get("title"),
            definition_text=str(d.get("definition") or ""),
            historical_patent_all_elements=list(c.get("historical_patent_all_elements") or c.get("all_elements") or []),
            source_position=d.get("source_position"),
            source_rows=[int(x) for x in (d.get("source_rows") or [])],
            source_provenance=list(d.get("source_provenance") or []),
            retrieval_run_id=target_rec.get("retrieval_run_id"),
            config_fingerprint=target_rec.get("config_fingerprint"),
            retrieval_rank=int(c["final_rank"]) if c.get("final_rank") is not None else None,
            retrieval_provenance=str(c.get("retrieval_provenance") or c.get("provenance") or "unknown"),
            scores={
                "semantic_score": c.get("semantic_score"),
                "bm25_score": c.get("bm25_score"),
                "rrf_score": c.get("rrf_score"),
                "reranker_score": c.get("reranker_score"),
            },
            selected_at=now,
            selection_method=selection_method,  # type: ignore[arg-type]
            selection_dependency_snapshot=dict(target_rec.get("dependency_snapshot") or {}),
        )
        records.append(rec.model_dump())
    return records


def render_element_retrieval_page(session: WorkbenchSession) -> None:
    st.markdown("### Stages 6–7 — Element-Level Retrieval & Historical Tanım Selection")

    approved_refs = session.approved_element_refs()
    if not approved_refs:
        st.warning("Approve selected Unsurlar in **Stage 3 (Unsur Extraction & Review)** first.")
        return

    approved_names = [r.target_element_name for r in approved_refs]
    ref_by_id = {r.target_element_id: r for r in approved_refs}
    all_target_ids = [r.target_element_id for r in approved_refs]

    resolution = _resolution_from_dict(session.leakage_resolution)
    if resolution is None:
        st.error("Anti-leakage identity missing. Load a case or new invention in **Stage 1**.")
        return

    _recover_persisted_session_state(session)

    stage6_ranking = (session.patent_retrieval_result or {}).get("final_ranking") or []
    cache = WorkbenchCacheStore()
    sys_status = load_cached_system_status() or {}
    corpus_hash, corpus_verified = resolve_corpus_snapshot_hash()
    if not corpus_verified:
        cached_hash = (sys_status.get("postgres") or {}).get("corpus_snapshot_hash")
        if cached_hash:
            corpus_hash = cached_hash
    emb_fp = (sys_status.get("embedding_service") or {}).get("instance_fingerprint")

    # Readiness dashboard for future Knowledge Aggregation
    readiness = session.knowledge_aggregation_readiness_summary()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Approved Unsurlar", readiness["total"])
    m2.metric("Ready for KA", readiness["ready"])
    m3.metric("Incomplete / Missing", readiness["incomplete_no_selection"] + readiness["not_retrieved"])
    m4.metric("Stale", readiness["stale"])
    m5.metric("Failed", readiness["failed"])
    if readiness["has_mixed_configs"]:
        st.warning(
            f"Mixed retrieval configurations detected across targets "
            f"({len(readiness['distinct_config_fingerprints'])} distinct fingerprints: "
            f"`{', '.join(readiness['distinct_config_fingerprints'])}`)."
        )
    if session.legacy_unmigrated_element_results or session.legacy_unmigrated_selections:
        st.warning(
            "Some legacy v1 name-keyed records could not be unambiguously migrated to stable "
            "element IDs and were quarantined in `legacy_unmigrated_*`. They will NOT be passed downstream."
        )

    with st.expander("Per-Unsur Readiness Status Table", expanded=False):
        status_rows = [
            {
                "ID": info["target_element_id"],
                "Target Unsur": info["target_element_name"],
                "Status": info["status"],
                "Retrieved": info["retrieved_count"],
                "Selected Tanım": info["selected_count"],
                "Cache Hit": info["cache_hit"],
                "Config": info["config_summary"],
                "Fingerprint": info["config_fingerprint"] or "—",
                "Notes": "; ".join(info["stale_reasons"] + info["selection_stale_reasons"]) or info.get("error_message") or "",
            }
            for info in readiness["per_target"].values()
        ]
        st.dataframe(pd.DataFrame(status_rows), hide_index=True, width="stretch")

    # Target Selection Controls (keyed strictly by stable target_element_id!)
    ms_key = f"elem_target_ids_{session.session_id}"
    if ms_key not in st.session_state:
        st.session_state[ms_key] = all_target_ids[: min(3, len(all_target_ids))]
    else:
        st.session_state[ms_key] = [tid for tid in st.session_state[ms_key] if tid in ref_by_id]

    with st.container(border=True):
        tc1, tc2, tc3 = st.columns([3.0, 1.0, 1.1])
        if tc2.button("Select All Approved", key="elem_sel_all_btn", width="stretch"):
            st.session_state[ms_key] = list(all_target_ids)
            st.rerun()
        missing_or_stale_ids = [
            tid
            for tid, info in readiness["per_target"].items()
            if info["status"] in {"not_retrieved", "stale", "failed"}
        ]
        if tc3.button("Select Missing / Stale", key="elem_sel_miss_btn", width="stretch", disabled=not missing_or_stale_ids):
            st.session_state[ms_key] = missing_or_stale_ids
            st.rerun()
        selected_target_ids = tc1.multiselect(
            "Target Approved Unsurlar (1, multiple, or all — keyed by stable ID)",
            options=all_target_ids,
            format_func=lambda tid: f"{tid} — {ref_by_id[tid].target_element_name}",
            key=ms_key,
        )

        c1, c2, c3, c4 = st.columns(4)
        scope_mode = c1.selectbox(
            "Search Scope (pre-Top-K)",
            ["entire_corpus", "top_n_patents", "all_retrieved_patents", "manual_patents"],
            index=0,
            key="elem_scope_mode",
        )
        top_n = c2.number_input("Top-N Patents", min_value=1, max_value=50, value=10, disabled=(scope_mode != "top_n_patents"), key="elem_top_n")
        q_form = c3.selectbox(
            "Semantic Query Formulation",
            ["element_name_only", "element_plus_all_elements"],
            index=0,
            key="elem_q_form",
        )
        lex_strategy = c4.selectbox(
            "BM25 Lexical Strategy",
            ["target_only", "weighted_target_context"],
            index=0,
            key="elem_lex_strategy",
        )

        c5, c6, c7, c8 = st.columns(4)
        cand_rep = c5.selectbox("Semantic Candidate Rep", DEF_REPS, index=0, key="elem_c_rep")
        lex_rep = c6.selectbox("BM25 Lexical Rep", DEF_REPS, index=0, key="elem_lex_rep")
        strategy = c7.selectbox("Retrieval Strategy", ["hybrid_rrf", "semantic", "bm25"], index=0, key="elem_strategy")
        top_k = c8.number_input("Final Top-K", min_value=1, max_value=100, value=15, step=5, key="elem_top_k")

        c9, c10 = st.columns(2)
        model_key = c9.selectbox("Embedding Model", list(DEFAULT_PATENT_MODEL_KEYS), index=0, disabled=(strategy == "bm25"), key="elem_model")
        sem_depth = c10.number_input("Semantic Depth", min_value=5, max_value=200, value=50, step=5, disabled=(strategy == "bm25"), key="elem_sem_depth")

        with st.expander("BM25 Contextual Weights, RRF & BGE Cross-Encoder Settings", expanded=False):
            w1, w2, w3 = st.columns(3)
            bm25_tw = w1.number_input(
                "Target Weight (experimental)",
                min_value=0.1,
                max_value=5.0,
                value=DEFAULT_BM25_TARGET_WEIGHT,
                step=0.1,
                disabled=(lex_strategy != "weighted_target_context"),
                key="elem_bm25_tw",
            )
            bm25_cw = w2.number_input(
                "Context Weight (experimental)",
                min_value=0.0,
                max_value=2.0,
                value=DEFAULT_BM25_CONTEXT_WEIGHT,
                step=0.05,
                disabled=(lex_strategy != "weighted_target_context"),
                key="elem_bm25_cw",
            )
            bm25_req_t = w3.checkbox(
                "Require Target Token Match",
                value=DEFAULT_BM25_REQUIRE_TARGET_MATCH,
                disabled=(lex_strategy != "weighted_target_context"),
                key="elem_bm25_req_t",
            )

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
        lexical_query_strategy=lex_strategy,
        bm25_target_weight=float(bm25_tw),
        bm25_context_weight=float(bm25_cw),
        bm25_require_target_match=bool(bm25_req_t),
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
    st.caption(
        f"**Effective Scope:** {scope_desc} · **Corpus Hash:** `{corpus_hash}` "
        f"({'verified' if corpus_verified else 'UNVERIFIED — cache reuse restricted'}) · "
        f"**Source Exclusion:** `{list(resolution.excluded_db_patent_ids)}`"
    )

    selected_refs = [ref_by_id[tid] for tid in selected_target_ids]
    svc = WorkbenchRetrievalService(cache=cache, corpus_snapshot_hash=corpus_hash)

    if selected_refs:
        first_ref = selected_refs[0]
        p1, p2 = st.columns(2)
        with p1:
            if strategy in {"semantic", "hybrid_rrf"}:
                st.caption(f"Semantic Query Preview (`{first_ref.target_element_id}` — `{first_ref.target_element_name}`):")
                st.code(
                    format_element_query_for_formulation(
                        first_ref.target_element_name,
                        query_formulation=q_form,
                        patent_elements=approved_names,
                    ),
                    language="text",
                )
        with p2:
            if strategy in {"bm25", "hybrid_rrf"}:
                st.caption(f"BM25 Lexical Query Preview (`{first_ref.target_element_id}` — `{first_ref.target_element_name}`):")
                st.code(
                    format_element_lexical_query_preview(
                        first_ref.target_element_name,
                        lexical_strategy=lex_strategy,
                        patent_elements=approved_names,
                        target_weight=float(bm25_tw),
                        context_weight=float(bm25_cw),
                        require_target_match=bool(bm25_req_t),
                    ),
                    language="text",
                )
        est = svc.estimate_element_remote_calls(
            selected_refs,
            all_invention_elements=approved_names,
            params=params,
            resolution=resolution,
            stage6_ranking=stage6_ranking,
            stage7_selected_ids=session.selected_patent_ids,
            invention_scope_id=session.session_id,
        )
        st.caption(
            f"**Dry-run cache estimate:** Stage HITs=`{est['stage_cache_hits']}/{est['target_count']}` · "
            f"Est. embedding calls=`{est['estimated_embedding_calls']}` · "
            f"Est. BGE pairs (max)=`{est['estimated_bge_pairs_max']}`"
        )

    b1, b2, b3 = st.columns(3)
    run_btn = b1.button("▶ Run Selected Unsurlar", type="primary", width="stretch", disabled=not selected_refs, key="elem_run_btn")
    run_miss_btn = b2.button("▶ Run Missing / Stale Only", width="stretch", disabled=not missing_or_stale_ids, key="elem_run_miss_btn")
    force_btn = b3.button("⟳ Force Recompute Selected", width="stretch", disabled=not selected_refs, key="elem_force_btn")

    run_targets = [ref_by_id[tid] for tid in missing_or_stale_ids] if run_miss_btn else selected_refs
    if (run_btn or run_miss_btn or force_btn) and run_targets:
        recorder = session.get_recorder()
        with st.spinner(f"Running independent retrieval for {len(run_targets)} Unsur(s)..."):
            try:
                res = svc.run_element_retrieval(
                    run_targets,
                    all_invention_elements=approved_names,
                    params=params,
                    resolution=resolution,
                    stage6_ranking=stage6_ranking,
                    stage7_selected_ids=session.selected_patent_ids,
                    recorder=recorder,
                    invention_scope_id=session.session_id,
                    force_recompute=bool(force_btn),
                    instance_fingerprint=emb_fp,
                    on_target_complete=lambda tid, rec: save_target_retrieval_record(session.session_id, tid, rec),
                )
                # Incremental merge: preserves ALL previously retrieved targets!
                session.merge_element_retrieval_results(res["per_element_by_id"], config=params.to_dict())
                session.sync_recorder(recorder)
                sc = res["summary_counts"]
                st.success(
                    f"Completed `{sc['completed']}/{sc['total']}` targets "
                    f"(cache hits: `{sc['cache_hits']}`, failed: `{sc['failed']}`). "
                    f"Total stored in session: `{len(session.element_retrieval_results_by_id)}`."
                )
                st.rerun()
            except Exception as exc:
                session.sync_recorder(recorder)
                st.error(f"Element retrieval error: {type(exc).__name__}: {exc}")

    # Per-Unsur Inspector & Historical Tanım Selection
    if not session.element_retrieval_results_by_id:
        return

    st.divider()
    available_ids = [
        tid for tid in all_target_ids if tid in session.element_retrieval_results_by_id
    ] + [
        tid for tid in session.element_retrieval_results_by_id if tid not in ref_by_id
    ]
    chosen_tid = st.selectbox(
        "Inspect Target Unsur Results (keyed by stable ID)",
        available_ids,
        format_func=lambda tid: (
            f"{tid} — {session.element_retrieval_results_by_id[tid].get('target_element_name', tid)} "
            f"[{readiness['per_target'].get(tid, {}).get('status', 'orphan')}]"
        ),
        key="elem_inspect_target_id",
    )
    t_rec = session.element_retrieval_results_by_id[chosen_tid]
    t_name = str(t_rec.get("target_element_name") or chosen_tid)
    t_info = readiness["per_target"].get(chosen_tid) or {}

    if t_rec.get("status") == "failed":
        st.error(f"Target `{chosen_tid}` failed: {t_rec.get('error_message')}")
        return
    if t_info.get("is_stale"):
        st.warning("Stale result: " + "; ".join(t_info.get("stale_reasons") or []))

    st.caption(
        f"**Run ID:** `{t_rec.get('retrieval_run_id')}` · **Fingerprint:** `{t_rec.get('config_fingerprint')}` · "
        f"**Scope:** `{t_rec.get('scope_label')}` · **Cache HIT:** `{t_rec.get('cache_hit')}` · "
        f"**Corpus Verified:** `{t_rec.get('corpus_snapshot_verified')}`"
    )
    render_five_tab_rankings(t_rec, scope="element", key_prefix=f"elem_{chosen_tid}")

    # Stage 9 — Independent Historical Tanım Selection (persisted atomically per target_element_id)
    st.divider()
    st.markdown(f"#### Stage 7 — Historical Tanım Selection for `{chosen_tid}` (`{t_name}`)")
    st.caption("Evidence only — no generation. Selections are persisted atomically per `target_element_id`.")

    final_items = list(t_rec.get("final_ranking") or [])
    options_map: dict[str, dict] = {}
    ordered_items: list[dict] = []
    for c in final_items:
        for d in c.get("definitions") or []:
            did = d.get("definition_id")
            if did is None:
                continue
            hist_code = c.get("historical_patent_code") or c.get("patent_code")
            hist_ename = c.get("historical_element_name") or c.get("element_name")
            hist_eid = c.get("historical_element_id") or c.get("element_id")
            key_lbl = (
                f"#{c.get('final_rank')} | def_id={did} | hist_elem={hist_ename} "
                f"(hist_eid={hist_eid}) | {hist_code} — {str(d.get('definition') or '')[:85]}..."
            )
            payload = {"cand": c, "def_row": d, "label": key_lbl}
            options_map[key_lbl] = payload
            ordered_items.append(payload)

    if options_map:
        existing_sels = session.selected_historical_definitions_by_id.get(chosen_tid, [])
        existing_def_ids = {
            int(x.get("historical_definition_id", x.get("definition_id", -1)))
            for x in existing_sels
        }
        defaults = [lbl for lbl, obj in options_map.items() if int(obj["def_row"]["definition_id"]) in existing_def_ids]
        picked_labels = st.multiselect(
            f"Historical Tanımlar for `{chosen_tid}` — `{t_name}`",
            list(options_map.keys()),
            default=defaults,
            key=f"stage9_pick_{session.session_id}_{chosen_tid}",
        )
        sc1, sc2, sc3 = st.columns([2, 1, 1.4])
        top_sel_n = sc2.number_input("Top-N", min_value=1, max_value=min(20, len(ordered_items)), value=min(3, len(ordered_items)), key=f"stage9_topn_{chosen_tid}")
        if sc1.button(f"Save Manual Selection for `{chosen_tid}`", type="primary", width="stretch", key=f"stage9_save_{chosen_tid}"):
            recs = _build_selection_records_from_candidates(
                session=session,
                target_id=chosen_tid,
                target_name=t_name,
                target_rec=t_rec,
                picked_items=[options_map[lbl] for lbl in picked_labels],
                selection_method="manual",
            )
            validate_selections_anti_leakage({chosen_tid: recs}, resolution.excluded_db_patent_ids)
            session.set_target_selections(chosen_tid, recs)
            save_target_selections(session.session_id, session.selected_historical_definitions_by_id)
            st.success(f"Saved {len(recs)} manual historical Tanım selection(s) for `{chosen_tid}`.")
            st.rerun()
        if sc3.button(f"Explicit Select Top-{int(top_sel_n)}", width="stretch", key=f"stage9_topn_btn_{chosen_tid}"):
            recs = _build_selection_records_from_candidates(
                session=session,
                target_id=chosen_tid,
                target_name=t_name,
                target_rec=t_rec,
                picked_items=ordered_items[: int(top_sel_n)],
                selection_method="explicit_top_n",
            )
            validate_selections_anti_leakage({chosen_tid: recs}, resolution.excluded_db_patent_ids)
            session.set_target_selections(chosen_tid, recs)
            save_target_selections(session.session_id, session.selected_historical_definitions_by_id)
            st.success(f"Explicitly selected Top-{len(recs)} historical Tanım record(s) for `{chosen_tid}`.")
            st.rerun()
    else:
        st.caption("Full definition rows appear when results come from PostgreSQL (`element_definitions`).")

    # Future Phase 4.1 Knowledge Aggregation Input Contract Preview (Zero LLM Calls)
    if session.invention_analysis and session.intake_bundle and chosen_tid in ref_by_id:
        with st.expander(f"Future Knowledge Aggregation Input Contract Preview (`{chosen_tid}`)", expanded=False):
            try:
                ka_input = assemble_knowledge_aggregation_input(
                    invention_scope_id=session.session_id,
                    target_element_id=chosen_tid,
                    invention_analysis=session.invention_analysis,
                    source_documents=session.intake_bundle.get("source_documents") or [],
                    all_approved_elements=session.approved_elements,
                    selected_historical_definitions=session.selected_historical_definitions_by_id.get(chosen_tid, []),
                    target_retrieval_record=t_rec,
                    shared_patent_retrieval_context=session.selected_patents_meta or stage6_ranking[:5],
                    excluded_patent_ids=resolution.excluded_db_patent_ids,
                    source_patent_code=session.source_patent_code,
                    invention_title=session.invention_title,
                    retrieval_input_provenance=session.retrieval_input_provenance,
                )
                st.success(
                    f"Contract valid (`{ka_input.schema_version}`) · "
                    f"Selected historical Tanımlar: `{len(ka_input.selected_historical_definitions)}`"
                )
                for w in ka_input.readiness_warnings:
                    st.warning(w)
                st.json(ka_input.model_dump(), expanded=False)
            except ValueError as contract_err:
                st.error(f"Not ready for Knowledge Aggregation: {contract_err}")

    if any(session.selected_historical_definitions_by_id.values()):
        with st.expander("View Complete Saved Historical Tanım Selections (by target_element_id)", expanded=False):
            st.json(session.selected_historical_definitions_by_id, expanded=False)
