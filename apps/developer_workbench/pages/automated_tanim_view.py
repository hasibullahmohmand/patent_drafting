"""Phase 4.5 — Automated On-Demand Per-Unsur Tanım Generation Workbench Page.

Preserves all existing manual step-by-step pages (Stages 1–11). Zero automatic live
API calls on Streamlit rerun; remote authorization is always required before live work.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from apps.developer_workbench.components.agent_notifications import (
    make_live_agent_notifier,
    queue_final_agent_toast,
)
from apps.developer_workbench.components.ranking_tables import render_five_tab_rankings
from apps.developer_workbench.services.automated_tanim_service import (
    build_target_progress_rows,
    default_mvp_element_params,
    default_mvp_patent_params,
    estimate_automated_workflow_workload,
    export_approved_tanims_for_istem_generation,
    recover_automated_session_artifacts,
    resume_automated_tanim_workflow,
    revise_single_target_tanim,
    run_automated_tanim_workflow,
)
from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.registry_service import (
    load_cached_system_status,
    resolve_corpus_snapshot_hash,
)
from apps.developer_workbench.services.retrieval_service import (
    ElementRetrievalParams,
    PatentRetrievalParams,
    WorkbenchRetrievalService,
)
from apps.developer_workbench.services.session_store import (
    save_target_selections,
    validate_selections_anti_leakage,
)
from apps.developer_workbench.services.tanim_generation_service import (
    apply_reference_mapping_updates,
    apply_tanim_human_review,
    load_read_only_expert_tanim_for_comparison,
)
from apps.developer_workbench.state.session_state import WorkbenchSession, hash_signature
from packages.agents.element_definitions import (
    CaseSpecificAdaptationConfig,
    TanimGenerationConfig,
)
from packages.agents.knowledge_aggregation import HistoricalGeneralDefinitionConfig
from packages.domain.retrieval import SelectedHistoricalDefinitionRecord
from packages.graphs.automated_tanim_workflow import (
    AutomatedTanimPolicyConfig,
    HISTORICAL_SELECTION_POLICY_VERSION,
)
from packages.models.embeddings.factory import DEFAULT_PATENT_MODEL_KEYS
from packages.models.llms.base import load_llm_config
from packages.models.llms.openai_adapter import ALLOWED_REASONING_EFFORTS
from packages.prompts import list_all_registered_prompts

DEF_REPS = [
    "name_only",
    "name_definition",
    "name_definition_title",
    "name_definition_elements",
    "full_context",
]


def _build_retrieval_service(cache: WorkbenchCacheStore) -> tuple[WorkbenchRetrievalService, str, bool, str | None]:
    sys_status = load_cached_system_status() or {}
    corpus_hash, corpus_verified = resolve_corpus_snapshot_hash()
    if not corpus_verified:
        cached_hash = (sys_status.get("postgres") or {}).get("corpus_snapshot_hash")
        if cached_hash:
            corpus_hash = cached_hash
    emb_fp = (sys_status.get("embedding_service") or {}).get("instance_fingerprint")
    svc = WorkbenchRetrievalService(cache=cache, corpus_snapshot_hash=corpus_hash)
    return svc, corpus_hash, corpus_verified, emb_fp


def render_automated_tanim_page(session: WorkbenchSession) -> None:
    st.markdown("### ⚡ Automated Tanım Generation (Phase 4.5 On-Demand MVP)")
    st.caption(
        "Orchestrates **shared invention-level retrieval** once and runs **independent per-target** "
        "Element-Level Retrieval, historical Tanım selection policy, and Phase 4.3 two-branch Tanım Generation "
        "(Branch A historical-only · Branch B case-specific multimodal · Branch C synthesis). "
        "Manual step-by-step pages remain available in the sidebar."
    )

    if not session.intake_bundle or not session.invention_analysis:
        st.warning("Complete **Document Intake (Stage 1)** and **Invention Analysis (Stage 2)** first.")
        if st.button("Go to Stage 1 — Document Intake", key="auto_goto_s1"):
            session.active_view = "workflow"
            session.active_stage = 1
            st.rerun()
        return

    approved_refs = session.approved_element_refs()
    if not approved_refs:
        st.warning("Approve **Tüm Unsurlar** in **Stage 3 (Unsur Extraction & Review)** first.")
        if st.button("Go to Stage 3 — Unsur Extraction & Review", key="auto_goto_s3"):
            session.active_view = "workflow"
            session.active_stage = 3
            st.rerun()
        return

    recover_automated_session_artifacts(session)
    cache = WorkbenchCacheStore()
    env_llm = load_llm_config()
    sys_status = load_cached_system_status() or {}
    ref_by_id = {r.target_element_id: r for r in approved_refs}
    all_target_ids = [r.target_element_id for r in approved_refs]
    ret_status = session.compute_per_element_dependency_status()
    tanim_status = session.compute_per_element_tanim_status()
    wf_state = session.automated_workflow_state or {}

    # ------------------------------------------------------------------
    # A. Session Overview
    # ------------------------------------------------------------------
    st.markdown("#### A. Session Overview")
    raw_docs = (session.intake_bundle or {}).get("source_documents") or []
    img_count = sum(len(d.get("images") or []) for d in raw_docs)
    pat_res = session.patent_retrieval_result or {}
    with st.container(border=True):
        o1, o2, o3, o4, o5 = st.columns(5)
        o1.metric("Patent Case", session.source_patent_code or "New Invention")
        o2.metric("Input Docs / Imgs", f"{len(raw_docs)} / {img_count}")
        o3.metric("Approved Unsurlar", len(approved_refs))
        o4.metric("Selected Patents", len(session.selected_patent_ids))
        o5.metric(
            "Shared Pat. Ret.",
            "Cached" if pat_res.get("cache_hit") else ("Ready" if pat_res.get("final_ranking") else "Missing"),
        )
        mode_lbl = "Mode B — Completed Case (Anti-Leakage Active)" if session.entry_mode == "completed_case" else "Mode A — New Invention"
        st.caption(
            f"**Mode:** {mode_lbl} · **Extraction Attempt:** `{session.active_extraction_attempt_id or 'session'}` · "
            f"**LLM (`.env`):** `{env_llm.provider or 'unset'}` / `{env_llm.model or 'unset'}` · "
            f"**Embedding Service:** `{(sys_status.get('embedding_service') or {}).get('status', 'unknown')}` · "
            f"**Reranker Service:** `{(sys_status.get('reranker_service') or {}).get('status', 'unknown')}`"
        )

    # ------------------------------------------------------------------
    # B. Target Selection (stable IDs, explicit user selection only)
    # ------------------------------------------------------------------
    st.markdown("#### B. Select Target Approved Unsurlar (keyed by stable ID)")
    sel_key = f"auto_tanim_selected_ids_{session.session_id}"
    if sel_key not in st.session_state:
        st.session_state[sel_key] = [all_target_ids[0]] if all_target_ids else []
    else:
        st.session_state[sel_key] = [tid for tid in st.session_state[sel_key] if tid in ref_by_id]

    missing_ids = [
        tid
        for tid in all_target_ids
        if tanim_status[tid]["final_tanim_status"] in {"not_run", "failed"}
    ]
    stale_ids = [
        tid
        for tid in all_target_ids
        if ret_status[tid]["is_stale"]
        or tanim_status[tid]["general_def_status"] == "stale"
        or tanim_status[tid]["case_specific_status"] == "stale"
        or tanim_status[tid]["final_tanim_status"] == "stale"
    ]

    bc1, bc2, bc3, bc4 = st.columns(4)
    if bc1.button("Select All", key="auto_sel_all", width="stretch"):
        st.session_state[sel_key] = list(all_target_ids)
        st.rerun()
    if bc2.button(f"Select Missing ({len(missing_ids)})", key="auto_sel_missing", width="stretch", disabled=not missing_ids):
        st.session_state[sel_key] = list(missing_ids)
        st.rerun()
    if bc3.button(f"Select Stale ({len(stale_ids)})", key="auto_sel_stale", width="stretch", disabled=not stale_ids):
        st.session_state[sel_key] = list(stale_ids)
        st.rerun()
    if bc4.button("Clear Selection", key="auto_sel_clear", width="stretch"):
        st.session_state[sel_key] = []
        st.rerun()

    approved_by_id = {str(e.get("element_id")): e for e in session.approved_elements}
    cur_sel_set = set(st.session_state[sel_key])
    target_rows = [
        {
            "Select": tid in cur_sel_set,
            "ID": tid,
            "Canonical Name": ref_by_id[tid].target_element_name,
            "Type": str((approved_by_id.get(tid) or {}).get("element_type") or "—"),
            "Retrieval": ret_status[tid]["status"],
            "Hist. Sel": f"{tanim_status[tid]['selected_history_count']}",
            "Gen (A/B/C)": (
                f"{tanim_status[tid]['general_def_status']} / "
                f"{tanim_status[tid]['case_specific_status']} / "
                f"{tanim_status[tid]['final_tanim_status']}"
            ),
            "Ref Val": tanim_status[tid]["validation_status"],
            "Review": tanim_status[tid]["human_review_status"],
        }
        for tid in all_target_ids
    ]
    edited_targets = st.data_editor(
        pd.DataFrame(target_rows),
        hide_index=True,
        width="stretch",
        disabled=["ID", "Canonical Name", "Type", "Retrieval", "Hist. Sel", "Gen (A/B/C)", "Ref Val", "Review"],
        key=f"auto_target_tbl_{session.session_id}",
    )
    selected_target_ids = [
        str(r["ID"]) for _, r in edited_targets.iterrows() if bool(r["Select"])
    ]
    st.session_state[sel_key] = selected_target_ids

    # ------------------------------------------------------------------
    # C. Generation & Policy Configuration
    # ------------------------------------------------------------------
    st.markdown("#### C. Generation & Selection Policy Configuration")
    def_pat = default_mvp_patent_params()
    def_elem = default_mvp_element_params()

    with st.container(border=True):
        p1, p2, p3, p4 = st.columns(4)
        pat_policy = p1.selectbox(
            "Patent Selection Policy",
            ["auto_top_n", "manual"],
            index=0,
            key="auto_pat_policy",
            help="Automatic Top-N is NOT equivalent to expert-approved patent relevance.",
        )
        pat_top_n = p2.number_input(
            "Auto Patent Top-N",
            min_value=1,
            max_value=50,
            value=10,
            disabled=(pat_policy != "auto_top_n"),
            key="auto_pat_topn",
        )
        hist_policy = p3.selectbox(
            "Historical Tanım Selection Policy",
            ["auto_top_n", "manual"],
            index=0,
            key="auto_hist_policy",
            help=f"auto_top_n uses `{HISTORICAL_SELECTION_POLICY_VERSION}` (prefers distinct elements/patents, skips duplicate texts).",
        )
        hist_top_n = p4.number_input(
            "Auto Historical Top-N",
            min_value=1,
            max_value=10,
            value=3,
            disabled=(hist_policy != "auto_top_n"),
            key="auto_hist_topn",
        )

        d1, d2, d3, d4 = st.columns(4)
        pref_dist_el = d1.checkbox("Prefer Distinct Hist. Elements", value=True, disabled=(hist_policy != "auto_top_n"), key="auto_dist_el")
        pref_dist_pat = d2.checkbox("Prefer Distinct Hist. Patents", value=True, disabled=(hist_policy != "auto_top_n"), key="auto_dist_pat")
        modality_mode = d3.selectbox(
            "Branch B Modality",
            ["combined_text_and_image", "text_only", "image_only"],
            index=0,
            key="auto_modality",
        )
        include_sr = d4.checkbox("Include Araştırma Raporu (Branch B)", value=False, key="auto_inc_sr")

        l1, l2, l3, l4 = st.columns(4)
        prov_opts = ["openai", "openrouter"]
        def_prov = env_llm.provider.lower() if (env_llm.provider or "").lower() in prov_opts else "openai"
        shared_prov = l1.selectbox("LLM Provider", prov_opts, index=prov_opts.index(def_prov), key="auto_llm_prov")
        shared_model = l2.text_input("LLM Model", value=env_llm.model or "gpt-6.1-terra", key="auto_llm_model")
        effort_opts = ["(none)"] + sorted(ALLOWED_REASONING_EFFORTS)
        def_eff = env_llm.reasoning_effort if env_llm.reasoning_effort in effort_opts else "(none)"
        effort_pick = l3.selectbox("Reasoning Effort", effort_opts, index=effort_opts.index(def_eff), key="auto_llm_effort")
        eff_val = None if effort_pick == "(none)" else effort_pick
        elem_strategy = l4.selectbox(
            "Element Retrieval Strategy",
            ["hybrid_rrf", "semantic", "bm25"],
            index=0,
            help="Explicitly choose `bm25` only if you want BM25 fallback (never switched silently).",
            key="auto_elem_strategy",
        )

        with st.expander("Advanced Retrieval, Prompt Versions & Optional Per-Branch Overrides", expanded=False):
            r1, r2, r3, r4 = st.columns(4)
            pat_model = r1.selectbox("Patent Model", list(DEFAULT_PATENT_MODEL_KEYS), index=list(DEFAULT_PATENT_MODEL_KEYS).index(def_pat.model_key), key="auto_pat_model")
            pat_q = r2.selectbox("Patent Query", ["all_elements", "title_all_elements"], index=0, key="auto_pat_q")
            pat_strat = r3.selectbox("Patent Strategy", ["hybrid_rrf", "semantic", "bm25"], index=0, key="auto_pat_strat")
            pat_bge = r4.checkbox("Patent BGE Reranker", value=False, key="auto_pat_bge")

            e1, e2, e3, e4 = st.columns(4)
            elem_model = e1.selectbox("Element Model", list(DEFAULT_PATENT_MODEL_KEYS), index=list(DEFAULT_PATENT_MODEL_KEYS).index(def_elem.model_key), key="auto_elem_model")
            elem_rep = e2.selectbox("Element Candidate Rep", DEF_REPS, index=0, key="auto_elem_rep")
            elem_topk = e3.number_input("Element Top-K", min_value=1, max_value=50, value=10, key="auto_elem_topk")
            elem_bge = e4.checkbox("Element BGE Reranker", value=False, key="auto_elem_bge")

            ov1, ov2, ov3 = st.columns(3)
            mod_a = ov1.text_input("Branch A Model Override (opt.)", value="", key="auto_mod_a")
            mod_b = ov2.text_input("Branch B Model Override (opt.)", value="", key="auto_mod_b")
            mod_c = ov3.text_input("Branch C Model Override (opt.)", value="", key="auto_mod_c")

            st.caption(
                "Frozen prompts active: `historical_general_definition_v1.md`, "
                "`case_specific_adaptation_v1.md`, `tanim_generation_v1.md` "
                f"({len(list_all_registered_prompts())} prompts registered)."
            )

    policy_cfg = AutomatedTanimPolicyConfig(
        patent_selection_policy=pat_policy,
        patent_auto_top_n=int(pat_top_n),
        historical_selection_policy=hist_policy,
        historical_auto_top_n=int(hist_top_n),
        prefer_distinct_historical_elements=bool(pref_dist_el),
        prefer_distinct_historical_patents=bool(pref_dist_pat),
        extraction_modality_mode=modality_mode,
        include_search_report=bool(include_sr),
    )
    patent_params = PatentRetrievalParams(
        **{
            **def_pat.__dict__,
            "model_key": pat_model,
            "query_formulation": pat_q,
            "retrieval_strategy": pat_strat,
            "enable_reranker": bool(pat_bge),
        }
    )
    element_params = ElementRetrievalParams(
        **{
            **def_elem.__dict__,
            "model_key": elem_model,
            "candidate_representation": elem_rep,
            "lexical_representation": elem_rep,
            "retrieval_strategy": elem_strategy,
            "top_k": int(elem_topk),
            "enable_reranker": bool(elem_bge),
        }
    )
    h_cfg = HistoricalGeneralDefinitionConfig(
        provider=shared_prov,
        model=mod_a.strip() or shared_model.strip(),
        reasoning_effort=eff_val,
    )
    c_cfg = CaseSpecificAdaptationConfig(
        provider=shared_prov,
        model=mod_b.strip() or shared_model.strip(),
        reasoning_effort=eff_val,
    )
    s_cfg = TanimGenerationConfig(
        provider=shared_prov,
        model=mod_c.strip() or shared_model.strip(),
        reasoning_effort=eff_val,
    )

    # ------------------------------------------------------------------
    # D. Dry-Run Estimate & Execution Controls
    # ------------------------------------------------------------------
    st.markdown("#### D. Workload Estimate & Execution Controls")
    ret_svc, corpus_hash, corpus_verified, emb_fp = _build_retrieval_service(cache)
    est = estimate_automated_workflow_workload(
        session,
        selected_target_ids,
        policy_config=policy_cfg,
        patent_params=patent_params,
        element_params=element_params,
        historical_config=h_cfg,
        case_specific_config=c_cfg,
        synthesis_config=s_cfg,
        cache=cache,
        retrieval_service=ret_svc,
    )
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Selected Targets", est["selected_target_count"])
    m2.metric("Shared Pat. Status", est["shared_patent_status"])
    m3.metric("Cache Hits / Misses", f"{est['expected_cache_hits']} / {est['expected_cache_misses']}")
    m4.metric("Est. Emb. Calls", est["estimated_embedding_requests"])
    m5.metric("Est. BGE Pairs", est["estimated_reranker_pairs_max"])
    m6.metric("Est. LLM Calls", est["estimated_llm_calls"])
    st.caption(f"Corpus hash: `{corpus_hash}` ({'verified' if corpus_verified else 'unverified'}) · {est['estimate_note']}")

    auth_remote = st.checkbox(
        "Authorize transmitting permitted inputs to the configured embedding, reranker (if enabled), and LLM APIs (may incur API cost)",
        value=False,
        key="auto_auth_remote",
    )

    failed_ids = [
        tid for tid, st_val in (wf_state.get("target_statuses_by_id") or {}).items() if st_val == "failed"
    ]
    eb1, eb2, eb3, eb4, eb5, eb6 = st.columns(6)
    run_sel_btn = eb1.button("▶ Run Selected", type="primary", width="stretch", disabled=not selected_target_ids, key="auto_run_sel")
    run_ms_btn = eb2.button("▶ Run Missing/Stale", width="stretch", disabled=not (missing_ids or stale_ids), key="auto_run_ms")
    resume_btn = eb3.button("▶ Resume", width="stretch", disabled=not wf_state.get("selected_target_ids"), key="auto_resume")
    load_btn = eb4.button("📂 Load Saved", width="stretch", key="auto_load_saved")
    retry_btn = eb5.button(f"🔁 Retry Failed ({len(failed_ids)})", width="stretch", disabled=not failed_ids, key="auto_retry_failed")
    force_btn = eb6.button("⟳ Force Selected", width="stretch", disabled=len(selected_target_ids) != 1, key="auto_force_one")

    if load_btn:
        recover_automated_session_artifacts(session)
        st.success("Loaded persisted retrieval records, selections, Branch A/B/C results, and workflow checkpoint (0 API calls).")
        st.rerun()

    action_targets: list[str] | None = None
    force_targets: list[str] = []
    do_resume = False
    if run_sel_btn:
        action_targets = list(selected_target_ids)
    elif run_ms_btn:
        action_targets = sorted(set(missing_ids) | set(stale_ids))
    elif retry_btn:
        action_targets = list(failed_ids)
    elif force_btn and len(selected_target_ids) == 1:
        action_targets = list(selected_target_ids)
        force_targets = list(selected_target_ids)
    elif resume_btn:
        do_resume = True

    if action_targets is not None or do_resume:
        recorder = session.get_recorder()
        with st.status("Running Automated Tanım Generation Workflow...", expanded=True) as status_box:
            cb, ev_list = make_live_agent_notifier(status_box)
            try:
                if do_resume:
                    ckpt = resume_automated_tanim_workflow(
                        session,
                        policy_config=policy_cfg,
                        patent_params=patent_params,
                        element_params=element_params,
                        historical_config=h_cfg,
                        case_specific_config=c_cfg,
                        synthesis_config=s_cfg,
                        cache=cache,
                        recorder=recorder,
                        retrieval_service=ret_svc,
                        authorize_remote_calls=bool(auth_remote),
                        on_agent_event=cb,
                        instance_fingerprint=emb_fp,
                    )
                else:
                    ckpt = run_automated_tanim_workflow(
                        session,
                        action_targets or [],
                        policy_config=policy_cfg,
                        patent_params=patent_params,
                        element_params=element_params,
                        historical_config=h_cfg,
                        case_specific_config=c_cfg,
                        synthesis_config=s_cfg,
                        cache=cache,
                        recorder=recorder,
                        retrieval_service=ret_svc,
                        authorize_remote_calls=bool(auth_remote),
                        force_recompute_target_ids=force_targets,
                        on_agent_event=cb,
                        instance_fingerprint=emb_fp,
                    )
                wf_st = ckpt.get("workflow_status")
                status_box.update(
                    label=f"Workflow finished: {wf_st}",
                    state="error" if wf_st == "failed" else "complete",
                    expanded=(wf_st in {"failed", "completed_with_errors", "awaiting_patent_selection", "awaiting_historical_selection"}),
                )
                queue_final_agent_toast(ev_list)
                st.rerun()
            except Exception as exc:
                session.sync_recorder(recorder)
                status_box.update(label=f"Workflow error: {type(exc).__name__}", state="error", expanded=True)
                st.error(f"**{type(exc).__name__}:** {exc}")

    # ------------------------------------------------------------------
    # E. Inline Pause Controls (Manual Patent / Historical Selection)
    # ------------------------------------------------------------------
    paused_reason = wf_state.get("paused_reason")
    if paused_reason == "awaiting_patent_selection":
        st.warning("⏸ **Paused (`awaiting_patent_selection`):** Select eligible historical patents below, save, then click **▶ Resume**.")
        final_rows = list((session.patent_retrieval_result or {}).get("final_ranking") or [])
        if final_rows:
            pdf = pd.DataFrame(
                [
                    {
                        "Select": int(r["patent_id"]) in set(session.selected_patent_ids),
                        "Rank": r.get("final_rank") or r.get("rank"),
                        "patent_id": int(r["patent_id"]),
                        "Code": r.get("patent_code"),
                        "Title": r.get("title") or "",
                    }
                    for r in final_rows
                ]
            )
            ped = st.data_editor(pdf, hide_index=True, disabled=["Rank", "patent_id", "Code", "Title"], width="stretch", key="auto_pause_pat_df")
            if st.button("Save Patent Scope Selection", type="primary", key="auto_save_pat_scope"):
                chosen_ids = [int(r["patent_id"]) for _, r in ped.iterrows() if bool(r["Select"])]
                session.selected_patent_ids = chosen_ids
                session.selected_patents_meta = [r for r in final_rows if int(r["patent_id"]) in chosen_ids]
                session.selected_patents_signature = hash_signature([r.get("patent_id") for r in final_rows])
                st.success(f"Saved {len(chosen_ids)} patent(s). Click **▶ Resume** above.")
                st.rerun()

    if paused_reason == "awaiting_historical_selection":
        paused_tids = list(wf_state.get("paused_target_ids") or [])
        st.warning(f"⏸ **Paused (`awaiting_historical_selection`):** Select historical Tanım examples for `{', '.join(paused_tids)}`, save, then click **▶ Resume**.")
        excl_ids = list((session.leakage_resolution or {}).get("excluded_db_patent_ids") or [])
        for ptid in paused_tids:
            t_rec = session.element_retrieval_results_by_id.get(ptid) or {}
            t_name = str(t_rec.get("target_element_name") or ptid)
            opts: dict[str, tuple[dict, dict]] = {}
            for c in t_rec.get("final_ranking") or []:
                for d in c.get("definitions") or []:
                    did = d.get("definition_id")
                    if did is None:
                        continue
                    lbl = f"#{c.get('final_rank')} | def_id={did} | {c.get('historical_patent_code')} ({c.get('historical_element_name')}) — {str(d.get('definition') or '')[:90]}..."
                    opts[lbl] = (c, d)
            if opts:
                picked = st.multiselect(f"Historical Tanımlar for `{ptid}` — `{t_name}`", list(opts.keys()), key=f"auto_hsel_{ptid}")
                if st.button(f"Save Historical Selection for `{ptid}`", key=f"auto_save_hsel_{ptid}"):
                    recs = [
                        SelectedHistoricalDefinitionRecord(
                            invention_scope_id=session.session_id,
                            target_element_id=ptid,
                            target_element_name=t_name,
                            historical_definition_id=int(opts[lbl][1]["definition_id"]),
                            historical_element_id=int(opts[lbl][0].get("historical_element_id", opts[lbl][0].get("element_id", 0))),
                            historical_element_name=str(opts[lbl][0].get("historical_element_name") or opts[lbl][0].get("element_name") or ""),
                            historical_patent_id=int(opts[lbl][0].get("historical_patent_id", opts[lbl][0].get("patent_id", 0))),
                            historical_patent_code=str(opts[lbl][0].get("historical_patent_code") or opts[lbl][0].get("patent_code") or ""),
                            historical_patent_title=opts[lbl][0].get("historical_patent_title") or opts[lbl][0].get("title"),
                            definition_text=str(opts[lbl][1].get("definition") or ""),
                            source_position=opts[lbl][1].get("source_position"),
                            source_rows=[int(x) for x in (opts[lbl][1].get("source_rows") or [])],
                            retrieval_run_id=t_rec.get("retrieval_run_id"),
                            config_fingerprint=t_rec.get("config_fingerprint"),
                            retrieval_rank=int(opts[lbl][0]["final_rank"]) if opts[lbl][0].get("final_rank") is not None else None,
                            selection_method="manual",
                        ).model_dump()
                        for lbl in picked
                    ]
                    validate_selections_anti_leakage({ptid: recs}, excl_ids)
                    session.set_target_selections(ptid, recs)
                    save_target_selections(session.session_id, session.selected_historical_definitions_by_id)
                    st.success(f"Saved {len(recs)} historical definition(s) for `{ptid}`. Click **▶ Resume**.")
                    st.rerun()

    # ------------------------------------------------------------------
    # F. Compact Progress Table & Export Approved Records
    # ------------------------------------------------------------------
    st.divider()
    st.markdown("#### F. Target Progress & Downstream Export")
    prog_rows = build_target_progress_rows(session)
    st.dataframe(pd.DataFrame(prog_rows), hide_index=True, width="stretch")

    exp_payload = export_approved_tanims_for_istem_generation(session)
    st.download_button(
        f"💾 Export Approved Tanım Records for Future İstem Generation ({exp_payload['approved_count']} approved)",
        data=json.dumps(exp_payload, ensure_ascii=False, indent=2),
        file_name=f"approved_tanims_{session.source_patent_code or session.session_id}.json",
        mime="application/json",
        key="auto_export_approved",
    )

    # ------------------------------------------------------------------
    # G. Per-Target Traceability Inspector & Human-in-the-Loop Review
    # ------------------------------------------------------------------
    st.divider()
    st.markdown("#### G. Per-Target Inspector & Human-in-the-Loop Review")
    chosen_tid = st.selectbox(
        "Inspect Target Unsur",
        all_target_ids,
        format_func=lambda tid: f"{tid} — {ref_by_id[tid].target_element_name}",
        key="auto_inspect_tid",
    )
    t_ret = session.element_retrieval_results_by_id.get(chosen_tid)
    t_sels = session.selected_historical_definitions_by_id.get(chosen_tid, [])
    gd = session.historical_general_definitions_by_id.get(chosen_tid)
    csa = session.case_specific_adaptations_by_id.get(chosen_tid)
    gen = session.generated_tanims_by_id.get(chosen_tid)
    app = session.approved_tanims_by_id.get(chosen_tid)

    t1, t2, t3, t4, t5 = st.tabs(
        ["Retrieval & History", "Branch A (General)", "Branch B (Case-Specific)", "Final Tanım & Review", "Reference Mapping"]
    )
    with t1:
        if not t_ret:
            st.info("No element retrieval result yet for this target.")
        else:
            st.caption(
                f"Run ID: `{t_ret.get('retrieval_run_id')}` · Scope: `{t_ret.get('scope_label')}` · "
                f"Cache HIT: `{t_ret.get('cache_hit')}` · Source file: `apps/developer_workbench/services/retrieval_service.py`"
            )
            render_five_tab_rankings(t_ret, scope="element", key_prefix=f"auto_insp_{chosen_tid}")
        st.markdown(f"**Selected Historical Tanımlar ({len(t_sels)})**")
        if t_sels:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Def ID": s.get("historical_definition_id"),
                            "Patent": s.get("historical_patent_code"),
                            "Hist. Element": s.get("historical_element_name"),
                            "Method": s.get("selection_method"),
                            "Definition": s.get("definition_text"),
                        }
                        for s in t_sels
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
        sel_meta = (wf_state.get("historical_selection_info_by_id") or {}).get(chosen_tid)
        if sel_meta:
            st.caption("Selection policy notes: " + " | ".join(sel_meta.get("diversity_notes") or []))

    with t2:
        st.caption("Module: `packages/agents/knowledge_aggregation.py` · Prompt: `packages/prompts/historical_general_definition_v1.md`")
        if not gd:
            st.info("Branch A has not run yet for this target.")
        else:
            st.info(f"**Candidate General Definition:** {gd.get('candidate_general_definition_phrase') or '—'}")
            st.caption(f"Status: `{gd.get('execution_status')}` · Sufficiency: `{gd.get('evidence_sufficiency')}` · Cache HIT: `{gd.get('cache_hit')}`")
            st.json(gd, expanded=False)

    with t3:
        st.caption("Module: `packages/agents/element_definitions.py` · Prompt: `packages/prompts/case_specific_adaptation_v1.md`")
        if not csa:
            st.info("Branch B has not run yet for this target.")
        else:
            st.success(f"**Case-Specific Adaptation:** {csa.get('case_specific_adaptation_phrase') or '—'}")
            st.caption(
                f"Status: `{csa.get('execution_status')}` · Sufficiency: `{csa.get('evidence_sufficiency')}` · "
                f"Modality Executed: `{csa.get('actual_modality_executed')}` · Images Sent: `{len(csa.get('images_sent_to_llm') or [])}`"
            )
            st.json(csa, expanded=False)

    with t4:
        st.caption("Module: `packages/agents/element_definitions.py` · Prompt: `packages/prompts/tanim_generation_v1.md`")
        if not gen:
            st.info("Final Tanım has not been generated yet for this target.")
        else:
            st.markdown(f"**Generated Tanım (Original AI Output):**\n> {gen.get('generated_tanim') or '(empty)'}")
            st.caption(
                f"Template IDs: `{gen.get('synthesized_tanim_with_element_ids')}` · "
                f"Validation: `{gen.get('validation_status')}` · Review: `{gen.get('human_review_status')}`"
            )
            if gen.get("has_unresolved_references"):
                st.warning(f"Unresolved reference placeholder(s): `{gen.get('unresolved_element_ids')}`")
            if app and app.get("needs_renewed_review"):
                st.warning(f"Approved Tanım requires renewed review: {app.get('renewed_review_reason')}")
            elif app:
                st.success(f"Approved Tanım (edited=`{app.get('was_human_edited')}`): {app.get('final_approved_tanim')}")

            ed_text = st.text_area("Editable Final Tanım", value=gen.get("generated_tanim") or "", height=100, key=f"auto_ed_{chosen_tid}_{gen.get('tanim_run_id')}")
            fb_text = st.text_input("Review / Revision Feedback", value="", key=f"auto_fb_{chosen_tid}")
            role_val = st.selectbox("Reviewer Role", ["developer", "domain_expert"], key=f"auto_role_{chosen_tid}")
            rc1, rc2, rc3, rc4 = st.columns(4)
            if rc1.button("✅ Approve", key=f"auto_app_{chosen_tid}", width="stretch"):
                apply_tanim_human_review(session, target_element_id=chosen_tid, action="approve", feedback=fb_text, reviewer_role=role_val)
                st.success("Approved original generated Tanım.")
                st.rerun()
            if rc2.button("✏️ Edit & Approve", key=f"auto_edapp_{chosen_tid}", width="stretch"):
                try:
                    apply_tanim_human_review(session, target_element_id=chosen_tid, action="edit_and_approve", edited_tanim_text=ed_text, feedback=fb_text, reviewer_role=role_val)
                    st.success("Saved human-edited approved Tanım separately from original LLM output.")
                    st.rerun()
                except ValueError as err:
                    st.error(str(err))
            if rc3.button("🔄 Revise ONLY This Target", key=f"auto_rev_{chosen_tid}", width="stretch", disabled=not auth_remote):
                rec = session.get_recorder()
                try:
                    revise_single_target_tanim(
                        session,
                        chosen_tid,
                        feedback=fb_text,
                        synthesis_config=s_cfg,
                        cache=cache,
                        recorder=rec,
                    )
                    st.success(f"Revised `{chosen_tid}` only.")
                    st.rerun()
                except Exception as err:
                    st.error(str(err))
            if rc4.button("❌ Reject", key=f"auto_rej_{chosen_tid}", width="stretch"):
                apply_tanim_human_review(session, target_element_id=chosen_tid, action="reject", feedback=fb_text, reviewer_role=role_val)
                st.warning("Rejected generated Tanım.")
                st.rerun()

            if session.entry_mode == "completed_case" and session.source_patent_code:
                with st.expander("Mode B Read-Only Expert Tanım Comparison (Post-Generation ONLY)", expanded=False):
                    exp_rows = load_read_only_expert_tanim_for_comparison(
                        session.source_patent_code,
                        target_element_name=ref_by_id[chosen_tid].target_element_name,
                    )
                    if exp_rows:
                        st.dataframe(pd.DataFrame(exp_rows), hide_index=True, width="stretch")
                    else:
                        st.info("No expert Tanım rows found in consolidated workbook.")

    with t5:
        st.caption("Internal IDs (e.g. `E08`) are NEVER assumed to equal patent reference numbers. Updates re-render drafts with `0` LLM calls.")
        cur_maps = session.get_reference_mappings()
        ref_ed = st.data_editor(
            pd.DataFrame(cur_maps),
            hide_index=True,
            width="stretch",
            disabled=["element_id", "canonical_name"],
            column_config={
                "status": st.column_config.SelectboxColumn(
                    "status",
                    options=["unresolved", "detected_unconfirmed", "approved", "human_corrected"],
                )
            },
            key=f"auto_refmap_ed_{session.session_id}",
        )
        if st.button("Save Reference Mappings & Re-render Drafts (0 LLM Calls)", key="auto_save_refmaps"):
            upd = apply_reference_mapping_updates(session, ref_ed.to_dict(orient="records"))
            st.success(f"Re-rendered {len(upd['rerendered_target_ids'])} draft(s). Renewed review flagged: {upd['approved_flagged_for_renewed_review']}")
            st.rerun()
