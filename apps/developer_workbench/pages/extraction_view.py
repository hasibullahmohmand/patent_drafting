"""Stages 2–3 — Invention Analysis & Unsur Extraction Playground."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from apps.developer_workbench.components.agent_notifications import (
    make_live_agent_notifier,
    queue_final_agent_toast,
)
from apps.developer_workbench.components.expert_comparison_panel import (
    ELEMENT_TYPE_OPTIONS,
    collect_approved_elements_from_rows,
    render_inline_expert_comparison,
    render_semantic_evaluation_dashboard,
)
from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.evaluation_store import (
    list_extraction_attempts,
    load_extraction_attempt,
    save_extraction_attempt,
    update_attempt_post_hitl,
)
from apps.developer_workbench.services.extraction_service import (
    apply_hitl_approval,
    check_extraction_cache,
    compute_expert_comparison,
    filter_documents_for_extraction,
    list_saved_phase2_runs,
    load_saved_phase2_run,
    run_invention_analysis_stage,
    run_unsur_extraction_stage,
)
from apps.developer_workbench.state.session_state import WorkbenchSession, hash_signature
from packages.domain.unsur import SourceDocument
from packages.evaluation.unsur_cases import ExpertElement, ExpertReference
from packages.models.llms.base import load_llm_config
from packages.models.llms.openai_adapter import ALLOWED_REASONING_EFFORTS


def _build_expert_ref(session: WorkbenchSession) -> ExpertReference | None:
    raw = (session.intake_bundle or {}).get("expert_reference")
    if not raw:
        return None
    return ExpertReference(
        patent_id=str(raw["patent_id"]),
        title=raw.get("title"),
        has_explicit_hierarchy=bool(raw.get("has_explicit_hierarchy", False)),
        source_documents=list(raw.get("source_documents") or []),
        elements=[
            ExpertElement(
                name=str(e["name"]),
                reference_number=e.get("reference_number"),
                parent_reference_number=e.get("parent_reference_number"),
                source=e.get("source"),
            )
            for e in (raw.get("elements") or [])
        ],
    )


def render_extraction_page(session: WorkbenchSession) -> None:
    stage_label = "Stage 2 — Invention Analysis" if session.active_stage == 2 else "Stage 3 — Unsur Extraction & Review"
    st.markdown(f"### {stage_label}")

    if not session.intake_bundle or not session.intake_bundle.get("source_documents"):
        st.info("Load source documents in **Stage 1 — Document Intake** first.")
        return

    all_raw_docs = session.intake_bundle["source_documents"]
    env_llm = load_llm_config()
    cache = WorkbenchCacheStore()

    # Offline Phase 2 replay section (for completed cases)
    if session.source_patent_code:
        saved_attempts = list_extraction_attempts(session.source_patent_code)
        if saved_attempts:
            with st.container(border=True):
                st.markdown("#### 🗂️ Saved Extraction Attempts (Immutable History · Offline)")
                ac1, ac2 = st.columns([3, 1])
                att_labels = [
                    f"{a['attempt_id']} · {a.get('model') or '?'} · {a.get('prompt_version') or '?'} · {a.get('ai_count', 0)} elems · Exact F1={a['exact_f1_gtb']:.3f}"
                    if a.get("exact_f1_gtb") is not None
                    else f"{a['attempt_id']} · {a.get('model') or '?'} · {a.get('prompt_version') or '?'} · {a.get('ai_count', 0)} elems"
                    for a in saved_attempts
                ]
                att_idx = ac1.selectbox(
                    "Select Immutable Extraction Attempt",
                    range(len(att_labels)),
                    format_func=lambda i: att_labels[i],
                    key="ext_saved_att_sel",
                )
                if ac2.button("Load Attempt", key="ext_saved_att_load", width="stretch"):
                    chosen_att = load_extraction_attempt(
                        saved_attempts[att_idx]["attempt_id"],
                        patent_code=session.source_patent_code,
                    )
                    session.active_extraction_attempt_id = chosen_att.attempt_id
                    if chosen_att.attempt_id not in session.extraction_attempt_ids:
                        session.extraction_attempt_ids.append(chosen_att.attempt_id)
                    session.original_ai_extraction = chosen_att.raw_extraction
                    session.invention_analysis = chosen_att.invention_analysis or session.invention_analysis
                    session.extraction_metadata = {
                        "cache_hit": True,
                        "loaded_from": f"attempt:{chosen_att.attempt_id}",
                        "saved_at": chosen_att.created_at,
                        "requested_model": chosen_att.extraction_model,
                        "prompt_version": chosen_att.extraction_prompt_version,
                        "latency_seconds": chosen_att.latency_seconds,
                        "total_input_tokens": chosen_att.input_tokens,
                        "total_output_tokens": chosen_att.output_tokens,
                        "total_estimated_cost_usd": chosen_att.estimated_cost_usd,
                    }
                    session.extraction_config = {
                        "model": chosen_att.extraction_model,
                        "prompt_version": chosen_att.extraction_prompt_version,
                        "reasoning_effort": chosen_att.reasoning_effort,
                        "include_images": chosen_att.include_images,
                        "include_search_report": chosen_att.include_search_report,
                        "source": "immutable_attempt",
                    }
                    session.active_semantic_evaluation = None
                    exp_ref = _build_expert_ref(session)
                    if exp_ref is not None:
                        docs_obj = [SourceDocument.model_validate(d) for d in all_raw_docs]
                        session.expert_comparison = compute_expert_comparison(
                            expert_reference=exp_ref,
                            extraction=chosen_att.raw_extraction,
                            documents=docs_obj,
                            adjudication_overlay=session.semantic_adjudication_overlay,
                        )
                    st.success(f"Loaded immutable attempt `{chosen_att.attempt_id}` offline (0 LLM calls).")
                    st.rerun()

        saved_runs = list_saved_phase2_runs(session.source_patent_code)
        if saved_runs:
            with st.container(border=True):
                st.markdown("#### 📂 Load Saved Phase 2 Output (Offline · Zero LLM Calls)")
                c1, c2 = st.columns([3, 1])
                labels = [r["label"] for r in saved_runs]
                pick_idx = c1.selectbox("Saved Phase 2 Run", range(len(labels)), format_func=lambda i: labels[i], key="p2_replay_sel")
                if c2.button("Load Saved Output", key="p2_replay_btn", width="stretch"):
                    chosen = saved_runs[pick_idx]
                    recorder = session.get_recorder()
                    loaded = load_saved_phase2_run(chosen["patent_dir"], recorder=recorder)
                    session.invention_analysis = loaded["invention_analysis"]
                    session.invention_analysis_signature = session.intake_signature
                    session.original_ai_extraction = loaded["extraction"]
                    session.extraction_metadata = loaded["metadata"]
                    session.extraction_signature = f"{session.intake_signature}|saved|{chosen['label']}"
                    session.extraction_config = {
                        "prompt_version": chosen.get("prompt_version") or "v2",
                        "model": chosen.get("model") or "saved",
                        "source": "saved_phase2_artifact",
                    }
                    docs_obj = [SourceDocument.model_validate(d) for d in all_raw_docs]
                    att_rec = save_extraction_attempt(
                        raw_extraction=loaded["extraction"],
                        source_documents=docs_obj,
                        patent_code=session.source_patent_code,
                        session_id=session.session_id,
                        entry_mode=session.entry_mode,
                        invention_analysis=loaded["invention_analysis"],
                        extraction_metadata={**dict(loaded["metadata"] or {}), "source_type": "saved_phase2_artifact"},
                        extraction_config=session.extraction_config,
                        label=f"Phase2 replay: {chosen['label']}",
                    )
                    session.active_extraction_attempt_id = att_rec.attempt_id
                    if att_rec.attempt_id not in session.extraction_attempt_ids:
                        session.extraction_attempt_ids.append(att_rec.attempt_id)
                    session.active_semantic_evaluation = None
                    exp_ref = _build_expert_ref(session)
                    if exp_ref is not None:
                        session.expert_comparison = compute_expert_comparison(
                            expert_reference=exp_ref,
                            extraction=loaded["extraction"],
                            documents=docs_obj,
                            adjudication_overlay=session.semantic_adjudication_overlay,
                        )
                    session.sync_recorder(recorder)
                    st.success(f"Loaded `{chosen['label']}` offline as attempt `{att_rec.attempt_id}` (0 LLM calls).")
                    st.rerun()

    st.markdown("#### Extraction Configuration")
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        model_name = c1.text_input(
            f"Configured LLM Model ({env_llm.provider or 'openai'})",
            value=env_llm.model or "gpt-6.1-terra",
            key="ext_model",
        )
        prompt_ver = c2.selectbox("Frozen Prompt Version", ["v2", "v1"], index=0, key="ext_prompt_ver")
        effort_opts = sorted(ALLOWED_REASONING_EFFORTS)
        def_effort = env_llm.reasoning_effort if env_llm.reasoning_effort in effort_opts else "medium"
        reasoning_effort = c3.selectbox("Reasoning Effort", effort_opts, index=effort_opts.index(def_effort), key="ext_effort")

        c4, c5, c6 = st.columns(3)
        inc_images = c4.checkbox("Include Technical Images", value=True, key="ext_inc_imgs")
        inc_sr = c5.checkbox("Include Araştırma Raporu", value=True, key="ext_inc_sr")
        use_full_graph = c6.checkbox("Run via full LangGraph HITL graph", value=True, key="ext_full_graph")

        doc_ids = [d["document_id"] for d in all_raw_docs]
        selected_doc_ids = st.multiselect("Active Source Documents", doc_ids, default=doc_ids, key="ext_sel_docs")
        rev_feedback = st.text_area("Optional Revision Feedback (for revision loop)", value=session.review_feedback or "", height=68, key="ext_rev_fb")

    try:
        active_docs = filter_documents_for_extraction(
            all_raw_docs,
            selected_document_ids=selected_doc_ids,
            include_images=inc_images,
            include_search_report=inc_sr,
        )
    except ValueError as err:
        st.error(str(err))
        return

    # Cache dry-run status
    hit_analysis = check_extraction_cache(
        cache,
        stage="invention_analysis",
        documents=active_docs,
        prompt_version=prompt_ver,
        model=model_name,
        reasoning_effort=reasoning_effort,
        include_images=inc_images,
        include_search_report=inc_sr,
    )
    stage_ext_key = "unsur_workflow_hitl" if use_full_graph else "unsur_extraction"
    hit_ext = check_extraction_cache(
        cache,
        stage=stage_ext_key,
        documents=active_docs,
        prompt_version=prompt_ver,
        model=model_name,
        reasoning_effort=reasoning_effort,
        include_images=inc_images,
        include_search_report=inc_sr,
        review_feedback=rev_feedback,
    )
    st.caption(
        f"**Cache preview:** Analysis=`{hit_analysis.status}` · Extraction=`{hit_ext.status}` · "
        f"Active docs=`{len(active_docs)}` · Attached images=`{sum(len(d.images) for d in active_docs)}` · "
        f"Est. new LLM calls=`{(0 if hit_ext.status == 'HIT' else (2 if use_full_graph else 1))}`"
    )

    auth_ext = st.checkbox(
        "Authorize transmitting ONLY the selected model-visible source documents to the configured LLM API",
        value=False,
        key="ext_auth_cb",
    )

    b1, b2, b3 = st.columns(3)
    run_analysis_btn = b1.button("Run Invention Analysis", width="stretch", key="btn_run_analysis")
    run_extract_btn = b2.button("Run Unsur Extraction", type="primary", width="stretch", key="btn_run_extract")
    force_btn = b3.button("Force Recompute Extraction", width="stretch", key="btn_force_extract")

    if run_analysis_btn:
        if not auth_ext and hit_analysis.status != "HIT":
            st.error("Check the authorization box before executing a live LLM call.")
        else:
            recorder = session.get_recorder()
            with st.status("Running Invention Analysis...", expanded=True) as status_box:
                on_agent_event, agent_events = make_live_agent_notifier(status_box)
                try:
                    out = run_invention_analysis_stage(
                        active_docs,
                        cache=cache,
                        recorder=recorder,
                        model=model_name,
                        reasoning_effort=reasoning_effort,
                        prompt_version=prompt_ver,
                        include_images=inc_images,
                        include_search_report=inc_sr,
                        on_agent_event=on_agent_event,
                    )
                    status_box.update(label="Invention Analysis complete.", state="complete", expanded=False)
                    session.invention_analysis = out["result"]
                    session.invention_analysis_signature = session.intake_signature
                    session.sync_recorder(recorder)
                    queue_final_agent_toast(agent_events)
                    st.success("Invention Analysis complete." + (" (Served from cache)" if out["metadata"].get("cache_hit") else ""))
                    st.rerun()
                except Exception as exc:
                    status_box.update(label=f"Invention Analysis failed: {type(exc).__name__}", state="error", expanded=True)
                    session.sync_recorder(recorder)
                    st.error(f"Invention Analysis failed: {type(exc).__name__}: {exc}")

    if run_extract_btn or force_btn:
        if not auth_ext and (force_btn or hit_ext.status != "HIT"):
            st.error("Check the authorization box before executing a live LLM call.")
        else:
            recorder = session.get_recorder()
            with st.status("Running Unsur Extraction...", expanded=True) as status_box:
                on_agent_event, agent_events = make_live_agent_notifier(status_box)
                try:
                    out = run_unsur_extraction_stage(
                        active_docs,
                        cache=cache,
                        recorder=recorder,
                        invention_analysis=session.invention_analysis,
                        model=model_name,
                        reasoning_effort=reasoning_effort,
                        prompt_version=prompt_ver,
                        include_images=inc_images,
                        include_search_report=inc_sr,
                        review_feedback=rev_feedback,
                        use_full_langgraph=use_full_graph,
                        force_recompute=bool(force_btn),
                        on_agent_event=on_agent_event,
                    )
                    status_box.update(label="Unsur Extraction complete.", state="complete", expanded=False)
                    session.invention_analysis = out.get("invention_analysis") or session.invention_analysis
                    session.invention_analysis_signature = session.intake_signature
                    session.original_ai_extraction = out["extraction"]
                    session.extraction_metadata = out["metadata"]
                    session.extraction_config = {
                        "provider": env_llm.provider or "openai",
                        "model": model_name,
                        "prompt_version": out.get("prompt_version", prompt_ver),
                        "reasoning_effort": reasoning_effort,
                        "include_images": inc_images,
                        "include_search_report": inc_sr,
                    }
                    session.extraction_signature = f"{session.intake_signature}|{hash_signature(session.extraction_config)}"
                    session.langgraph_thread_id = out.get("thread_id")
                    att_rec = save_extraction_attempt(
                        raw_extraction=out["extraction"],
                        source_documents=active_docs,
                        patent_code=session.source_patent_code,
                        session_id=session.session_id,
                        entry_mode=session.entry_mode,
                        invention_analysis=session.invention_analysis,
                        extraction_metadata=out["metadata"],
                        extraction_config=session.extraction_config,
                    )
                    session.active_extraction_attempt_id = att_rec.attempt_id
                    if att_rec.attempt_id not in session.extraction_attempt_ids:
                        session.extraction_attempt_ids.append(att_rec.attempt_id)
                    session.active_semantic_evaluation = None
                    exp_ref = _build_expert_ref(session)
                    if exp_ref is not None:
                        session.expert_comparison = compute_expert_comparison(
                            expert_reference=exp_ref,
                            extraction=out["extraction"],
                            documents=active_docs,
                            adjudication_overlay=session.semantic_adjudication_overlay,
                        )
                    session.sync_recorder(recorder)
                    queue_final_agent_toast(agent_events)
                    st.success(
                        f"Unsur Extraction complete — saved immutable attempt `{att_rec.attempt_id}`."
                        + (" (Served from cache)" if out["metadata"].get("cache_hit") else "")
                    )
                    st.rerun()
                except Exception as exc:
                    status_box.update(label=f"Unsur Extraction failed: {type(exc).__name__}", state="error", expanded=True)
                    session.sync_recorder(recorder)
                    st.error(f"Unsur Extraction failed: {type(exc).__name__}: {exc}")

    # Results display
    if session.invention_analysis:
        st.divider()
        st.markdown("#### Invention Analysis Output")
        ia = session.invention_analysis
        with st.container(border=True):
            st.markdown(f"**Summary:** {ia.get('invention_summary')}")
            st.markdown(f"**Technical Problem:** {ia.get('technical_problem')}")
            st.markdown(f"**Technical Solution:** {ia.get('technical_solution')}")
            if ia.get("prior_art_summary"):
                st.markdown(f"**Prior Art Summary:** {ia.get('prior_art_summary')}")
            if ia.get("bbf_group_headings_detected"):
                st.caption("BBF group headings detected: " + ", ".join(ia["bbf_group_headings_detected"]))

    if session.original_ai_extraction:
        st.divider()
        meta = session.extraction_metadata or {}
        if meta.get("cache_hit"):
            st.info(f"Served from cache / saved run (`{meta.get('loaded_from') or meta.get('saved_at') or 'local cache'}`).")
        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        elems = session.original_ai_extraction.get("elements") or []
        excl = session.original_ai_extraction.get("excluded_concepts") or []
        mc1.metric("Proposed Unsurlar", len(elems))
        mc2.metric("Excluded Concepts", len(excl))
        mc3.metric("Latency (s)", meta.get("latency_seconds", "—"))
        mc4.metric("Tokens (In/Out)", f"{meta.get('total_input_tokens', '—')} / {meta.get('total_output_tokens', '—')}")
        cost = meta.get("total_estimated_cost_usd")
        mc5.metric("Est. Cost (USD)", f"${cost:.5f}" if cost is not None else "—")

        if session.active_extraction_attempt_id:
            st.caption(
                f"**Active Immutable Attempt ID:** `{session.active_extraction_attempt_id}` "
                "(primary evaluation metrics always measure raw unedited AI output; post-HITL approvals are stored separately)."
            )
        else:
            sc1, sc2 = st.columns([3, 1])
            sc1.caption("Current extraction output is not yet registered as an immutable attempt record.")
            if sc2.button("📌 Snapshot as Attempt", key="ext_snapshot_att_btn", width="stretch"):
                att_rec = save_extraction_attempt(
                    raw_extraction=session.original_ai_extraction,
                    source_documents=active_docs,
                    patent_code=session.source_patent_code,
                    session_id=session.session_id,
                    entry_mode=session.entry_mode,
                    invention_analysis=session.invention_analysis,
                    extraction_metadata=meta,
                    extraction_config=session.extraction_config,
                    label="Manual snapshot from active session",
                )
                session.active_extraction_attempt_id = att_rec.attempt_id
                if att_rec.attempt_id not in session.extraction_attempt_ids:
                    session.extraction_attempt_ids.append(att_rec.attempt_id)
                st.success(f"Saved immutable attempt `{att_rec.attempt_id}`.")
                st.rerun()

        exp_ref = _build_expert_ref(session)
        has_expert_ref = exp_ref is not None or session.expert_comparison is not None
        show_compare = bool(st.session_state.get("ext_show_expert_compare", False))
        if has_expert_ref:
            tc1, tc2 = st.columns([2.2, 1.0])
            with tc1:
                if show_compare:
                    st.caption("Showing inline **AI Extracted Unsurlar** vs **Expert Ground Truth** comparison.")
                else:
                    st.caption("Showing only **AI Extracted Unsurlar**. Click the button to compare against Expert Ground Truth.")
            with tc2:
                btn_label = (
                    "✕ Hide Expert Comparison"
                    if show_compare
                    else "⚖️ Compare with Expert Ground Truth"
                )
                btn_type = "secondary" if show_compare else "primary"
                if st.button(btn_label, key="ext_toggle_expert_compare", type=btn_type, width="stretch"):
                    st.session_state["ext_show_expert_compare"] = not show_compare
                    st.rerun()

        tab_el, tab_sem_eval, tab_ev, tab_excl, tab_json = st.tabs(
            [
                "Proposed Unsurlar & Hierarchy",
                "Semantic Evaluation (GT-A / GT-B)",
                "Evidence",
                "Excluded Concepts",
                "Structured JSON",
            ]
        )
        with tab_sem_eval:
            ext_cfg = session.extraction_config or {}
            render_semantic_evaluation_dashboard(
                session,
                attempt_id=session.active_extraction_attempt_id,
                raw_extraction=session.original_ai_extraction,
                source_documents=active_docs,
                extraction_model=str(ext_cfg.get("model") or meta.get("requested_model") or "") or None,
                extraction_prompt_version=str(ext_cfg.get("prompt_version") or meta.get("prompt_version") or "") or None,
                key_prefix="stage3_sem_eval",
            )
        with tab_el:
            selected_ids: set[str] | None = None
            approved_by_id: dict[str, dict] = {}
            if session.review_status == "approved" and session.approved_elements:
                approved_by_id = {
                    str(e.get("element_id") or "").strip(): e
                    for e in session.approved_elements
                    if str(e.get("element_id") or "").strip()
                }
                selected_ids = set(approved_by_id.keys())

            if has_expert_ref and show_compare:
                if session.expert_comparison is None and exp_ref is not None:
                    session.expert_comparison = compute_expert_comparison(
                        expert_reference=exp_ref,
                        extraction=session.original_ai_extraction,
                        documents=active_docs,
                        adjudication_overlay=session.semantic_adjudication_overlay,
                    )
                if session.expert_comparison is not None:
                    editor_payload = render_inline_expert_comparison(
                        elems,
                        session.expert_comparison,
                        expert_reference=(session.intake_bundle or {}).get("expert_reference"),
                        selected_element_ids=selected_ids,
                        key_prefix="stage3_cmp",
                    )
                else:
                    st.info("Expert comparison is not available for the current session.")
                    editor_payload = {"mode": "standard", "edited_rows": [], "status_filter": "All"}
            else:
                editor_rows = []
                seen_orig_ids: set[str] = set()
                for i, e in enumerate(elems, start=1):
                    eid = str(e.get("element_id") or f"E-{i:02d}").strip()
                    seen_orig_ids.add(eid)
                    override = approved_by_id.get(eid)
                    editor_rows.append(
                        {
                            "Approve": True if selected_ids is None else (eid in selected_ids),
                            "Order": i,
                            "element_id": eid,
                            "canonical_name": str((override or e).get("canonical_name") or (override or e).get("name") or ""),
                            "element_type": str((override or e).get("element_type") or "component"),
                            "parent_element_id": str((override or e).get("parent_element_id") or ""),
                            "technical_role": str((override or e).get("technical_role") or ""),
                        }
                    )
                if approved_by_id:
                    for extra in session.approved_elements:
                        extra_id = str(extra.get("element_id") or "").strip()
                        if extra_id and extra_id not in seen_orig_ids:
                            editor_rows.append(
                                {
                                    "Approve": True,
                                    "Order": len(editor_rows) + 1,
                                    "element_id": extra_id,
                                    "canonical_name": str(extra.get("canonical_name") or extra.get("name") or ""),
                                    "element_type": str(extra.get("element_type") or "component"),
                                    "parent_element_id": str(extra.get("parent_element_id") or ""),
                                    "technical_role": str(extra.get("technical_role") or ""),
                                }
                            )
                std_cols = [
                    "Approve",
                    "Order",
                    "element_id",
                    "canonical_name",
                    "element_type",
                    "parent_element_id",
                    "technical_role",
                ]
                edited_df = st.data_editor(
                    pd.DataFrame(editor_rows) if editor_rows else pd.DataFrame(columns=std_cols),
                    num_rows="dynamic",
                    hide_index=True,
                    width="stretch",
                    key="stage3_std_editor_df",
                    column_config={
                        "Approve": st.column_config.CheckboxColumn("Approve"),
                        "Order": st.column_config.NumberColumn("Order", min_value=1, step=1),
                        "element_type": st.column_config.SelectboxColumn(
                            "Type",
                            options=ELEMENT_TYPE_OPTIONS,
                        ),
                    },
                )
                editor_payload = {
                    "mode": "standard",
                    "edited_rows": edited_df.to_dict(orient="records"),
                    "status_filter": "All",
                }

            st.divider()
            st.markdown("##### Approve Selected Unsurlar (`Tüm Unsurlar`)")
            st.caption(
                "Original AI extraction output is preserved untouched. Checked rows become your "
                "HITL-approved `Tüm Unsurlar` list for Patent-Level and Element-Level Retrieval."
            )
            feedback = st.text_area(
                "Review Feedback",
                value=session.review_feedback or "",
                height=68,
                key="stage3_hitl_feedback",
            )
            ac1, ac2, ac3 = st.columns(3)
            approve_btn = ac1.button(
                "✅ Approve Selected Unsurlar",
                type="primary",
                width="stretch",
                key="stage3_approve_btn",
            )
            revise_btn = ac2.button(
                "↩ Request Revision",
                width="stretch",
                key="stage3_revise_btn",
            )
            cancel_btn = ac3.button(
                "✖ Cancel / Clear Approval",
                width="stretch",
                key="stage3_cancel_btn",
            )

            if approve_btn:
                new_elems = collect_approved_elements_from_rows(
                    mode=editor_payload["mode"],
                    edited_rows=editor_payload["edited_rows"],
                    original_elements=elems,
                    previously_approved=session.approved_elements,
                    status_filter=editor_payload["status_filter"],
                )
                recorder = session.get_recorder()
                try:
                    res = apply_hitl_approval(
                        action="approve",
                        original_elements=elems,
                        edited_elements=new_elems,
                        feedback=feedback,
                        recorder=recorder,
                    )
                    session.review_status = res["review_status"]
                    session.review_feedback = res["review_feedback"]
                    session.approved_elements = res["approved_elements"]
                    session.retrieval_input_provenance = (
                        "ai_approved_hitl" if elems else "manual_user"
                    )
                    session.approved_elements_signature = hash_signature(res["approved_names"])
                    if session.active_extraction_attempt_id:
                        try:
                            update_attempt_post_hitl(
                                session.active_extraction_attempt_id,
                                res["approved_elements"],
                                patent_code=session.source_patent_code,
                                source_documents=active_docs,
                            )
                        except Exception:
                            pass
                    session.sync_recorder(recorder)
                    st.success(f"Approved {len(res['approved_names'])} Unsurlar into Tüm Unsurlar.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"HITL approval validation failed: {exc}")

            if revise_btn:
                recorder = session.get_recorder()
                res = apply_hitl_approval(
                    action="revise",
                    original_elements=elems,
                    feedback=feedback,
                    recorder=recorder,
                )
                session.review_status = res["review_status"]
                session.review_feedback = res["review_feedback"]
                session.approved_elements = []
                session.sync_recorder(recorder)
                st.info("Revision requested. Update feedback above and rerun Unsur Extraction.")
                st.rerun()

            if cancel_btn:
                recorder = session.get_recorder()
                res = apply_hitl_approval(
                    action="cancel",
                    original_elements=elems,
                    feedback=feedback,
                    recorder=recorder,
                )
                session.review_status = res["review_status"]
                session.review_feedback = res["review_feedback"]
                session.approved_elements = []
                session.retrieval_input_provenance = None
                session.sync_recorder(recorder)
                st.warning("Approval cleared.")
                st.rerun()

            if session.review_status == "approved" and session.approved_elements:
                st.success(
                    f"**Approved Tüm Unsurlar ({len(session.approved_element_names())}):** "
                    + ", ".join(session.approved_element_names())
                )

            if exp_ref is not None and exp_ref.elements:
                with st.expander(
                    "⚙️ Advanced: Controlled Retrieval with Expert Unsurlar (expert_controlled)",
                    expanded=False,
                ):
                    ec1, ec2 = st.columns([3, 1])
                    ec1.caption(
                        "Loads **Expert Unsurlar** explicitly as retrieval input. "
                        "Strictly labeled `expert_controlled` — NOT an AI end-to-end run."
                    )
                    if ec2.button("Use Expert Unsurlar", key="stage3_use_expert_btn", width="stretch"):
                        exp_elems = [
                            {
                                "element_id": f"EXP-{e.reference_number or i}",
                                "canonical_name": e.name,
                                "element_type": "component",
                                "parent_element_id": None,
                                "technical_role": f"Expert reference ({e.source or 'expert_references.json'})",
                                "evidence": [
                                    {
                                        "document_id": "EXPERT-REF",
                                        "document_type": "expert_reference",
                                        "source_location": str(e.source or "expert_references.json"),
                                        "evidence_modality": "text",
                                        "quote": e.name,
                                    }
                                ],
                            }
                            for i, e in enumerate(exp_ref.elements, start=1)
                        ]
                        session.approved_elements = exp_elems
                        session.review_status = "approved"
                        session.retrieval_input_provenance = "expert_controlled"
                        session.approved_elements_signature = hash_signature([x["canonical_name"] for x in exp_elems])
                        st.warning("Loaded Expert Unsurlar as controlled retrieval input (`expert_controlled`).")
                        st.rerun()
        with tab_ev:
            ev_rows = []
            for e in elems:
                for ev in e.get("evidence") or []:
                    ev_rows.append(
                        {
                            "Element": e.get("canonical_name"),
                            "Doc": ev.get("document_id"),
                            "Location": ev.get("source_location"),
                            "Modality": ev.get("evidence_modality"),
                            "Quote / Observation": (ev.get("quote") or ev.get("visual_observation") or "")[:140],
                            "Image ID": ev.get("image_id") or "—",
                        }
                    )
            st.dataframe(pd.DataFrame(ev_rows), hide_index=True, width="stretch")
        with tab_excl:
            if excl:
                st.dataframe(pd.DataFrame(excl), hide_index=True, width="stretch")
            else:
                st.caption("No excluded concepts recorded.")
        with tab_json:
            st.json(session.original_ai_extraction, expanded=False)
