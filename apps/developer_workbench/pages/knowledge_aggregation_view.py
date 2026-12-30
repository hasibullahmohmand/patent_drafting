"""Stage 10 — Phase 4.1 LLM-Based Per-Unsur Knowledge Aggregation Workbench View."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from apps.developer_workbench.components.agent_notifications import (
    make_live_agent_notifier,
    queue_final_agent_toast,
)
from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.knowledge_aggregation_service import (
    add_knowledge_review_annotation,
    run_knowledge_aggregation_stage,
)
from apps.developer_workbench.services.session_store import (
    load_knowledge_review_annotations,
    load_session_knowledge_packets,
    load_session_retrieval_records,
    load_session_selections,
)
from apps.developer_workbench.state.session_state import WorkbenchSession
from packages.agents.knowledge_aggregation import KnowledgeAggregationConfig
from packages.domain.knowledge import (
    ElementKnowledgeLLMOutput,
    build_aggregated_knowledge_bundle,
)
from packages.evaluation.knowledge_review_rubric import (
    build_packet_review_sheet,
    render_review_sheet_csv_text,
)
from packages.models.llms.base import load_llm_config
from packages.models.llms.openai_adapter import ALLOWED_REASONING_EFFORTS
from packages.prompts.knowledge_aggregation import load_knowledge_aggregation_prompt


def _recover_ka_state(session: WorkbenchSession) -> None:
    if not session.element_retrieval_results_by_id:
        disk_recs = load_session_retrieval_records(session.session_id)
        if disk_recs:
            session.merge_element_retrieval_results(disk_recs)
    if not session.selected_historical_definitions_by_id:
        disk_sels = load_session_selections(session.session_id)
        if disk_sels:
            for tid, recs in disk_sels.items():
                session.set_target_selections(tid, recs)
    if not session.knowledge_packets_by_id:
        disk_pkts = load_session_knowledge_packets(session.session_id)
        if disk_pkts:
            session.merge_knowledge_packets(disk_pkts)
    if not session.knowledge_review_annotations_by_id:
        disk_revs = load_knowledge_review_annotations(session.session_id)
        if disk_revs:
            session.knowledge_review_annotations_by_id.update(disk_revs)


def render_knowledge_aggregation_page(session: WorkbenchSession) -> None:
    st.markdown("### Stage 10 — Knowledge Aggregation (Phase 4.1 · Per-Unsur)")
    st.caption(
        "Transforms source-grounded invention evidence and target-specific selected historical `Tanım` "
        "records into validated per-Unsur knowledge packets. **Does NOT generate final `Tanım` or `İstem`.**"
    )

    if not session.intake_bundle or not session.invention_analysis:
        st.warning("Complete **Stage 1 (Document Intake)** and **Stage 2 (Invention Analysis)** first.")
        return

    approved_refs = session.approved_element_refs()
    if not approved_refs:
        st.warning("Approve Unsurlar in **Stage 3 (Unsur Extraction & Review)** first.")
        return

    _recover_ka_state(session)
    ref_by_id = {r.target_element_id: r for r in approved_refs}
    all_target_ids = [r.target_element_id for r in approved_refs]
    env_llm = load_llm_config()
    cache = WorkbenchCacheStore()
    ka_status_map = session.compute_per_element_ka_status()

    # Mode indicator
    if session.entry_mode == "new_invention":
        st.caption("Mode A — **New Invention** (no ground-truth metrics displayed).")
    elif session.entry_mode == "completed_case":
        st.caption(
            f"Mode B — **Completed Test Case (`{session.source_patent_code}`)** · "
            "Anti-leakage boundary active; expert final documents excluded from KA LLM input."
        )

    # Overview table
    overview_rows = []
    for tid in all_target_ids:
        info = ka_status_map[tid]
        pkt = session.knowledge_packets_by_id.get(tid) or {}
        em = pkt.get("execution_metadata") or {}
        vr = pkt.get("validation_report") or {}
        tok_in = em.get("total_input_tokens")
        tok_out = em.get("total_output_tokens")
        cost = em.get("total_estimated_cost_usd")
        overview_rows.append(
            {
                "ID": tid,
                "Target Unsur": info["target_element_name"],
                "Selected Tanım": info["selected_count"],
                "Input Readiness": "ready" if info["selected_count"] > 0 else "missing_history",
                "Execution": info["execution_status"],
                "Cache Hit": info.get("cache_hit", False),
                "Validation": "valid" if vr.get("is_valid") else ("invalid" if pkt else "—"),
                "Model": em.get("model") or "—",
                "Prompt": em.get("prompt_version") or "—",
                "Latency (s)": em.get("latency_seconds", "—"),
                "Tokens (In/Out)": f"{tok_in} / {tok_out}" if tok_in is not None else "—",
                "Cost": f"${cost:.5f}" if cost is not None else "—",
                "Review Status": info["readiness_state"],
            }
        )
    st.dataframe(pd.DataFrame(overview_rows), hide_index=True, width="stretch")

    # Independent LLM & Prompt Configuration
    with st.container(border=True):
        st.markdown("#### Knowledge Aggregation Configuration (Independent of Unsur Extraction)")
        c1, c2, c3, c4 = st.columns(4)
        prov_opts = ["openrouter", "openai"]
        def_prov = env_llm.provider.lower() if env_llm.provider.lower() in prov_opts else "openrouter"
        provider = c1.selectbox("LLM Provider", prov_opts, index=prov_opts.index(def_prov), key="ka_provider")
        model = c2.text_input("Model Name", value=env_llm.model or "nvidia/nemotron-3.5-super-vl:free", key="ka_model")
        prompt_ver = c3.text_input("Prompt Version", value="v1", key="ka_prompt_ver")
        max_out_tokens = c4.number_input("Output Token Budget", min_value=512, max_value=32000, value=4096, step=512, key="ka_max_out")

        c5, c6, c7, c8 = st.columns(4)
        max_in_tokens = c5.number_input("Input Token Budget", min_value=2000, max_value=200000, value=24000, step=2000, key="ka_max_in")
        max_hist_refs = c6.number_input("Max Historical Refs (0=all)", min_value=0, max_value=50, value=0, key="ka_max_refs")
        timeout_s = c7.number_input("Timeout (s)", min_value=15.0, max_value=600.0, value=120.0, step=15.0, key="ka_timeout")
        max_retries = c8.number_input("Provider Retries", min_value=0, max_value=5, value=2, key="ka_retries")

        c9, c10, c11 = st.columns(3)
        effort_opts = ["(none)"] + sorted(ALLOWED_REASONING_EFFORTS)
        def_eff = env_llm.reasoning_effort if env_llm.reasoning_effort in effort_opts else "(none)"
        effort_pick = c9.selectbox("Reasoning Effort", effort_opts, index=effort_opts.index(def_eff), key="ka_effort")
        repair_retries = c10.number_input("Structured Repair Retries", min_value=0, max_value=3, value=2, key="ka_repair")
        allow_inv_only = c11.checkbox("Allow Invention-Only Control (no history)", value=False, key="ka_allow_inv_only")

        custom_prompt_text: str | None = None
        if prompt_ver.strip() != "v1":
            with st.expander("Custom Experimental Prompt Text (does NOT overwrite frozen v1)", expanded=True):
                custom_prompt_text = st.text_area("System Prompt", value="", height=180, key="ka_custom_prompt")

    ka_cfg = KnowledgeAggregationConfig(
        provider=provider,
        model=model.strip(),
        prompt_version=prompt_ver.strip() or "v1",
        custom_prompt_text=custom_prompt_text,
        max_tokens=int(max_out_tokens),
        timeout_seconds=float(timeout_s),
        max_retries=int(max_retries),
        reasoning_effort=None if effort_pick == "(none)" else effort_pick,
        max_structured_repair_retries=int(repair_retries),
        max_historical_references=None if int(max_hist_refs) == 0 else int(max_hist_refs),
        max_input_tokens=int(max_in_tokens),
        allow_invention_only_control=bool(allow_inv_only),
    )

    ready_input_ids = [
        tid
        for tid in all_target_ids
        if ka_status_map[tid]["selected_count"] > 0 or allow_inv_only
    ]
    missing_or_stale_ids = [
        tid
        for tid in ready_input_ids
        if not ka_status_map[tid]["has_packet"]
        or ka_status_map[tid]["is_stale"]
        or ka_status_map[tid]["execution_status"] != "completed"
    ]

    ms_key = f"ka_target_ids_{session.session_id}"
    if ms_key not in st.session_state:
        st.session_state[ms_key] = ready_input_ids[: min(3, len(ready_input_ids))]
    else:
        st.session_state[ms_key] = [tid for tid in st.session_state[ms_key] if tid in ref_by_id]

    tc1, tc2, tc3 = st.columns([3.0, 1.0, 1.2])
    if tc2.button("Select All Ready", key="ka_sel_ready_btn", width="stretch", disabled=not ready_input_ids):
        st.session_state[ms_key] = list(ready_input_ids)
        st.rerun()
    if tc3.button("Select Missing / Stale", key="ka_sel_miss_btn", width="stretch", disabled=not missing_or_stale_ids):
        st.session_state[ms_key] = list(missing_or_stale_ids)
        st.rerun()
    picked_tids = tc1.multiselect(
        "Target Approved Unsurlar",
        options=all_target_ids,
        format_func=lambda tid: f"{tid} — {ref_by_id[tid].target_element_name}",
        key=ms_key,
    )

    auth_ka = st.checkbox(
        "Authorize transmitting selected permitted invention documents & historical Tanımlar to the configured LLM API",
        value=False,
        key="ka_auth_cb",
    )

    bc1, bc2, bc3, bc4, bc5 = st.columns(5)
    run_btn = bc1.button("▶ Run Knowledge Aggregation", type="primary", width="stretch", disabled=not picked_tids, key="ka_run_btn")
    run_miss_btn = bc2.button("▶ Run Missing / Stale Only", width="stretch", disabled=not missing_or_stale_ids, key="ka_run_miss_btn")
    load_btn = bc3.button("📂 Load Saved Result", width="stretch", key="ka_load_btn")
    force_btn = bc4.button("⟳ Force Recompute", width="stretch", disabled=not picked_tids, key="ka_force_btn")
    if session.knowledge_packets_by_id:
        bundle = build_aggregated_knowledge_bundle(session.session_id, session.knowledge_packets_by_id)
        bc5.download_button(
            "💾 Export Bundle JSON",
            data=json.dumps(bundle.model_dump(), ensure_ascii=False, indent=2),
            file_name=f"knowledge_bundle_{session.source_patent_code or session.session_id}.json",
            width="stretch",
        )
    else:
        bc5.button("💾 Export Bundle JSON", disabled=True, width="stretch", key="ka_exp_dis")

    if load_btn:
        disk_pkts = load_session_knowledge_packets(session.session_id)
        if disk_pkts:
            session.merge_knowledge_packets(disk_pkts)
            st.success(f"Loaded {len(disk_pkts)} saved knowledge packet(s) from disk (0 LLM calls).")
            st.rerun()
        else:
            st.info("No saved knowledge packets found for this session.")

    if run_btn or run_miss_btn or force_btn:
        targets_to_run = missing_or_stale_ids if run_miss_btn else picked_tids
        if not auth_ka:
            st.error("Check the authorization box before executing live LLM Knowledge Aggregation.")
        else:
            recorder = session.get_recorder()
            with st.status(f"Running Knowledge Aggregation for {len(targets_to_run)} Unsur(s)...", expanded=True) as status_box:
                on_agent_event, agent_events = make_live_agent_notifier(status_box)
                try:
                    out = run_knowledge_aggregation_stage(
                        session,
                        target_ids=targets_to_run,
                        config=ka_cfg,
                        cache=cache,
                        recorder=recorder,
                        force_recompute=bool(force_btn),
                        on_agent_event=on_agent_event,
                    )
                    session.merge_knowledge_packets(out["packets_by_id"], config=ka_cfg.to_safe_dict())
                    session.sync_recorder(recorder)
                    sc = out["summary_counts"]
                    status_box.update(
                        label=f"Knowledge Aggregation finished ({sc['completed']}/{sc['total']} completed, {sc['cache_hits']} cache hits, {sc['failed']} failed).",
                        state="complete" if sc["failed"] == 0 else "error",
                        expanded=False,
                    )
                    queue_final_agent_toast(agent_events)
                    st.rerun()
                except Exception as exc:
                    status_box.update(label=f"Knowledge Aggregation failed: {type(exc).__name__}", state="error", expanded=True)
                    session.sync_recorder(recorder)
                    st.error(f"Knowledge Aggregation failed: {type(exc).__name__}: {exc}")

    if not session.knowledge_packets_by_id:
        return

    st.divider()
    avail_pkt_ids = [tid for tid in all_target_ids if tid in session.knowledge_packets_by_id]
    chosen_tid = st.selectbox(
        "Inspect Knowledge Packet",
        avail_pkt_ids,
        format_func=lambda tid: f"{tid} — {session.knowledge_packets_by_id[tid].get('target_element_name', tid)} [{ka_status_map.get(tid, {}).get('readiness_state', '?')}]",
        key="ka_inspect_tid",
    )
    pkt = session.knowledge_packets_by_id[chosen_tid]
    if pkt.get("execution_status") == "failed":
        st.error(f"Packet `{chosen_tid}` failed: {pkt.get('error_message')}")
    if ka_status_map.get(chosen_tid, {}).get("is_stale"):
        st.warning("Stale packet: " + "; ".join(ka_status_map[chosen_tid]["stale_reasons"]))

    tabs = st.tabs(
        [
            "1. Invention Context",
            "2. Target Unsur",
            "3. Historical Inputs",
            "4. Facts & Hist. Knowledge",
            "5. Terminology",
            "6. Func/Struct Patterns",
            "7. Applicability",
            "8. Non-Transferable",
            "9. Uncertainties",
            "10. Refs & Validation",
            "11. JSON Output",
            "12. Trace & Prompt",
        ]
    )
    with tabs[0]:
        st.json(session.invention_analysis, expanded=True)
    with tabs[1]:
        t_elem = next((e for e in session.approved_elements if e.get("element_id") == chosen_tid), {})
        st.json(t_elem, expanded=True)
    with tabs[2]:
        st.caption("Input Preparation Summary (deduped & budgeted — no silent truncation):")
        st.json(pkt.get("input_preparation_summary") or {}, expanded=True)
        st.json(session.selected_historical_definitions_by_id.get(chosen_tid, []), expanded=False)
    with tabs[3]:
        st.markdown("**Invention-Specific Facts (Source-Confirmed)**")
        st.dataframe(pd.DataFrame(pkt.get("invention_facts") or []), hide_index=True, width="stretch")
        st.markdown("**Historical Technical Knowledge (Candidate Historical Patterns — NOT CGK)**")
        st.dataframe(pd.DataFrame(pkt.get("historical_technical_knowledge") or []), hide_index=True, width="stretch")
    with tabs[4]:
        st.dataframe(pd.DataFrame(pkt.get("technical_terminology") or []), hide_index=True, width="stretch")
    with tabs[5]:
        st.markdown("**Functional Patterns**")
        st.dataframe(pd.DataFrame(pkt.get("functional_patterns") or []), hide_index=True, width="stretch")
        st.markdown("**Structural Patterns**")
        st.dataframe(pd.DataFrame(pkt.get("structural_patterns") or []), hide_index=True, width="stretch")
        st.markdown("**Definition Writing Patterns**")
        st.dataframe(pd.DataFrame(pkt.get("definition_writing_patterns") or []), hide_index=True, width="stretch")
    with tabs[6]:
        st.dataframe(pd.DataFrame(pkt.get("applicability_assessments") or []), hide_index=True, width="stretch")
    with tabs[7]:
        st.dataframe(pd.DataFrame(pkt.get("non_transferable_details") or []), hide_index=True, width="stretch")
    with tabs[8]:
        st.dataframe(pd.DataFrame(pkt.get("uncertainties") or []), hide_index=True, width="stretch")
    with tabs[9]:
        st.json(pkt.get("validation_report") or {}, expanded=True)
        st.dataframe(pd.DataFrame(pkt.get("source_references") or []), hide_index=True, width="stretch")
    with tabs[10]:
        st.json(pkt, expanded=False)
    with tabs[11]:
        st.json(pkt.get("execution_metadata") or {}, expanded=False)
        with st.expander("Resolved System Prompt (v1 frozen unless custom)", expanded=False):
            try:
                spec = load_knowledge_aggregation_prompt(
                    str((pkt.get("execution_metadata") or {}).get("prompt_version") or "v1"),
                    custom_prompts=ka_cfg.resolved_custom_prompts(),
                )
                st.code(spec.system_prompt, language="markdown")
            except Exception as exc:
                st.caption(str(exc))
        with st.expander("Output JSON Schema", expanded=False):
            st.json(ElementKnowledgeLLMOutput.model_json_schema(), expanded=False)

    # Separate Human Review Annotation (never mutates original packet!)
    st.divider()
    st.markdown(f"#### Human Review Annotation for `{chosen_tid}` (Stored Separately)")
    try:
        review_sheet = build_packet_review_sheet(pkt, case_id=session.source_patent_code)
        exp_c1, exp_c2 = st.columns(2)
        exp_c1.download_button(
            "📥 Export Review Rubric (CSV)",
            data=render_review_sheet_csv_text(review_sheet).encode("utf-8"),
            file_name=f"ka_review_{session.source_patent_code or session.session_id}_{chosen_tid}.csv",
            mime="text/csv",
            width="stretch",
            key=f"ka_exp_rubric_csv_{chosen_tid}",
        )
        exp_c2.download_button(
            "📥 Export Review Rubric (JSON)",
            data=json.dumps(review_sheet.model_dump(), ensure_ascii=False, indent=2),
            file_name=f"ka_review_{session.source_patent_code or session.session_id}_{chosen_tid}.json",
            mime="application/json",
            width="stretch",
            key=f"ka_exp_rubric_json_{chosen_tid}",
        )
    except Exception as exc:
        st.caption(f"Review rubric export unavailable for this packet: {exc}")
    with st.form(f"ka_review_form_{chosen_tid}"):
        rc1, rc2 = st.columns(2)
        rev_decision = rc1.selectbox("Review Decision", ["approved", "needs_revision", "rejected"], key=f"krev_dec_{chosen_tid}")
        rev_role = rc2.selectbox("Reviewer Role", ["developer", "domain_expert"], key=f"krev_role_{chosen_tid}")
        rev_flags = st.multiselect(
            "Issue Flags",
            [
                "incorrect_technical_interpretation",
                "unsupported_knowledge",
                "inapplicable_historical_detail",
                "missing_fact",
                "unresolved_uncertainty",
            ],
            key=f"krev_flags_{chosen_tid}",
        )
        rev_notes = st.text_area("Review Notes", height=68, key=f"krev_notes_{chosen_tid}")
        if st.form_submit_button("Save Review Annotation"):
            ann = add_knowledge_review_annotation(
                session,
                target_element_id=chosen_tid,
                packet_run_id=str(pkt.get("packet_run_id") or ""),
                decision=rev_decision,
                issue_flags=rev_flags,
                notes=rev_notes,
                reviewer_role=rev_role,
            )
            st.success(f"Saved review `{ann['review_id']}` as `{ann['decision']}` (original packet unchanged).")
            st.rerun()

    existing_revs = session.knowledge_review_annotations_by_id.get(chosen_tid, [])
    if existing_revs:
        with st.expander(f"Review History ({len(existing_revs)})", expanded=False):
            st.json(existing_revs, expanded=False)
