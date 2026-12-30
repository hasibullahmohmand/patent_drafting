"""Stage 11 — Phase 4.3 Two-Branch Tanım Generation MVP Workbench View."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from apps.developer_workbench.components.agent_notifications import (
    make_live_agent_notifier,
    queue_final_agent_toast,
)
from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.session_store import (
    load_reference_mappings,
    load_session_case_specific_adaptations,
    load_session_generated_tanims,
    load_session_historical_general_defs,
    load_session_retrieval_records,
    load_session_selections,
    load_tanim_reviews_and_approvals,
)
from apps.developer_workbench.services.tanim_generation_service import (
    apply_reference_mapping_updates,
    apply_tanim_human_review,
    load_read_only_expert_tanim_for_comparison,
    run_case_specific_adaptation_for_target,
    run_final_tanim_synthesis_for_target,
    run_historical_general_definition_for_target,
    run_missing_tanim_stages_for_target,
)
from apps.developer_workbench.state.session_state import WorkbenchSession
from packages.agents.element_definitions import (
    CaseSpecificAdaptationConfig,
    TanimGenerationConfig,
)
from packages.agents.knowledge_aggregation import HistoricalGeneralDefinitionConfig
from packages.models.llms.base import load_llm_config
from packages.models.llms.openai_adapter import ALLOWED_REASONING_EFFORTS
from packages.prompts import list_all_registered_prompts


def _recover_tanim_state(session: WorkbenchSession) -> None:
    """Recover persisted Stage 8–9 and Stage 11 outputs without triggering inference."""
    if not session.element_retrieval_results_by_id:
        recs = load_session_retrieval_records(session.session_id)
        if recs:
            session.merge_element_retrieval_results(recs)
    if not session.selected_historical_definitions_by_id:
        sels = load_session_selections(session.session_id)
        for tid, items in sels.items():
            session.set_target_selections(tid, items)
    if not session.unsur_reference_mappings_by_id:
        maps = load_reference_mappings(session.session_id)
        if maps:
            session.unsur_reference_mappings_by_id.update(maps)
    if not session.historical_general_definitions_by_id:
        gds = load_session_historical_general_defs(session.session_id)
        for tid, d in gds.items():
            session.merge_historical_general_definition(tid, d)
    if not session.case_specific_adaptations_by_id:
        csas = load_session_case_specific_adaptations(session.session_id)
        for tid, d in csas.items():
            session.merge_case_specific_adaptation(tid, d)
    if not session.generated_tanims_by_id:
        gens = load_session_generated_tanims(session.session_id)
        for tid, d in gens.items():
            session.merge_generated_tanim(tid, d)
    if not session.tanim_review_decisions_by_id and not session.approved_tanims_by_id:
        decs, apps = load_tanim_reviews_and_approvals(session.session_id)
        if decs:
            session.tanim_review_decisions_by_id.update(decs)
        if apps:
            session.approved_tanims_by_id.update(apps)


def render_tanim_generation_page(session: WorkbenchSession) -> None:
    st.markdown("### Stage 11 — Two-Branch Tanım Generation (Phase 4.3 MVP)")
    st.caption(
        "Generates Turkish patent **Tanım** definitions by combining two **independent** branches: "
        "**Branch A (Historical RAG General Definition — NO BBF)** and **Branch B (Multimodal Case-Specific Adaptation — NO historical Tanımlar)**, "
        "followed by deterministic square-bracket reference resolution (`[E02]` → `[2]`) and human review."
    )

    if not session.intake_bundle or not session.invention_analysis:
        st.warning("Complete **Stage 1 (Document Intake)** and **Stage 2 (Invention Analysis)** first.")
        return

    approved_refs = session.approved_element_refs()
    if not approved_refs:
        st.warning("Approve Unsurlar in **Stage 3 (Unsur Extraction & Review)** first.")
        return

    _recover_tanim_state(session)
    ref_by_id = {r.target_element_id: r for r in approved_refs}
    all_target_ids = [r.target_element_id for r in approved_refs]
    cache = WorkbenchCacheStore()
    env_llm = load_llm_config()
    status_map = session.compute_per_element_tanim_status()

    # Mode indicator
    if session.entry_mode == "new_invention":
        st.caption("Mode A — **New Invention** (no expert ground-truth metrics displayed).")
    elif session.entry_mode == "completed_case":
        st.caption(
            f"Mode B — **Completed Test Case (`{session.source_patent_code}`)** · "
            "Anti-leakage enforced; expert final Tanım is quarantined and available ONLY read-only after generation."
        )

    # Overview table across all approved targets
    overview_rows = []
    for tid in all_target_ids:
        info = status_map[tid]
        overview_rows.append(
            {
                "ID": tid,
                "Target Unsur": info["target_element_name"],
                "Reference": info["reference_display"],
                "Hist. Ready": f"✓ ({info['selected_history_count']})" if info["history_ready"] else "Missing (0)",
                "General Def (A)": info["general_def_status"],
                "Case-Specific (B)": info["case_specific_status"],
                "Final Tanım": info["final_tanim_status"],
                "Validation": info["validation_status"],
                "Review": info["human_review_status"],
                "Cache (A/B/S)": (
                    f"{'H' if info['general_def_cache_hit'] else '—'}/"
                    f"{'H' if info['case_specific_cache_hit'] else '—'}/"
                    f"{'H' if info['final_tanim_cache_hit'] else '—'}"
                ),
            }
        )
    st.dataframe(pd.DataFrame(overview_rows), hide_index=True, width="stretch")

    # Reference Mapping Editor (never guesses E04 -> 4)
    with st.expander("Unsur Reference Number Mapping (Deterministic [E02] → [2])", expanded=False):
        st.caption(
            "Internal IDs (`E01`, `E02`, …) are NEVER assumed to equal patent reference numbers. "
            "Changing a reference number deterministically re-renders drafts (0 LLM calls) and flags impacted approvals for renewed review."
        )
        cur_maps = session.get_reference_mappings()
        edited_df = st.data_editor(
            pd.DataFrame(cur_maps),
            hide_index=True,
            width="stretch",
            disabled=["element_id", "canonical_name"],
            column_config={
                "status": st.column_config.SelectboxColumn(
                    "status",
                    options=["unresolved", "detected_unconfirmed", "approved", "human_corrected"],
                ),
            },
            key="tg_ref_map_editor",
        )
        if st.button("Save Reference Mappings & Re-render Drafts (0 LLM Calls)", key="tg_save_refs_btn"):
            res = apply_reference_mapping_updates(session, edited_df.to_dict(orient="records"))
            msg = f"Updated mappings. Re-rendered {len(res['rerendered_target_ids'])} draft(s)."
            if res["approved_flagged_for_renewed_review"]:
                msg += f" Flagged approved target(s) for renewed review: {res['approved_flagged_for_renewed_review']}."
            st.success(msg)
            st.rerun()

    # Model & Prompt Configuration
    with st.container(border=True):
        st.markdown("#### Model, Modality & Prompt Configuration")
        c1, c2, c3, c4 = st.columns(4)
        prov_opts = ["openrouter", "openai"]
        def_prov = env_llm.provider.lower() if env_llm.provider.lower() in prov_opts else "openrouter"
        shared_prov = c1.selectbox("Shared LLM Provider", prov_opts, index=prov_opts.index(def_prov), key="tg_prov")
        shared_model = c2.text_input("Shared LLM Model", value=env_llm.model or "nvidia/nemotron-3.5-super-vl:free", key="tg_model")
        effort_opts = ["(none)"] + sorted(ALLOWED_REASONING_EFFORTS)
        def_eff = env_llm.reasoning_effort if env_llm.reasoning_effort in effort_opts else "(none)"
        effort_pick = c3.selectbox("Reasoning Effort", effort_opts, index=effort_opts.index(def_eff), key="tg_effort")
        modality_mode = c4.selectbox(
            "Branch B Modality",
            ["combined_text_and_image", "text_only", "image_only"],
            index=0,
            key="tg_modality",
        )

        m1, m2, m3, m4 = st.columns(4)
        hist_pver = m1.text_input("Branch A Prompt Version", value="v1", key="tg_hpver")
        csa_pver = m2.text_input("Branch B Prompt Version", value="v1", key="tg_cpver")
        synth_pver = m3.text_input("Synthesis Prompt Version", value="v1", key="tg_spver")
        raw_intake_docs = (session.intake_bundle or {}).get("source_documents") or []
        has_sr_doc = any(str(d.get("document_type") or "").strip().lower() == "search_report" for d in raw_intake_docs)
        include_sr = m4.checkbox(
            "Include Araştırma Raporu in Branch B",
            value=bool(has_sr_doc),
            key=f"tg_inc_sr_{session.session_id}",
        )

        with st.expander("Optional Per-Branch Model Overrides & Custom Prompts", expanded=False):
            oc1, oc2, oc3 = st.columns(3)
            h_mod_ov = oc1.text_input("Branch A Model Override (blank=shared)", value="", key="tg_hmod_ov").strip()
            c_mod_ov = oc2.text_input("Branch B Model Override (blank=shared)", value="", key="tg_cmod_ov").strip()
            s_mod_ov = oc3.text_input("Synthesis Model Override (blank=shared)", value="", key="tg_smod_ov").strip()
            h_custom = st.text_area("Branch A Custom Prompt (when version != v1)", value="", height=100, key="tg_hcustom")
            c_custom = st.text_area("Branch B Custom Prompt (when version != v1)", value="", height=100, key="tg_ccustom")
            s_custom = st.text_area("Synthesis Custom Prompt (when version != v1)", value="", height=100, key="tg_scustom")

        with st.expander("Prompt Studio Registry (Frozen Runtime Prompts)", expanded=False):
            reg = list_all_registered_prompts()
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Prompt": r["name"],
                            "Version": r["version"],
                            "Source": r["source"],
                            "Frozen": r["frozen"],
                            "SHA-256 (short)": r["sha256"][:16],
                        }
                        for r in reg
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
            pick_p = st.selectbox("Inspect Frozen Prompt", [f"{r['name']}:{r['version']}" for r in reg], key="tg_ps_pick")
            chosen_p = next((r for r in reg if f"{r['name']}:{r['version']}" == pick_p), None)
            if chosen_p:
                st.code(chosen_p["system_prompt"], language="markdown")

    eff_effort = None if effort_pick == "(none)" else effort_pick
    h_cfg = HistoricalGeneralDefinitionConfig(
        provider=shared_prov,
        model=h_mod_ov or shared_model.strip(),
        prompt_version=hist_pver.strip() or "v1",
        custom_prompt_text=h_custom if hist_pver.strip() != "v1" else None,
        reasoning_effort=eff_effort,
    )
    c_cfg = CaseSpecificAdaptationConfig(
        provider=shared_prov,
        model=c_mod_ov or shared_model.strip(),
        prompt_version=csa_pver.strip() or "v1",
        custom_prompt_text=c_custom if csa_pver.strip() != "v1" else None,
        reasoning_effort=eff_effort,
    )
    s_cfg = TanimGenerationConfig(
        provider=shared_prov,
        model=s_mod_ov or shared_model.strip(),
        prompt_version=synth_pver.strip() or "v1",
        custom_prompt_text=s_custom if synth_pver.strip() != "v1" else None,
        reasoning_effort=eff_effort,
    )

    # Target selection & explicit action controls
    chosen_tid = st.selectbox(
        "Select Target Approved Unsur",
        options=all_target_ids,
        format_func=lambda tid: f"{tid} — {ref_by_id[tid].target_element_name} ({status_map[tid]['reference_display']})",
        key="tg_target_tid",
    )
    if not status_map[chosen_tid]["history_ready"]:
        st.info(
            f"Prerequisite notice: `{chosen_tid}` has no selected historical Tanımlar yet (Stage 9). "
            "Branch A will return `insufficient_evidence` without fabricating historical content."
        )

    auth_cb = st.checkbox(
        "Authorize transmitting permitted inputs for the selected action to the configured LLM API",
        value=False,
        key="tg_auth_cb",
    )
    force_cb = st.checkbox("Force Recompute Selected Stage (bypass cache)", value=False, key="tg_force_cb")

    ac1, ac2, ac3, ac4, ac5, ac6 = st.columns(6)
    btn_a = ac1.button("Generate General Def (A)", width="stretch", key="tg_btn_a")
    btn_b = ac2.button("Generate Case-Specific (B)", width="stretch", key="tg_btn_b")
    btn_s = ac3.button("Generate Final Tanım", width="stretch", key="tg_btn_s")
    btn_missing = ac4.button("Run Missing Stages", type="primary", width="stretch", key="tg_btn_missing")
    btn_load = ac5.button("Load Saved Result", width="stretch", key="tg_btn_load")

    export_payload = {
        "session_id": session.session_id,
        "target_element_id": chosen_tid,
        "general_definition": session.historical_general_definitions_by_id.get(chosen_tid),
        "case_specific_adaptation": session.case_specific_adaptations_by_id.get(chosen_tid),
        "generated_tanim": session.generated_tanims_by_id.get(chosen_tid),
        "approved_tanim": session.approved_tanims_by_id.get(chosen_tid),
        "reviews": session.tanim_review_decisions_by_id.get(chosen_tid, []),
    }
    ac6.download_button(
        "Export Result JSON",
        data=json.dumps(export_payload, ensure_ascii=False, indent=2),
        file_name=f"tanim_{session.source_patent_code or session.session_id}_{chosen_tid}.json",
        width="stretch",
        key="tg_btn_export",
    )

    if btn_load:
        session.historical_general_definitions_by_id.update(load_session_historical_general_defs(session.session_id))
        session.case_specific_adaptations_by_id.update(load_session_case_specific_adaptations(session.session_id))
        session.generated_tanims_by_id.update(load_session_generated_tanims(session.session_id))
        decs, apps = load_tanim_reviews_and_approvals(session.session_id)
        session.tanim_review_decisions_by_id.update(decs)
        session.approved_tanims_by_id.update(apps)
        st.success("Loaded saved Phase 4.3 artifacts from disk (0 LLM calls).")
        st.rerun()

    err_state_key = f"tg_last_errors_{session.session_id}_{chosen_tid}"
    if btn_a or btn_b or btn_s or btn_missing:
        if not auth_cb:
            st.error("Check the authorization box before executing live LLM generation.")
        else:
            recorder = session.get_recorder()
            with st.status(f"Executing Tanım Generation stage for `{chosen_tid}`...", expanded=True) as box:
                on_ev, ev_list = make_live_agent_notifier(box)
                try:
                    stage_errors: dict[str, str] = {}
                    if btn_a:
                        run_historical_general_definition_for_target(
                            session, chosen_tid, config=h_cfg, cache=cache, recorder=recorder,
                            force_recompute=force_cb, on_agent_event=on_ev,
                        )
                    elif btn_b:
                        run_case_specific_adaptation_for_target(
                            session, chosen_tid, config=c_cfg, cache=cache, recorder=recorder,
                            extraction_modality_mode=modality_mode, include_search_report=include_sr,
                            force_recompute=force_cb, on_agent_event=on_ev,
                        )
                    elif btn_s:
                        run_final_tanim_synthesis_for_target(
                            session, chosen_tid, config=s_cfg, cache=cache, recorder=recorder,
                            force_recompute=force_cb, on_agent_event=on_ev,
                        )
                    else:
                        missing_res = run_missing_tanim_stages_for_target(
                            session, chosen_tid,
                            historical_config=h_cfg, case_specific_config=c_cfg, synthesis_config=s_cfg,
                            cache=cache, recorder=recorder,
                            extraction_modality_mode=modality_mode, include_search_report=include_sr,
                            on_agent_event=on_ev,
                        )
                        stage_errors = dict(missing_res.get("errors") or {})
                    st.session_state[err_state_key] = stage_errors
                    session.sync_recorder(recorder)
                    if stage_errors:
                        box.update(
                            label=f"Completed with errors for `{chosen_tid}` ({', '.join(stage_errors.keys())}).",
                            state="error",
                            expanded=True,
                        )
                        for st_name, st_err in stage_errors.items():
                            st.error(f"**{st_name}** failed: {st_err}")
                    else:
                        box.update(label=f"Completed for `{chosen_tid}`.", state="complete", expanded=False)
                        queue_final_agent_toast(ev_list)
                    st.rerun()
                except Exception as exc:
                    session.sync_recorder(recorder)
                    st.session_state[err_state_key] = {"stage": f"{type(exc).__name__}: {exc}"}
                    box.update(label=f"Failed: {type(exc).__name__}", state="error", expanded=True)
                    st.error(f"{type(exc).__name__}: {exc}")

    persisted_errors = st.session_state.get(err_state_key) or {}
    if persisted_errors:
        for st_name, st_err in persisted_errors.items():
            st.error(f"**Last run error (`{st_name}`):** {st_err}")

    # ------------------------------------------------------------------
    # Three Visually Distinct Workspace Sections for Selected Target
    # ------------------------------------------------------------------
    st.divider()
    gd = session.historical_general_definitions_by_id.get(chosen_tid)
    csa = session.case_specific_adaptations_by_id.get(chosen_tid)
    gen = session.generated_tanims_by_id.get(chosen_tid)
    app = session.approved_tanims_by_id.get(chosen_tid)

    sec_a, sec_b, sec_c = st.tabs(
        [
            "Section A — General Definition (Historical RAG)",
            "Section B — Case-Specific Adaptation (Invention Text + Images)",
            "Section C — Final Tanım & Human Review",
        ]
    )

    with sec_a:
        st.markdown(
            '<div style="padding:0.5rem 0.75rem;border-left:4px solid #3b82f6;background:rgba(37,99,235,0.14);border-radius:4px;margin-bottom:0.5rem;">'
            '<strong>Dal A — Genel Geçer Tanım</strong> · Strictly derived from historical Tanım selections (NO BBF text or images).'
            '</div>',
            unsafe_allow_html=True,
        )
        sels = session.selected_historical_definitions_by_id.get(chosen_tid, [])
        st.markdown(f"**Selected Historical Tanımlar ({len(sels)})**")
        if sels:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Def ID": s.get("historical_definition_id"),
                            "Patent": s.get("historical_patent_code"),
                            "Historical Element": s.get("historical_element_name"),
                            "Definition": s.get("definition_text"),
                        }
                        for s in sels
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
        if not gd:
            st.info("Branch A has not been executed yet for this target.")
        else:
            st.markdown(f"**Status:** `{gd.get('execution_status')}` · **Sufficiency:** `{gd.get('evidence_sufficiency')}` · **Cache Hit:** `{gd.get('cache_hit')}`")
            st.info(f"**Candidate General Definition Phrase:** {gd.get('candidate_general_definition_phrase') or '—'}")
            st.markdown(f"**General Technical Identity:** {gd.get('general_technical_identity') or '—'}")
            st.markdown("**General Functions & Structural Patterns**")
            st.dataframe(pd.DataFrame((gd.get("general_functions") or []) + (gd.get("general_structural_patterns") or [])), hide_index=True, width="stretch")
            st.markdown("**Technical Terminology**")
            st.dataframe(pd.DataFrame(gd.get("technical_terminology") or []), hide_index=True, width="stretch")
            st.markdown("**Applicability Conditions & Limitations**")
            st.write(gd.get("applicability_conditions_and_limitations") or [])
            with st.expander("Non-Generalizable Details, Provenance & Validation", expanded=False):
                st.json(
                    {
                        "non_generalizable_historical_details": gd.get("non_generalizable_historical_details"),
                        "historical_source_refs": gd.get("historical_source_refs"),
                        "validation_report": gd.get("validation_report"),
                        "execution_metadata": gd.get("execution_metadata"),
                    },
                    expanded=False,
                )

    with sec_b:
        st.markdown(
            '<div style="padding:0.5rem 0.75rem;border-left:4px solid #10b981;background:rgba(5,150,105,0.14);border-radius:4px;margin-bottom:0.5rem;">'
            '<strong>Dal B — Buluşa Özgü Uyarlama</strong> · Derived from permitted invention documents &amp; drawings (NO historical Tanımlar).'
            '</div>',
            unsafe_allow_html=True,
        )
        raw_docs = (session.intake_bundle or {}).get("source_documents") or []
        permitted_docs = [
            doc for doc in raw_docs
            if include_sr or str(doc.get("document_type") or "").strip().lower() != "search_report"
        ]
        imgs = [img for doc in permitted_docs for img in (doc.get("images") or [])]
        if imgs:
            with st.expander(f"Permitted Source Images ({len(imgs)})", expanded=False):
                cols = st.columns(min(3, len(imgs)))
                for idx, img in enumerate(imgs[:6]):
                    p = Path(str(img.get("local_path") or ""))
                    if p.is_file():
                        cols[idx % len(cols)].image(str(p), caption=f"{img.get('image_id')} ({img.get('source_location')})")
        if not csa:
            st.info("Branch B has not been executed yet for this target.")
        else:
            st.markdown(
                f"**Status:** `{csa.get('execution_status')}` · **Sufficiency:** `{csa.get('evidence_sufficiency')}` · "
                f"**Modality Executed:** `{csa.get('actual_modality_executed')}` · **Images Sent:** `{len(csa.get('images_sent_to_llm') or [])}`"
            )
            if csa.get("execution_status") == "failed" or csa.get("error_message"):
                st.error(f"**Branch B error:** {csa.get('error_message') or 'Execution failed.'}")
            if csa.get("multimodal_limitation_note"):
                st.warning(csa["multimodal_limitation_note"])
            st.success(f"**Case-Specific Adaptation Phrase:** {csa.get('case_specific_adaptation_phrase') or '—'}")
            st.markdown("**Extracted Characteristics**")
            st.dataframe(pd.DataFrame(csa.get("characteristics") or []), hide_index=True, width="stretch")
            st.markdown("**Extracted Unsur Relationships**")
            st.dataframe(pd.DataFrame(csa.get("relationships") or []), hide_index=True, width="stretch")
            st.markdown("**Textual & Visual Evidence References**")
            st.dataframe(pd.DataFrame(csa.get("source_evidence_refs") or []), hide_index=True, width="stretch")
            st.markdown("**Limitations, Conflicts & Uncertainties**")
            st.dataframe(pd.DataFrame(csa.get("limitations_and_uncertainties") or []), hide_index=True, width="stretch")
            with st.expander("Detected Drawing Labels (informational only), Validation & Metadata", expanded=False):
                st.json(
                    {
                        "detected_drawing_labels": csa.get("detected_drawing_labels"),
                        "validation_report": csa.get("validation_report"),
                        "execution_metadata": csa.get("execution_metadata"),
                    },
                    expanded=False,
                )

    with sec_c:
        if not gen:
            st.info("Final Tanım has not been synthesized yet for this target.")
        else:
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown(
                    '<div style="padding:0.5rem 0.75rem;border-left:4px solid #3b82f6;background:rgba(37,99,235,0.14);border-radius:4px;">'
                    f'<strong>General Definition (Branch A)</strong><br>{(gen.get("general_definition") or {}).get("candidate_general_definition_phrase") or "—"}'
                    '</div>',
                    unsafe_allow_html=True,
                )
            with c_right:
                st.markdown(
                    '<div style="padding:0.5rem 0.75rem;border-left:4px solid #10b981;background:rgba(5,150,105,0.14);border-radius:4px;">'
                    f'<strong>Case-Specific Adaptation (Branch B)</strong><br>{(gen.get("case_specific_adaptation") or {}).get("case_specific_adaptation_phrase") or "—"}'
                    '</div>',
                    unsafe_allow_html=True,
                )

            st.markdown("#### Final Synthesized Tanım")
            st.markdown(
                '<div style="padding:0.75rem;border-left:4px solid #f59e0b;background:rgba(217,119,6,0.16);border-radius:4px;font-size:1.05rem;">'
                f'{gen.get("generated_tanim") or "(empty)"}'
                '</div>',
                unsafe_allow_html=True,
            )
            st.caption(f"Template with stable IDs: `{gen.get('synthesized_tanim_with_element_ids')}`")
            if gen.get("has_unresolved_references"):
                st.warning(f"Unresolved reference placeholder(s) remain: `{gen.get('unresolved_element_ids')}` — resolve in the mapping editor before final export.")
            st.markdown(f"**Validation Status:** `{gen.get('validation_status')}` · **Human Review:** `{gen.get('human_review_status')}`")
            with st.expander("Deterministic Validation Report & Synthesis Tracking", expanded=False):
                st.json(
                    {
                        "validation_report": gen.get("validation_report"),
                        "used_general_definition_points": gen.get("used_general_definition_points"),
                        "omitted_or_qualified_general_points": gen.get("omitted_or_qualified_general_points"),
                        "used_case_specific_points": gen.get("used_case_specific_points"),
                        "used_relationship_ids": gen.get("used_relationship_ids"),
                        "execution_metadata": gen.get("execution_metadata"),
                    },
                    expanded=False,
                )

            # Human Review & Approval (preserves original LLM output separately!)
            st.divider()
            st.markdown("#### Human Review & Approval")
            if app and app.get("needs_renewed_review"):
                st.warning(f"Approved Tanım requires renewed review: {app.get('renewed_review_reason')}")
            elif app:
                st.success(f"Approved Tanım (edited=`{app.get('was_human_edited')}`): {app.get('final_approved_tanim')}")

            edited_text = st.text_area(
                "Editable Final Tanım Text",
                value=gen.get("generated_tanim") or "",
                height=100,
                key=f"tg_edit_{chosen_tid}_{gen.get('tanim_run_id')}",
            )
            rev_notes = st.text_input("Review / Revision Feedback", value="", key=f"tg_fb_{chosen_tid}")
            rev_role = st.selectbox("Reviewer Role", ["developer", "domain_expert"], key=f"tg_role_{chosen_tid}")
            rc1, rc2, rc3, rc4 = st.columns(4)
            if rc1.button("✅ Approve", key=f"tg_app_{chosen_tid}", width="stretch"):
                apply_tanim_human_review(session, target_element_id=chosen_tid, action="approve", feedback=rev_notes, reviewer_role=rev_role)
                st.success("Approved original generated Tanım.")
                st.rerun()
            if rc2.button("✏️ Edit & Approve", key=f"tg_edapp_{chosen_tid}", width="stretch"):
                try:
                    apply_tanim_human_review(session, target_element_id=chosen_tid, action="edit_and_approve", edited_tanim_text=edited_text, feedback=rev_notes, reviewer_role=rev_role)
                    st.success("Saved human-edited approved Tanım (original LLM output preserved separately).")
                    st.rerun()
                except ValueError as err:
                    st.error(str(err))
            if rc3.button("🔄 Request Revision", key=f"tg_rev_{chosen_tid}", width="stretch"):
                apply_tanim_human_review(session, target_element_id=chosen_tid, action="revise", feedback=rev_notes, reviewer_role=rev_role)
                st.info("Revision requested; feedback saved.")
                st.rerun()
            if rc4.button("❌ Reject", key=f"tg_rej_{chosen_tid}", width="stretch"):
                apply_tanim_human_review(session, target_element_id=chosen_tid, action="reject", feedback=rev_notes, reviewer_role=rev_role)
                st.warning("Rejected generated Tanım.")
                st.rerun()

            # Mode B post-generation read-only comparison
            if session.entry_mode == "completed_case" and session.source_patent_code:
                with st.expander("Mode B Read-Only Expert Tanım Comparison (Post-Generation ONLY)", expanded=False):
                    st.caption("Never fed into runtime prompts. Differing wording does NOT automatically imply technical incorrectness.")
                    exp_rows = load_read_only_expert_tanim_for_comparison(
                        session.source_patent_code,
                        target_element_name=ref_by_id[chosen_tid].target_element_name,
                    )
                    if exp_rows:
                        st.dataframe(pd.DataFrame(exp_rows), hide_index=True, width="stretch")
                    else:
                        st.info("No matching expert Tanım rows found in consolidated workbook.")
