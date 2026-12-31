"""Phase 5 — Evidence-Grounded Turkish Patent Claim Generation (İstemler) Workbench Page."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from apps.developer_workbench.services.claim_generation_service import (
    apply_session_claim_review,
    build_claim_input_from_session,
    load_read_only_ground_truth_claims_for_comparison,
    recover_claim_generation_artifacts,
    run_claim_generation_for_session,
)
from apps.developer_workbench.state.session_state import WorkbenchSession
from packages.agents.claims import ClaimGenerationConfig, export_final_istemler
from packages.domain.claims import ClaimGenerationResult
from packages.models.llms.base import create_chat_model, load_llm_config


def render_claim_generation_page(session: WorkbenchSession) -> None:
    st.markdown("### 📜 İstem Generation (Phase 5 — Turkish Patent Claims)")
    st.caption(
        "Transforms approved Unsurlar, Phase 4.5 finalized Tanımlar, technical relationships, "
        "and source evidence into a structured, validated, numbered Turkish `İSTEMLER` document."
    )

    if not session.invention_analysis or not session.approved_elements:
        st.warning("Complete **Document Intake (Stage 1)**, **Invention Analysis (Stage 2)**, and **Unsur Review (Stage 3)** first.")
        return

    recover_claim_generation_artifacts(session)
    env_llm = load_llm_config()

    # Execution Controls
    with st.expander("⚙️ Phase 5 Generation Controls", expanded=(session.claim_generation_result is None)):
        c1, c2, c3, c4 = st.columns(4)
        claim_style = c1.selectbox(
            "Drafting Style",
            options=["ile_karakterize_edilen", "olup_ozelligi"],
            index=0,
            key="p5_claim_style",
        )
        enable_sem_val = c2.checkbox("Enable Semantic Validation (LLM)", value=True, key="p5_sem_val")
        include_drafts = c3.checkbox(
            "Include Unapproved Draft Tanımlar",
            value=(len(session.approved_tanims_by_id) == 0 and len(session.generated_tanims_by_id) > 0),
            help="When enabled, uses Phase 4.5 generated drafts clearly marked as NOT expert-approved.",
            key="p5_inc_drafts",
        )
        authorize = c4.checkbox(
            f"Authorize LLM ({env_llm.provider}:{env_llm.model})",
            value=False,
            key="p5_auth_llm",
        )

        if st.button("▶ Run Phase 5 Claim Generation", type="primary", disabled=(not authorize), key="p5_run_btn"):
            cfg = ClaimGenerationConfig(
                provider=env_llm.provider,
                model=env_llm.model,
                claim_style=claim_style,  # type: ignore[arg-type]
                enable_semantic_validation=enable_sem_val,
                reasoning_effort=env_llm.reasoning_effort,
                temperature=env_llm.temperature,
                max_tokens=env_llm.max_tokens,
                timeout_seconds=env_llm.timeout_seconds,
                max_retries=env_llm.max_retries,
            )
            with st.spinner("Running Feature Analysis → Planning → DAG → Drafting → Validation..."):
                try:
                    run_claim_generation_for_session(
                        session,
                        config=cfg,
                        include_unapproved_drafts=include_drafts,
                        authorize_remote_calls=authorize,
                    )
                    st.success("Phase 5 Claim Generation completed (saved as draft pending expert review).")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Phase 5 failed (Phase 4.5 data untouched): {exc}")

    # Build 9 required inspection tabs
    tabs = st.tabs(
        [
            "1. Finalized Tanımlar",
            "2. Claim Features",
            "3. Claim Plan",
            "4. Dependency Graph",
            "5. Generated Claims",
            "6. Validation Results",
            "7. Expert Review",
            "8. Final İSTEMLER & Export",
            "9. Ground Truth Comparison",
        ]
    )

    # Tab 1: Finalized Tanımlar
    with tabs[0]:
        try:
            inp_preview = build_claim_input_from_session(
                session,
                include_unapproved_drafts=bool(st.session_state.get("p5_inc_drafts", False)),
            )
            st.caption(f"Invention ID: `{inp_preview.invention_id}` · Approved Elements: `{len(inp_preview.approved_elements)}` · Tanımlar Loaded: `{len(inp_preview.tanims)}` · Evidence Items: `{len(inp_preview.source_evidence)}`")
            if inp_preview.tanims:
                rows = [
                    {
                        "Element ID": t.element_id,
                        "Element Name": t.element_name,
                        "Ref": t.reference_number or "—",
                        "Approved?": "Yes" if t.is_human_approved else "Draft (NOT approved)",
                        "Validation": t.validation_status,
                        "Definition": t.definition_text,
                    }
                    for t in inp_preview.tanims
                ]
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            else:
                st.info("No Tanımlar available yet. Approve Tanımlar in Stage 11 or enable unapproved drafts above.")
        except Exception as exc:
            st.warning(str(exc))

    # Tab 2: Extracted Claim Features
    with tabs[1]:
        fa = session.claim_feature_analysis
        if not fa:
            st.info("Run Phase 5 to extract atomic claim features.")
        else:
            st.markdown(f"**Main Subject:** {fa.get('main_invention_subject_tr', '')}")
            feats = fa.get("features") or []
            if feats:
                f_rows = [
                    {
                        "ID": f.get("feature_id"),
                        "Classification": f.get("classification"),
                        "Essentiality": f.get("essentiality_assessment"),
                        "Distinguishing": f.get("distinguishing_assessment"),
                        "Alt Group": f.get("alternative_group_id") or "—",
                        "Elements": ", ".join(f.get("element_ids") or []),
                        "Evidence": ", ".join(f.get("evidence_ids") or []),
                        "Review?": "⚠️" if f.get("review_required") else "",
                        "Feature (TR)": f.get("feature_text_tr"),
                    }
                    for f in feats
                ]
                st.dataframe(pd.DataFrame(f_rows), hide_index=True, width="stretch")

    # Tab 3: Claim Plan
    with tabs[2]:
        plan = session.claim_plan
        if not plan:
            st.info("Run Phase 5 to view the structured Claim Plan.")
        else:
            if plan.get("multi_independent_flag"):
                st.warning(f"Planner flagged multi-independent structure: {plan.get('multi_independent_reason')}")
            p_rows = [
                {
                    "Temp ID": p.get("temp_claim_id"),
                    "Type": p.get("claim_type"),
                    "Parents": ", ".join(p.get("parent_claim_ids") or []) or "—",
                    "Dep Mode": p.get("dependency_mode") or "—",
                    "Alt Group": p.get("alternative_embodiment_group") or "—",
                    "Features": ", ".join(p.get("selected_feature_ids") or []),
                    "Subject": p.get("claim_subject"),
                    "Justification": p.get("technical_justification"),
                }
                for p in (plan.get("planned_claims") or [])
            ]
            st.dataframe(pd.DataFrame(p_rows), hide_index=True, width="stretch")

    # Tab 4: Claim Dependency Graph
    with tabs[3]:
        graph = session.claim_dependency_graph
        if not graph:
            st.info("Run Phase 5 to construct and inspect the Claim Dependency Graph (DAG).")
        else:
            g1, g2 = st.columns([2, 1])
            with g1:
                st.markdown("#### Visual DAG")
                dot = graph.get("graphviz_dot") or ""
                if dot:
                    st.graphviz_chart(dot, width="stretch")
                if graph.get("is_valid"):
                    st.success("DAG Validation: VALID (acyclic, coherent inheritance, stable numbering)")
                else:
                    st.error("DAG Validation: INVALID")
                    for err in graph.get("errors") or []:
                        st.error(f"[{err.get('code')}] {err.get('message')}")
            with g2:
                st.markdown("#### Adjacency & Numbering")
                st.json(
                    {
                        "id_to_number": graph.get("id_to_number"),
                        "adjacency_list": graph.get("adjacency_list"),
                        "alternative_groups": graph.get("alternative_groups"),
                    }
                )
            mermaid = graph.get("mermaid_diagram") or ""
            if mermaid:
                with st.expander("Mermaid Export"):
                    st.code(mermaid, language="mermaid")

    # Tab 5: Generated Claims
    with tabs[4]:
        res_raw = session.claim_generation_result
        if not res_raw:
            st.info("No generated claims yet.")
        else:
            st.caption(
                f"Lifecycle Status: **`{res_raw.get('review_status')}`** · "
                f"Validation: **`{res_raw.get('validation_status')}`** · "
                f"Style: `{res_raw.get('claim_style')}`"
            )
            for c in res_raw.get("claims") or []:
                badge = "🟢 BAĞIMSIZ" if c.get("claim_type") == "independent" else f"🔵 BAĞIMLI → {c.get('depends_on')}"
                with st.container(border=True):
                    st.markdown(f"**İstem {c.get('claim_number')}** ({c.get('temp_claim_id')}) · {badge} · Review: `{c.get('review_status')}`")
                    st.write(c.get("claim_text"))
                    st.caption(
                        f"Elements: `{c.get('element_ids')}` · Features: `{c.get('feature_ids')}` · Evidence: `{c.get('evidence_ids')}`"
                    )

    # Tab 6: Validation Results
    with tabs[5]:
        val = session.claim_validation_result
        if not val:
            st.info("No validation report available yet.")
        else:
            v1, v2, v3 = st.columns(3)
            v1.metric("Errors (Blocking)", len(val.get("errors") or []))
            v2.metric("Warnings (Review)", len(val.get("warnings") or []))
            v3.metric("Info", len(val.get("info") or []))
            st.caption(f"Deterministic Passed: `{val.get('deterministic_passed')}` · Semantic Passed: `{val.get('semantic_passed')}`")
            for err in val.get("errors") or []:
                st.error(f"[{err.get('source')}:{err.get('check_name')}] Claim {err.get('claim_number')}: {err.get('message')}")
            for warn in val.get("warnings") or []:
                st.warning(f"[{warn.get('source')}:{warn.get('check_name')}] Claim {warn.get('claim_number')}: {warn.get('message')}")
            for info_item in val.get("info") or []:
                st.info(f"[{info_item.get('source')}:{info_item.get('check_name')}] {info_item.get('message')}")

    # Tab 7: Expert Review
    with tabs[6]:
        res_raw = session.claim_generation_result
        if not res_raw:
            st.info("Generate claims before reviewing.")
        else:
            st.info("Unreviewed claims are **never** labeled `expert_approved`. Any edit or dependency change triggers automatic revalidation.")
            claims = res_raw.get("claims") or []
            if claims:
                claim_nums = [int(c["claim_number"]) for c in claims]
                sel_num = st.selectbox("Select Claim to Review", options=claim_nums, key="p5_rev_num")
                sel_claim = next(c for c in claims if int(c["claim_number"]) == sel_num)
                edited_text = st.text_area("Claim Text (edit if needed)", value=sel_claim["claim_text"], height=120, key=f"p5_edit_{sel_num}")
                dep_options = [n for n in claim_nums if n < sel_num]
                new_deps = st.multiselect(
                    "Dependencies (for modify_dependencies)",
                    options=dep_options,
                    default=[d for d in (sel_claim.get("depends_on") or []) if d in dep_options],
                    key=f"p5_deps_{sel_num}",
                )
                rev_feedback = st.text_input("Expert Note / Feedback", key=f"p5_fb_{sel_num}")

                b1, b2, b3, b4, b5 = st.columns(5)
                if b1.button("Accept Claim", key=f"p5_acc_{sel_num}"):
                    apply_session_claim_review(session, action="accept", claim_number=sel_num, feedback=rev_feedback or None)
                    st.rerun()
                if b2.button("Save Edit & Revalidate", key=f"p5_save_{sel_num}"):
                    apply_session_claim_review(session, action="edit", claim_number=sel_num, edited_claim_text=edited_text, feedback=rev_feedback or None)
                    st.rerun()
                if b3.button("Update Deps & Revalidate", key=f"p5_udep_{sel_num}"):
                    apply_session_claim_review(session, action="modify_dependencies", claim_number=sel_num, updated_depends_on=new_deps, feedback=rev_feedback or None)
                    st.rerun()
                if b4.button("Reject Claim", key=f"p5_rej_{sel_num}"):
                    apply_session_claim_review(session, action="reject", claim_number=sel_num, feedback=rev_feedback or None)
                    st.rerun()
                if b5.button("Regenerate (LLM)", disabled=(not st.session_state.get("p5_auth_llm", False)), key=f"p5_reg_{sel_num}"):
                    llm = create_chat_model(env_llm)
                    cfg = ClaimGenerationConfig(**{k: v for k, v in (session.claim_generation_config or {}).items() if k in ClaimGenerationConfig.__dataclass_fields__})
                    apply_session_claim_review(session, action="regenerate", claim_number=sel_num, feedback=rev_feedback or None, llm=llm, config=cfg)
                    st.rerun()

                st.divider()
                if st.button("✅ Approve Complete Claim Set (Expert Final)", type="primary", key="p5_approve_all"):
                    updated = apply_session_claim_review(session, action="approve_all", reviewer_role="domain_expert")
                    if updated.review_status == "expert_approved":
                        st.success("Claim set marked as `expert_approved`!")
                    else:
                        st.error("Cannot approve claim set while blocking validation errors remain.")
                    st.rerun()

    # Tab 8: Final İSTEMLER & Export
    with tabs[7]:
        res_raw = session.claim_generation_result
        if not res_raw:
            st.info("No İSTEMLER document generated yet.")
        else:
            parsed_res = ClaimGenerationResult.model_validate(res_raw)
            exports = export_final_istemler(parsed_res)
            st.text_area("Final İSTEMLER Preview", value=exports["txt"], height=360, disabled=True, key="p5_preview_txt")
            d1, d2, d3 = st.columns(3)
            d1.download_button("Download .TXT", data=exports["txt"], file_name=f"{parsed_res.invention_id}_istemler.txt", mime="text/plain")
            d2.download_button("Download .MD", data=exports["md"], file_name=f"{parsed_res.invention_id}_istemler.md", mime="text/markdown")
            d3.download_button("Download .JSON", data=exports["json"], file_name=f"{parsed_res.invention_id}_istemler.json", mime="application/json")

    # Tab 9: Ground Truth Comparison (Mode B + post-generation ONLY)
    with tabs[8]:
        if session.entry_mode != "completed_case":
            st.info("Ground Truth Comparison is available **only** in Mode B (completed evaluation case).")
        elif not session.claim_generation_result:
            st.info("Ground Truth Comparison is locked until Phase 5 generation completes (anti-leakage guard).")
        else:
            gt = load_read_only_ground_truth_claims_for_comparison(session)
            if not gt:
                st.info("No ground truth claims available for this case.")
            elif gt.get("error"):
                st.warning(f"Could not load ground truth claims: {gt['error']}")
            else:
                st.warning("Read-only post-generation evaluation comparison. Ground truth was NEVER provided to the generator.")
                from packages.evaluation.claim_evaluation import evaluate_claim_set
                from packages.evaluation.claim_ground_truth import PatentGroundTruthClaims

                gt_obj = PatentGroundTruthClaims.model_validate(gt)
                gen_obj = ClaimGenerationResult.model_validate(session.claim_generation_result)
                eval_res = evaluate_claim_set(gen_obj, gt_obj)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Gen / GT Claims", f"{eval_res.structure.generated_claim_count} / {eval_res.structure.ground_truth_claim_count}")
                c2.metric("Valid Dep %", f"{eval_res.structure.valid_dependency_pct:.1f}%")
                c3.metric("Feature F1", f"{eval_res.technical_content.technical_feature_f1:.3f}")
                c4.metric("ROUGE-L F1", f"{eval_res.text_similarity.mean_rouge_l_f1:.3f}")
                with st.expander("Full Evaluation JSON"):
                    st.code(json.dumps(eval_res.model_dump(), ensure_ascii=False, indent=2), language="json")
