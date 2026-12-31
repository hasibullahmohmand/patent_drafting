"""Benchmark Lab — Phase 3.5 Contextual Representation Runner, Offline Results & Blinded Review."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from apps.developer_workbench.components.metric_help import metric_tooltip_text, render_metric_popover
from apps.developer_workbench.services.evaluation_service import (
    discover_offline_benchmarks,
    export_annotations_csv,
    prepare_blinded_review_items,
    save_developer_review_annotation,
)
from packages.evaluation.contextual_benchmark import (
    ELEMENT_CANDIDATE_REPRESENTATIONS,
    PATENT_CANDIDATE_REPRESENTATIONS,
    Phase35ExperimentConfig,
    estimate_phase35_workload,
    run_phase35_benchmark,
)
from packages.evaluation.knowledge_aggregation_benchmark import (
    REFERENCE_POLICIES,
    KnowledgeAggregationExperimentConfig,
    discover_ka_experiment_runs,
)
from packages.evaluation.tanim_generation_benchmark import (
    ARCHITECTURE_MODES,
    CASE_SPECIFIC_MODALITIES,
    HISTORICAL_SOURCE_MODES,
    TanimExperimentConfig,
    compare_saved_tanim_runs,
    discover_tanim_experiment_runs,
)
from packages.models.embeddings.factory import DEFAULT_PATENT_MODEL_KEYS
from packages.models.rerankers.config import load_reranker_config
from packages.models.rerankers.factory import create_reranker_provider
from packages.rag.retrieval import SemanticRetrievalService
from packages.rag.search.reranking import CrossEncoderRerankingService


def render_benchmark_lab_page() -> None:
    st.markdown("### ⚗️ Benchmark Lab — Phase 3.5 & Offline Evaluation")
    tab_batch, tab_interactive, tab_offline, tab_blind, tab_ka, tab_tanim, tab_unsur_eval = st.tabs(
        [
            "Phase 3.5 Batch Benchmark",
            "Interactive Single Query",
            "Offline Results (Phases 3.2–3.5)",
            "Blinded Relevance Review (0–3)",
            "Knowledge Aggregation Lab (Phase 4.1)",
            "Tanım Generation Lab (Phase 4.3)",
            "Unsur Evaluation Lab (Attempt A vs B)",
        ]
    )

    with tab_batch:
        st.caption(
            "Reuses `packages/evaluation/contextual_benchmark.py` and frozen Phase 3.2 queries / "
            "Phase 3.4 `qrels_v3.json`. Outputs save under `evaluations/retrieval/phase_3_5/<run_name>/` "
            "with atomic checkpoints and resume safety."
        )
        with st.container(border=True):
            c1, c2, c3 = st.columns(3)
            run_name = c1.text_input("Run Name", value="phase_3_5_stage1_semantic", key="p35_run_name")
            stage = c2.selectbox(
                "Recommended Stage",
                [
                    "semantic_representation_isolation",
                    "shortlisted_hybrid_rrf",
                    "shortlisted_bge_reranking",
                    "exhaustive",
                ],
                index=0,
                key="p35_stage",
            )
            task = c3.selectbox("Task", ["patent", "element", "both"], index=0, key="p35_task")

            c4, c5, c6 = st.columns(3)
            split = c4.selectbox("Patent Query Split", ["controlled", "ai_e2e", "both"], index=0, key="p35_split")
            models = c5.multiselect("Embedding Models", list(DEFAULT_PATENT_MODEL_KEYS), default=list(DEFAULT_PATENT_MODEL_KEYS), key="p35_models")
            top_k = c6.number_input("Top-K", min_value=10, max_value=100, value=50, step=10, key="p35_topk")

            if task in {"patent", "both"}:
                p1, p2 = st.columns(2)
                pat_qforms = p1.multiselect("Patent Query Formulations", ["all_elements", "title_all_elements"], default=["all_elements", "title_all_elements"], key="p35_pqf")
                pat_creps = p2.multiselect("Patent Candidate Reps", list(PATENT_CANDIDATE_REPRESENTATIONS), default=list(PATENT_CANDIDATE_REPRESENTATIONS), key="p35_pcr")
            else:
                pat_qforms, pat_creps = ["all_elements"], ["all_elements"]

            if task in {"element", "both"}:
                e1, e2, e3 = st.columns(3)
                elem_qforms = e1.multiselect("Element Semantic Query Formulations", ["element_name_only", "element_plus_all_elements"], default=["element_name_only"], key="p35_eqf")
                elem_creps = e2.multiselect("Element Candidate Reps", list(ELEMENT_CANDIDATE_REPRESENTATIONS), default=list(ELEMENT_CANDIDATE_REPRESENTATIONS), key="p35_ecr")
                elem_lex_strat = e3.selectbox("Element BM25 Strategy", ["target_only", "weighted_target_context"], index=0, key="p35_bm25_strat")
                if elem_lex_strat == "weighted_target_context":
                    bw1, bw2, bw3 = st.columns(3)
                    p35_tw = bw1.number_input("BM25 Target Weight (exp.)", min_value=0.1, max_value=5.0, value=1.0, step=0.1, key="p35_bm25_tw")
                    p35_cw = bw2.number_input("BM25 Context Weight (exp.)", min_value=0.0, max_value=2.0, value=0.25, step=0.05, key="p35_bm25_cw")
                    p35_req_t = bw3.checkbox("Require Target Match", value=True, key="p35_bm25_req_t")
                else:
                    p35_tw, p35_cw, p35_req_t = 1.0, 0.25, True
            else:
                elem_qforms, elem_creps = ["element_name_only"], ["name_only"]
                elem_lex_strat, p35_tw, p35_cw, p35_req_t = "target_only", 1.0, 0.25, True

            r1, r2, r3, r4 = st.columns(4)
            methods = r1.multiselect("Methods", ["semantic", "bm25", "hybrid_rrf"], default=["semantic"] if stage == "semantic_representation_isolation" else ["hybrid_rrf"], key="p35_methods")
            bge_en = r2.checkbox("Enable BGE Reranking", value=(stage == "shortlisted_bge_reranking"), key="p35_bge")
            bge_depth = r3.selectbox("BGE Depth", [10, 20, 30, 50], index=1, disabled=not bge_en, help=metric_tooltip_text("reranking_depth"), key="p35_bge_d")
            allow_exh = r4.checkbox("Allow Exhaustive Opt-In", value=False, disabled=(stage != "exhaustive"), key="p35_exh")

        try:
            cfg = Phase35ExperimentConfig(
                run_name=run_name.strip() or "phase_3_5_run",
                stage=stage,
                task=task,
                dataset_split=split,
                models=tuple(models) or DEFAULT_PATENT_MODEL_KEYS,
                patent_query_formulations=tuple(pat_qforms) or ("all_elements",),
                patent_candidate_representations=tuple(pat_creps) or ("all_elements",),
                element_query_formulations=tuple(elem_qforms) or ("element_name_only",),
                element_candidate_representations=tuple(elem_creps) or ("name_only",),
                lexical_element_strategy=elem_lex_strat,
                bm25_target_weight=float(p35_tw),
                bm25_context_weight=float(p35_cw),
                bm25_require_target_match=bool(p35_req_t),
                retrieval_methods=tuple(methods) or ("semantic",),
                top_k=int(top_k),
                enable_bge=bool(bge_en),
                bge_depth=int(bge_depth),
                allow_exhaustive=bool(allow_exh),
            )
            est = estimate_phase35_workload(cfg)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Experiments", f"{est['completed_experiments']} / {est['total_experiments']} done")
            m2.metric("Remaining", est["remaining_experiments"])
            m3.metric("Est. Embed Queries (max)", est["estimated_embedding_queries_max"], help=metric_tooltip_text("cache_reuse"))
            m4.metric("Est. BGE Pairs (max)", est["estimated_bge_pairs_max"])

            with st.expander("Preview Experiment Matrix", expanded=False):
                st.dataframe(pd.DataFrame(est["matrix"]), hide_index=True, width="stretch")

            auth_p35 = st.checkbox("Authorize remote Colab embedding/reranker calls for this Phase 3.5 run", value=False, key="p35_auth")
            if st.button("▶ Run / Resume Phase 3.5 Benchmark", type="primary", key="p35_run_btn"):
                if not auth_p35:
                    st.error("Check the remote authorization box first (pure BM25 runs require no remote service).")
                else:
                    prog = st.progress(0.0, text="Starting Phase 3.5 benchmark...")
                    status_box = st.empty()
                    sem_svc = SemanticRetrievalService(env_file=".env") if any(r["model_key"] for r in est["matrix"]) else None
                    rer_svc = None
                    if cfg.enable_bge or cfg.stage == "shortlisted_bge_reranking":
                        rcfg = load_reranker_config(env_file=".env", require_base_url=True)
                        rer_svc = CrossEncoderRerankingService(create_reranker_provider(rcfg), model_id=rcfg.model, max_length=cfg.bge_max_length)
                    try:
                        summary = run_phase35_benchmark(
                            cfg,
                            authorized_remote=True,
                            semantic_service=sem_svc,
                            reranker_service=rer_svc,
                            progress_callback=lambda i, n, msg: (prog.progress(i / max(1, n), text=msg), status_box.caption(msg)),
                        )
                        st.success(f"Phase 3.5 finished with status `{summary['status']}` (`{summary['completed_count']}/{summary['total_count']}`).")
                    except Exception as exc:
                        st.error(f"Benchmark halted (checkpoint preserved for resume): {type(exc).__name__}: {exc}")
        except ValueError as val_err:
            st.warning(str(val_err))

    with tab_interactive:
        st.info(
            "Use **Workflow Stages 6–9** to run manual single-patent or single-element experiments "
            "with full trace/prompt/SQL inspection. Manual interactive explorations are kept under "
            "`evaluations/developer_workbench/` and are **never labeled as completed scientific benchmarks**."
        )

    with tab_offline:
        data = discover_offline_benchmarks()
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Phase 3.2", "Available" if data["phase_3_2"]["exists"] else "Missing")
        mc2.metric("Phase 3.3", "Available" if data["phase_3_3"]["exists"] else "Missing")
        mc3.metric("Phase 3.4", "Available" if data["phase_3_4"]["exists"] else "Missing")
        mc4.metric("Phase 3.5 Runs", len(data["phase_3_5_runs"]))

        help_cols = st.columns(5)
        for col, key in zip(help_cols, ["precision_at_k", "pooled_recall", "ndcg", "mrr", "confidence_intervals"]):
            with col:
                render_metric_popover(key)

        p32_pq = data["phase_3_2"].get("patent_queries") or {}
        p32_eq = data["phase_3_2"].get("element_queries") or {}
        if p32_pq or p32_eq:
            st.markdown("#### Frozen Query Sets")
            st.caption(
                f"Patent controlled: `{len(p32_pq.get('controlled_queries') or [])}` · "
                f"Patent AI-E2E: `{len(p32_pq.get('end_to_end_ai_queries') or [])}` · "
                f"Element queries: `{len(p32_eq.get('queries') or [])}`"
            )

        p34_pat = data["phase_3_4"].get("patent_comparison") or {}
        p34_elem = data["phase_3_4"].get("element_comparison") or {}
        if p34_pat:
            with st.expander("Phase 3.4 Patent Comparison (`qrels_v3`)", expanded=True):
                st.json(p34_pat.get("summary") or p34_pat, expanded=False)
        if p34_elem:
            with st.expander("Phase 3.4 Element Comparison (`qrels_v3`)", expanded=False):
                st.json(p34_elem.get("summary") or p34_elem, expanded=False)

        charts = data["phase_3_4"].get("charts") or []
        if charts:
            with st.expander(f"Phase 3.4 Charts ({len(charts)} SVGs)", expanded=False):
                pick = st.selectbox("Select Chart", charts, key="p34_chart_pick")
                svg_content = Path(pick).read_text(encoding="utf-8", errors="replace")
                st.image(svg_content, caption=pick, width="stretch")

        if data["phase_3_5_runs"]:
            st.markdown("#### Saved Phase 3.5 Runs")
            st.dataframe(pd.DataFrame(data["phase_3_5_runs"]), hide_index=True, width="stretch")

    with tab_blind:
        st.markdown("#### Blinded Relevance Review (0–3 Rubric)")
        st.caption(
            "Retrieval method, ranks, proposed grades, and numeric scores are **strictly hidden** during annotation. "
            "Developer annotations are tagged `developer_provisional`, distinct from domain-expert-confirmed judgments."
        )
        csv_candidates = [
            "evaluations/retrieval/phase_3_4/cross_encoder_v1/patent_level/human_review.csv",
            "evaluations/retrieval/phase_3_4/cross_encoder_v1/element_level/human_review.csv",
            "evaluations/retrieval/phase_3_3/hybrid_baseline_v1/patent_level/human_review.csv",
            "evaluations/retrieval/phase_3_3/hybrid_baseline_v1/element_level/human_review.csv",
            "evaluations/retrieval/phase_3_2/semantic_baseline_v1/patent_level/human_review.csv",
            "evaluations/retrieval/phase_3_2/semantic_baseline_v1/element_level/human_review.csv",
        ]
        avail_csvs = [p for p in csv_candidates if Path(p).is_file()]
        if not avail_csvs:
            st.info("No `human_review.csv` files found under `evaluations/retrieval/`.")
        else:
            chosen_csv = st.selectbox("Review Sheet", avail_csvs, key="blind_csv_sel")
            role = st.selectbox("Reviewer Role", ["developer", "domain_expert"], index=0, key="blind_role")
            items = prepare_blinded_review_items(chosen_csv, limit=25, seed=42)
            if not items:
                st.success("No pending rows in this sheet.")
            else:
                idx = st.number_input("Item #", min_value=1, max_value=len(items), value=1, key="blind_idx") - 1
                item = items[idx]
                with st.container(border=True):
                    st.markdown(f"**Query (`{item['query_id']}`):** {item['query_text']}")
                    st.markdown(f"**Candidate (`{item['candidate_id']}`):** {item['candidate_name']}")
                    st.caption(item["candidate_technical_context"] or "No extra context provided.")
                    grade = st.radio(
                        "Relevance Grade (0 = Irrelevant, 1 = Weakly related, 2 = Relevant, 3 = Highly relevant)",
                        [0, 1, 2, 3],
                        horizontal=True,
                        key=f"blind_grade_{item['query_id']}_{item['candidate_id']}",
                    )
                    note = st.text_input("Notes (optional)", key=f"blind_note_{item['query_id']}_{item['candidate_id']}")
                    if st.button("Save Blinded Annotation", type="primary", key="blind_save_btn"):
                        ds_name = Path(chosen_csv).parent.parent.name + "_" + Path(chosen_csv).parent.name
                        saved = save_developer_review_annotation(
                            dataset_name=ds_name,
                            query_id=item["query_id"],
                            candidate_id=item["candidate_id"],
                            grade=int(grade),
                            notes=note,
                            reviewer_role=role,
                        )
                        st.success(f"Saved grade `{saved['relevance_grade']}` as `{saved['human_review_status']}`.")
                ds_name = Path(chosen_csv).parent.parent.name + "_" + Path(chosen_csv).parent.name
                csv_out = export_annotations_csv(ds_name)
                if csv_out:
                    st.download_button("Export Annotations CSV (UTF-8-SIG)", data=csv_out, file_name=f"{ds_name}_annotations.csv")

    with tab_ka:
        st.markdown("#### Knowledge Aggregation Experiment Lab (Phase 4.1)")
        st.caption(
            "Configure reproducible comparisons across models, prompt versions, and historical reference "
            "policies (`manual_selected`, `top_3`, `top_5`, `top_10`, `invention_only_control`). "
            "Engineering metrics ONLY — **NOT** technical correctness or Precision/Recall/F1."
        )
        with st.container(border=True):
            kc1, kc2, kc3 = st.columns(3)
            ka_run_name = kc1.text_input("Experiment Run Name", value="ka_exp_p0485_v1", key="ka_lab_run")
            ka_case_id = kc2.text_input("Case ID", value="P0485", key="ka_lab_case")
            ka_targets_raw = kc3.text_input("Target Element IDs (comma-separated)", value="E01,E02,E03", key="ka_lab_targets")

            kc4, kc5, kc6, kc7 = st.columns(4)
            ka_prov = kc4.selectbox("Provider", ["openrouter", "openai"], key="ka_lab_prov")
            ka_model = kc5.text_input("Model", value="nvidia/nemotron-3.5-super-vl:free", key="ka_lab_model")
            ka_pver = kc6.text_input("Prompt Version", value="v1", key="ka_lab_pver")
            ka_policy = kc7.selectbox("Reference Policy", list(REFERENCE_POLICIES), key="ka_lab_policy")

            kc8, kc9 = st.columns(2)
            ka_in_tok = kc8.number_input("Max Input Tokens", min_value=2000, max_value=200000, value=24000, step=2000, key="ka_lab_in")
            ka_out_tok = kc9.number_input("Max Output Tokens", min_value=512, max_value=32000, value=4096, step=512, key="ka_lab_out")

        tids = tuple(x.strip() for x in ka_targets_raw.split(",") if x.strip())
        if tids:
            try:
                exp_cfg = KnowledgeAggregationExperimentConfig(
                    run_name=ka_run_name.strip() or "ka_exp",
                    case_id=ka_case_id.strip() or "UNKNOWN",
                    target_element_ids=tids,
                    provider=ka_prov,
                    model=ka_model.strip(),
                    prompt_version=ka_pver.strip() or "v1",
                    reference_policy=ka_policy,
                    max_input_tokens=int(ka_in_tok),
                    max_output_tokens=int(ka_out_tok),
                )
                with st.expander("Preview Experiment Manifest (no automatic LLM run)", expanded=False):
                    st.json(exp_cfg.to_dict(), expanded=True)
            except ValueError as err:
                st.warning(str(err))

        ka_runs = discover_ka_experiment_runs()
        if ka_runs:
            st.markdown("#### Saved Knowledge Aggregation Experiment Runs")
            st.dataframe(pd.DataFrame(ka_runs), hide_index=True, width="stretch")
        else:
            st.info("No saved Knowledge Aggregation experiment runs yet under `evaluations/knowledge_aggregation/`.")

    with tab_tanim:
        st.markdown("#### Tanım Generation Experiment Lab (Phase 4.3)")
        st.caption(
            "Configure reproducible comparisons across modalities, historical source modes, architecture modes, "
            "models, and prompts. Engineering metrics ONLY — **NOT** Precision/Recall/F1 or technical accuracy. "
            "No benchmark executes automatically."
        )
        with st.container(border=True):
            tc1, tc2, tc3 = st.columns(3)
            tg_run = tc1.text_input("Experiment Run Name", value="tanim_exp_p0485_v1", key="tg_lab_run")
            tg_case = tc2.text_input("Test Case ID", value="P0485", key="tg_lab_case")
            tg_targets_raw = tc3.text_input("Target Element IDs (comma-separated)", value="E01,E02,E03", key="tg_lab_targets")

            tc4, tc5, tc6, tc7 = st.columns(4)
            tg_prov = tc4.selectbox("Provider", ["openrouter", "openai"], key="tg_lab_prov")
            tg_model = tc5.text_input("Model", value="nvidia/nemotron-3.5-super-vl:free", key="tg_lab_model")
            tg_modality = tc6.selectbox("Case-Specific Modality", list(CASE_SPECIFIC_MODALITIES), key="tg_lab_mod")
            tg_hist_mode = tc7.selectbox("Historical Source Mode", list(HISTORICAL_SOURCE_MODES), key="tg_lab_hmode")

            tc8, tc9, tc10, tc11 = st.columns(4)
            tg_arch = tc8.selectbox("Architecture Mode", list(ARCHITECTURE_MODES), key="tg_lab_arch")
            tg_hpv = tc9.text_input("Branch A Prompt", value="v1", key="tg_lab_hpv")
            tg_cpv = tc10.text_input("Branch B Prompt", value="v1", key="tg_lab_cpv")
            tg_spv = tc11.text_input("Synthesis Prompt", value="v1", key="tg_lab_spv")

        tg_tids = tuple(x.strip() for x in tg_targets_raw.split(",") if x.strip())
        if tg_tids:
            try:
                t_cfg = TanimExperimentConfig(
                    run_name=tg_run.strip() or "tanim_exp",
                    case_id=tg_case.strip() or "UNKNOWN",
                    target_element_ids=tg_tids,
                    provider=tg_prov,
                    model=tg_model.strip(),
                    historical_prompt_version=tg_hpv.strip() or "v1",
                    case_specific_prompt_version=tg_cpv.strip() or "v1",
                    synthesis_prompt_version=tg_spv.strip() or "v1",
                    case_specific_modality=tg_modality,
                    historical_source_mode=tg_hist_mode,
                    architecture_mode=tg_arch,
                )
                with st.expander("Preview Experiment Manifest (no automatic LLM run)", expanded=False):
                    st.json(t_cfg.to_dict(), expanded=True)
            except ValueError as err:
                st.warning(str(err))

        t_runs = discover_tanim_experiment_runs()
        if t_runs:
            st.markdown("#### Saved Tanım Generation Experiment Runs")
            st.dataframe(pd.DataFrame(t_runs), hide_index=True, width="stretch")
            if len(t_runs) >= 2:
                sc1, sc2 = st.columns(2)
                pa = sc1.selectbox("Run A", [r["path"] for r in t_runs], index=0, key="tg_cmp_a")
                pb = sc2.selectbox("Run B", [r["path"] for r in t_runs], index=1, key="tg_cmp_b")
                if st.button("Compare Saved Runs", key="tg_cmp_btn"):
                    st.json(compare_saved_tanim_runs(pa, pb), expanded=True)
        else:
            st.info("No saved Tanım Generation experiment runs yet under `evaluations/tanim_generation/`.")

    with tab_unsur_eval:
        from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
        from apps.developer_workbench.services.evaluation_store import (
            DEFAULT_SEMANTIC_EVALS_DIR,
            compare_extraction_attempts,
            list_extraction_attempts,
            load_extraction_attempt,
            run_and_cache_semantic_evaluation,
        )
        from packages.evaluation.semantic_evaluator import (
            SemanticEvaluationResult,
            aggregate_semantic_evaluations,
            load_ground_truth_reference,
        )

        st.markdown("#### Unsur Evaluation Lab (Attempt A vs B & Multi-Case Summary)")
        st.caption(
            "Controlled comparison between immutable extraction attempts using deterministic offline "
            "or cached semantic evaluations. Keeps Dev vs Held-out and Provisional vs Human-Confirmed strictly separate."
        )
        ue_patent = st.text_input("Patent Code", value="P0257", key="ue_lab_patent").strip().upper()
        ue_gt = st.selectbox("Ground Truth Version", ["GT-B", "GT-A"], index=0, key="ue_lab_gt")
        attempts = list_extraction_attempts(ue_patent) if ue_patent else []
        if len(attempts) < 2:
            st.info(
                f"Need at least 2 immutable extraction attempts for `{ue_patent or '—'}` "
                f"(found {len(attempts)}). Run or load attempts in Stage 3 first."
            )
        else:
            att_labels = {
                f"{a['attempt_id']} · {a.get('model') or '?'} · {a.get('prompt_version') or '?'} · {a.get('ai_count', 0)} elems": a["attempt_id"]
                for a in attempts
            }
            lbls = list(att_labels.keys())
            uc1, uc2 = st.columns(2)
            a_lbl = uc1.selectbox("Attempt A", lbls, index=0, key="ue_lab_a")
            b_lbl = uc2.selectbox("Attempt B", lbls, index=min(1, len(lbls) - 1), key="ue_lab_b")
            if st.button("Compare Attempt A vs B", type="primary", key="ue_lab_cmp_btn"):
                try:
                    att_a = load_extraction_attempt(att_labels[a_lbl], patent_code=ue_patent)
                    att_b = load_extraction_attempt(att_labels[b_lbl], patent_code=ue_patent)
                    gt_ref = load_ground_truth_reference(ue_patent, gt_version=ue_gt)
                    cache = WorkbenchCacheStore()
                    ev_a = run_and_cache_semantic_evaluation(
                        attempt_id=att_a.attempt_id,
                        gt_ref=gt_ref,
                        raw_extraction=att_a.raw_extraction,
                        source_documents=[],
                        evaluation_mode="deterministic_local",
                        cache=cache,
                    )
                    ev_b = run_and_cache_semantic_evaluation(
                        attempt_id=att_b.attempt_id,
                        gt_ref=gt_ref,
                        raw_extraction=att_b.raw_extraction,
                        source_documents=[],
                        evaluation_mode="deterministic_local",
                        cache=cache,
                    )
                    cmp_res = compare_extraction_attempts(att_a, ev_a, att_b, ev_b)
                    for w in cmp_res["comparability_warnings"]:
                        st.warning(w)
                    st.dataframe(pd.DataFrame(cmp_res["metric_comparison_rows"]), hide_index=True, width="stretch")
                    with st.expander("Element-Level Diff (Found Both / Only A / Only B / Missed)", expanded=False):
                        st.json(cmp_res["element_level_diff"])
                except Exception as exc:
                    st.error(f"Comparison failed: {type(exc).__name__}: {exc}")

        st.divider()
        st.markdown("##### Multi-Case Aggregation Preview (Saved Semantic Evaluations)")
        eval_files = sorted(Path(DEFAULT_SEMANTIC_EVALS_DIR).rglob("*.json")) if Path(DEFAULT_SEMANTIC_EVALS_DIR).is_dir() else []
        loaded_evals: list[SemanticEvaluationResult] = []
        for ef in eval_files:
            try:
                loaded_evals.append(SemanticEvaluationResult.model_validate_json(ef.read_text(encoding="utf-8")))
            except Exception:
                continue
        if loaded_evals:
            agg = aggregate_semantic_evaluations(loaded_evals)
            st.json(agg, expanded=False)
        else:
            st.caption("No saved semantic evaluations found yet under `evaluations/developer_workbench/semantic_evaluations/`.")
