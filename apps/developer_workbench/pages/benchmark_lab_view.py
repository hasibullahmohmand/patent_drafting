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
from packages.models.embeddings.factory import DEFAULT_PATENT_MODEL_KEYS
from packages.models.rerankers.config import load_reranker_config
from packages.models.rerankers.factory import create_reranker_provider
from packages.rag.retrieval import SemanticRetrievalService
from packages.rag.search.reranking import CrossEncoderRerankingService


def render_benchmark_lab_page() -> None:
    st.markdown("### ⚗️ Benchmark Lab — Phase 3.5 & Offline Evaluation")
    tab_batch, tab_interactive, tab_offline, tab_blind = st.tabs(
        [
            "Phase 3.5 Batch Benchmark",
            "Interactive Single Query",
            "Offline Results (Phases 3.2–3.5)",
            "Blinded Relevance Review (0–3)",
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
                e1, e2 = st.columns(2)
                elem_qforms = e1.multiselect("Element Query Formulations", ["element_name_only", "element_plus_all_elements"], default=["element_name_only"], key="p35_eqf")
                elem_creps = e2.multiselect("Element Candidate Reps", list(ELEMENT_CANDIDATE_REPRESENTATIONS), default=list(ELEMENT_CANDIDATE_REPRESENTATIONS), key="p35_ecr")
            else:
                elem_qforms, elem_creps = ["element_name_only"], ["name_only"]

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
