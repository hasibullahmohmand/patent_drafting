"""Experiment History, Session Save/Replay & Side-by-Side Comparison."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from apps.developer_workbench.services.session_store import (
    compare_two_rankings,
    delete_saved_session,
    export_rankings_csv,
    list_saved_sessions,
    load_saved_session,
    save_session,
)
from apps.developer_workbench.state.session_state import WorkbenchSession


def render_history_page(session: WorkbenchSession) -> None:
    st.markdown("### 🗂️ Experiment History & Side-by-Side Comparison")

    with st.container(border=True):
        st.markdown("#### Save Current Session Snapshot")
        c1, c2 = st.columns([3, 1])
        label = c1.text_input(
            "Snapshot Label",
            value=f"{session.source_patent_code or 'new_inv'}_{(session.patent_retrieval_config or {}).get('retrieval_strategy') or 'wip'}",
            key="hist_save_label",
        )
        if c2.button("Save Session", type="primary", width="stretch", key="hist_save_btn"):
            path = save_session(session, label=label)
            st.success(f"Saved session snapshot to `{path}`.")
            st.rerun()

    saved = list_saved_sessions()
    if not saved:
        st.info("No saved sessions yet under `evaluations/developer_workbench/sessions/`.")
        return

    st.markdown("#### Saved Developer Sessions")
    st.dataframe(pd.DataFrame(saved)[["session_id", "label", "entry_mode", "source_patent_code", "retrieval_input_provenance", "prompt_version", "patent_model", "patent_strategy", "updated_at"]], hide_index=True, width="stretch")

    s_labels = [f"{s['label']} ({s['session_id']})" for s in saved]
    r1, r2, r3 = st.columns([2.5, 1, 1])
    pick_idx = r1.selectbox("Load / Manage Session", range(len(s_labels)), format_func=lambda i: s_labels[i], key="hist_pick")
    if r2.button("Replay in Workflow", width="stretch", key="hist_load_btn"):
        loaded = load_saved_session(saved[pick_idx]["path"])
        loaded.active_view = "workflow"
        st.session_state["wb_session"] = loaded
        st.rerun()
    if r3.button("Delete Snapshot", width="stretch", key="hist_del_btn"):
        delete_saved_session(saved[pick_idx]["session_id"])
        st.rerun()

    st.divider()
    st.markdown("#### Side-by-Side Comparison")
    if len(saved) < 2:
        st.caption("Save at least two sessions to compare candidate overlap, rank deltas, latency, and configurations.")
        return

    cc1, cc2, cc3 = st.columns([1.4, 1.4, 1.0])
    idx_a = cc1.selectbox("Session A", range(len(s_labels)), index=0, format_func=lambda i: s_labels[i], key="cmp_a")
    idx_b = cc2.selectbox("Session B", range(len(s_labels)), index=1, format_func=lambda i: s_labels[i], key="cmp_b")
    scope = cc3.selectbox("Ranking Scope", ["patent", "element"], index=0, key="cmp_scope")

    sa = load_saved_session(saved[idx_a]["path"])
    sb = load_saved_session(saved[idx_b]["path"])

    meta_cmp = [
        {"Field": "Entry Mode", "A": sa.entry_mode, "B": sb.entry_mode},
        {"Field": "Input Provenance", "A": sa.retrieval_input_provenance, "B": sb.retrieval_input_provenance},
        {"Field": "Prompt Version", "A": sa.extraction_config.get("prompt_version"), "B": sb.extraction_config.get("prompt_version")},
        {"Field": "Patent Model", "A": sa.patent_retrieval_config.get("model_key"), "B": sb.patent_retrieval_config.get("model_key")},
        {"Field": "Patent Rep", "A": sa.patent_retrieval_config.get("candidate_representation"), "B": sb.patent_retrieval_config.get("candidate_representation")},
        {"Field": "Patent Strategy", "A": sa.patent_retrieval_config.get("retrieval_strategy"), "B": sb.patent_retrieval_config.get("retrieval_strategy")},
        {"Field": "BGE Enabled", "A": sa.patent_retrieval_config.get("enable_reranker"), "B": sb.patent_retrieval_config.get("enable_reranker")},
        {"Field": "Patent Latency (s)", "A": ((sa.patent_retrieval_result or {}).get("latencies") or {}).get("total"), "B": ((sb.patent_retrieval_result or {}).get("latencies") or {}).get("total")},
    ]
    st.dataframe(pd.DataFrame(meta_cmp), hide_index=True, width="stretch")

    if scope == "patent":
        rk_a = (sa.patent_retrieval_result or {}).get("final_ranking") or []
        rk_b = (sb.patent_retrieval_result or {}).get("final_ranking") or []
    else:
        pa = sa.element_retrieval_results_by_id or ((sa.element_retrieval_result or {}).get("per_element") or {})
        pb = sb.element_retrieval_results_by_id or ((sb.element_retrieval_result or {}).get("per_element") or {})
        all_keys = sorted(set(pa) | set(pb))
        chosen_key = st.selectbox("Target Element ID", all_keys, key="cmp_elem_key") if all_keys else None
        rk_a = (pa.get(chosen_key) or {}).get("final_ranking") or [] if chosen_key else []
        rk_b = (pb.get(chosen_key) or {}).get("final_ranking") or [] if chosen_key else []

    if rk_a or rk_b:
        diff = compare_two_rankings(rk_a, rk_b, label_a="A", label_b="B")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Overlap Count", diff["overlap_count"])
        d2.metric("Jaccard Similarity", f"{diff['jaccard']:.4f}")
        d3.metric("Only in A", diff["only_a_count"])
        d4.metric("Only in B", diff["only_b_count"])
        st.dataframe(pd.DataFrame(diff["rows"]), hide_index=True, width="stretch")

        ex1, ex2 = st.columns(2)
        ex1.download_button(
            "Export Comparison CSV (UTF-8-SIG)",
            data=export_rankings_csv(diff["rows"]),
            file_name=f"compare_{sa.session_id}_vs_{sb.session_id}.csv",
            width="stretch",
        )
        ex2.download_button(
            "Export Comparison JSON",
            data=json.dumps(diff, ensure_ascii=False, indent=2),
            file_name=f"compare_{sa.session_id}_vs_{sb.session_id}.json",
            width="stretch",
        )
    else:
        st.caption(f"No {scope}-level retrieval rankings saved in the selected sessions yet.")
