"""Home dashboard with Mode A (New Invention), Mode B (Completed Cases) & global tools."""

from __future__ import annotations

import streamlit as st

from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.registry_service import load_cached_system_status
from apps.developer_workbench.services.session_store import list_saved_sessions, load_saved_session
from apps.developer_workbench.state.session_state import WorkbenchSession


def render_home_page(session: WorkbenchSession) -> None:
    st.markdown("### Select Entry Mode")
    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        with st.container(border=True):
            st.markdown("#### 🆕 Mode A — New Patent")
            st.caption("NO expert ground truth · Confidential local intake")
            st.write(
                "Start a new patent drafting session by manually uploading original BBF files, "
                "Araştırma Raporu, PDF/DOCX documents, and technical drawings. "
                "No completed Tanım is required."
            )
            st.markdown(
                "- Original inputs clearly separated from generated outputs\n"
                "- Scanned PDF limitations flagged explicitly (no hidden OCR)\n"
                "- Files remain local unless you explicitly click an inference button"
            )
            if st.button("Start New Patent Session", type="primary", width="stretch", key="home_mode_a"):
                fresh = WorkbenchSession(entry_mode="new_invention", active_view="workflow", active_stage=1)
                st.session_state["wb_session"] = fresh
                st.rerun()

    with col_b:
        with st.container(border=True):
            st.markdown("#### 🧪 Mode B — Test Mode")
            st.caption("WITH expert ground truth · Strict anti-leakage protection")
            st.write(
                "Select a test patent folder from `data/evaluation/` "
                "(`P0209`, `P0257`, `P0262`, `P0271`, `P0485`), then manually upload only "
                "the specific input files you want to test."
            )
            st.markdown(
                "- Folder files are NOT auto-loaded; you upload exact inputs manually\n"
                "- Ground-truth references are quarantined strictly for evaluation\n"
                "- Excludes source patent + duplicate DB IDs before Top-K retrieval"
            )
            if st.button("Open Test Mode", type="primary", width="stretch", key="home_mode_b"):
                fresh = WorkbenchSession(entry_mode="completed_case", active_view="workflow", active_stage=1)
                st.session_state["wb_session"] = fresh
                st.rerun()

    st.divider()
    st.markdown("### Control Center Modules")
    mcols = st.columns(3)
    cards = [
        ("reports", "📚 Project Reports", "Browse real Phase 2 & Phase 3.1–3.4 Markdown reports, diagrams, SVG charts & PDFs."),
        ("architecture", "🗺️ Architecture Explorer", "Interactive repository module map highlighting your actual execution trace."),
        ("benchmark_lab", "⚗️ Benchmark Lab (Phase 3.5)", "Interactive & staged batch experiments, frozen Phase 3.2–3.4 results & blinded 0–3 review."),
        ("history", "🗂️ Experiment History", "Save, reload, replay sessions and compare runs side-by-side (CSV/JSON export)."),
        ("db_explorer", "🗄️ Database Explorer", "Read-only PostgreSQL + pgvector counts, 21 active model×rep vectors & templates."),
        ("system_status", "🩺 System Status", "Cached/live health for PostgreSQL, Colab embeddings, BGE reranker & LLM config."),
    ]
    for i, (view_key, title, desc) in enumerate(cards):
        with mcols[i % 3]:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(desc)
                if st.button(f"Open {title.split(' ', 1)[1]}", key=f"home_card_{view_key}", width="stretch"):
                    session.active_view = view_key
                    st.rerun()

    st.divider()
    c_left, c_right = st.columns([1.4, 1.0])
    with c_left:
        st.markdown("### Recent Saved Sessions")
        saved = list_saved_sessions()
        if not saved:
            st.caption("No saved developer sessions yet under `evaluations/developer_workbench/sessions/`.")
        else:
            for item in saved[:8]:
                with st.container(border=True):
                    sc1, sc2 = st.columns([3, 1])
                    sc1.markdown(
                        f"**{item['label']}** (`{item['session_id']}`)  \n"
                        f"Mode: `{item.get('entry_mode')}` · Prov: `{item.get('retrieval_input_provenance') or '—'}` · Updated: `{str(item.get('updated_at') or '')[:19]}`"
                    )
                    if sc2.button("Resume", key=f"resume_{item['session_id']}", width="stretch"):
                        loaded = load_saved_session(item["path"])
                        loaded.active_view = "workflow"
                        st.session_state["wb_session"] = loaded
                        st.rerun()

    with c_right:
        st.markdown("### Local Snapshot")
        cached = load_cached_system_status()
        cache_stats = WorkbenchCacheStore().summary_stats()
        with st.container(border=True):
            if cached and cached.get("postgres", {}).get("status") == "connected":
                pg = cached["postgres"]
                cnt = pg.get("counts", {})
                st.markdown(
                    f"**PostgreSQL:** 🟢 Connected (`pgvector {pg.get('pgvector_version')}`)  \n"
                    f"**Patents:** `{cnt.get('patents')}` · **Elements:** `{cnt.get('patent_elements')}` · "
                    f"**Definitions:** `{cnt.get('element_definitions')}`  \n"
                    f"**Stored Vectors:** `{pg.get('total_vectors')}` (`{pg.get('active_combination_count')}` active combos)"
                )
            else:
                st.caption("PostgreSQL status not cached yet — visit **System Status** and click **Refresh Status**.")
            st.caption(
                f"**Workbench Cache:** `{cache_stats['query_vector_entries']}` query vectors · "
                f"`{cache_stats['bge_score_entries']}` BGE pair scores"
            )
            st.caption("Remote endpoints are never called automatically on Home load.")
