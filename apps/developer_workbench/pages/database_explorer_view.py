"""Read-only PostgreSQL + pgvector Database Explorer & Embedding Registry."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from apps.developer_workbench.services.registry_service import fetch_database_registry_snapshot
from packages.rag.database.connection import get_connection


def render_db_explorer_page() -> None:
    st.markdown("### 🗄️ Database Explorer (Read-Only)")
    st.caption("Never modifies PostgreSQL data or stored embeddings. Dynamically queries active models, representations, templates, and vector counts.")

    if "db_registry_snap" not in st.session_state or st.button("Refresh Database Snapshot", key="db_exp_refresh"):
        try:
            st.session_state["db_registry_snap"] = fetch_database_registry_snapshot()
        except Exception as exc:
            st.error(f"PostgreSQL unreachable: {type(exc).__name__}: {exc}")
            return

    snap = st.session_state["db_registry_snap"]
    cnt = snap.get("counts") or {}
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Patents", cnt.get("patents", 0))
    c2.metric("Elements", cnt.get("patent_elements", 0))
    c3.metric("Definitions", cnt.get("element_definitions", 0))
    c4.metric("Total Vectors", snap.get("total_vectors", 0))
    c5.metric("Active Combos", snap.get("active_combination_count", 0))

    tab_reg, tab_tpl, tab_dups, tab_browse = st.tabs(
        ["21 Active Model×Rep Combos", "Models & Exact Templates", "Duplicate Codes Audit", "Search Patents / Elements"]
    )
    with tab_reg:
        st.dataframe(pd.DataFrame(snap.get("active_combinations") or []), hide_index=True, width="stretch")

    with tab_tpl:
        st.markdown("#### Registered `embedding_models`")
        st.dataframe(pd.DataFrame(snap.get("models") or []), hide_index=True, width="stretch")
        st.markdown("#### Exact Stored `embedding_representations` Templates")
        for rep in snap.get("representations") or []:
            with st.expander(f"ID {rep['id']} · `{rep['name']}` (scope=`{rep['scope']}`, v{rep['version']})", expanded=True):
                st.code(rep["template"], language="text")
                st.caption(rep.get("description") or "")

    with tab_dups:
        dups = snap.get("duplicate_patent_codes") or []
        st.caption(f"Found `{len(dups)}` duplicate `patent_code` groups. Anti-leakage exclusion removes ALL matching IDs.")
        st.dataframe(pd.DataFrame(dups), hide_index=True, width="stretch")

    with tab_browse:
        q = st.text_input("Filter patents by code or title (read-only SQL ILIKE)", "", key="db_pat_search").strip()
        if st.button("Search Patents", key="db_pat_btn"):
            try:
                with get_connection(env_file=".env") as conn:
                    with conn.cursor() as cur:
                        if q:
                            cur.execute(
                                """
                                SELECT id, patent_code, title, array_length(all_elements, 1) AS elem_count, file_name
                                FROM patents
                                WHERE patent_code ILIKE %s OR COALESCE(title, '') ILIKE %s
                                ORDER BY id ASC LIMIT 50;
                                """,
                                (f"%{q}%", f"%{q}%"),
                            )
                        else:
                            cur.execute(
                                """
                                SELECT id, patent_code, title, array_length(all_elements, 1) AS elem_count, file_name
                                FROM patents ORDER BY id ASC LIMIT 50;
                                """
                            )
                        rows = [
                            {"id": r[0], "patent_code": r[1], "title": r[2], "elem_count": r[3], "file_name": r[4]}
                            for r in cur.fetchall()
                        ]
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            except Exception as exc:
                st.error(f"Query failed: {type(exc).__name__}: {exc}")
