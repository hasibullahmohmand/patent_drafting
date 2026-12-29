"""Interactive Architecture Explorer distinct from actual execution traces."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from apps.developer_workbench.services.architecture_catalog import (
    ARCHITECTURE_LAYERS,
    build_architecture_dot,
    compute_node_execution_states,
    resolve_catalog_with_disk_check,
)
from apps.developer_workbench.state.session_state import WorkbenchSession


def render_architecture_explorer_page(session: WorkbenchSession) -> None:
    st.markdown("### 🗺️ Architecture Explorer")
    st.caption(
        "Static repository architecture map linked to **real files on disk**. "
        "Nodes highlighted in color reflect the **actual execution trace** from the current session."
    )

    c1, c2 = st.columns([1.2, 2.8])
    include_planned = c1.checkbox("Show Planned 0-byte Stubs", value=True, key="arch_inc_planned")
    exec_states = compute_node_execution_states(session.trace_events)
    c2.markdown(
        "Legend: `🟢 Executed` · `🔵 Cached` · `🔴 Failed` · `⚪ Idle (implemented)` · `Dashed Gray Planned (stub)`"
    )

    dot = build_architecture_dot(execution_states=exec_states, include_planned=include_planned)
    st.graphviz_chart(dot, width="stretch")

    st.divider()
    st.markdown("#### Layer-by-Layer Module Directory")
    catalog = resolve_catalog_with_disk_check()
    for layer in ARCHITECTURE_LAYERS:
        nodes = [n for n in catalog if n["layer"] == layer and (include_planned or n["status"] != "planned")]
        if not nodes:
            continue
        with st.expander(f"{layer} ({len(nodes)} modules)", expanded=(layer in {"Agents", "LangGraph Nodes"})):
            rows = [
                {
                    "Module": n["label"],
                    "Status": n["status"],
                    "Trace State": exec_states.get(str(n["node_id"]), "idle"),
                    "Repo File": n["repo_path"],
                    "Exists": "✓" if n["exists"] else "MISSING",
                    "Bytes": n["size_bytes"],
                    "Description": n["description"],
                }
                for n in nodes
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
