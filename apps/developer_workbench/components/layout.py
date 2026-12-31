"""Top global navigation bar and shared layout styling."""

from __future__ import annotations

import streamlit as st

from apps.developer_workbench.state.session_state import WorkbenchSession

GLOBAL_NAV_ITEMS: tuple[tuple[str, str], ...] = (
    ("home", "Home"),
    ("automated_tanim", "⚡ Automated Tanım"),
    ("reports", "Project Reports"),
    ("architecture", "Architecture Explorer"),
    ("benchmark_lab", "Benchmark Lab"),
    ("history", "Experiment History"),
    ("db_explorer", "Database Explorer"),
    ("system_status", "System Status"),
)


def apply_workbench_theme() -> None:
    """Apply clean, compact internal research workbench styling."""
    st.markdown(
        """
        <style>
        .block-container { padding: 1.2rem 1.5rem 2rem 1.5rem; max-width: 100%; }
        div[data-testid="stSidebar"] { min-width: 255px; max-width: 295px; }
        .aries-banner {
            padding: 0.65rem 1rem;
            border-radius: 0.5rem;
            background: linear-gradient(90deg, #0f172a 0%, #1e293b 100%);
            color: #f8fafc;
            margin-bottom: 0.75rem;
        }
        .aries-banner h2 { margin: 0; font-size: 1.25rem; font-weight: 700; color: #f8fafc; }
        .aries-banner p { margin: 0.15rem 0 0 0; font-size: 0.8rem; color: #cbd5e1; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_global_header(session: WorkbenchSession) -> None:
    """Render the persistent header and global navigation bar."""
    st.markdown(
        '<div class="aries-banner">'
        '<h2>ARIES Developer &amp; Research Workbench</h2>'
        '<p>Internal local environment · Pipeline execution, retrieval experimentation, tracing &amp; Phase 3.5 benchmarking · Not the expert-facing product</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(len(GLOBAL_NAV_ITEMS))
    for col, (view_key, label) in zip(cols, GLOBAL_NAV_ITEMS):
        btn_type = "primary" if session.active_view == view_key else "secondary"
        with col:
            if st.button(label, key=f"gnav_{view_key}", type=btn_type, width="stretch"):
                session.active_view = view_key
                st.rerun()
