"""ARIES Developer & Research Workbench — Local Streamlit Entrypoint.

Run locally via:
    .venv\\Scripts\\streamlit.exe run apps/developer_workbench/app.py
"""

from __future__ import annotations

from pathlib import Path
import sys

# Ensure repository root is importable regardless of working directory.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st

from apps.developer_workbench.components.agent_notifications import flush_pending_agent_toasts
from apps.developer_workbench.components.inspector_panel import render_inspector_panel
from apps.developer_workbench.components.layout import apply_workbench_theme, render_global_header
from apps.developer_workbench.components.leakage_panel import render_leakage_panel
from apps.developer_workbench.components.workflow_nav import render_workflow_sidebar
from apps.developer_workbench.pages.architecture_explorer_view import render_architecture_explorer_page
from apps.developer_workbench.pages.automated_tanim_view import render_automated_tanim_page
from apps.developer_workbench.pages.benchmark_lab_view import render_benchmark_lab_page
from apps.developer_workbench.pages.claim_generation_view import render_claim_generation_page
from apps.developer_workbench.pages.database_explorer_view import render_db_explorer_page
from apps.developer_workbench.pages.element_retrieval_view import render_element_retrieval_page
from apps.developer_workbench.pages.extraction_view import render_extraction_page
from apps.developer_workbench.pages.history_view import render_history_page
from apps.developer_workbench.pages.home import render_home_page
from apps.developer_workbench.pages.intake_view import render_intake_page
from apps.developer_workbench.pages.knowledge_aggregation_view import render_knowledge_aggregation_page
from apps.developer_workbench.pages.patent_retrieval_view import render_patent_retrieval_page
from apps.developer_workbench.pages.reports_view import render_reports_page
from apps.developer_workbench.pages.system_status_view import render_system_status_page
from apps.developer_workbench.pages.tanim_generation_view import render_tanim_generation_page
from apps.developer_workbench.state.session_state import WORKFLOW_STAGES, WorkbenchSession


def _get_session() -> WorkbenchSession:
    if "wb_session" not in st.session_state:
        st.session_state["wb_session"] = WorkbenchSession()
    return st.session_state["wb_session"]


def _render_workflow_main(session: WorkbenchSession) -> None:
    flush_pending_agent_toasts()
    stale_flags = session.mark_stale_flags()
    if stale_flags.get(session.active_stage):
        st.warning("This stage's saved result is **STALE** relative to upstream changes. Previous outputs remain visible until you explicitly rerun.")

    render_leakage_panel(
        session.leakage_resolution,
        retrieval_input_provenance=session.retrieval_input_provenance,
    )

    stage = session.active_stage
    if stage == 1:
        render_intake_page(session)
    elif stage in (2, 3, 4, 5):
        render_extraction_page(session)
    elif stage in (6, 7):
        render_patent_retrieval_page(session)
    elif stage in (8, 9):
        render_element_retrieval_page(session)
    elif stage == 10:
        render_knowledge_aggregation_page(session)
    elif stage == 11:
        render_tanim_generation_page(session)
    elif stage == 13:
        render_claim_generation_page(session)
    else:
        meta = next((s for s in WORKFLOW_STAGES if s["id"] == stage), {})
        st.info(f"**{meta.get('label', f'Stage {stage}')}** is planned for a future phase (`{meta.get('stub_path', 'TBD')}`).")


def main() -> None:
    st.set_page_config(
        page_title="ARIES Developer & Research Workbench",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_workbench_theme()
    session = _get_session()

    render_workflow_sidebar(session)
    render_global_header(session)

    view = session.active_view
    if view == "home":
        render_home_page(session)
    elif view == "reports":
        render_reports_page()
    elif view == "architecture":
        render_architecture_explorer_page(session)
    elif view == "benchmark_lab":
        render_benchmark_lab_page()
    elif view == "history":
        render_history_page(session)
    elif view == "db_explorer":
        render_db_explorer_page()
    elif view == "system_status":
        render_system_status_page()
    elif view == "automated_tanim":
        flush_pending_agent_toasts()
        if session.show_inspector:
            main_col, insp_col = st.columns([3.0, 1.0], gap="small")
            with main_col:
                render_automated_tanim_page(session)
            with insp_col:
                render_inspector_panel(session)
        else:
            render_automated_tanim_page(session)
    elif view == "workflow":
        if session.show_inspector:
            main_col, insp_col = st.columns([3.0, 1.0], gap="small")
            with main_col:
                _render_workflow_main(session)
            with insp_col:
                render_inspector_panel(session)
        else:
            _render_workflow_main(session)
    else:
        render_home_page(session)


if __name__ == "__main__":
    main()
