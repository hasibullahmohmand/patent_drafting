"""Persistent 13-stage workflow navigator in the sidebar."""

from __future__ import annotations

import streamlit as st

from apps.developer_workbench.state.session_state import WORKFLOW_STAGES, WorkbenchSession

_STATUS_ICON = {
    "done": "●",
    "stale": "◐",
    "empty": "○",
    "planned": "⊘",
}


def render_workflow_sidebar(session: WorkbenchSession) -> None:
    """Render the persistent 13-stage ARIES pipeline navigator."""
    with st.sidebar:
        st.markdown("### ARIES Workflow")
        if session.source_patent_code:
            st.caption(f"Active Case: **`{session.source_patent_code}`**")
        elif session.entry_mode == "new_invention":
            st.caption(f"Mode: **New Invention** (`{session.session_id}`)")
        else:
            st.caption("No active session loaded yet.")

        auto_btn_type = "primary" if session.active_view == "automated_tanim" else "secondary"
        if st.button(
            "⚡ Automated Tanım Generation",
            key="sidebar_auto_tanim_btn",
            type=auto_btn_type,
            width="stretch",
        ):
            session.active_view = "automated_tanim"
            st.rerun()
        st.caption("Manual step-by-step stages:")

        statuses = session.stage_statuses()
        for display_num, stage in enumerate(WORKFLOW_STAGES, start=1):
            sid = int(stage["id"])
            status = statuses.get(sid, "empty")
            icon = _STATUS_ICON.get(status, "○")
            implemented = bool(stage["implemented"])

            if implemented:
                suffix = " · STALE" if status == "stale" else ""
                btn_type = "primary" if (session.active_view == "workflow" and session.active_stage == sid) else "secondary"
                if st.button(
                    f"{icon} {display_num}. {stage['label']}{suffix}",
                    key=f"wf_nav_{sid}",
                    type=btn_type,
                    width="stretch",
                ):
                    session.active_view = "workflow"
                    session.active_stage = sid
                    st.rerun()
            else:
                st.button(
                    f"{icon} {display_num}. {stage['label']} [PLANNED]",
                    key=f"wf_nav_{sid}",
                    disabled=True,
                    help=f"Future phase (unimplemented). Placeholder: {stage.get('stub_path', 'TBD')}",
                    width="stretch",
                )

        st.divider()
        st.caption("Legend: `● Done` · `◐ Stale` · `○ Empty` · `⊘ Planned`")
        toggle_label = "Hide Architecture Inspector" if session.show_inspector else "Show Architecture Inspector"
        if st.button(toggle_label, key="sidebar_toggle_inspector", width="stretch"):
            session.show_inspector = not session.show_inspector
            st.rerun()
