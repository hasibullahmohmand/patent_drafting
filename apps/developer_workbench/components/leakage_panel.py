"""Always-visible Data Leakage Protection panel."""

from __future__ import annotations

from typing import Any, Mapping

import streamlit as st


def render_leakage_panel(
    resolution: Mapping[str, Any] | None,
    *,
    retrieval_input_provenance: str | None = None,
) -> None:
    """Render source exclusion, eligible corpus counts, and provenance guards."""
    if not resolution:
        with st.container(border=True):
            st.caption("🛡️ **Data Leakage Protection** — Select a Completed Patent Case or start a New Invention in Stage 1 to initialize exclusion guards.")
        return

    status = str(resolution.get("validation_status") or "BLOCKED")
    src_code = resolution.get("source_patent_code") or "New Invention"
    excl_ids = resolution.get("excluded_db_patent_ids") or []
    dup_rows = resolution.get("excluded_duplicate_identities") or []
    elig_pat = resolution.get("eligible_patents_count", 0)
    total_pat = resolution.get("total_corpus_patents", 0)
    elig_elem = resolution.get("eligible_elements_count", 0)
    total_elem = resolution.get("total_corpus_elements", 0)

    badge_map = {
        "VERIFIED": ("🟢", "VERIFIED"),
        "NOT_IN_CORPUS": ("🔵", "NOT IN DB CORPUS"),
        "NEW_INVENTION": ("⚪", "NEW INVENTION"),
        "BLOCKED": ("🔴", "BLOCKED"),
    }
    icon, badge_label = badge_map.get(status, ("⚠️", status))

    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1.4, 1.3, 1.2, 1.2, 1.4])
        c1.markdown(f"**🛡️ Leakage Guard**  \n{icon} `{badge_label}`")
        c2.markdown(f"**Source Patent**  \n`{src_code}`")
        c3.markdown(f"**Excluded DB IDs**  \n`{excl_ids if excl_ids else 'None (0)'}`")
        c4.markdown(f"**Eligible Patents**  \n`{elig_pat} / {total_pat}`")
        c5.markdown(f"**Eligible Elements**  \n`{elig_elem} / {total_elem}`")

        if retrieval_input_provenance == "expert_controlled":
            st.warning(
                "Controlled Retrieval Input Active: **Expert Unsurlar** are being used as retrieval input. "
                "This run MUST NOT be labeled as an AI end-to-end extraction experiment."
            )
        elif retrieval_input_provenance == "ai_approved_hitl":
            st.caption("Provenance: `ai_approved_hitl` (AI-proposed Unsurlar approved through Stage 3 HITL review boundary).")

        if status == "BLOCKED":
            st.error(f"BLOCKER: {resolution.get('blocker_reason') or 'Source patent identity unresolved. Retrieval is blocked.'}")

        if dup_rows or resolution.get("notes"):
            with st.expander("Exclusion Audit Details", expanded=False):
                if dup_rows:
                    st.dataframe(dup_rows, hide_index=True)
                for note in resolution.get("notes") or []:
                    st.caption(f"• {note}")
