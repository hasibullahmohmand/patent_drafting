"""Global Project Reports browser (docs/ and authorized evaluations/ only)."""

from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd
import streamlit as st

from apps.developer_workbench.services.reports_service import (
    discover_project_reports,
    is_authorized_report_path,
)


def render_reports_page() -> None:
    st.markdown("### 📚 Project Reports & Technical Documentation")
    st.caption(
        "Discovers actual files strictly inside authorized directories (`docs/` and `evaluations/`). "
        "No reports are fabricated or duplicated."
    )

    reports = discover_project_reports()
    if not reports:
        st.info("No reports found under `docs/` or `evaluations/`.")
        return

    categories = sorted({r.category for r in reports})
    c1, c2 = st.columns([1.4, 2.0])
    chosen_cat = c1.selectbox("Filter by Phase / Category", ["All"] + categories, key="rpt_cat")
    search = c2.text_input("Search filename or path", "", key="rpt_search").strip().lower()

    filtered = [
        r for r in reports
        if (chosen_cat == "All" or r.category == chosen_cat)
        and (not search or search in r.repo_path.lower() or search in r.file_name.lower())
    ]

    st.caption(f"Showing `{len(filtered)}` of `{len(reports)}` discovered artifacts.")
    if not filtered:
        st.warning("No matching reports.")
        return

    df = pd.DataFrame(
        [
            {
                "Category": r.category,
                "File": r.file_name,
                "Type": r.extension,
                "Size (KB)": round(r.size_bytes / 1024, 1),
                "Repo Path": r.repo_path,
            }
            for r in filtered
        ]
    )
    st.dataframe(df, hide_index=True, width="stretch")

    labels = [f"[{r.phase}] {r.repo_path}" for r in filtered]
    idx = st.selectbox("Open Report / Chart", range(len(labels)), format_func=lambda i: labels[i], key="rpt_pick")
    chosen = filtered[idx]

    if not is_authorized_report_path(chosen.repo_path):
        st.error("Access denied: path is outside authorized documentation directories.")
        return

    full_path = Path(chosen.repo_path)
    if not full_path.is_file():
        st.error(f"File not found: `{chosen.repo_path}`")
        return

    hc1, hc2 = st.columns([4, 1])
    hc1.markdown(f"**Viewing:** `{chosen.repo_path}` (`{chosen.size_bytes:,}` bytes · modified `{chosen.modified_utc[:19]} UTC`)")
    hc2.download_button(
        "Download",
        data=full_path.read_bytes(),
        file_name=chosen.file_name,
        key="rpt_dl_btn",
        width="stretch",
    )

    with st.container(border=True):
        if chosen.extension == ".md":
            content = full_path.read_text(encoding="utf-8", errors="replace")
            st.markdown(content)
        elif chosen.extension == ".png":
            st.image(str(full_path), caption=chosen.repo_path, width="stretch")
        elif chosen.extension == ".svg":
            svg_text = full_path.read_text(encoding="utf-8", errors="replace")
            st.image(svg_text, caption=chosen.repo_path, width="stretch")
        elif chosen.extension == ".pdf":
            raw = full_path.read_bytes()
            b64 = base64.b64encode(raw).decode("ascii")
            st.components.v1.html(
                f'<iframe src="data:application/pdf;base64,{b64}" width="100%" height="680" type="application/pdf"></iframe>',
                height=700,
            )
