"""Metric explanation tooltip/popover helpers backed by metrics_glossary.py."""

from __future__ import annotations

import streamlit as st

from apps.developer_workbench.services.metrics_glossary import get_metric_explanation


def metric_tooltip_text(key: str) -> str:
    """Return concise plain-text help string suitable for Streamlit ``help=`` tooltips."""
    item = get_metric_explanation(key)
    if item is None:
        return ""
    return (
        f"{item.title} ({item.direction})\n"
        f"{item.plain_explanation}\n"
        f"Formula: {item.formula}\n"
        f"Range: {item.value_range}\n"
        f"Denominator: {item.denominator}\n"
        f"Note: {item.limitations}"
    )


def render_metric_popover(key: str, *, label: str | None = None) -> None:
    """Render a compact clickable popover with full metric formula and limitations."""
    item = get_metric_explanation(key)
    if item is None:
        return
    btn_label = label or f"ⓘ {item.title}"
    with st.popover(btn_label):
        st.markdown(f"**{item.title}** · `{item.direction}`")
        st.write(item.plain_explanation)
        st.code(item.formula, language="text")
        st.caption(f"**Range:** {item.value_range}")
        st.caption(f"**Denominator:** {item.denominator}")
        st.warning(item.limitations)
