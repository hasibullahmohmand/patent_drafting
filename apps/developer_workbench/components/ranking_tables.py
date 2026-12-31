"""Reusable 5-tab ranking table viewer (Semantic, BM25, RRF, BGE, Final)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd
import streamlit as st

from apps.developer_workbench.components.metric_help import metric_tooltip_text


def _fmt_score(val: Any, digits: int = 4) -> str:
    if val is None or val == "":
        return "—"
    try:
        return f"{float(val):.{digits}f}"
    except Exception:
        return "—"


def _build_rows(items: Sequence[Mapping[str, Any]], *, scope: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, c in enumerate(items, start=1):
        before = c.get("original_rank")
        after = c.get("reranked_rank")
        if before is not None and after is not None:
            delta = int(before) - int(after)
            move = f"{before} → {after} ({delta:+d})"
        else:
            move = "—"

        base: dict[str, Any] = {
            "Final Rank": c.get("final_rank") or c.get("rank") or idx,
            "Patent ID": c.get("patent_id"),
            "Code": c.get("patent_code") or "—",
            "Title": (c.get("title") or "—")[:70],
        }
        if scope == "element":
            base = {
                "Final Rank": c.get("final_rank") or c.get("rank") or idx,
                "Element ID": c.get("element_id"),
                "Element Name": c.get("element_name") or "—",
                "Patent": c.get("patent_code") or "—",
                "Defs": c.get("definition_count", len(c.get("definitions") or [])),
                "Title": (c.get("title") or "—")[:50],
            }
        base.update(
            {
                "Cosine Dist": _fmt_score(c.get("cosine_distance"), 4),
                "Cosine Sim": _fmt_score(c.get("cosine_similarity", c.get("semantic_score", c.get("original_semantic_score"))), 4),
                "Sem Rank": c.get("semantic_rank") if c.get("semantic_rank") is not None else "—",
                "BM25 Score": _fmt_score(c.get("bm25_score", c.get("original_bm25_score")), 4),
                "BM25 Rank": c.get("bm25_rank") if c.get("bm25_rank") is not None else "—",
                "RRF Score": _fmt_score(c.get("rrf_score", c.get("original_rrf_score")), 6),
                "BGE Logit": _fmt_score(c.get("reranker_score"), 4),
                "Rerank Δ": move,
                "Provenance": c.get("retrieval_provenance") or c.get("provenance") or "—",
            }
        )
        rows.append(base)
    return rows


def render_five_tab_rankings(
    result: Mapping[str, Any],
    *,
    scope: str = "patent",
    key_prefix: str = "rk",
) -> None:
    """Display Semantic, BM25, RRF, BGE Cross-Encoder, and Final Ranking tabs."""
    st.caption(
        f"Score note: Cosine similarity and BGE logits are **uncalibrated scores**, not probabilities or percentages. "
        f" | {metric_tooltip_text('cosine_similarity').splitlines()[0]}"
    )

    tab_sem, tab_bm25, tab_rrf, tab_bge, tab_final = st.tabs(
        [
            f"Semantic ({len(result.get('semantic_ranking') or [])})",
            f"BM25 ({len(result.get('bm25_ranking') or [])})",
            f"RRF Fusion ({len(result.get('rrf_ranking') or [])})",
            f"BGE Cross-Encoder ({len(result.get('reranked_ranking') or [])})",
            f"Final Rankings ({len(result.get('final_ranking') or [])})",
        ]
    )

    for tab, field, empty_msg in (
        (tab_sem, "semantic_ranking", "Semantic retrieval was not run for this configuration."),
        (tab_bm25, "bm25_ranking", "BM25 retrieval was not run for this configuration."),
        (tab_rrf, "rrf_ranking", "RRF fusion was not run (only active in Hybrid RRF mode)."),
        (tab_bge, "reranked_ranking", "BGE Cross-Encoder reranking was disabled for this run."),
        (tab_final, "final_ranking", "No candidates returned."),
    ):
        with tab:
            items = list(result.get(field) or [])
            if not items:
                st.info(empty_msg)
                continue
            df = pd.DataFrame(_build_rows(items, scope=scope))
            st.dataframe(df, hide_index=True, width="stretch")

            with st.expander("Inspect candidate text representations", expanded=False):
                max_show = min(len(items), 15)
                for c in items[:max_show]:
                    cid = c.get("candidate_id") or c.get("patent_code") or c.get("element_name")
                    lbl = (
                        f"#{c.get('final_rank') or c.get('rank')} · {c.get('element_name')} ({c.get('patent_code')}, elem_id={c.get('element_id')})"
                        if scope == "element"
                        else f"#{c.get('final_rank') or c.get('rank')} · {c.get('patent_code')} (id={c.get('patent_id')}) — {c.get('title') or ''}"
                    )
                    with st.expander(lbl, expanded=False):
                        if scope == "patent":
                            st.caption("Historical Unsurlar:")
                            st.write(", ".join(c.get("all_elements") or []) or "—")
                        else:
                            defs = c.get("definitions") or []
                            st.caption(f"Stored Definitions ({len(defs)}):")
                            for d in defs:
                                st.markdown(f"- **`def_id={d.get('definition_id')}`**: {d.get('definition')}")
                            if c.get("all_elements"):
                                st.caption("Other historical elements in this patent:")
                                st.write(", ".join(c.get("all_elements") or []))
                        txt = c.get("embedded_text") or c.get("bm25_text")
                        if txt:
                            st.caption(f"Stored representation text (`{cid}`):")
                            st.code(str(txt), language="text")
