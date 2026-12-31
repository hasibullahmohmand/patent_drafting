"""Persistent right-side Architecture Inspector & Execution Trace panel."""

from __future__ import annotations

import json

import streamlit as st

from apps.developer_workbench.state.session_state import WORKFLOW_STAGES, WorkbenchSession

_STAGE_KEY_BY_ID = {int(s["id"]): s["key"] for s in WORKFLOW_STAGES}


def render_inspector_panel(session: WorkbenchSession) -> None:
    """Display real recorded execution traces, submitted prompts & SQL/retrieval details."""
    with st.container(border=True):
        st.markdown("#### 🔎 Architecture Inspector & Trace")
        events = list(session.trace_events)
        active_key = _STAGE_KEY_BY_ID.get(session.active_stage, "")
        scope_filter = st.segmented_control(
            "Trace Scope",
            options=["Current Stage", "All Stages"],
            default="All Stages",
            key="inspector_scope_ctrl",
            label_visibility="collapsed",
        )
        if scope_filter == "Current Stage" and active_key:
            filtered = [e for e in events if active_key in str(e.get("stage_name") or "")]
        else:
            filtered = events

        tab_trace, tab_prompt, tab_sql = st.tabs(["Trace", "Prompts", "Retrieval / SQL"])

        with tab_trace:
            if not filtered:
                st.caption("No operations executed yet in this scope. Widget changes never trigger hidden calls.")
            else:
                for ev in reversed(filtered[-25:]):
                    op = str(ev.get("operation_status") or "executed")
                    badge = {"executed": "🟢", "cached": "🔵", "skipped": "🟡", "failed": "🔴"}.get(op, "⚪")
                    title = f"{badge} {ev.get('stage_name')} · {ev.get('service_or_agent')} ({ev.get('latency_seconds', 0):.3f}s)"
                    with st.expander(title, expanded=False):
                        st.markdown(f"**Status:** `{op}` · **Cache hit:** `{ev.get('cache_hit')}`")
                        if ev.get("langgraph_node"):
                            st.markdown(f"**LangGraph Node:** `{ev['langgraph_node']}`")
                        loc = ev.get("file_path") or "unavailable"
                        if ev.get("line_number"):
                            loc = f"{loc}:{ev['line_number']}"
                        st.markdown(f"**Source:** `{loc}`")
                        if ev.get("symbol_name"):
                            st.markdown(f"**Symbol:** `{ev['symbol_name']}`")
                        if ev.get("model"):
                            st.markdown(f"**Model:** `{ev['model']}`")
                        st.caption(f"Started: `{ev.get('started_at')}` · Ended: `{ev.get('ended_at')}`")
                        if ev.get("error_detail"):
                            st.error(ev["error_detail"])
                        if ev.get("config_snapshot"):
                            st.json(ev["config_snapshot"], expanded=False)
                        if ev.get("inputs_summary"):
                            st.caption("Inputs")
                            st.json(ev["inputs_summary"], expanded=False)
                        if ev.get("outputs_summary"):
                            st.caption("Outputs")
                            st.json(ev["outputs_summary"], expanded=False)

        with tab_prompt:
            llm_events = [e for e in filtered if e.get("prompt_messages")]
            if not llm_events:
                st.caption("No LLM prompt calls recorded yet. Chain-of-thought is never exposed; only submitted system/user messages and structured outputs appear here.")
            else:
                for ev in reversed(llm_events[-10:]):
                    with st.expander(f"📝 {ev.get('stage_name')} · {ev.get('model')} ({ev.get('operation_status')})", expanded=False):
                        for msg in ev.get("prompt_messages") or []:
                            st.markdown(f"**Role:** `{msg.get('role')}`")
                            text = str(msg.get("text") or "")
                            st.text_area(
                                f"msg_{ev['event_id']}_{msg.get('role')}",
                                value=text,
                                height=160,
                                disabled=True,
                                label_visibility="collapsed",
                            )
                            if msg.get("images"):
                                st.caption(f"Attached images ({len(msg['images'])}, base64 omitted):")
                                st.json(msg["images"], expanded=False)
                        if ev.get("structured_output_schema"):
                            st.caption("Structured Output JSON Schema")
                            st.code(json.dumps(ev["structured_output_schema"], ensure_ascii=False, indent=2)[:4000], language="json")

        with tab_sql:
            ret_events = [e for e in filtered if e.get("retrieval_details")]
            if not ret_events:
                st.caption("No retrieval/SQL trace events recorded yet.")
            else:
                for ev in reversed(ret_events[-15:]):
                    rd = ev["retrieval_details"]
                    with st.expander(f"🗄️ {ev.get('service_or_agent')} · {ev.get('model') or 'retrieval'}", expanded=False):
                        if rd.get("serialized_query"):
                            st.caption("Serialized Query")
                            st.code(str(rd["serialized_query"]), language="text")
                        if rd.get("sql_template"):
                            st.caption("Parameterized SQL Template")
                            st.code(str(rd["sql_template"]), language="sql")
                        meta = {k: v for k, v in rd.items() if k not in {"serialized_query", "sql_template"}}
                        st.json(meta, expanded=False)
