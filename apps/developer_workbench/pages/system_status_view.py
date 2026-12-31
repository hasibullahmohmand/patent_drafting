"""System Status — live/cached checks for PostgreSQL, Embeddings, Reranker & LLM."""

from __future__ import annotations

import streamlit as st

from apps.developer_workbench.services.registry_service import (
    load_cached_system_status,
    load_safe_env_summary,
    refresh_system_status,
    update_remote_endpoint_urls,
)


def render_system_status_page() -> None:
    st.markdown("### 🩺 System Status & Configuration")
    st.caption(
        "Reads `.env` safely (API keys and passwords are NEVER displayed). "
        "Does NOT start/restart Colab and NEVER runs paid LLM or embedding inference on page load."
    )

    c1, c2 = st.columns([1, 1])
    refresh_all = c1.button("⟳ Refresh Status (DB + Remote /health)", type="primary", width="stretch", key="sys_refresh_all")
    refresh_db_only = c2.button("Refresh Local DB Only (Offline)", width="stretch", key="sys_refresh_db")

    if refresh_all:
        with st.spinner("Checking PostgreSQL and remote /health endpoints..."):
            snap = refresh_system_status(check_remote=True)
            st.session_state["sys_status_snap"] = snap
    elif refresh_db_only:
        with st.spinner("Checking local PostgreSQL..."):
            snap = refresh_system_status(check_remote=False)
            st.session_state["sys_status_snap"] = snap
    elif "sys_status_snap" not in st.session_state:
        st.session_state["sys_status_snap"] = load_cached_system_status()

    snap = st.session_state.get("sys_status_snap")
    env_safe = (snap or {}).get("env") or load_safe_env_summary()

    if snap:
        st.caption(f"Last checked: `{snap.get('checked_at')}`")
    else:
        st.info("No cached status snapshot yet. Click **Refresh Local DB Only** or **Refresh Status** above.")

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            pg = (snap or {}).get("postgres") or {"status": "not_checked"}
            badge = "🟢" if pg.get("status") == "connected" else ("🔴" if pg.get("status") == "disconnected" else "⚪")
            st.markdown(f"#### {badge} PostgreSQL + pgvector")
            st.markdown(f"**Status:** `{pg.get('status')}`")
            if pg.get("status") == "connected":
                cnt = pg.get("counts") or {}
                st.markdown(
                    f"- Database: `{pg.get('database')}` · `pgvector {pg.get('pgvector_version')}`\n"
                    f"- Patents: `{cnt.get('patents')}` · Elements: `{cnt.get('patent_elements')}` · Definitions: `{cnt.get('element_definitions')}`\n"
                    f"- Total vectors: `{pg.get('total_vectors')}` · Active combos: `{pg.get('active_combination_count')}`"
                )
            elif pg.get("error"):
                st.error(pg["error"])
            st.json(env_safe["database"], expanded=False)

        with st.container(border=True):
            rer = (snap or {}).get("reranker_service") or {"status": "not_checked"}
            badge = "🟢" if rer.get("status") == "connected" else ("🔴" if rer.get("status") == "disconnected" else "⚪")
            st.markdown(f"#### {badge} Remote BGE Reranker")
            st.markdown(f"**Status:** `{rer.get('status')}`")
            if rer.get("status") == "connected":
                st.markdown(
                    f"- Model: `{rer.get('model')}` · Precision: `{rer.get('precision')}` · Max len: `{rer.get('max_length')}`\n"
                    f"- Revision: `{rer.get('model_revision') or 'unknown'}` · Device: `{rer.get('device')}`"
                )
            elif rer.get("error"):
                st.caption(rer["error"])
            st.json(env_safe["reranker"], expanded=False)

    with col2:
        with st.container(border=True):
            emb = (snap or {}).get("embedding_service") or {"status": "not_checked"}
            badge = "🟢" if emb.get("status") == "connected" else ("🔴" if emb.get("status") == "disconnected" else "⚪")
            st.markdown(f"#### {badge} Remote Embedding Service")
            st.markdown(f"**Status:** `{emb.get('status')}`")
            if emb.get("status") == "connected":
                st.markdown(
                    f"- Loaded models: `{emb.get('loaded_models')}`\n"
                    f"- Device: `{emb.get('device')}` · GPU: `{emb.get('gpu')}` · Latency: `{emb.get('latency_seconds')}s`"
                )
            elif emb.get("error"):
                st.caption(emb["error"])
            st.json(env_safe["embedding"], expanded=False)

        with st.container(border=True):
            llm = (snap or {}).get("llm") or {}
            configured = bool(env_safe["llm"].get("api_key_configured"))
            st.markdown(f"#### {'🟢' if configured else '🟡'} Configured Generative LLM")
            st.markdown(
                f"- Provider: `{env_safe['llm']['provider']}`\n"
                f"- Model: `{env_safe['llm']['model']}`\n"
                f"- Base URL: `{env_safe['llm']['base_url']}`\n"
                f"- Reasoning effort: `{env_safe['llm']['reasoning_effort']}`\n"
                f"- API Key env var: `{env_safe['llm'].get('api_key_env_var', 'OPENAI_API_KEY')}`\n"
                f"- API Key configured: `{configured}` *(value never displayed)*"
            )
            st.caption(llm.get("note") or "No paid LLM call is performed during status checks.")

    st.divider()
    with st.container(border=True):
        st.markdown("#### Update Remote Endpoint URLs")
        st.caption(
            "Changing Cloudflare URLs takes effect immediately without restarting Streamlit and "
            "does NOT invalidate compatible cache entries. No remote calls are made automatically."
        )
        cur_emb_url = env_safe["embedding"]["api_base_url"]
        if cur_emb_url == "not configured":
            cur_emb_url = ""
        cur_rer_url = str(env_safe["reranker"].get("api_base_url") or "")

        new_emb_url = st.text_input(
            "EMBEDDING_API_BASE_URL (shared by Qwen3, PatentSBERTa & EmbeddingGemma-2)",
            value=cur_emb_url,
            placeholder="https://xxxx.trycloudflare.com",
            key="sys_edit_emb_url",
        )
        new_rer_url = st.text_input(
            "RERANKER_API_BASE_URL (BAAI/bge-reranker-v2-m3)",
            value=cur_rer_url,
            placeholder="https://yyyy.trycloudflare.com",
            key="sys_edit_rer_url",
        )

        bc1, bc2 = st.columns(2)
        apply_session_btn = bc1.button(
            "Apply in Session (No Restart)",
            type="primary",
            width="stretch",
            key="sys_apply_urls_session",
        )
        save_env_btn = bc2.button(
            "Apply & Save to .env",
            width="stretch",
            key="sys_apply_urls_env",
        )

        if apply_session_btn or save_env_btn:
            try:
                updated = update_remote_endpoint_urls(
                    embedding_url=new_emb_url,
                    reranker_url=new_rer_url,
                    persist_to_env=bool(save_env_btn),
                )
                if isinstance(st.session_state.get("sys_status_snap"), dict):
                    st.session_state["sys_status_snap"]["env"] = load_safe_env_summary()
                st.session_state["sys_url_update_msg"] = (
                    "Updated remote endpoint URLs in session and saved to .env."
                    if updated["persisted_to_env"]
                    else "Updated remote endpoint URLs in current session (not written to .env)."
                )
                st.rerun()
            except ValueError as err:
                st.error(f"Invalid endpoint URL: {err}")

        if st.session_state.get("sys_url_update_msg"):
            st.success(st.session_state.pop("sys_url_update_msg"))
