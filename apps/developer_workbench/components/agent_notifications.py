"""Real-time agent lifecycle notifications for the Developer Workbench."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import streamlit as st

from packages.graphs.unsur_workflow import AgentEventCallback

_PENDING_TOASTS_KEY = "_wb_pending_agent_toasts"


def format_agent_notification(event: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(message, icon)`` for a single agent lifecycle event."""
    status = str(event.get("status") or "").lower()
    agent_name = str(event.get("agent_name") or "Agent")
    if status == "started":
        return f"Agent started: {agent_name}", "🤖"
    if status == "completed":
        return f"Agent completed: {agent_name}", "✅"
    if status == "failed":
        return f"Agent failed: {agent_name}", "❌"
    return f"Agent {status or 'event'}: {agent_name}", "ℹ️"


def make_live_agent_notifier(
    status_box: Any | None = None,
) -> tuple[AgentEventCallback, list[dict[str, Any]]]:
    """Create a callback that emits real-time Streamlit toasts and status lines."""
    captured_events: list[dict[str, Any]] = []

    def _notify(event: dict[str, Any]) -> None:
        captured_events.append(dict(event))
        msg, icon = format_agent_notification(event)
        st.toast(msg, icon=icon)
        if status_box is not None:
            latency = event.get("latency_seconds")
            line = f"{icon} {msg}"
            if latency is not None:
                line = f"{line} ({float(latency):.2f}s)"
            if event.get("error"):
                line = f"{line} — {event['error']}"
            status_box.write(line)
            status_box.update(label=msg)

    return _notify, captured_events


def queue_final_agent_toast(events: Sequence[Mapping[str, Any]]) -> None:
    """Persist the final completion toast across an immediate ``st.rerun()``."""
    if not events:
        return
    last = events[-1]
    if str(last.get("status") or "").lower() == "completed":
        st.session_state[_PENDING_TOASTS_KEY] = [format_agent_notification(last)]


def flush_pending_agent_toasts() -> None:
    """Display and clear any pending post-rerun agent completion toasts."""
    pending = st.session_state.pop(_PENDING_TOASTS_KEY, None)
    if not pending:
        return
    for msg, icon in pending:
        st.toast(msg, icon=icon)
