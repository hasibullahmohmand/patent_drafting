"""Saved runs (presentation replay) and live-session records read from disk, plus their traces.

Saved runs are shown exactly as recorded: review decisions keep their recorded reviewer labels
(``auto_policy:not_human_reviewed`` etc.), and steps added to the workflow after a run was recorded are
marked ``not_in_saved_run`` instead of being filled in.
"""

from __future__ import annotations

import json
from pathlib import Path

from graphs.drafting import e2e_checks as C
from graphs.drafting import grounding as G
from patent_api.config import DEMO_DIR, LIVE_DIR
from patent_api.services.workflow_view import steps, token_summary


def _run_dirs() -> list[tuple[str, Path, str]]:
    out = []
    for d in sorted(DEMO_DIR.glob("e2e_*"), reverse=True):
        if (d / "config.json").exists():
            out.append((d.name, d, "saved_replay"))
    for d in sorted(LIVE_DIR.glob("live_*"), reverse=True):
        if (d / "session.json").exists():
            out.append((d.name, d, "live_record"))
    return out


def _find(run_id: str) -> tuple[Path, str]:
    for rid, d, mode in _run_dirs():
        if rid == run_id:
            return d, mode
    raise KeyError(run_id)


def list_runs() -> list[dict]:
    rows = []
    for rid, d, mode in _run_dirs():
        cases = []
        for f in sorted(d.glob("workflow_*.json")):
            v = json.loads(f.read_text(encoding="utf-8"))
            st = v.get("state") or {}
            cases.append({"case_id": v["case_id"], "status": v.get("status"), "wall_seconds": v.get("wall_seconds"),
                          "final_status": (st.get("final") or {}).get("status"), "tokens": token_summary(st)})
        cfg_path = d / ("config.json" if mode == "saved_replay" else "session.json")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        rows.append({"run_id": rid, "mode": mode, "cases": cases,
                     "model_id": (cfg.get("model") or {}).get("model_id") or cfg.get("model_id"),
                     "retrieval_method": (cfg.get("e2e_config") or {}).get("retrieval_method"),
                     "label": "SAVED REPLAY - recorded outputs, no model calls" if mode == "saved_replay" else "LIVE SESSION RECORD"})
    return rows


def grounding_recheck(st: dict) -> dict | None:
    """Deterministic source-grounding gate applied offline to a saved run recorded before the gate existed."""
    if st.get("claims_grounding") or not st.get("claims"):
        return None
    inv = (st.get("analysis") or {}).get("invention_text") or C.invention_text((st.get("input_document") or {}).get("text", ""))
    support = G.support_vocabulary(inv, st.get("title"), st.get("approved_elements") or [])
    hist = G.historical_vocabulary(st.get("retrieval") or {})
    first = (st.get("revision") or {}).get("claims_before") or st["claims"]
    return {"label": "OFFLINE RE-CHECK on saved outputs: the gate did not exist when this run was recorded; no model calls",
            "definitions": G.check_definitions(st.get("selected_definitions") or [], st.get("definitions") or {}, support, hist),
            "claims_first_draft": G.check_claims(first, support, hist), "claims_final": G.check_claims(st["claims"], support, hist)}


def case_view(run_id: str, case_id: str) -> dict:
    d, mode = _find(run_id)
    f = d / f"workflow_{case_id.replace(':', '_')}.json"
    v = json.loads(f.read_text(encoding="utf-8"))
    st = v.get("state") or {}
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8")) if (d / "config.json").exists() else {}
    rechecks = d / "rechecks_checks_v2.json"
    recheck = grounding_recheck(st)
    return {"run_id": run_id, "mode": mode, "case_id": case_id, "status": v.get("status"), "error": v.get("error"),
            "trace_id": v.get("trace_id"), "model_id": v.get("model_id"), "wall_seconds": v.get("wall_seconds"),
            "config": cfg, "steps": steps(st, mode=mode, rechecked=recheck is not None), "tokens": token_summary(st), "state": st,
            "grounding_recheck": recheck,
            "rechecks": (json.loads(rechecks.read_text(encoding="utf-8"))["results"].get(case_id) if rechecks.exists() else None),
            "label": "SAVED REPLAY - recorded outputs, no model calls; review decisions shown with their recorded labels"}


def spans(run_dir: Path, trace_ids: list[str] | None) -> list[dict]:
    path = run_dir / "spans.jsonl"
    if not path.exists():
        return []
    keep = set(trace_ids or [])
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if keep and r["trace_id"] not in keep:
            continue
        out.append({k: r.get(k) for k in ("span_id", "trace_id", "parent_span_id", "name", "kind", "start_time", "end_time", "latency_ms",
                                         "node_name", "model_id", "provider", "prompt_version", "attempt", "token_usage", "cost_usd",
                                         "status", "error_class", "error_message", "metadata", "input_preview", "output_preview")})
    out.sort(key=lambda r: r["start_time"] or 0)
    return out


def case_spans(run_id: str, case_id: str) -> dict:
    d, mode = _find(run_id)
    v = json.loads((d / f"workflow_{case_id.replace(':', '_')}.json").read_text(encoding="utf-8"))
    ids = v.get("trace_ids") or ([v["trace_id"]] if v.get("trace_id") else [])
    return {"run_id": run_id, "case_id": case_id, "trace_ids": ids, "spans": spans(d, ids)}
