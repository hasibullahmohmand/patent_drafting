"""Persistent developer session storage, replay, side-by-side comparison & exports."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from apps.developer_workbench.state.session_state import WorkbenchSession

DEFAULT_SESSIONS_DIR = Path("evaluations/developer_workbench/sessions")
DEFAULT_STATE_STORE_DIR = Path("evaluations/developer_workbench/state_store")


def _safe_filename(raw: str) -> str:
    return "".join(c if (c.isalnum() or c in "_-") else "_" for c in str(raw))


def _write_json_atomic(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def save_target_retrieval_record(
    session_id: str,
    target_element_id: str,
    record_dict: Mapping[str, Any],
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> Path:
    """Atomically persist one target Unsur's retrieval record for interruption/resume safety."""
    path = Path(state_dir) / _safe_filename(session_id) / "element_retrieval" / f"{_safe_filename(target_element_id)}.json"
    return _write_json_atomic(path, dict(record_dict))


def load_session_retrieval_records(
    session_id: str,
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> dict[str, dict[str, Any]]:
    """Load all incrementally persisted per-Unsur retrieval records for a session."""
    folder = Path(state_dir) / _safe_filename(session_id) / "element_retrieval"
    if not folder.is_dir():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(folder.glob("*.json")):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                tid = str(doc.get("target_element_id") or p.stem)
                out[tid] = doc
        except Exception:
            continue
    return out


def save_target_selections(
    session_id: str,
    selections_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> Path:
    """Atomically persist all per-Unsur historical Tanım selections keyed by ``target_element_id``."""
    path = Path(state_dir) / _safe_filename(session_id) / "selected_historical_definitions.json"
    payload = {
        "schema_version": "historical_tanim_selection_v2",
        "session_id": session_id,
        "selections_by_id": {
            str(tid): [dict(rec) for rec in recs]
            for tid, recs in selections_by_id.items()
        },
    }
    return _write_json_atomic(path, payload)


def load_session_selections(
    session_id: str,
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> dict[str, list[dict[str, Any]]]:
    """Recover previously persisted per-Unsur historical Tanım selections without inference."""
    path = Path(state_dir) / _safe_filename(session_id) / "selected_historical_definitions.json"
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    raw = doc.get("selections_by_id") if isinstance(doc, dict) else None
    if not isinstance(raw, dict):
        return {}
    return {str(tid): list(recs) for tid, recs in raw.items() if isinstance(recs, list)}


def validate_selections_anti_leakage(
    selections_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    excluded_patent_ids: Sequence[int],
) -> None:
    """Reject any selected historical definition belonging to an excluded source patent."""
    excluded = {int(pid) for pid in excluded_patent_ids}
    if not excluded:
        return
    for tid, recs in selections_by_id.items():
        for rec in recs:
            pid = rec.get("historical_patent_id", rec.get("patent_id"))
            if pid is not None and int(pid) in excluded:
                raise ValueError(
                    f"Data leakage detected in selected historical definitions for {tid!r}: "
                    f"excluded historical_patent_id={int(pid)} "
                    f"(def_id={rec.get('historical_definition_id', rec.get('definition_id'))})."
                )


def save_target_knowledge_packet(
    session_id: str,
    target_element_id: str,
    packet_dict: Mapping[str, Any],
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> Path:
    """Atomically persist one target Unsur's Knowledge Aggregation packet (plus history copy)."""
    base = Path(state_dir) / _safe_filename(session_id) / "knowledge_packets"
    latest_path = base / f"{_safe_filename(target_element_id)}.json"
    _write_json_atomic(latest_path, dict(packet_dict))
    run_id = _safe_filename(str(packet_dict.get("packet_run_id") or "run"))
    hist_path = base / "history" / _safe_filename(target_element_id) / f"{run_id}.json"
    _write_json_atomic(hist_path, dict(packet_dict))
    return latest_path


def load_session_knowledge_packets(
    session_id: str,
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> dict[str, dict[str, Any]]:
    """Recover persisted latest Knowledge Aggregation packets keyed by ``target_element_id``."""
    folder = Path(state_dir) / _safe_filename(session_id) / "knowledge_packets"
    if not folder.is_dir():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(folder.glob("*.json")):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                tid = str(doc.get("target_element_id") or p.stem)
                out[tid] = doc
        except Exception:
            continue
    return out


def save_knowledge_review_annotations(
    session_id: str,
    annotations_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> Path:
    """Atomically persist human review annotations separately from original LLM packets."""
    path = Path(state_dir) / _safe_filename(session_id) / "knowledge_review_annotations.json"
    payload = {
        "schema_version": "knowledge_review_v1",
        "session_id": session_id,
        "annotations_by_id": {
            str(tid): [dict(rec) for rec in recs]
            for tid, recs in annotations_by_id.items()
        },
    }
    return _write_json_atomic(path, payload)


def load_knowledge_review_annotations(
    session_id: str,
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> dict[str, list[dict[str, Any]]]:
    path = Path(state_dir) / _safe_filename(session_id) / "knowledge_review_annotations.json"
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    raw = doc.get("annotations_by_id") if isinstance(doc, dict) else None
    if not isinstance(raw, dict):
        return {}
    return {str(tid): list(recs) for tid, recs in raw.items() if isinstance(recs, list)}


# ---------------------------------------------------------------------------
# Phase 4.3 Two-Branch Tanım Generation Per-Unsur Persistence Helpers
# ---------------------------------------------------------------------------

def _tanim_base_dir(session_id: str, state_dir: Path | str = DEFAULT_STATE_STORE_DIR) -> Path:
    return Path(state_dir) / _safe_filename(session_id) / "tanim_generation"


def save_reference_mappings(
    session_id: str,
    mappings_by_id: Mapping[str, Mapping[str, Any]],
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> Path:
    path = _tanim_base_dir(session_id, state_dir) / "reference_mappings.json"
    return _write_json_atomic(
        path,
        {
            "session_id": session_id,
            "mappings_by_id": {str(k): dict(v) for k, v in mappings_by_id.items()},
        },
    )


def load_reference_mappings(
    session_id: str,
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> dict[str, dict[str, Any]]:
    path = _tanim_base_dir(session_id, state_dir) / "reference_mappings.json"
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        raw = doc.get("mappings_by_id") if isinstance(doc, dict) else None
        return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)} if isinstance(raw, dict) else {}
    except Exception:
        return {}


def save_target_historical_general_def(
    session_id: str,
    target_element_id: str,
    output_dict: Mapping[str, Any],
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> Path:
    base = _tanim_base_dir(session_id, state_dir) / "historical_general_defs"
    latest = base / f"{_safe_filename(target_element_id)}.json"
    _write_json_atomic(latest, dict(output_dict))
    run_id = _safe_filename(str(output_dict.get("branch_run_id") or "run"))
    _write_json_atomic(base / "history" / _safe_filename(target_element_id) / f"{run_id}.json", dict(output_dict))
    return latest


def load_session_historical_general_defs(
    session_id: str,
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> dict[str, dict[str, Any]]:
    folder = _tanim_base_dir(session_id, state_dir) / "historical_general_defs"
    if not folder.is_dir():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(folder.glob("*.json")):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                out[str(doc.get("target_element_id") or p.stem)] = doc
        except Exception:
            continue
    return out


def save_target_case_specific_adaptation(
    session_id: str,
    target_element_id: str,
    output_dict: Mapping[str, Any],
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> Path:
    base = _tanim_base_dir(session_id, state_dir) / "case_specific_adaptations"
    latest = base / f"{_safe_filename(target_element_id)}.json"
    _write_json_atomic(latest, dict(output_dict))
    run_id = _safe_filename(str(output_dict.get("branch_run_id") or "run"))
    _write_json_atomic(base / "history" / _safe_filename(target_element_id) / f"{run_id}.json", dict(output_dict))
    return latest


def load_session_case_specific_adaptations(
    session_id: str,
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> dict[str, dict[str, Any]]:
    folder = _tanim_base_dir(session_id, state_dir) / "case_specific_adaptations"
    if not folder.is_dir():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(folder.glob("*.json")):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                out[str(doc.get("target_element_id") or p.stem)] = doc
        except Exception:
            continue
    return out


def save_target_generated_tanim(
    session_id: str,
    target_element_id: str,
    record_dict: Mapping[str, Any],
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> Path:
    base = _tanim_base_dir(session_id, state_dir) / "generated_tanims"
    latest = base / f"{_safe_filename(target_element_id)}.json"
    _write_json_atomic(latest, dict(record_dict))
    run_id = _safe_filename(str(record_dict.get("tanim_run_id") or "run"))
    _write_json_atomic(base / "history" / _safe_filename(target_element_id) / f"{run_id}.json", dict(record_dict))
    return latest


def load_session_generated_tanims(
    session_id: str,
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> dict[str, dict[str, Any]]:
    folder = _tanim_base_dir(session_id, state_dir) / "generated_tanims"
    if not folder.is_dir():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(folder.glob("*.json")):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                out[str(doc.get("target_element_id") or p.stem)] = doc
        except Exception:
            continue
    return out


def save_tanim_reviews_and_approvals(
    session_id: str,
    decisions_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    approved_by_id: Mapping[str, Mapping[str, Any]],
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> Path:
    path = _tanim_base_dir(session_id, state_dir) / "reviews_and_approvals.json"
    return _write_json_atomic(
        path,
        {
            "schema_version": "tanim_review_v1",
            "session_id": session_id,
            "decisions_by_id": {str(k): [dict(x) for x in v] for k, v in decisions_by_id.items()},
            "approved_by_id": {str(k): dict(v) for k, v in approved_by_id.items()},
        },
    )


def load_tanim_reviews_and_approvals(
    session_id: str,
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    path = _tanim_base_dir(session_id, state_dir) / "reviews_and_approvals.json"
    if not path.is_file():
        return {}, {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            return {}, {}
        raw_dec = doc.get("decisions_by_id") or {}
        raw_app = doc.get("approved_by_id") or {}
        decs = {str(k): list(v) for k, v in raw_dec.items() if isinstance(v, list)}
        apps = {str(k): dict(v) for k, v in raw_app.items() if isinstance(v, dict)}
        return decs, apps
    except Exception:
        return {}, {}


def save_automated_workflow_checkpoint(
    session_id: str,
    checkpoint: Mapping[str, Any],
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> Path:
    """Persist compact Phase 4.5 automated workflow checkpoint atomically per session."""
    path = Path(state_dir) / _safe_filename(session_id) / "automated_tanim_workflow.json"
    return _write_json_atomic(path, dict(checkpoint))


def load_automated_workflow_checkpoint(
    session_id: str,
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> dict[str, Any] | None:
    """Load persisted Phase 4.5 automated workflow checkpoint if present and valid."""
    path = Path(state_dir) / _safe_filename(session_id) / "automated_tanim_workflow.json"
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else None
    except Exception:
        return None


def save_session(
    session: WorkbenchSession,
    *,
    label: str | None = None,
    sessions_dir: Path | str = DEFAULT_SESSIONS_DIR,
) -> Path:
    """Persist a complete developer session snapshot without modifying previous ones."""
    out_dir = Path(sessions_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = session.to_dict()
    if label:
        payload["label"] = label.strip()
    path = out_dir / f"{session.session_id}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def list_saved_sessions(sessions_dir: Path | str = DEFAULT_SESSIONS_DIR) -> list[dict[str, Any]]:
    base = Path(sessions_dir)
    if not base.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for p in sorted(base.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            pat_cfg = d.get("patent_retrieval_config") or {}
            items.append(
                {
                    "session_id": d.get("session_id", p.stem),
                    "label": d.get("label") or d.get("source_patent_code") or d.get("invention_title") or p.stem,
                    "entry_mode": d.get("entry_mode"),
                    "source_patent_code": d.get("source_patent_code"),
                    "retrieval_input_provenance": d.get("retrieval_input_provenance"),
                    "prompt_version": (d.get("extraction_config") or {}).get("prompt_version"),
                    "patent_model": pat_cfg.get("model_key"),
                    "patent_strategy": pat_cfg.get("retrieval_strategy"),
                    "updated_at": d.get("updated_at"),
                    "path": str(p).replace("\\", "/"),
                }
            )
        except Exception:
            continue
    return items


def load_saved_session(path_or_id: Path | str, *, sessions_dir: Path | str = DEFAULT_SESSIONS_DIR) -> WorkbenchSession:
    candidate = Path(path_or_id)
    if not candidate.is_file():
        candidate = Path(sessions_dir) / f"{path_or_id}.json"
    data = json.loads(candidate.read_text(encoding="utf-8"))
    return WorkbenchSession.from_dict(data)


def delete_saved_session(session_id: str, *, sessions_dir: Path | str = DEFAULT_SESSIONS_DIR) -> bool:
    p = Path(sessions_dir) / f"{session_id}.json"
    if p.is_file():
        p.unlink()
        return True
    return False


def compare_two_rankings(
    ranking_a: Sequence[Mapping[str, Any]],
    ranking_b: Sequence[Mapping[str, Any]],
    *,
    label_a: str = "Run A",
    label_b: str = "Run B",
    id_key: str = "candidate_id",
) -> dict[str, Any]:
    """Compute overlap, Jaccard similarity, and per-candidate rank changes."""
    pos_a = {str(r.get(id_key)): int(r.get("final_rank") or r.get("rank") or i) for i, r in enumerate(ranking_a, start=1) if r.get(id_key)}
    pos_b = {str(r.get(id_key)): int(r.get("final_rank") or r.get("rank") or i) for i, r in enumerate(ranking_b, start=1) if r.get(id_key)}
    meta_a = {str(r.get(id_key)): r for r in ranking_a if r.get(id_key)}
    meta_b = {str(r.get(id_key)): r for r in ranking_b if r.get(id_key)}

    set_a = set(pos_a)
    set_b = set(pos_b)
    overlap = set_a & set_b
    union = set_a | set_b
    jaccard = (len(overlap) / len(union)) if union else 0.0

    rows: list[dict[str, Any]] = []
    for cid in sorted(union, key=lambda x: (min(pos_a.get(x, 9999), pos_b.get(x, 9999)), x)):
        ra = pos_a.get(cid)
        rb = pos_b.get(cid)
        delta = (ra - rb) if (ra is not None and rb is not None) else None
        ref = meta_a.get(cid) or meta_b.get(cid) or {}
        rows.append(
            {
                "candidate_id": cid,
                "name": ref.get("element_name") or ref.get("patent_code") or cid,
                "title": ref.get("title") or "",
                f"{label_a}_rank": ra,
                f"{label_b}_rank": rb,
                "rank_delta_a_minus_b": delta,
                "presence": "both" if (ra and rb) else (f"{label_a}_only" if ra else f"{label_b}_only"),
            }
        )
    return {
        "count_a": len(set_a),
        "count_b": len(set_b),
        "overlap_count": len(overlap),
        "jaccard": round(jaccard, 4),
        "only_a_count": len(set_a - set_b),
        "only_b_count": len(set_b - set_a),
        "rows": rows,
    }


def export_rankings_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    """Export any list of ranking/comparison dicts as Excel-friendly UTF-8-SIG CSV."""
    if not rows:
        return ""
    keys: list[str] = []
    for row in rows:
        for k in row.keys():
            if k not in keys:
                keys.append(str(k))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=keys)
    writer.writeheader()
    for row in rows:
        flat = {
            k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
            for k, v in row.items()
        }
        writer.writerow(flat)
    return "\ufeff" + buf.getvalue()


# ---------------------------------------------------------------------------
# Phase 5 Claim Generation (İstemler) Atomic Persistence Helpers
# ---------------------------------------------------------------------------

def _claim_base_dir(session_id: str, state_dir: Path | str = DEFAULT_STATE_STORE_DIR) -> Path:
    return Path(state_dir) / _safe_filename(session_id) / "claim_generation"


def save_claim_generation_artifacts(
    session_id: str,
    *,
    input_snapshot: Mapping[str, Any] | None = None,
    feature_analysis: Mapping[str, Any] | None = None,
    claim_plan: Mapping[str, Any] | None = None,
    dependency_graph: Mapping[str, Any] | None = None,
    generation_result: Mapping[str, Any] | None = None,
    validation_report: Mapping[str, Any] | None = None,
    review_decisions: Sequence[Mapping[str, Any]] | None = None,
    istemler_text: str | None = None,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> Path:
    """Atomically persist Phase 5 intermediate and final outputs."""
    base = _claim_base_dir(session_id, state_dir)
    base.mkdir(parents=True, exist_ok=True)
    mapping: tuple[tuple[str, Any], ...] = (
        ("input_snapshot.json", input_snapshot),
        ("feature_analysis.json", feature_analysis),
        ("claim_plan.json", claim_plan),
        ("dependency_graph.json", dependency_graph),
        ("generation_result.json", generation_result),
        ("validation_report.json", validation_report),
        ("review_decisions.json", list(review_decisions) if review_decisions is not None else None),
    )
    for fname, payload in mapping:
        if payload is not None:
            _write_json_atomic(base / fname, payload)
    if istemler_text is not None:
        txt_path = base / "istemler.txt"
        tmp = txt_path.with_suffix(".txt.tmp")
        tmp.write_text(istemler_text, encoding="utf-8")
        tmp.replace(txt_path)
    return base


def load_claim_generation_artifacts(
    session_id: str,
    *,
    state_dir: Path | str = DEFAULT_STATE_STORE_DIR,
) -> dict[str, Any]:
    """Load persisted Phase 5 artifacts for a session without modifying Phase 4.5 files."""
    base = _claim_base_dir(session_id, state_dir)
    if not base.is_dir():
        return {}
    out: dict[str, Any] = {}
    for key, fname in (
        ("input_snapshot", "input_snapshot.json"),
        ("feature_analysis", "feature_analysis.json"),
        ("claim_plan", "claim_plan.json"),
        ("dependency_graph", "dependency_graph.json"),
        ("generation_result", "generation_result.json"),
        ("validation_report", "validation_report.json"),
        ("review_decisions", "review_decisions.json"),
    ):
        p = base / fname
        if p.is_file():
            try:
                out[key] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
    txt_p = base / "istemler.txt"
    if txt_p.is_file():
        try:
            out["istemler_text"] = txt_p.read_text(encoding="utf-8")
        except Exception:
            pass
    return out

