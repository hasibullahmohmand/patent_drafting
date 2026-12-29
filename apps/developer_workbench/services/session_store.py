"""Persistent developer session storage, replay, side-by-side comparison & exports."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from apps.developer_workbench.state.session_state import WorkbenchSession

DEFAULT_SESSIONS_DIR = Path("evaluations/developer_workbench/sessions")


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
