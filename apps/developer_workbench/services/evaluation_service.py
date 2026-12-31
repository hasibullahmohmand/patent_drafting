"""Offline benchmark loader, compatible-qrels metric evaluator & blinded review store."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

from packages.evaluation.metrics import (
    DEFAULT_EVAL_KS,
    PRIMARY_RELEVANCE_THRESHOLD,
    evaluate_ranking_set,
)

DEFAULT_REVIEWS_DIR = Path("evaluations/developer_workbench/reviews")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_load_json(path: Path) -> Any | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def discover_offline_benchmarks(evals_root: Path | str = Path("evaluations/retrieval")) -> dict[str, Any]:
    """Discover existing Phase 3.2, 3.3, 3.4, and 3.5 benchmark artifacts offline."""
    root = Path(evals_root)
    p32 = root / "phase_3_2" / "semantic_baseline_v1"
    p33 = root / "phase_3_3" / "hybrid_baseline_v1"
    p34 = root / "phase_3_4" / "cross_encoder_v1"
    p35 = root / "phase_3_5"

    p35_runs: list[dict[str, Any]] = []
    if p35.is_dir():
        for child in sorted(p35.iterdir()):
            if child.is_dir() and ((child / "summary.json").is_file() or (child / "checkpoint.json").is_file()):
                p35_runs.append(
                    {
                        "run_name": child.name,
                        "path": str(child).replace("\\", "/"),
                        "has_summary": (child / "summary.json").is_file(),
                        "has_checkpoint": (child / "checkpoint.json").is_file(),
                    }
                )

    charts_34 = (
        sorted(str(p).replace("\\", "/") for p in (p34 / "charts").glob("*.svg"))
        if (p34 / "charts").is_dir()
        else []
    )
    return {
        "phase_3_2": {
            "exists": p32.is_dir(),
            "path": str(p32).replace("\\", "/"),
            "patent_queries": _safe_load_json(p32 / "patent_level" / "queries.json"),
            "element_queries": _safe_load_json(p32 / "element_level" / "queries.json"),
            "patent_comparison": _safe_load_json(p32 / "patent_level" / "model_comparison.json"),
            "element_comparison": _safe_load_json(p32 / "element_level" / "model_comparison.json"),
            "patent_qrels_v1": _safe_load_json(p32 / "patent_level" / "qrels.json"),
            "element_qrels_v1": _safe_load_json(p32 / "element_level" / "qrels.json"),
        },
        "phase_3_3": {
            "exists": p33.is_dir(),
            "path": str(p33).replace("\\", "/"),
            "patent_comparison": _safe_load_json(p33 / "patent_level" / "model_comparison.json"),
            "element_comparison": _safe_load_json(p33 / "element_level" / "model_comparison.json"),
            "patent_qrels_v2": _safe_load_json(p33 / "patent_level" / "qrels_v2.json"),
            "element_qrels_v2": _safe_load_json(p33 / "element_level" / "qrels_v2.json"),
        },
        "phase_3_4": {
            "exists": p34.is_dir(),
            "path": str(p34).replace("\\", "/"),
            "summary": _safe_load_json(p34 / "benchmark_summary.json"),
            "depth_sensitivity": _safe_load_json(p34 / "depth_sensitivity.json"),
            "patent_comparison": _safe_load_json(p34 / "patent_level" / "model_comparison.json"),
            "element_comparison": _safe_load_json(p34 / "element_level" / "model_comparison.json"),
            "patent_qrels_v3": _safe_load_json(p34 / "patent_level" / "qrels_v3.json"),
            "element_qrels_v3": _safe_load_json(p34 / "element_level" / "qrels_v3.json"),
            "charts": charts_34,
        },
        "phase_3_5_runs": p35_runs,
    }


def evaluate_query_if_compatible(
    *,
    query_id: str | None,
    ranked_candidate_ids: Sequence[str],
    qrels_by_query: Mapping[str, Mapping[str, int | None]] | None,
    scope_patent_ids: Sequence[int] | None = None,
    candidate_patent_id_map: Mapping[str, int] | None = None,
    ks: Sequence[int] = DEFAULT_EVAL_KS,
) -> dict[str, Any]:
    """Compute metrics ONLY when compatible qrels exist; never treat unjudged as irrelevant.

    When ``scope_patent_ids`` is given, distinguishes **end_to_end_pooled** recall
    (against full eligible corpus qrels) from **within_scope** recall (restricted
    to judged candidates belonging to ``scope_patent_ids``).
    """
    if not query_id or not qrels_by_query or query_id not in qrels_by_query:
        return {
            "metrics_status": "UNAVAILABLE",
            "reason": (
                "No compatible relevance judgments (qrels) exist for this query. "
                "Metrics are intentionally unavailable rather than treating unjudged items as irrelevant."
            ),
            "end_to_end_pooled": None,
            "within_scope": None,
        }

    q_qrels = dict(qrels_by_query[query_id])
    e2e = evaluate_ranking_set(
        {query_id: list(ranked_candidate_ids)},
        {query_id: q_qrels},
        ks=ks,
        threshold=PRIMARY_RELEVANCE_THRESHOLD,
    )
    within_scope_result = None
    if scope_patent_ids is not None and candidate_patent_id_map is not None:
        allowed_pids = {int(pid) for pid in scope_patent_ids}
        scoped_qrels = {
            cid: grade
            for cid, grade in q_qrels.items()
            if cid in candidate_patent_id_map and int(candidate_patent_id_map[cid]) in allowed_pids
        }
        within_scope_result = evaluate_ranking_set(
            {query_id: list(ranked_candidate_ids)},
            {query_id: scoped_qrels},
            ks=ks,
            threshold=PRIMARY_RELEVANCE_THRESHOLD,
        )["overall"]

    return {
        "metrics_status": "AVAILABLE",
        "query_id": query_id,
        "end_to_end_pooled": e2e["overall"],
        "within_scope": within_scope_result,
    }


def prepare_blinded_review_items(
    csv_path: Path | str,
    *,
    limit: int = 50,
    seed: int = 42,
    only_pending: bool = True,
) -> list[dict[str, str]]:
    """Load review rows while STRIPPING method, ranks, and scoring information."""
    path = Path(csv_path)
    if not path.is_file():
        return []
    blinded: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            status = str(row.get("human_review_status") or "").strip().lower()
            if only_pending and status not in {"", "pending", "unjudged"}:
                continue
            blinded.append(
                {
                    "query_id": str(row.get("query_id") or ""),
                    "query_text": str(row.get("query_text") or ""),
                    "candidate_id": str(row.get("candidate_id") or ""),
                    "candidate_name": str(row.get("candidate_name") or ""),
                    "candidate_technical_context": str(row.get("candidate_technical_context") or ""),
                    # Strictly omit proposed_relevance_grade, ranks, retrieval_method, and scores!
                }
            )
    rng = random.Random(seed)
    rng.shuffle(blinded)
    return blinded[: max(1, int(limit))]


def save_developer_review_annotation(
    *,
    dataset_name: str,
    query_id: str,
    candidate_id: str,
    grade: int,
    notes: str = "",
    reviewer_role: str = "developer",
    reviews_dir: Path | str = DEFAULT_REVIEWS_DIR,
) -> dict[str, Any]:
    """Save blinded 0–3 annotation distinguishing developer vs domain-expert roles."""
    if grade not in (0, 1, 2, 3):
        raise ValueError(f"Relevance grade must be in 0..3, got {grade!r}.")
    if reviewer_role not in {"developer", "domain_expert"}:
        raise ValueError(f"reviewer_role must be 'developer' or 'domain_expert', got {reviewer_role!r}.")

    out_dir = Path(reviews_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(c if (c.isalnum() or c in "_-") else "_" for c in dataset_name)
    out_path = out_dir / f"{safe_name}_annotations.json"

    existing: dict[str, Any] = (
        json.loads(out_path.read_text(encoding="utf-8"))
        if out_path.is_file()
        else {"dataset_name": dataset_name, "annotations": {}}
    )
    record = {
        "query_id": query_id,
        "candidate_id": candidate_id,
        "relevance_grade": int(grade),
        "notes": notes.strip(),
        "reviewer_role": reviewer_role,
        "judgment_source": "expert_assessment" if reviewer_role == "domain_expert" else "developer_review",
        "human_review_status": "confirmed" if reviewer_role == "domain_expert" else "developer_provisional",
        "updated_at": _utc_now_iso(),
    }
    existing["annotations"][f"{query_id}||{candidate_id}"] = record
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    return record


def export_annotations_csv(
    dataset_name: str,
    *,
    reviews_dir: Path | str = DEFAULT_REVIEWS_DIR,
) -> str:
    safe_name = "".join(c if (c.isalnum() or c in "_-") else "_" for c in dataset_name)
    path = Path(reviews_dir) / f"{safe_name}_annotations.json"
    if not path.is_file():
        return ""
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = list((data.get("annotations") or {}).values())
    if not rows:
        return ""
    import io

    buf = io.StringIO()
    cols = [
        "query_id", "candidate_id", "relevance_grade",
        "reviewer_role", "judgment_source", "human_review_status",
        "notes", "updated_at",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    writer.writerows(rows)
    return "\ufeff" + buf.getvalue()
