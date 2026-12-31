"""Runnable background worker CLI with transactional lease & input_version fencing."""

import argparse
import os
import time
from pathlib import Path
from typing import Any

from psycopg import Connection
from psycopg.rows import DictRow

from packages.drafting.claims import ProtectionTarget
from patent_api.config import DatabaseSettings, load_database_settings
from patent_api.db.connection import connect_database
from patent_api.main import PersistentWorkspaceService
from patent_api.repositories.project_repository import PostgresProjectRepository
from patent_api.worker import PostgresJobWorker, assert_job_fencing_on_conn


def check_input_version_on_conn(
    conn: Connection[DictRow],
    *,
    project_id: int,
    job_type: str,
    expected_ver: int,
) -> bool:
    """Authoritative input_version check executed inside a PostgreSQL transaction."""
    if job_type == "noop_health":
        return True
    repo = PostgresProjectRepository(conn)
    if job_type in {"technical_extraction", "visual_analysis"}:
        sources = repo.list_sources(project_id=project_id)
        if not sources:
            return False
        return max(int(s["id"]) for s in sources) == expected_ver
    if job_type in {"corporate_retrieval", "prior_art_analysis", "claim_assembly"}:
        latest = repo.get_latest_analysis_version(project_id=project_id)
        if latest is None:
            return False
        return int(latest["version_number"]) == expected_ver
    if job_type == "specification_generation":
        latest_draft = repo.get_latest_claim_draft(project_id=project_id)
        if latest_draft is None or latest_draft["status"] == "stale":
            return False
        return int(latest_draft["version_number"]) == expected_ver
    return True


def _make_fencing_guard(payload: dict[str, Any]):
    ctx = payload.get("_job_context")
    if not isinstance(ctx, dict):
        return None

    def _guard(conn: Connection[DictRow]) -> None:
        assert_job_fencing_on_conn(
            conn,
            job_id=int(ctx["job_id"]),
            worker_id=str(ctx["worker_id"]),
            fencing_token=int(ctx["fencing_token"]),
            is_version_current=lambda c: check_input_version_on_conn(
                c,
                project_id=int(ctx["project_id"]),
                job_type=str(ctx["job_type"]),
                expected_ver=int(ctx["input_version"]),
            ),
        )

    return _guard


def build_default_handlers(
    settings: DatabaseSettings | None = None,
    *,
    storage_root: Path | None = None,
) -> dict[str, Any]:
    """Register durable handlers with transactional domain-commit fencing."""
    handlers: dict[str, Any] = {
        "noop_health": lambda payload: {"ok": True, "echo": payload},
    }
    if settings is None:
        return handlers

    root = storage_root or Path(os.getenv("PATENT_STORAGE_ROOT", "storage/projects"))
    service = PersistentWorkspaceService(settings, storage_root=root)

    def _handle_extraction(payload: dict[str, Any]) -> dict[str, Any]:
        return service.run_extraction(
            project_key=str(payload["project_key"]),
            actor_id=str(payload["actor_id"]),
            fencing_guard=_make_fencing_guard(payload),
        )

    def _handle_retrieval(payload: dict[str, Any]) -> dict[str, Any]:
        return service.run_corporate_retrieval(
            project_key=str(payload["project_key"]),
            actor_id=str(payload["actor_id"]),
            top_k=int(payload.get("top_k", 5)),
            representation_type=str(payload.get("representation_type", "B")),
            fencing_guard=_make_fencing_guard(payload),
        )

    def _handle_claim_assembly(payload: dict[str, Any]) -> dict[str, Any]:
        targets = tuple(
            ProtectionTarget.model_validate(t, strict=False) for t in payload["targets"]
        )
        return service.approve_strategy_and_assemble(
            project_key=str(payload["project_key"]),
            targets=targets,
            actor_id=str(payload["actor_id"]),
            fencing_guard=_make_fencing_guard(payload),
        )

    def _handle_visual(payload: dict[str, Any]) -> dict[str, Any]:
        return service.run_visual_analysis(
            project_key=str(payload["project_key"]),
            source_id=str(payload["source_id"]),
            figure_number=str(payload.get("figure_number", "1")),
            caption_or_hints=str(payload.get("caption_or_hints", "")),
            actor_id=str(payload["actor_id"]),
            fencing_guard=_make_fencing_guard(payload),
        )

    def _handle_prior_art(payload: dict[str, Any]) -> dict[str, Any]:
        return service.run_prior_art_analysis(
            project_key=str(payload["project_key"]),
            reference_doc_label=str(payload["reference_doc_label"]),
            reference_text=str(payload["reference_text"]),
            actor_id=str(payload["actor_id"]),
            fencing_guard=_make_fencing_guard(payload),
        )

    def _handle_specification(payload: dict[str, Any]) -> dict[str, Any]:
        return service.generate_specification(
            project_key=str(payload["project_key"]),
            jurisdiction=str(payload.get("jurisdiction", "TR-SMK")),
            actor_id=str(payload["actor_id"]),
            fencing_guard=_make_fencing_guard(payload),
        )

    handlers["technical_extraction"] = _handle_extraction
    handlers["corporate_retrieval"] = _handle_retrieval
    handlers["claim_assembly"] = _handle_claim_assembly
    handlers["visual_analysis"] = _handle_visual
    handlers["prior_art_analysis"] = _handle_prior_art
    handlers["specification_generation"] = _handle_specification
    return handlers


def build_input_version_checker(settings: DatabaseSettings):
    """Verify job input_version is still current for ALL domain job types."""

    def _is_current(job: dict[str, Any]) -> bool:
        with connect_database(settings, autocommit=False) as conn:
            return check_input_version_on_conn(
                conn,
                project_id=int(job["project_id"]),
                job_type=str(job["job_type"]),
                expected_ver=int(job.get("input_version", 1)),
            )

    return _is_current


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Patent Drafting durable PostgreSQL worker.")
    parser.add_argument("--worker-id", default="patent-worker-1")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)

    settings = load_database_settings(args.env_file, allow_missing_env_file=True)
    worker = PostgresJobWorker(
        settings,
        worker_id=args.worker_id,
        handlers=build_default_handlers(settings),
        version_checker=build_input_version_checker(settings),
    )

    if args.once:
        worker.process_one()
        return 0

    while True:
        processed = worker.process_one()
        if not processed:
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
