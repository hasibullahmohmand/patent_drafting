"""PostgreSQL integration tests for DEV-018–042 project workspace persistence."""

from pathlib import Path

from patent_api.db.connection import connect_database
from patent_api.db.migrations import discover_migrations, run_migrations
from patent_api.repositories.project_repository import PostgresProjectRepository


def test_project_workspace_migration_and_repository_round_trip(
    isolated_database_settings,
):
    with connect_database(isolated_database_settings, autocommit=True) as conn:
        run_migrations(conn, discover_migrations(Path("deploy/migrations")))

    with connect_database(isolated_database_settings, autocommit=False) as conn:
        repo = PostgresProjectRepository(conn)
        project = repo.create_project(
            project_key="PRJ-001",
            title="Sıcaklık Ölçüm Sistemi",
            owner_id="expert-1",
            technical_field="Havacılık Sensörleri",
            data_classification="restricted",
        )
        assert project["id"] > 0
        assert project["lifecycle_state"] == "draft"

        fetched = repo.get_project_by_key("PRJ-001")
        assert fetched is not None
        assert fetched["title"] == "Sıcaklık Ölçüm Sistemi"

        src = repo.register_source(
            project_id=project["id"],
            source_key="src-1",
            source_type="document",
            file_name="disclosure.md",
            media_type="text/markdown",
            size_bytes=256,
            sha256="a" * 64,
            version=1,
            storage_ref="storage/projects/PRJ-001/a.md",
            parse_status="parsed",
        )
        assert src["id"] > 0

        analysis = repo.save_analysis_version(
            project_id=project["id"],
            version_number=1,
            status="approved",
            knowledge_snapshot={"elements": [{"element_id": "el-1"}]},
            approved_by="expert-1",
        )
        assert analysis["approved_by"] == "expert-1"

        job1, created1 = repo.enqueue_job(
            project_id=project["id"],
            job_type="extract",
            idempotency_key="extract-v1",
            payload={"source_key": "src-1"},
        )
        job2, created2 = repo.enqueue_job(
            project_id=project["id"],
            job_type="extract",
            idempotency_key="extract-v1",
        )
        assert created1 is True
        assert created2 is False
        assert job1["id"] == job2["id"]

        audit_id = repo.record_audit(
            project_id=project["id"],
            actor_id="expert-1",
            action="approve_analysis",
            target_type="analysis_version",
            target_id=str(analysis["id"]),
        )
        assert audit_id > 0
        conn.commit()

    # Verify DEV-049 durable background worker claims & completes the enqueued job
    from patent_api.worker import PostgresJobWorker

    with connect_database(isolated_database_settings, autocommit=False) as conn:
        worker = PostgresJobWorker(
            conn,
            worker_id="worker-test-1",
            handlers={"extract": lambda payload: {"processed_source": payload["source_key"]}},
        )
        assert worker.process_one() is True
        assert worker.process_one() is False
        row = conn.execute(
            "SELECT status, result, attempt_count FROM workspace.workflow_jobs WHERE id = %s",
            (job1["id"],),
        ).fetchone()
        assert row is not None
        assert row["status"] == "completed"
        assert row["result"] == {"processed_source": "src-1"}
        assert row["attempt_count"] == 1
        conn.commit()
