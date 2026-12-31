"""FastAPI HTTP integration & fenced PostgreSQL worker concurrency tests (Packages J, L)."""

import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient
from patent_api.auth import AuthBoundary
from patent_api.db.connection import connect_database
from patent_api.db.migrations import discover_migrations, run_migrations
from patent_api.main import create_app
from patent_api.repositories.project_repository import PostgresProjectRepository
from patent_api.worker import PostgresJobWorker


def test_fastapi_http_e2e_persistence_across_restart_and_auth(
    isolated_database_settings,
    tmp_path,
):
    with connect_database(isolated_database_settings, autocommit=True) as conn:
        run_migrations(conn, discover_migrations(Path("deploy/migrations")))

    auth = AuthBoundary(
        mode="token",
        api_tokens={"tok-expert-1": "expert-1", "tok-other": "expert-2"},
    )
    app1 = create_app(
        settings=isolated_database_settings,
        auth=auth,
        storage_root=tmp_path / "projects",
    )
    client1 = TestClient(app1)

    assert client1.get("/health").status_code == 200
    assert client1.get("/ready").json()["database"] == "connected"

    # Spoofed/missing auth MUST be rejected with 401
    assert (
        client1.post(
            "/projects",
            json={"project_key": "PRJ-HTTP-1", "title": "Test"},
            headers={"X-Actor-Id": "expert-1"},
        ).status_code
        == 401
    )

    h1 = {"Authorization": "Bearer tok-expert-1"}
    h2 = {"Authorization": "Bearer tok-other"}

    # Create project
    resp = client1.post(
        "/projects",
        json={"project_key": "PRJ-HTTP-1", "title": "Sıcaklık Ölçüm Sistemi"},
        headers=h1,
    )
    assert resp.status_code == 200

    # Cross-user access denied (403)
    assert client1.get("/projects/PRJ-HTTP-1", headers=h2).status_code == 403

    # Upload & parse document
    up = client1.post(
        "/projects/PRJ-HTTP-1/sources",
        files={"file": ("disclosure.md", b"# Alan\n\nSensor sicaklik olcer.", "text/markdown")},
        headers=h1,
    )
    assert up.status_code == 200
    span = up.json()["spans"][0]

    # Simulate FULL API process restart: brand new FastAPI app instance against same DB!
    app2 = create_app(
        settings=isolated_database_settings,
        auth=auth,
        storage_root=tmp_path / "projects",
    )
    client2 = TestClient(app2)
    persisted = client2.get("/projects/PRJ-HTTP-1", headers=h1)
    assert persisted.status_code == 200
    assert persisted.json()["sources_count"] == 1
    assert persisted.json()["workflow_stage"] == "invention_analysis"

    # Approve technical analysis
    snap_payload = {
        "project_key": "PRJ-HTTP-1",
        "version_number": 1,
        "title": "Sıcaklık Ölçüm Sistemi",
        "elements": [
            {
                "element_id": "el-sensor",
                "canonical_name": "Sensör",
                "technical_function": "sıcaklık ölçer",
                "evidence": [
                    {
                        "source_reference": {
                            "source_id": span["source_id"],
                            "original_location": span["span_id"],
                        },
                        "evidence_type": "explicit_text",
                        "excerpt": span["text"],
                    }
                ],
            }
        ],
    }
    ap = client2.post(
        "/projects/PRJ-HTTP-1/analysis/approve",
        json=snap_payload,
        headers=h1,
    )
    assert ap.status_code == 200
    assert ap.json()["approved_by"] == "expert-1"

    # Terminology is an input condition of claim assembly
    term = client2.post(
        "/projects/PRJ-HTTP-1/terminology/review",
        json={
            "element_id": "el-sensor",
            "canonical_term": snap_payload["elements"][0]["canonical_name"],
            "definition_text": "Ölçüm yapan sensör.",
            "decision": "approved",
        },
        headers=h1,
    )
    assert term.status_code == 200, term.text

    # Assemble claims
    asm = client2.post(
        "/projects/PRJ-HTTP-1/strategy/assemble",
        json={
            "targets": [
                {
                    "target_id": "t-1",
                    "title": "Sensör yapısı",
                    "priority": "essential",
                    "element_ids": ["el-sensor"],
                }
            ]
        },
        headers=h1,
    )
    assert asm.status_code == 200
    assert asm.json()["validation"]["passed"] is True

    # Final DOCX export before final approval MUST fail (400), preview succeeds (200)
    assert client2.get("/projects/PRJ-HTTP-1/claims/export", headers=h1).status_code == 400
    prev = client2.get("/projects/PRJ-HTTP-1/claims/export?preview=true", headers=h1)
    assert prev.status_code == 200

    # Final approval & approved DOCX download
    fin = client2.post("/projects/PRJ-HTTP-1/claims/approve", headers=h1)
    assert fin.status_code == 200
    docx_resp = client2.get("/projects/PRJ-HTTP-1/claims/export", headers=h1)
    assert docx_resp.status_code == 200
    docx_file = tmp_path / "downloaded.docx"
    docx_file.write_bytes(docx_resp.content)
    with zipfile.ZipFile(docx_file, "r") as zf:
        assert "ONAYLI" in zf.read("word/document.xml").decode("utf-8")


def test_worker_lease_fencing_and_concurrent_claim_exclusivity(
    isolated_database_settings,
):
    with connect_database(isolated_database_settings, autocommit=True) as conn:
        run_migrations(conn, discover_migrations(Path("deploy/migrations")))

    with connect_database(isolated_database_settings, autocommit=False) as conn:
        repo = PostgresProjectRepository(conn)
        proj = repo.create_project(
            project_key="PRJ-W",
            title="Worker Test",
            owner_id="expert-1",
        )
        job, _ = repo.enqueue_job(
            project_id=proj["id"],
            job_type="extract",
            idempotency_key="job-1",
            payload={"k": "v"},
        )
        conn.commit()

    # Two concurrent workers race to claim the single job: exactly ONE wins!
    w1 = PostgresJobWorker(
        isolated_database_settings,
        worker_id="worker-1",
        handlers={"extract": lambda p: {"by": "w1"}},
    )
    w2 = PostgresJobWorker(
        isolated_database_settings,
        worker_id="worker-2",
        handlers={"extract": lambda p: {"by": "w2"}},
    )
    barrier = threading.Barrier(2, timeout=10)

    def race(worker):
        barrier.wait()
        return worker.claim_next_job(lease_seconds=300)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(race, w1)
        f2 = pool.submit(race, w2)
        c1, c2 = f1.result(timeout=15), f2.result(timeout=15)

    winners = [c for c in (c1, c2) if c is not None]
    assert len(winners) == 1
    stale_token = winners[0]["fencing_token"]
    stale_worker = w1 if c1 is not None else w2
    fresh_worker = w2 if c1 is not None else w1

    # Simulate lease expiry: fresh_worker reclaims job with a HIGHER fencing_token!
    with connect_database(isolated_database_settings, autocommit=False) as conn:
        conn.execute(
            "UPDATE workspace.workflow_jobs "
            "SET lease_expires_at = now() - interval '10 seconds' WHERE id = %s",
            (job["id"],),
        )
        conn.commit()

    reclaimed = fresh_worker.claim_next_job(lease_seconds=300)
    assert reclaimed is not None
    assert reclaimed["fencing_token"] == stale_token + 1

    # Stale worker tries to publish result -> MUST be rejected (False)!
    assert (
        stale_worker.publish_result(
            job_id=job["id"],
            fencing_token=stale_token,
            result={"by": "stale"},
        )
        is False
    )

    # Fresh worker publishes with current fencing_token -> succeeds!
    assert (
        fresh_worker.publish_result(
            job_id=job["id"],
            fencing_token=reclaimed["fencing_token"],
            result={"by": "fresh"},
        )
        is True
    )
