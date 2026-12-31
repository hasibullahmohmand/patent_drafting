"""Lease-fenced durable PostgreSQL background job worker (Package L / DEV-049)."""

import threading
from collections.abc import Callable
from typing import Any

from psycopg import Connection
from psycopg.rows import DictRow
from psycopg.types.json import Jsonb

from packages.governance.security import sanitize_log_text
from patent_api.config import DatabaseSettings
from patent_api.db.connection import connect_database


class FencingViolationError(RuntimeError):
    """Raised when a worker loses its lease/fencing_token or input_version before domain commit."""


def assert_job_fencing_on_conn(
    conn: Connection[DictRow],
    *,
    job_id: int,
    worker_id: str,
    fencing_token: int,
    is_version_current: Callable[[Connection[DictRow]], bool] | None = None,
) -> None:
    """Atomically lock and verify job lease, fencing_token & input_version in the SAME txn.

    Must be called inside the domain write transaction immediately before committing
    domain rows so a worker that lost its lease or computed against a stale version
    can NEVER publish stale domain mutations.
    """
    row = conn.execute(
        """
        SELECT id
        FROM workspace.workflow_jobs
        WHERE id = %s
          AND lease_owner = %s
          AND fencing_token = %s
          AND status = 'running'
          AND (lease_expires_at IS NULL OR lease_expires_at >= now())
        FOR UPDATE
        """,
        (job_id, worker_id, fencing_token),
    ).fetchone()
    if row is None:
        raise FencingViolationError(
            f"Worker '{worker_id}' lost lease or fencing_token={fencing_token} "
            f"for job {job_id} before domain commit."
        )
    if is_version_current is not None and not is_version_current(conn):
        raise FencingViolationError(
            f"Job {job_id} input_version was superseded before domain commit."
        )


class PostgresJobWorker:
    """Durable worker using monotonic fencing tokens, live heartbeats, and version fencing.

    Transaction 1 (claim): atomically acquires lease and increments fencing_token, then commits.
    Execution: runs handler strictly OUTSIDE any database transaction with background heartbeat.
    Transaction 2 (publish): verifies input_version (if checker configured) and writes result
    ONLY if (id, lease_owner, fencing_token) still match.
    """

    def __init__(
        self,
        connection_or_settings: Connection[DictRow] | DatabaseSettings,
        *,
        worker_id: str,
        handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]],
        version_checker: Callable[[dict[str, Any]], bool] | None = None,
        heartbeat_interval_seconds: float = 30.0,
    ) -> None:
        self._settings: DatabaseSettings | None = None
        self._connection: Connection[DictRow] | None = None
        if isinstance(connection_or_settings, DatabaseSettings):
            self._settings = connection_or_settings
        else:
            if connection_or_settings.autocommit:
                raise ValueError("Worker requires a transactional connection.")
            self._connection = connection_or_settings
        self._worker_id = worker_id
        self._handlers = handlers
        self._version_checker = version_checker
        self._heartbeat_interval = heartbeat_interval_seconds

    def _claim_on_conn(
        self,
        conn: Connection[DictRow],
        *,
        lease_seconds: int = 300,
    ) -> dict[str, Any] | None:
        row = conn.execute(
            """
            UPDATE workspace.workflow_jobs
            SET status = 'running',
                lease_owner = %s,
                lease_expires_at = now() + make_interval(secs => %s),
                attempt_count = attempt_count + 1,
                fencing_token = fencing_token + 1,
                updated_at = now()
            WHERE id = (
                SELECT id
                FROM workspace.workflow_jobs
                WHERE (
                    status = 'pending'
                    OR (status = 'running' AND lease_expires_at < now())
                )
                  AND attempt_count < max_attempts
                ORDER BY id
                FOR UPDATE SKIP LOCKED
                LIMIT 1
            )
            RETURNING id, project_id, job_type, idempotency_key, status,
                      payload, attempt_count, max_attempts, lease_owner,
                      fencing_token, input_version
            """,
            (self._worker_id, lease_seconds),
        ).fetchone()
        return dict(row) if row is not None else None

    def claim_next_job(self, *, lease_seconds: int = 300) -> dict[str, Any] | None:
        if self._settings is not None:
            with connect_database(self._settings, autocommit=False) as conn:
                job = self._claim_on_conn(conn, lease_seconds=lease_seconds)
                conn.commit()
                return job
        assert self._connection is not None
        return self._claim_on_conn(self._connection, lease_seconds=lease_seconds)

    def heartbeat(
        self,
        *,
        job_id: int,
        fencing_token: int,
        extend_seconds: int = 300,
    ) -> bool:
        sql = """
            UPDATE workspace.workflow_jobs
            SET lease_expires_at = now() + make_interval(secs => %s),
                updated_at = now()
            WHERE id = %s
              AND lease_owner = %s
              AND fencing_token = %s
              AND status = 'running'
        """
        params = (extend_seconds, job_id, self._worker_id, fencing_token)
        if self._settings is not None:
            with connect_database(self._settings, autocommit=False) as conn:
                cur = conn.execute(sql, params)
                conn.commit()
                return cur.rowcount == 1
        assert self._connection is not None
        return self._connection.execute(sql, params).rowcount == 1

    def publish_result(
        self,
        *,
        job_id: int,
        fencing_token: int,
        result: dict[str, Any],
    ) -> bool:
        """Atomically publish result only if this worker still holds the exact fencing token."""
        sql = """
            UPDATE workspace.workflow_jobs
            SET status = 'completed',
                result = %s,
                error_message = NULL,
                updated_at = now()
            WHERE id = %s
              AND lease_owner = %s
              AND fencing_token = %s
              AND status = 'running'
        """
        params = (Jsonb(result), job_id, self._worker_id, fencing_token)
        if self._settings is not None:
            with connect_database(self._settings, autocommit=False) as conn:
                cur = conn.execute(sql, params)
                conn.commit()
                return cur.rowcount == 1
        assert self._connection is not None
        return self._connection.execute(sql, params).rowcount == 1

    def publish_failure(
        self,
        *,
        job_id: int,
        fencing_token: int,
        attempt_count: int,
        max_attempts: int,
        error_message: str,
    ) -> bool:
        next_status = "failed" if attempt_count >= max_attempts else "pending"
        sanitized = sanitize_log_text(error_message)[:500]
        sql = """
            UPDATE workspace.workflow_jobs
            SET status = %s,
                error_message = %s,
                lease_owner = NULL,
                lease_expires_at = NULL,
                updated_at = now()
            WHERE id = %s
              AND lease_owner = %s
              AND fencing_token = %s
              AND status = 'running'
        """
        params = (next_status, sanitized, job_id, self._worker_id, fencing_token)
        if self._settings is not None:
            with connect_database(self._settings, autocommit=False) as conn:
                cur = conn.execute(sql, params)
                conn.commit()
                return cur.rowcount == 1
        assert self._connection is not None
        return self._connection.execute(sql, params).rowcount == 1

    def process_one(self, *, lease_seconds: int = 300) -> bool:
        job = self.claim_next_job(lease_seconds=lease_seconds)
        if job is None:
            return False

        job_id = int(job["id"])
        token = int(job["fencing_token"])
        handler = self._handlers.get(job["job_type"])
        if handler is None:
            self.publish_failure(
                job_id=job_id,
                fencing_token=token,
                attempt_count=int(job["max_attempts"]),
                max_attempts=int(job["max_attempts"]),
                error_message=f"No handler registered for {job['job_type']}",
            )
            return True

        stop_hb = threading.Event()
        hb_thread: threading.Thread | None = None
        if self._settings is not None and self._heartbeat_interval > 0:
            def _hb_loop() -> None:
                while not stop_hb.wait(self._heartbeat_interval):
                    try:
                        still_owned = self.heartbeat(
                            job_id=job_id,
                            fencing_token=token,
                            extend_seconds=lease_seconds,
                        )
                        if not still_owned:
                            break
                    except Exception:
                        break

            hb_thread = threading.Thread(target=_hb_loop, daemon=True)
            hb_thread.start()

        try:
            if self._version_checker is not None and not self._version_checker(job):
                self.publish_failure(
                    job_id=job_id,
                    fencing_token=token,
                    attempt_count=int(job["max_attempts"]),
                    max_attempts=int(job["max_attempts"]),
                    error_message=(
                        f"Stale input_version={job.get('input_version')} superseded "
                        "before execution."
                    ),
                )
                return True

            enriched_payload = {
                **dict(job["payload"] or {}),
                "_job_context": {
                    "job_id": job_id,
                    "project_id": int(job["project_id"]),
                    "job_type": str(job["job_type"]),
                    "worker_id": self._worker_id,
                    "fencing_token": token,
                    "input_version": int(job.get("input_version", 1)),
                },
            }
            result = handler(enriched_payload)

            if self._version_checker is not None and not self._version_checker(job):
                self.publish_failure(
                    job_id=job_id,
                    fencing_token=token,
                    attempt_count=int(job["max_attempts"]),
                    max_attempts=int(job["max_attempts"]),
                    error_message=(
                        f"Stale input_version={job.get('input_version')} superseded "
                        "before publish."
                    ),
                )
                return True

            self.publish_result(job_id=job_id, fencing_token=token, result=result)
        except FencingViolationError as exc:
            self.publish_failure(
                job_id=job_id,
                fencing_token=token,
                attempt_count=int(job["max_attempts"]),
                max_attempts=int(job["max_attempts"]),
                error_message=str(exc),
            )
        except Exception as exc:
            self.publish_failure(
                job_id=job_id,
                fencing_token=token,
                attempt_count=int(job["attempt_count"]),
                max_attempts=int(job["max_attempts"]),
                error_message=str(exc),
            )
        finally:
            stop_hb.set()
            if hb_thread is not None:
                hb_thread.join(timeout=1.0)
        return True
