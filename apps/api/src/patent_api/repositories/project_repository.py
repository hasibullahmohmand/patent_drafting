"""PostgreSQL repository for persistent project workspace aggregates (V1 Integrated)."""

from typing import Any

from psycopg import Connection
from psycopg.rows import DictRow
from psycopg.types.json import Jsonb


class PostgresProjectRepository:
    """Persist projects, sources, spans, versions, retrieval, terminology, drafts, deps, jobs."""

    def __init__(self, connection: Connection[DictRow]) -> None:
        if connection.autocommit:
            raise ValueError("Project repository requires a transactional connection.")
        self._connection = connection

    def create_project(
        self,
        *,
        project_key: str,
        title: str,
        owner_id: str,
        technical_field: str | None = None,
        data_classification: str = "restricted",
    ) -> dict[str, Any]:
        row = self._connection.execute(
            """
            INSERT INTO workspace.projects (
                project_key, title, technical_field, data_classification, owner_id
            )
            VALUES (%s, %s, %s, %s, %s)
            RETURNING id, project_key, title, technical_field, lifecycle_state,
                      data_classification, owner_id, created_at, updated_at
            """,
            (project_key, title, technical_field, data_classification, owner_id),
        ).fetchone()
        assert row is not None
        return dict(row)

    def get_project_by_key(self, project_key: str) -> dict[str, Any] | None:
        row = self._connection.execute(
            """
            SELECT id, project_key, title, technical_field, lifecycle_state,
                   data_classification, owner_id, created_at, updated_at
            FROM workspace.projects
            WHERE project_key = %s
            """,
            (project_key,),
        ).fetchone()
        return dict(row) if row is not None else None

    def list_projects(self, *, owner_id: str | None = None) -> list[dict[str, Any]]:
        if owner_id is not None:
            rows = self._connection.execute(
                """
                SELECT id, project_key, title, technical_field, lifecycle_state,
                       data_classification, owner_id, created_at, updated_at
                FROM workspace.projects
                WHERE owner_id = %s
                ORDER BY id DESC
                """,
                (owner_id,),
            ).fetchall()
        else:
            rows = self._connection.execute(
                """
                SELECT id, project_key, title, technical_field, lifecycle_state,
                       data_classification, owner_id, created_at, updated_at
                FROM workspace.projects
                ORDER BY id DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def update_lifecycle(self, *, project_id: int, lifecycle_state: str) -> None:
        self._connection.execute(
            """
            UPDATE workspace.projects
            SET lifecycle_state = %s, updated_at = now()
            WHERE id = %s
            """,
            (lifecycle_state, project_id),
        )

    def update_title(self, *, project_id: int, title: str) -> None:
        self._connection.execute(
            "UPDATE workspace.projects SET title = %s, updated_at = now() WHERE id = %s",
            (title, project_id),
        )

    def next_source_version(self, *, project_id: int, file_name: str) -> int:
        row = self._connection.execute(
            """
            SELECT COALESCE(MAX(version), 0) + 1 AS next_ver
            FROM workspace.project_sources
            WHERE project_id = %s AND file_name = %s
            """,
            (project_id, file_name),
        ).fetchone()
        return int(row["next_ver"]) if row is not None else 1

    def register_source(
        self,
        *,
        project_id: int,
        source_key: str,
        source_type: str,
        file_name: str,
        media_type: str,
        size_bytes: int,
        sha256: str,
        version: int,
        storage_ref: str,
        parse_status: str = "registered",
        source_role: str = "invention_disclosure",
        parent_source_key: str | None = None,
        data_classification: str = "restricted",
    ) -> dict[str, Any]:
        row = self._connection.execute(
            """
            INSERT INTO workspace.project_sources (
                project_id, source_key, source_type, file_name, media_type,
                size_bytes, sha256, version, storage_ref, parse_status,
                source_role, parent_source_key, data_classification
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (project_id, sha256, version) DO NOTHING
            RETURNING id, project_id, source_key, source_type, file_name,
                      media_type, size_bytes, sha256, version, storage_ref,
                      parse_status, source_role, parent_source_key, data_classification
            """,
            (
                project_id,
                source_key,
                source_type,
                file_name,
                media_type,
                size_bytes,
                sha256,
                version,
                storage_ref,
                parse_status,
                source_role,
                parent_source_key,
                data_classification,
            ),
        ).fetchone()
        if row is not None:
            return dict(row)
        existing = self._connection.execute(
            """
            SELECT id, project_id, source_key, source_type, file_name,
                   media_type, size_bytes, sha256, version, storage_ref,
                   parse_status, source_role, parent_source_key, data_classification
            FROM workspace.project_sources
            WHERE project_id = %s AND sha256 = %s AND version = %s
            """,
            (project_id, sha256, version),
        ).fetchone()
        assert existing is not None
        return dict(existing)

    def list_sources(self, *, project_id: int) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            """
            SELECT id, project_id, source_key, source_type, file_name,
                   media_type, size_bytes, sha256, version, storage_ref,
                   parse_status, source_role, parent_source_key,
                   data_classification, created_at
            FROM workspace.project_sources
            WHERE project_id = %s
            ORDER BY id
            """,
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def save_parsed_document(
        self,
        *,
        project_id: int,
        source_id: int,
        source_sha256: str,
        parse_status: str,
        spans: list[dict[str, Any]],
        notes: str = "",
    ) -> dict[str, Any]:
        row = self._connection.execute(
            """
            INSERT INTO workspace.parsed_documents (
                project_id, source_id, source_sha256, parse_status, spans, notes
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING id, project_id, source_id, source_sha256, parse_status, spans, notes
            """,
            (project_id, source_id, source_sha256, parse_status, Jsonb(spans), notes),
        ).fetchone()
        self._connection.execute(
            """
            UPDATE workspace.project_sources
            SET parse_status = %s
            WHERE id = %s AND project_id = %s
            """,
            (parse_status, source_id, project_id),
        )
        assert row is not None
        return dict(row)

    def list_parsed_documents(self, *, project_id: int) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            """
            SELECT id, project_id, source_id, source_sha256, parse_status, spans, notes, created_at
            FROM workspace.parsed_documents
            WHERE project_id = %s
            ORDER BY id
            """,
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def save_analysis_version(
        self,
        *,
        project_id: int,
        version_number: int,
        status: str,
        knowledge_snapshot: dict[str, Any],
        approved_by: str | None = None,
    ) -> dict[str, Any]:
        row = self._connection.execute(
            """
            INSERT INTO workspace.analysis_versions (
                project_id, version_number, status, knowledge_snapshot, approved_by,
                approved_at
            )
            VALUES (
                %s, %s, %s, %s, %s,
                CASE WHEN %s = 'approved' THEN now() ELSE NULL END
            )
            RETURNING id, project_id, version_number, status, knowledge_snapshot,
                      approved_by, approved_at, created_at
            """,
            (
                project_id,
                version_number,
                status,
                Jsonb(knowledge_snapshot),
                approved_by,
                status,
            ),
        ).fetchone()
        assert row is not None
        return dict(row)

    def get_latest_analysis_version(self, *, project_id: int) -> dict[str, Any] | None:
        row = self._connection.execute(
            """
            SELECT id, project_id, version_number, status, knowledge_snapshot,
                   approved_by, approved_at, created_at
            FROM workspace.analysis_versions
            WHERE project_id = %s
            ORDER BY version_number DESC
            LIMIT 1
            """,
            (project_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def get_analysis_version_by_id(
        self, *, project_id: int, analysis_version_id: int
    ) -> dict[str, Any] | None:
        row = self._connection.execute(
            """
            SELECT id, project_id, version_number, status, knowledge_snapshot,
                   approved_by, approved_at, created_at
            FROM workspace.analysis_versions
            WHERE project_id = %s AND id = %s
            """,
            (project_id, analysis_version_id),
        ).fetchone()
        return dict(row) if row is not None else None

    def get_last_approved_analysis(
        self, *, project_id: int, before_id: int
    ) -> dict[str, Any] | None:
        """Newest expert-approved analysis older than the given version."""
        row = self._connection.execute(
            """
            SELECT id, project_id, version_number, status, knowledge_snapshot, approved_by
            FROM workspace.analysis_versions
            WHERE project_id = %s AND id < %s AND approved_by IS NOT NULL
            ORDER BY id DESC
            LIMIT 1
            """,
            (project_id, before_id),
        ).fetchone()
        return dict(row) if row is not None else None

    def save_retrieval_run(
        self,
        *,
        project_id: int,
        analysis_version_id: int,
        element_id: str,
        representation_type: str,
        method: str,
        corpus_fingerprint: str,
        query_payload: dict[str, Any],
        results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        row = self._connection.execute(
            """
            INSERT INTO workspace.retrieval_runs (
                project_id, analysis_version_id, element_id, representation_type,
                method, corpus_fingerprint, query_payload, results
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id, project_id, analysis_version_id, element_id,
                      representation_type, method, corpus_fingerprint,
                      query_payload, results, created_at
            """,
            (
                project_id,
                analysis_version_id,
                element_id,
                representation_type,
                method,
                corpus_fingerprint,
                Jsonb(query_payload),
                Jsonb(results),
            ),
        ).fetchone()
        assert row is not None
        return dict(row)

    def list_retrieval_runs(self, *, project_id: int) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            """
            SELECT id, project_id, analysis_version_id, element_id,
                   representation_type, method, corpus_fingerprint,
                   query_payload, results, created_at
            FROM workspace.retrieval_runs
            WHERE project_id = %s
            ORDER BY id DESC
            """,
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def update_source_role(
        self, *, project_id: int, source_key: str, source_role: str
    ) -> None:
        """Correct the semantic role; file content, hash and version stay immutable."""
        self._connection.execute(
            """
            UPDATE workspace.project_sources
            SET source_role = %s, source_type = %s
            WHERE project_id = %s AND source_key = %s
            """,
            (source_role, source_role, project_id, source_key),
        )

    def save_terminology_decision(
        self,
        *,
        project_id: int,
        analysis_version_id: int,
        element_id: str,
        canonical_term: str,
        aliases: list[str],
        definition_text: str,
        source_basis: str,
        status: str,
        version_number: int,
        approved_by: str | None = None,
    ) -> dict[str, Any]:
        row = self._connection.execute(
            """
            INSERT INTO workspace.terminology_decisions (
                project_id, analysis_version_id, element_id, canonical_term,
                aliases, definition_text, source_basis, status, version_number, approved_by
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id, project_id, analysis_version_id, element_id, canonical_term,
                      aliases, definition_text, source_basis, status, version_number,
                      approved_by, created_at
            """,
            (
                project_id,
                analysis_version_id,
                element_id,
                canonical_term,
                Jsonb(aliases),
                definition_text,
                source_basis,
                status,
                version_number,
                approved_by,
            ),
        ).fetchone()
        assert row is not None
        return dict(row)

    def list_terminology_decisions(self, *, project_id: int) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            """
            SELECT id, project_id, analysis_version_id, element_id, canonical_term,
                   aliases, definition_text, source_basis, status, version_number,
                   approved_by, created_at
            FROM workspace.terminology_decisions
            WHERE project_id = %s
            ORDER BY id DESC
            """,
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def mark_terminology_stale(self, *, project_id: int, element_ids: list[str]) -> None:
        if not element_ids:
            return
        self._connection.execute(
            """
            UPDATE workspace.terminology_decisions
            SET status = 'stale'
            WHERE project_id = %s AND element_id = ANY(%s::text[])
              AND status IN ('proposed', 'approved')
            """,
            (project_id, element_ids),
        )

    def mark_strategies_and_drafts_stale(self, *, project_id: int) -> None:
        self._connection.execute(
            """
            UPDATE workspace.protection_strategies
            SET status = 'stale'
            WHERE project_id = %s AND status IN ('draft', 'approved')
            """,
            (project_id,),
        )
        self._connection.execute(
            """
            UPDATE workspace.claim_drafts
            SET status = 'stale'
            WHERE project_id = %s AND status IN ('draft', 'in_review', 'approved')
            """,
            (project_id,),
        )

    def save_protection_strategy(
        self,
        *,
        project_id: int,
        analysis_version_id: int,
        version_number: int,
        targets: list[dict[str, Any]],
        status: str,
        approved_by: str | None = None,
    ) -> dict[str, Any]:
        row = self._connection.execute(
            """
            INSERT INTO workspace.protection_strategies (
                project_id, analysis_version_id, version_number, targets, status, approved_by
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING id, project_id, analysis_version_id, version_number, targets,
                      status, approved_by, created_at
            """,
            (
                project_id,
                analysis_version_id,
                version_number,
                Jsonb(targets),
                status,
                approved_by,
            ),
        ).fetchone()
        assert row is not None
        return dict(row)

    def get_latest_strategy(self, *, project_id: int) -> dict[str, Any] | None:
        row = self._connection.execute(
            """
            SELECT id, project_id, analysis_version_id, version_number, targets,
                   status, approved_by, created_at
            FROM workspace.protection_strategies
            WHERE project_id = %s
            ORDER BY version_number DESC
            LIMIT 1
            """,
            (project_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def get_strategy_by_id(
        self, *, project_id: int, strategy_version_id: int
    ) -> dict[str, Any] | None:
        row = self._connection.execute(
            """
            SELECT id, project_id, analysis_version_id, version_number, targets,
                   status, approved_by, created_at
            FROM workspace.protection_strategies
            WHERE project_id = %s AND id = %s
            """,
            (project_id, strategy_version_id),
        ).fetchone()
        return dict(row) if row is not None else None

    def save_claim_draft(
        self,
        *,
        project_id: int,
        analysis_version_id: int,
        strategy_version_id: int,
        version_number: int,
        claims: list[dict[str, Any]],
        validation_summary: dict[str, Any],
        status: str,
        approved_by: str | None = None,
        critic_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        row = self._connection.execute(
            """
            INSERT INTO workspace.claim_drafts (
                project_id, analysis_version_id, strategy_version_id,
                version_number, claims, validation_summary, critic_summary,
                status, approved_by
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id, project_id, analysis_version_id, strategy_version_id,
                      version_number, claims, validation_summary, critic_summary,
                      status, approved_by, created_at
            """,
            (
                project_id,
                analysis_version_id,
                strategy_version_id,
                version_number,
                Jsonb(claims),
                Jsonb(validation_summary),
                Jsonb(critic_summary or {}),
                status,
                approved_by,
            ),
        ).fetchone()
        assert row is not None
        return dict(row)

    def get_latest_claim_draft(self, *, project_id: int) -> dict[str, Any] | None:
        row = self._connection.execute(
            """
            SELECT id, project_id, analysis_version_id, strategy_version_id,
                   version_number, claims, validation_summary, critic_summary,
                   status, approved_by, created_at
            FROM workspace.claim_drafts
            WHERE project_id = %s
            ORDER BY version_number DESC
            LIMIT 1
            """,
            (project_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def save_dependency_node(
        self,
        *,
        project_id: int,
        node_type: str,
        node_key: str,
        version_number: int,
        stale: bool,
        upstream_keys: list[str],
    ) -> dict[str, Any]:
        row = self._connection.execute(
            """
            INSERT INTO workspace.dependency_nodes (
                project_id, node_type, node_key, version_number, stale, upstream_keys
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (project_id, node_type, node_key) DO UPDATE
            SET version_number = EXCLUDED.version_number,
                stale = EXCLUDED.stale,
                upstream_keys = EXCLUDED.upstream_keys,
                updated_at = now()
            RETURNING id, project_id, node_type, node_key, version_number, stale, upstream_keys
            """,
            (project_id, node_type, node_key, version_number, stale, Jsonb(upstream_keys)),
        ).fetchone()
        assert row is not None
        return dict(row)

    def delete_dependency_nodes(
        self, *, project_id: int, node_types: list[str], keep_keys: list[str]
    ) -> None:
        """Drop graph nodes of outputs that no longer exist; the outputs stay versioned."""
        self._connection.execute(
            """
            DELETE FROM workspace.dependency_nodes
            WHERE project_id = %s
              AND node_type = ANY(%s::text[])
              AND NOT (node_key = ANY(%s::text[]))
            """,
            (project_id, node_types, keep_keys),
        )

    def list_dependency_nodes(self, *, project_id: int) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            """
            SELECT id, project_id, node_type, node_key, version_number, stale, upstream_keys
            FROM workspace.dependency_nodes
            WHERE project_id = %s
            ORDER BY node_key
            """,
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def save_workflow_checkpoint(
        self,
        *,
        project_id: int,
        thread_id: str,
        current_stage: str,
        waiting_for_expert: bool,
        state_payload: dict[str, Any],
    ) -> dict[str, Any]:
        row = self._connection.execute(
            """
            INSERT INTO workspace.workflow_checkpoints (
                project_id, thread_id, current_stage, waiting_for_expert, state_payload
            )
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (project_id) DO UPDATE
            SET current_stage = EXCLUDED.current_stage,
                waiting_for_expert = EXCLUDED.waiting_for_expert,
                state_payload = EXCLUDED.state_payload,
                updated_at = now()
            RETURNING id, project_id, thread_id, current_stage, waiting_for_expert, state_payload
            """,
            (project_id, thread_id, current_stage, waiting_for_expert, Jsonb(state_payload)),
        ).fetchone()
        assert row is not None
        return dict(row)

    def get_workflow_checkpoint(self, *, project_id: int) -> dict[str, Any] | None:
        row = self._connection.execute(
            """
            SELECT id, project_id, thread_id, current_stage, waiting_for_expert,
                   state_payload, updated_at
            FROM workspace.workflow_checkpoints
            WHERE project_id = %s
            """,
            (project_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def record_audit(
        self,
        *,
        project_id: int | None,
        actor_id: str,
        action: str,
        target_type: str,
        target_id: str,
        details: dict[str, Any] | None = None,
    ) -> int:
        row = self._connection.execute(
            """
            INSERT INTO workspace.audit_logs (
                project_id, actor_id, action, target_type, target_id, details
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (project_id, actor_id, action, target_type, target_id, Jsonb(details or {})),
        ).fetchone()
        assert row is not None
        return int(row["id"])

    def enqueue_job(
        self,
        *,
        project_id: int,
        job_type: str,
        idempotency_key: str,
        payload: dict[str, Any] | None = None,
        input_version: int = 1,
    ) -> tuple[dict[str, Any], bool]:
        row = self._connection.execute(
            """
            INSERT INTO workspace.workflow_jobs (
                project_id, job_type, idempotency_key, payload, input_version
            )
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (project_id, job_type, idempotency_key) DO NOTHING
            RETURNING id, project_id, job_type, idempotency_key, status,
                      payload, result, attempt_count, max_attempts, fencing_token, input_version
            """,
            (project_id, job_type, idempotency_key, Jsonb(payload or {}), input_version),
        ).fetchone()
        if row is not None:
            return dict(row), True
        existing = self._connection.execute(
            """
            SELECT id, project_id, job_type, idempotency_key, status,
                   payload, result, attempt_count, max_attempts, fencing_token, input_version
            FROM workspace.workflow_jobs
            WHERE project_id = %s AND job_type = %s AND idempotency_key = %s
            """,
            (project_id, job_type, idempotency_key),
        ).fetchone()
        assert existing is not None
        return dict(existing), False

    def list_jobs(self, *, project_id: int) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            """
            SELECT id, project_id, job_type, idempotency_key, status,
                   attempt_count, max_attempts, fencing_token, input_version,
                   error_message, created_at, updated_at
            FROM workspace.workflow_jobs
            WHERE project_id = %s
            ORDER BY id DESC
            """,
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # --- Migration 013: Full Architecture Workspace Aggregates ---

    def save_visual_analysis(
        self,
        *,
        project_id: int,
        source_id: int,
        source_sha256: str = "",
        source_version: int = 1,
        figure_number: str,
        observations: list[dict[str, Any]],
        visual_relations: list[dict[str, Any]],
        cross_modal_findings: list[dict[str, Any]],
        provider_metadata: dict[str, Any],
    ) -> dict[str, Any]:
        row = self._connection.execute(
            """
            INSERT INTO workspace.visual_analyses (
                project_id, source_id, source_sha256, source_version, figure_number,
                observations, visual_relations, cross_modal_findings, provider_metadata
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id, project_id, source_id, source_sha256, source_version,
                      figure_number, status, observations, visual_relations,
                      cross_modal_findings, provider_metadata, created_at
            """,
            (
                project_id,
                source_id,
                source_sha256,
                source_version,
                figure_number,
                Jsonb(observations),
                Jsonb(visual_relations),
                Jsonb(cross_modal_findings),
                Jsonb(provider_metadata),
            ),
        ).fetchone()
        assert row is not None
        return dict(row)

    def list_visual_analyses(self, *, project_id: int) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            """
            SELECT id, project_id, source_id, source_sha256, source_version,
                   figure_number, status, observations, visual_relations,
                   cross_modal_findings, provider_metadata, created_at
            FROM workspace.visual_analyses
            WHERE project_id = %s
            ORDER BY id DESC
            """,
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def save_missing_info_question(
        self,
        *,
        project_id: int,
        analysis_version_id: int,
        question_key: str,
        priority: str,
        element_id: str | None,
        question_text: str,
        alternatives: list[str],
        status: str = "open",
        answer_text: str | None = None,
        answered_by: str | None = None,
        version_number: int = 1,
    ) -> dict[str, Any]:
        row = self._connection.execute(
            """
            INSERT INTO workspace.missing_info_questions (
                project_id, analysis_version_id, question_key, priority,
                element_id, question_text, alternatives, answer_text,
                answered_by, status, version_number
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (project_id, question_key, version_number) DO UPDATE
            SET answer_text = EXCLUDED.answer_text,
                answered_by = EXCLUDED.answered_by,
                status = EXCLUDED.status,
                updated_at = now()
            RETURNING id, project_id, analysis_version_id, question_key, priority,
                      element_id, question_text, alternatives, answer_text,
                      answered_by, status, version_number, created_at, updated_at
            """,
            (
                project_id,
                analysis_version_id,
                question_key,
                priority,
                element_id,
                question_text,
                Jsonb(alternatives),
                answer_text,
                answered_by,
                status,
                version_number,
            ),
        ).fetchone()
        assert row is not None
        return dict(row)

    def list_missing_info_questions(
        self,
        *,
        project_id: int,
        analysis_version_id: int | None = None,
    ) -> list[dict[str, Any]]:
        if analysis_version_id is not None:
            rows = self._connection.execute(
                """
                SELECT DISTINCT ON (question_key)
                       id, project_id, analysis_version_id, question_key, priority,
                       element_id, question_text, alternatives, answer_text,
                       answered_by, status, version_number, created_at, updated_at
                FROM workspace.missing_info_questions
                WHERE project_id = %s AND analysis_version_id = %s
                ORDER BY question_key, version_number DESC
                """,
                (project_id, analysis_version_id),
            ).fetchall()
        else:
            rows = self._connection.execute(
                """
                SELECT DISTINCT ON (question_key)
                       id, project_id, analysis_version_id, question_key, priority,
                       element_id, question_text, alternatives, answer_text,
                       answered_by, status, version_number, created_at, updated_at
                FROM workspace.missing_info_questions
                WHERE project_id = %s
                ORDER BY question_key, version_number DESC
                """,
                (project_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def mark_prior_art_stale(self, *, project_id: int) -> None:
        self._connection.execute(
            """
            UPDATE workspace.prior_art_analyses
            SET status = 'stale'
            WHERE project_id = %s AND status IN ('in_review', 'approved')
            """,
            (project_id,),
        )

    def list_expert_statements(self, *, project_id: int) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            """
            SELECT id, project_id, statement_key, expert_id,
                   statement_text, related_element_id, created_at
            FROM workspace.expert_statements
            WHERE project_id = %s
            ORDER BY id DESC
            """,
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def save_prior_art_analysis(
        self,
        *,
        project_id: int,
        analysis_version_id: int,
        source_id: int | None,
        reference_doc_label: str,
        extracted_prior_elements: list[dict[str, Any]],
        comparison_matrix: list[dict[str, Any]],
        distinguishing_candidates: list[dict[str, Any]],
        status: str = "in_review",
        approved_by: str | None = None,
        version_number: int = 1,
    ) -> dict[str, Any]:
        row = self._connection.execute(
            """
            INSERT INTO workspace.prior_art_analyses (
                project_id, analysis_version_id, source_id, reference_doc_label,
                extracted_prior_elements, comparison_matrix,
                distinguishing_candidates, status, approved_by, version_number
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id, project_id, analysis_version_id, source_id,
                      reference_doc_label, extracted_prior_elements,
                      comparison_matrix, distinguishing_candidates,
                      status, approved_by, version_number, created_at
            """,
            (
                project_id,
                analysis_version_id,
                source_id,
                reference_doc_label,
                Jsonb(extracted_prior_elements),
                Jsonb(comparison_matrix),
                Jsonb(distinguishing_candidates),
                status,
                approved_by,
                version_number,
            ),
        ).fetchone()
        assert row is not None
        return dict(row)

    def list_prior_art_analyses(self, *, project_id: int) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            """
            SELECT id, project_id, analysis_version_id, source_id,
                   reference_doc_label, extracted_prior_elements,
                   comparison_matrix, distinguishing_candidates,
                   status, approved_by, version_number, created_at
            FROM workspace.prior_art_analyses
            WHERE project_id = %s
            ORDER BY id DESC
            """,
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_prior_art_by_id(
        self, *, project_id: int, prior_art_id: int
    ) -> dict[str, Any] | None:
        row = self._connection.execute(
            """
            SELECT id, project_id, analysis_version_id, source_id,
                   reference_doc_label, extracted_prior_elements,
                   comparison_matrix, distinguishing_candidates,
                   status, approved_by, version_number, created_at
            FROM workspace.prior_art_analyses
            WHERE project_id = %s AND id = %s
            """,
            (project_id, prior_art_id),
        ).fetchone()
        return dict(row) if row is not None else None

    def save_specification(
        self,
        *,
        project_id: int,
        analysis_version_id: int,
        claim_draft_id: int,
        jurisdiction: str,
        rule_version: str,
        version_number: int,
        sections: list[dict[str, Any]],
        validation_summary: dict[str, Any],
        status: str,
        approved_by: str | None = None,
    ) -> dict[str, Any]:
        row = self._connection.execute(
            """
            INSERT INTO workspace.patent_specifications (
                project_id, analysis_version_id, claim_draft_id,
                jurisdiction, rule_version, version_number,
                sections, validation_summary, status, approved_by
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id, project_id, analysis_version_id, claim_draft_id,
                      jurisdiction, rule_version, version_number,
                      sections, validation_summary, status, approved_by, created_at
            """,
            (
                project_id,
                analysis_version_id,
                claim_draft_id,
                jurisdiction,
                rule_version,
                version_number,
                Jsonb(sections),
                Jsonb(validation_summary),
                status,
                approved_by,
            ),
        ).fetchone()
        assert row is not None
        return dict(row)

    def get_latest_specification(self, *, project_id: int) -> dict[str, Any] | None:
        row = self._connection.execute(
            """
            SELECT id, project_id, analysis_version_id, claim_draft_id,
                   jurisdiction, rule_version, version_number,
                   sections, validation_summary, status, approved_by, created_at
            FROM workspace.patent_specifications
            WHERE project_id = %s
            ORDER BY version_number DESC
            LIMIT 1
            """,
            (project_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def mark_specifications_stale(self, *, project_id: int) -> None:
        self._connection.execute(
            """
            UPDATE workspace.patent_specifications
            SET status = 'stale'
            WHERE project_id = %s AND status IN ('draft', 'in_review', 'approved')
            """,
            (project_id,),
        )

    def record_expert_statement(
        self,
        *,
        project_id: int,
        statement_key: str,
        expert_id: str,
        statement_text: str,
        related_element_id: str | None = None,
    ) -> dict[str, Any]:
        row = self._connection.execute(
            """
            INSERT INTO workspace.expert_statements (
                project_id, statement_key, expert_id, statement_text, related_element_id
            )
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (project_id, statement_key) DO UPDATE
            SET statement_text = EXCLUDED.statement_text
            RETURNING id, project_id, statement_key, expert_id,
                      statement_text, related_element_id, created_at
            """,
            (project_id, statement_key, expert_id, statement_text, related_element_id),
        ).fetchone()
        assert row is not None
        return dict(row)

    def record_recompute_event(
        self,
        *,
        project_id: int,
        trigger_action: str,
        changed_node_keys: list[str],
        stale_node_keys: list[str],
        before_summary: dict[str, Any],
        after_summary: dict[str, Any],
    ) -> dict[str, Any]:
        row = self._connection.execute(
            """
            INSERT INTO workspace.recompute_events (
                project_id, trigger_action, changed_node_keys,
                stale_node_keys, before_summary, after_summary
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING id, project_id, trigger_action, changed_node_keys,
                      stale_node_keys, before_summary, after_summary, created_at
            """,
            (
                project_id,
                trigger_action,
                Jsonb(changed_node_keys),
                Jsonb(stale_node_keys),
                Jsonb(before_summary),
                Jsonb(after_summary),
            ),
        ).fetchone()
        assert row is not None
        return dict(row)

    def list_recompute_events(self, *, project_id: int) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            """
            SELECT id, project_id, trigger_action, changed_node_keys,
                   stale_node_keys, before_summary, after_summary, created_at
            FROM workspace.recompute_events
            WHERE project_id = %s
            ORDER BY id DESC
            LIMIT 20
            """,
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Durable Agent Artifacts (Migration 015 — Section 7)
    # ------------------------------------------------------------------

    def save_agent_artifact(
        self,
        *,
        project_id: int,
        artifact_type: str,
        artifact_key: str,
        agent_id: str,
        payload: dict[str, Any],
        analysis_version_id: int | None = None,
        execution_mode: str = "executed",
        input_fingerprint: str = "",
        config_fingerprint: str = "",
        freshness: str = "current",
        approval_status: str = "unapproved",
        approved_by: str | None = None,
    ) -> dict[str, Any]:
        ver_row = self._connection.execute(
            """
            SELECT COALESCE(MAX(version_number), 0) + 1 AS next_ver
            FROM workspace.agent_artifacts
            WHERE project_id = %s AND artifact_type = %s AND artifact_key = %s
            """,
            (project_id, artifact_type, artifact_key),
        ).fetchone()
        next_ver = int(ver_row["next_ver"]) if ver_row is not None else 1
        row = self._connection.execute(
            """
            INSERT INTO workspace.agent_artifacts (
                project_id, analysis_version_id, artifact_type, artifact_key,
                version_number, agent_id, execution_mode, input_fingerprint,
                config_fingerprint, freshness, approval_status, approved_by, payload
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id, project_id, analysis_version_id, artifact_type, artifact_key,
                      version_number, agent_id, execution_mode, input_fingerprint,
                      config_fingerprint, freshness, approval_status, approved_by,
                      payload, created_at
            """,
            (
                project_id,
                analysis_version_id,
                artifact_type,
                artifact_key,
                next_ver,
                agent_id,
                execution_mode,
                input_fingerprint,
                config_fingerprint,
                freshness,
                approval_status,
                approved_by,
                Jsonb(payload),
            ),
        ).fetchone()
        assert row is not None
        return dict(row)

    def get_latest_agent_artifact(
        self,
        *,
        project_id: int,
        artifact_type: str,
        artifact_key: str = "active",
    ) -> dict[str, Any] | None:
        row = self._connection.execute(
            """
            SELECT id, project_id, analysis_version_id, artifact_type, artifact_key,
                   version_number, agent_id, execution_mode, input_fingerprint,
                   config_fingerprint, freshness, approval_status, approved_by,
                   payload, created_at
            FROM workspace.agent_artifacts
            WHERE project_id = %s AND artifact_type = %s AND artifact_key = %s
            ORDER BY version_number DESC
            LIMIT 1
            """,
            (project_id, artifact_type, artifact_key),
        ).fetchone()
        return dict(row) if row is not None else None

    def list_agent_artifacts(
        self,
        *,
        project_id: int,
        artifact_type: str | None = None,
    ) -> list[dict[str, Any]]:
        if artifact_type is not None:
            rows = self._connection.execute(
                """
                SELECT DISTINCT ON (artifact_type, artifact_key)
                       id, project_id, analysis_version_id, artifact_type, artifact_key,
                       version_number, agent_id, execution_mode, input_fingerprint,
                       config_fingerprint, freshness, approval_status, approved_by,
                       payload, created_at
                FROM workspace.agent_artifacts
                WHERE project_id = %s AND artifact_type = %s
                ORDER BY artifact_type, artifact_key, version_number DESC
                """,
                (project_id, artifact_type),
            ).fetchall()
        else:
            rows = self._connection.execute(
                """
                SELECT DISTINCT ON (artifact_type, artifact_key)
                       id, project_id, analysis_version_id, artifact_type, artifact_key,
                       version_number, agent_id, execution_mode, input_fingerprint,
                       config_fingerprint, freshness, approval_status, approved_by,
                       payload, created_at
                FROM workspace.agent_artifacts
                WHERE project_id = %s
                ORDER BY artifact_type, artifact_key, version_number DESC
                """,
                (project_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_recent_artifact_payloads(
        self, *, project_id: int, artifact_type: str, limit: int
    ) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            """
            SELECT payload
            FROM workspace.agent_artifacts
            WHERE project_id = %s AND artifact_type = %s
            ORDER BY id DESC
            LIMIT %s
            """,
            (project_id, artifact_type, limit),
        ).fetchall()
        return [dict(r["payload"]) for r in rows]

    def mark_agent_artifacts_stale(
        self,
        *,
        project_id: int,
        artifact_types: tuple[str, ...] | None = None,
        exclude_types: tuple[str, ...] = (),
    ) -> None:
        if artifact_types:
            self._connection.execute(
                """
                UPDATE workspace.agent_artifacts
                SET freshness = 'stale'
                WHERE project_id = %s AND artifact_type = ANY(%s)
                """,
                (project_id, list(artifact_types)),
            )
        else:
            self._connection.execute(
                """
                UPDATE workspace.agent_artifacts
                SET freshness = 'stale'
                WHERE project_id = %s AND NOT (artifact_type = ANY(%s::text[]))
                """,
                (project_id, list(exclude_types)),
            )

    # ------------------------------------------------------------------
    # Controlled Corporate Memory Promotions (Migration 015 — Section 5)
    # ------------------------------------------------------------------

    def create_corporate_memory_promotion(
        self,
        *,
        promotion_key: str,
        project_id: int,
        analysis_version_id: int | None,
        source_element_id: str,
        canonical_term: str,
        definition_text: str,
        aliases: list[str],
        data_classification: str,
        promoted_by: str,
        notes: str = "",
    ) -> tuple[dict[str, Any], bool]:
        """Idempotently create or supersede a controlled corporate memory promotion."""
        existing_same = self._connection.execute(
            """
            SELECT id, promotion_key, project_id, analysis_version_id, source_element_id,
                   canonical_term, definition_text, aliases, data_classification,
                   promoted_by, decision_status, version_number, superseded_by_id,
                   corporate_definition_id, notes, created_at
            FROM corporate.memory_promotions
            WHERE promotion_key = %s
            ORDER BY version_number DESC
            LIMIT 1
            """,
            (promotion_key,),
        ).fetchone()
        if (
            existing_same is not None
            and existing_same["decision_status"] == "promoted"
            and existing_same["canonical_term"].strip().lower() == canonical_term.strip().lower()
            and existing_same["definition_text"].strip() == definition_text.strip()
        ):
            return dict(existing_same), False

        next_ver = (int(existing_same["version_number"]) + 1) if existing_same is not None else 1
        row = self._connection.execute(
            """
            INSERT INTO corporate.memory_promotions (
                promotion_key, project_id, analysis_version_id, source_element_id,
                canonical_term, definition_text, aliases, data_classification,
                promoted_by, decision_status, version_number, notes
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'promoted', %s, %s)
            RETURNING id, promotion_key, project_id, analysis_version_id, source_element_id,
                      canonical_term, definition_text, aliases, data_classification,
                      promoted_by, decision_status, version_number, superseded_by_id,
                      corporate_definition_id, notes, created_at
            """,
            (
                promotion_key,
                project_id,
                analysis_version_id,
                source_element_id,
                canonical_term.strip(),
                definition_text.strip(),
                Jsonb(aliases),
                data_classification,
                promoted_by,
                next_ver,
                notes,
            ),
        ).fetchone()
        assert row is not None
        if existing_same is not None and existing_same["decision_status"] == "promoted":
            self._connection.execute(
                """
                UPDATE corporate.memory_promotions
                SET decision_status = 'superseded', superseded_by_id = %s
                WHERE id = %s
                """,
                (row["id"], existing_same["id"]),
            )
        return dict(row), True

    def reject_corporate_memory_promotion(
        self,
        *,
        promotion_id: int,
        notes: str = "",
    ) -> dict[str, Any] | None:
        row = self._connection.execute(
            """
            UPDATE corporate.memory_promotions
            SET decision_status = 'rejected',
                notes = CASE WHEN %s <> '' THEN %s ELSE notes END
            WHERE id = %s
            RETURNING id, promotion_key, project_id, analysis_version_id, source_element_id,
                      canonical_term, definition_text, aliases, data_classification,
                      promoted_by, decision_status, version_number, superseded_by_id,
                      corporate_definition_id, notes, created_at
            """,
            (notes, notes, promotion_id),
        ).fetchone()
        return dict(row) if row is not None else None

    def list_corporate_memory_promotions(
        self,
        *,
        project_id: int | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if project_id is not None:
            clauses.append("project_id = %s")
            params.append(project_id)
        if status is not None:
            clauses.append("decision_status = %s")
            params.append(status)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._connection.execute(
            f"""
            SELECT id, promotion_key, project_id, analysis_version_id, source_element_id,
                   canonical_term, definition_text, aliases, data_classification,
                   promoted_by, decision_status, version_number, superseded_by_id,
                   corporate_definition_id, notes, created_at
            FROM corporate.memory_promotions
            {where_sql}
            ORDER BY id DESC
            """,
            tuple(params),
        ).fetchall()
        return [dict(r) for r in rows]
