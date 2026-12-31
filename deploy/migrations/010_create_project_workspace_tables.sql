-- Project workspace schema isolated from corporate patent corpus (DEV-018–DEV-049).

CREATE SCHEMA IF NOT EXISTS workspace;

CREATE TABLE workspace.projects (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_key TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    technical_field TEXT,
    lifecycle_state TEXT NOT NULL DEFAULT 'draft',
    data_classification TEXT NOT NULL DEFAULT 'restricted',
    owner_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT project_key_nonempty CHECK (btrim(project_key) <> ''),
    CONSTRAINT project_title_nonempty CHECK (btrim(title) <> ''),
    CONSTRAINT project_lifecycle_check CHECK (
        lifecycle_state IN (
            'draft',
            'analyzing',
            'technical_review',
            'terminology_review',
            'strategy_review',
            'claim_drafting',
            'validation_review',
            'approved_for_export',
            'archived'
        )
    ),
    CONSTRAINT project_classification_check CHECK (
        data_classification IN ('restricted', 'internal', 'public', 'unknown')
    )
);

CREATE TABLE workspace.audit_logs (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id BIGINT REFERENCES workspace.projects (id) ON DELETE RESTRICT,
    actor_id TEXT NOT NULL,
    action TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    details JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX audit_logs_project_idx
    ON workspace.audit_logs (project_id, created_at DESC);

CREATE TABLE workspace.project_sources (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES workspace.projects (id) ON DELETE RESTRICT,
    source_key TEXT NOT NULL,
    source_type TEXT NOT NULL,
    file_name TEXT NOT NULL,
    media_type TEXT NOT NULL,
    size_bytes BIGINT NOT NULL CHECK (size_bytes >= 0),
    sha256 TEXT NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    version INTEGER NOT NULL DEFAULT 1 CHECK (version >= 1),
    storage_ref TEXT NOT NULL,
    parse_status TEXT NOT NULL DEFAULT 'registered',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT project_source_unique_key UNIQUE (project_id, source_key),
    CONSTRAINT project_source_unique_hash_ver UNIQUE (project_id, sha256, version)
);

CREATE TABLE workspace.analysis_versions (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES workspace.projects (id) ON DELETE RESTRICT,
    version_number INTEGER NOT NULL CHECK (version_number >= 1),
    status TEXT NOT NULL DEFAULT 'draft',
    knowledge_snapshot JSONB NOT NULL,
    approved_by TEXT,
    approved_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT analysis_version_unique UNIQUE (project_id, version_number),
    CONSTRAINT analysis_status_check CHECK (
        status IN ('draft', 'in_review', 'approved', 'superseded')
    )
);

CREATE TABLE workspace.terminology_decisions (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES workspace.projects (id) ON DELETE RESTRICT,
    analysis_version_id BIGINT NOT NULL REFERENCES workspace.analysis_versions (id) ON DELETE RESTRICT,
    element_id TEXT NOT NULL,
    canonical_term TEXT NOT NULL,
    aliases JSONB NOT NULL DEFAULT '[]'::jsonb,
    definition_text TEXT NOT NULL,
    source_basis TEXT NOT NULL DEFAULT 'invention_verified',
    status TEXT NOT NULL DEFAULT 'proposed',
    version_number INTEGER NOT NULL DEFAULT 1 CHECK (version_number >= 1),
    approved_by TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT terminology_status_check CHECK (
        status IN ('proposed', 'approved', 'rejected', 'stale')
    )
);

CREATE TABLE workspace.protection_strategies (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES workspace.projects (id) ON DELETE RESTRICT,
    analysis_version_id BIGINT NOT NULL REFERENCES workspace.analysis_versions (id) ON DELETE RESTRICT,
    version_number INTEGER NOT NULL CHECK (version_number >= 1),
    targets JSONB NOT NULL,
    status TEXT NOT NULL DEFAULT 'draft',
    approved_by TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT strategy_unique UNIQUE (project_id, version_number),
    CONSTRAINT strategy_status_check CHECK (
        status IN ('draft', 'approved', 'stale', 'superseded')
    )
);

CREATE TABLE workspace.claim_drafts (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES workspace.projects (id) ON DELETE RESTRICT,
    analysis_version_id BIGINT NOT NULL REFERENCES workspace.analysis_versions (id) ON DELETE RESTRICT,
    strategy_version_id BIGINT NOT NULL REFERENCES workspace.protection_strategies (id) ON DELETE RESTRICT,
    version_number INTEGER NOT NULL CHECK (version_number >= 1),
    claims JSONB NOT NULL,
    validation_summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    status TEXT NOT NULL DEFAULT 'draft',
    approved_by TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT claim_draft_unique UNIQUE (project_id, version_number),
    CONSTRAINT claim_draft_status_check CHECK (
        status IN ('draft', 'in_review', 'approved', 'stale', 'superseded')
    )
);

CREATE TABLE workspace.workflow_jobs (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES workspace.projects (id) ON DELETE RESTRICT,
    job_type TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    result JSONB,
    error_message TEXT,
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
    max_attempts INTEGER NOT NULL DEFAULT 3 CHECK (max_attempts >= 1),
    lease_owner TEXT,
    lease_expires_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT workflow_job_idempotency UNIQUE (project_id, job_type, idempotency_key),
    CONSTRAINT workflow_job_status_check CHECK (
        status IN ('pending', 'running', 'waiting_review', 'completed', 'failed', 'cancelled')
    )
);

CREATE TABLE workspace.dependency_nodes (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES workspace.projects (id) ON DELETE RESTRICT,
    node_type TEXT NOT NULL,
    node_key TEXT NOT NULL,
    version_number INTEGER NOT NULL DEFAULT 1 CHECK (version_number >= 1),
    stale BOOLEAN NOT NULL DEFAULT false,
    upstream_keys JSONB NOT NULL DEFAULT '[]'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT dependency_node_unique UNIQUE (project_id, node_type, node_key)
);
