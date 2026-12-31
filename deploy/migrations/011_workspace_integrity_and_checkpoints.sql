-- Package B & L: Cross-project composite integrity, parsed spans, retrieval runs,
-- persistent LangGraph checkpoints, and monotonic worker fencing tokens (DEV-018–049).

ALTER TABLE workspace.project_sources
    ADD CONSTRAINT project_sources_id_project_key UNIQUE (id, project_id);

ALTER TABLE workspace.analysis_versions
    ADD CONSTRAINT analysis_versions_id_project_key UNIQUE (id, project_id);

ALTER TABLE workspace.protection_strategies
    ADD CONSTRAINT protection_strategies_id_project_key UNIQUE (id, project_id);

CREATE TABLE workspace.parsed_documents (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id BIGINT NOT NULL,
    source_id BIGINT NOT NULL,
    source_sha256 TEXT NOT NULL CHECK (source_sha256 ~ '^[0-9a-f]{64}$'),
    parse_status TEXT NOT NULL,
    spans JSONB NOT NULL DEFAULT '[]'::jsonb,
    notes TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT parsed_doc_source_fk
        FOREIGN KEY (source_id, project_id)
        REFERENCES workspace.project_sources (id, project_id)
        ON DELETE RESTRICT
);

CREATE TABLE workspace.retrieval_runs (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES workspace.projects (id) ON DELETE RESTRICT,
    analysis_version_id BIGINT NOT NULL,
    element_id TEXT NOT NULL,
    representation_type TEXT NOT NULL,
    method TEXT NOT NULL,
    corpus_fingerprint TEXT NOT NULL CHECK (corpus_fingerprint ~ '^[0-9a-f]{64}$'),
    query_payload JSONB NOT NULL,
    results JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT retrieval_run_analysis_fk
        FOREIGN KEY (analysis_version_id, project_id)
        REFERENCES workspace.analysis_versions (id, project_id)
        ON DELETE RESTRICT
);

CREATE TABLE workspace.workflow_checkpoints (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    project_id BIGINT NOT NULL UNIQUE REFERENCES workspace.projects (id) ON DELETE RESTRICT,
    thread_id TEXT NOT NULL,
    current_stage TEXT NOT NULL,
    waiting_for_expert BOOLEAN NOT NULL DEFAULT false,
    state_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE workspace.workflow_jobs
    ADD COLUMN fencing_token BIGINT NOT NULL DEFAULT 0 CHECK (fencing_token >= 0),
    ADD COLUMN input_version INTEGER NOT NULL DEFAULT 1 CHECK (input_version >= 1);
