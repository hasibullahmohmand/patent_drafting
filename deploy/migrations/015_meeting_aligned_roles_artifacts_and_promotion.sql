-- Forward-only migration 015: Meeting-aligned semantic source roles,
-- durable agent artifacts, and controlled corporate memory promotions.
-- Never modifies applied migrations 001-014 or raw corporate Excel imports.

ALTER TABLE workspace.project_sources
    ADD COLUMN IF NOT EXISTS source_role TEXT NOT NULL DEFAULT 'invention_disclosure',
    ADD COLUMN IF NOT EXISTS parent_source_key TEXT,
    ADD COLUMN IF NOT EXISTS data_classification TEXT NOT NULL DEFAULT 'restricted';

CREATE INDEX IF NOT EXISTS idx_project_sources_role
    ON workspace.project_sources (project_id, source_role);

CREATE TABLE IF NOT EXISTS workspace.agent_artifacts (
    id BIGSERIAL PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES workspace.projects(id) ON DELETE CASCADE,
    analysis_version_id BIGINT,
    artifact_type TEXT NOT NULL,
    artifact_key TEXT NOT NULL,
    version_number INTEGER NOT NULL CHECK (version_number >= 1),
    agent_id TEXT NOT NULL,
    execution_mode TEXT NOT NULL DEFAULT 'executed',
    input_fingerprint TEXT NOT NULL DEFAULT '',
    config_fingerprint TEXT NOT NULL DEFAULT '',
    freshness TEXT NOT NULL DEFAULT 'current' CHECK (freshness IN ('current', 'stale')),
    approval_status TEXT NOT NULL DEFAULT 'unapproved',
    approved_by TEXT,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (project_id, artifact_type, artifact_key, version_number)
);

CREATE INDEX IF NOT EXISTS idx_agent_artifacts_lookup
    ON workspace.agent_artifacts (project_id, artifact_type, artifact_key, version_number DESC);

CREATE TABLE IF NOT EXISTS corporate.memory_promotions (
    id BIGSERIAL PRIMARY KEY,
    promotion_key TEXT NOT NULL,
    project_id BIGINT NOT NULL REFERENCES workspace.projects(id) ON DELETE CASCADE,
    analysis_version_id BIGINT,
    source_element_id TEXT NOT NULL,
    canonical_term TEXT NOT NULL,
    definition_text TEXT NOT NULL,
    aliases JSONB NOT NULL DEFAULT '[]'::jsonb,
    data_classification TEXT NOT NULL DEFAULT 'internal',
    promoted_by TEXT NOT NULL,
    decision_status TEXT NOT NULL DEFAULT 'promoted'
        CHECK (decision_status IN ('promoted', 'rejected', 'superseded')),
    version_number INTEGER NOT NULL DEFAULT 1 CHECK (version_number >= 1),
    superseded_by_id BIGINT REFERENCES corporate.memory_promotions(id),
    corporate_definition_id BIGINT,
    notes TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (promotion_key, version_number)
);

CREATE INDEX IF NOT EXISTS idx_corporate_memory_promotions_term
    ON corporate.memory_promotions (lower(canonical_term), decision_status);
