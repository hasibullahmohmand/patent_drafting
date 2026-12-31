-- Forward-only migration 013: Full architecture workspace aggregates
-- Preserves migrations 001-012 and all corporate/public tables untouched.

CREATE TABLE IF NOT EXISTS workspace.visual_analyses (
    id BIGSERIAL PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES workspace.projects(id) ON DELETE CASCADE,
    source_id BIGINT NOT NULL,
    figure_number TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'analyzed',
    observations JSONB NOT NULL DEFAULT '[]'::jsonb,
    visual_relations JSONB NOT NULL DEFAULT '[]'::jsonb,
    cross_modal_findings JSONB NOT NULL DEFAULT '[]'::jsonb,
    provider_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    FOREIGN KEY (source_id, project_id)
        REFERENCES workspace.project_sources(id, project_id)
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS workspace.missing_info_questions (
    id BIGSERIAL PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES workspace.projects(id) ON DELETE CASCADE,
    analysis_version_id BIGINT NOT NULL,
    question_key TEXT NOT NULL,
    priority TEXT NOT NULL DEFAULT 'high',
    element_id TEXT,
    question_text TEXT NOT NULL,
    alternatives JSONB NOT NULL DEFAULT '[]'::jsonb,
    answer_text TEXT,
    answered_by TEXT,
    status TEXT NOT NULL DEFAULT 'open',
    version_number INTEGER NOT NULL DEFAULT 1,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (project_id, question_key, version_number),
    FOREIGN KEY (analysis_version_id, project_id)
        REFERENCES workspace.analysis_versions(id, project_id)
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS workspace.prior_art_analyses (
    id BIGSERIAL PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES workspace.projects(id) ON DELETE CASCADE,
    analysis_version_id BIGINT NOT NULL,
    source_id BIGINT,
    reference_doc_label TEXT NOT NULL,
    extracted_prior_elements JSONB NOT NULL DEFAULT '[]'::jsonb,
    comparison_matrix JSONB NOT NULL DEFAULT '[]'::jsonb,
    distinguishing_candidates JSONB NOT NULL DEFAULT '[]'::jsonb,
    status TEXT NOT NULL DEFAULT 'in_review',
    approved_by TEXT,
    version_number INTEGER NOT NULL DEFAULT 1,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    FOREIGN KEY (analysis_version_id, project_id)
        REFERENCES workspace.analysis_versions(id, project_id)
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS workspace.patent_specifications (
    id BIGSERIAL PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES workspace.projects(id) ON DELETE CASCADE,
    analysis_version_id BIGINT NOT NULL,
    claim_draft_id BIGINT NOT NULL,
    jurisdiction TEXT NOT NULL DEFAULT 'TR-SMK',
    rule_version TEXT NOT NULL DEFAULT '1',
    version_number INTEGER NOT NULL DEFAULT 1,
    sections JSONB NOT NULL DEFAULT '[]'::jsonb,
    validation_summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    status TEXT NOT NULL DEFAULT 'draft',
    approved_by TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (project_id, version_number),
    FOREIGN KEY (analysis_version_id, project_id)
        REFERENCES workspace.analysis_versions(id, project_id)
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS workspace.expert_statements (
    id BIGSERIAL PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES workspace.projects(id) ON DELETE CASCADE,
    statement_key TEXT NOT NULL,
    expert_id TEXT NOT NULL,
    statement_text TEXT NOT NULL,
    related_element_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (project_id, statement_key)
);

CREATE TABLE IF NOT EXISTS workspace.recompute_events (
    id BIGSERIAL PRIMARY KEY,
    project_id BIGINT NOT NULL REFERENCES workspace.projects(id) ON DELETE CASCADE,
    trigger_action TEXT NOT NULL,
    changed_node_keys JSONB NOT NULL DEFAULT '[]'::jsonb,
    stale_node_keys JSONB NOT NULL DEFAULT '[]'::jsonb,
    before_summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    after_summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
