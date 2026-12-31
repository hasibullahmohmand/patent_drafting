-- Forward-only migration 014: Composite FK integrity for Migration 013 tables
-- and real visual source SHA-256 / version provenance.

ALTER TABLE workspace.visual_analyses
    ADD COLUMN IF NOT EXISTS source_sha256 TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS source_version INTEGER NOT NULL DEFAULT 1;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'uq_claim_drafts_id_project'
    ) THEN
        ALTER TABLE workspace.claim_drafts
            ADD CONSTRAINT uq_claim_drafts_id_project UNIQUE (id, project_id);
    END IF;
END $$;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'fk_patent_specs_claim_draft_project'
    ) THEN
        ALTER TABLE workspace.patent_specifications
            ADD CONSTRAINT fk_patent_specs_claim_draft_project
            FOREIGN KEY (claim_draft_id, project_id)
            REFERENCES workspace.claim_drafts (id, project_id)
            ON DELETE CASCADE;
    END IF;
END $$;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'fk_prior_art_source_project'
    ) THEN
        ALTER TABLE workspace.prior_art_analyses
            ADD CONSTRAINT fk_prior_art_source_project
            FOREIGN KEY (source_id, project_id)
            REFERENCES workspace.project_sources (id, project_id)
            ON DELETE SET NULL;
    END IF;
END $$;
