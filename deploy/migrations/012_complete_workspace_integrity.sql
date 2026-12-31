-- Migration 012: Complete cross-project composite FK integrity across workspace tables
-- (never modifies migrations 001–011).

ALTER TABLE workspace.terminology_decisions
    ADD CONSTRAINT terminology_analysis_project_fk
        FOREIGN KEY (analysis_version_id, project_id)
        REFERENCES workspace.analysis_versions (id, project_id)
        ON DELETE RESTRICT;

ALTER TABLE workspace.protection_strategies
    ADD CONSTRAINT strategy_analysis_project_fk
        FOREIGN KEY (analysis_version_id, project_id)
        REFERENCES workspace.analysis_versions (id, project_id)
        ON DELETE RESTRICT;

ALTER TABLE workspace.claim_drafts
    ADD CONSTRAINT claim_draft_analysis_project_fk
        FOREIGN KEY (analysis_version_id, project_id)
        REFERENCES workspace.analysis_versions (id, project_id)
        ON DELETE RESTRICT,
    ADD CONSTRAINT claim_draft_strategy_project_fk
        FOREIGN KEY (strategy_version_id, project_id)
        REFERENCES workspace.protection_strategies (id, project_id)
        ON DELETE RESTRICT;

ALTER TABLE workspace.claim_drafts
    ADD COLUMN critic_summary JSONB NOT NULL DEFAULT '{}'::jsonb;
