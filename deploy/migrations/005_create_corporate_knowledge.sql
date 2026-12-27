CREATE SCHEMA IF NOT EXISTS corporate;


-- ==================================================
-- Corporate patent contexts
-- ==================================================

CREATE TABLE corporate.patent_contexts (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    source_import_id BIGINT NOT NULL
        REFERENCES public.source_imports(id)
        ON DELETE RESTRICT,

    source_file_name TEXT NOT NULL
        CHECK (btrim(source_file_name) <> ''),

    patent_title TEXT,
    patent_title_key TEXT,

    normalization_version TEXT NOT NULL DEFAULT '1'
        CHECK (btrim(normalization_version) <> ''),

    quality_rule_version TEXT NOT NULL DEFAULT '1'
        CHECK (btrim(quality_rule_version) <> ''),

    context_version TEXT NOT NULL DEFAULT '1'
        CHECK (btrim(context_version) <> ''),

    context_hash TEXT NOT NULL
        CHECK (context_hash ~ '^[0-9a-f]{64}$'),

    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT corporate_context_title_pair_check
        CHECK (
            (patent_title IS NULL)
            = (patent_title_key IS NULL)
        ),

    CONSTRAINT corporate_context_identity_key
        UNIQUE (
            source_import_id,
            source_file_name,
            normalization_version,
            quality_rule_version,
            context_version
        )
);


-- ==================================================
-- Corporate definitions
-- ==================================================

CREATE TABLE corporate.definitions (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    context_id BIGINT NOT NULL
        REFERENCES corporate.patent_contexts(id)
        ON DELETE RESTRICT,

    source_row_id BIGINT NOT NULL
        REFERENCES public.source_rows(id)
        ON DELETE RESTRICT,

    normalized_source_row_id BIGINT NOT NULL
        REFERENCES public.normalized_source_rows(id)
        ON DELETE RESTRICT,

    reference TEXT,

    element_name TEXT NOT NULL
        CHECK (btrim(element_name) <> ''),

    element_name_key TEXT NOT NULL
        CHECK (btrim(element_name_key) <> ''),

    definition TEXT NOT NULL
        CHECK (btrim(definition) <> ''),

    position_text TEXT,

    content_hash TEXT NOT NULL
        CHECK (content_hash ~ '^[0-9a-f]{64}$'),

    normalization_version TEXT NOT NULL DEFAULT '1'
        CHECK (btrim(normalization_version) <> ''),

    quality_rule_version TEXT NOT NULL DEFAULT '1'
        CHECK (btrim(quality_rule_version) <> ''),

    context_version TEXT NOT NULL DEFAULT '1'
        CHECK (btrim(context_version) <> ''),

    duplicate_of_source_row_id BIGINT
        REFERENCES public.source_rows(id)
        ON DELETE RESTRICT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT corporate_definition_identity_key
        UNIQUE (
            normalized_source_row_id,
            context_version
        ),

    CONSTRAINT corporate_definition_no_self_duplicate
        CHECK (
            duplicate_of_source_row_id IS NULL
            OR duplicate_of_source_row_id <> source_row_id
        )
);


-- ==================================================
-- Corporate context terms
-- ==================================================

CREATE TABLE corporate.context_terms (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    context_id BIGINT NOT NULL
        REFERENCES corporate.patent_contexts(id)
        ON DELETE RESTRICT,

    term TEXT NOT NULL
        CHECK (btrim(term) <> ''),

    term_key TEXT NOT NULL
        CHECK (btrim(term_key) <> ''),

    source_kind TEXT NOT NULL
        CHECK (
            source_kind IN (
                'element_name',
                'context_list'
            )
        ),

    source_row_ids BIGINT[] NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT corporate_term_evidence_check
        CHECK (
            cardinality(source_row_ids) > 0
            AND array_position(
                source_row_ids,
                NULL
            ) IS NULL
            AND 0 < ALL(source_row_ids)
        ),

    CONSTRAINT corporate_term_identity_key
        UNIQUE (
            context_id,
            term_key,
            source_kind
        )
);


-- ==================================================
-- Indexes
-- ==================================================

CREATE INDEX idx_corporate_context_title
    ON corporate.patent_contexts(patent_title_key);

CREATE INDEX idx_corporate_definition_context
    ON corporate.definitions(context_id);

CREATE INDEX idx_corporate_definition_name
    ON corporate.definitions(element_name_key);

CREATE INDEX idx_corporate_definition_source
    ON corporate.definitions(source_row_id);

CREATE INDEX idx_corporate_definition_hash
    ON corporate.definitions(content_hash);

CREATE INDEX idx_corporate_definition_duplicate
    ON corporate.definitions(duplicate_of_source_row_id)
    WHERE duplicate_of_source_row_id IS NOT NULL;

CREATE INDEX idx_corporate_term_key
    ON corporate.context_terms(term_key);
