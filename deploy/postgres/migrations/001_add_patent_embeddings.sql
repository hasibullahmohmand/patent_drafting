-- Migration 001: Add patent-level embeddings table and representation scope
-- Additive, non-destructive, and idempotent migration for populated ARIES databases.
-- Preserves all existing definition_embeddings rows unchanged.
-- Keeps Exact KNN search architecture (no HNSW/IVFFlat indexes).

-- 1. Distinguish definition-level vs patent-level representations
ALTER TABLE embedding_representations
    ADD COLUMN IF NOT EXISTS scope TEXT NOT NULL DEFAULT 'definition';

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'chk_embedding_representations_scope'
          AND conrelid = 'embedding_representations'::regclass
    ) THEN
        ALTER TABLE embedding_representations
            ADD CONSTRAINT chk_embedding_representations_scope
            CHECK (scope IN ('definition', 'patent'));
    END IF;
END;
$$;

-- 2. Patent-level dense embeddings (untyped VECTOR for Exact KNN across models)
CREATE TABLE IF NOT EXISTS patent_embeddings (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    patent_id BIGINT NOT NULL
        REFERENCES patents(id) ON DELETE CASCADE,
    model_id BIGINT NOT NULL
        REFERENCES embedding_models(id) ON DELETE RESTRICT,
    representation_id BIGINT NOT NULL
        REFERENCES embedding_representations(id) ON DELETE RESTRICT,
    embedded_text TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    embedding VECTOR NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (patent_id, model_id, representation_id)
);

-- Supports Exact KNN filtering by (model_id, representation_id)
CREATE INDEX IF NOT EXISTS idx_patent_embeddings_model_rep
    ON patent_embeddings (model_id, representation_id);

-- 3. Reuse existing dimensionality validation trigger function
DROP TRIGGER IF EXISTS trg_validate_patent_embedding_dimensions ON patent_embeddings;

CREATE TRIGGER trg_validate_patent_embedding_dimensions
    BEFORE INSERT OR UPDATE OF model_id, embedding
    ON patent_embeddings
    FOR EACH ROW
    EXECUTE FUNCTION validate_embedding_dimensions();

-- 4. Enforce that patent_embeddings only references scope='patent' representations
CREATE OR REPLACE FUNCTION validate_patent_embedding_scope()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    rep_scope TEXT;
BEGIN
    SELECT scope
    INTO rep_scope
    FROM embedding_representations
    WHERE id = NEW.representation_id;

    IF rep_scope IS NULL THEN
        RAISE EXCEPTION 'Unknown representation_id: %', NEW.representation_id;
    END IF;

    IF rep_scope <> 'patent' THEN
        RAISE EXCEPTION
            'Representation scope mismatch for representation_id %: expected ''patent'', got ''%''',
            NEW.representation_id, rep_scope;
    END IF;

    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_validate_patent_embedding_scope ON patent_embeddings;

CREATE TRIGGER trg_validate_patent_embedding_scope
    BEFORE INSERT OR UPDATE OF representation_id
    ON patent_embeddings
    FOR EACH ROW
    EXECUTE FUNCTION validate_patent_embedding_scope();

-- 5. Register patent-level representations (fail loudly on semantic conflict)
DO $$
DECLARE
    rec RECORD;
    existing_scope TEXT;
    existing_template TEXT;
BEGIN
    FOR rec IN
        SELECT *
        FROM (VALUES
            (
                'all_elements',
                1,
                'patent',
                'Patent-level representation using only the canonical list of technical elements (Unsurlar).',
                E'Unsurlar: {all_elements}'
            ),
            (
                'title_all_elements',
                1,
                'patent',
                'Patent-level representation combining patent title and canonical list of technical elements (Başlık + Unsurlar).',
                E'Başlık: {title}\nUnsurlar: {all_elements}'
            )
        ) AS v(name, version, scope, description, template)
    LOOP
        SELECT er.scope, er.template
        INTO existing_scope, existing_template
        FROM embedding_representations er
        WHERE er.name = rec.name
          AND er.version = rec.version;

        IF FOUND THEN
            IF existing_scope <> rec.scope OR existing_template <> rec.template THEN
                RAISE EXCEPTION
                    'Conflict for embedding_representations (% v%): existing (scope=%, template=%) differs from expected (scope=%, template=%)',
                    rec.name, rec.version, existing_scope, existing_template, rec.scope, rec.template;
            END IF;
        ELSE
            INSERT INTO embedding_representations (name, version, scope, description, template)
            VALUES (rec.name, rec.version, rec.scope, rec.description, rec.template);
        END IF;
    END LOOP;
END;
$$;
