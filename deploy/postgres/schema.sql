-- Corporate Patent RAG Database Schema (IP1 & IP2)
-- Engine: PostgreSQL + pgvector (Exact KNN search; no HNSW/IVFFlat indexes at this stage)

CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Source patent documents (one row per unique Excel File Name)
CREATE TABLE IF NOT EXISTS patents (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    patent_code TEXT NOT NULL,
    file_name TEXT NOT NULL UNIQUE,
    title TEXT,
    all_elements TEXT[] NOT NULL DEFAULT '{}',
    all_elements_source TEXT NOT NULL DEFAULT 'original_column_g'
        CHECK (all_elements_source IN (
            'original_column_g',
            'selected_highest_overlap',
            'reconstructed_from_elements'
        )),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_patents_patent_code
    ON patents (patent_code);

-- 2. Technical elements within each patent
CREATE TABLE IF NOT EXISTS patent_elements (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    patent_id BIGINT NOT NULL
        REFERENCES patents(id) ON DELETE RESTRICT,
    reference_number TEXT NOT NULL,
    element_name TEXT NOT NULL,
    element_name_norm TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (patent_id, reference_number, element_name)
);

CREATE INDEX IF NOT EXISTS idx_patent_elements_patent_id
    ON patent_elements (patent_id);

CREATE INDEX IF NOT EXISTS idx_patent_elements_name_norm
    ON patent_elements (element_name_norm);

-- 3. Element definitions & Excel provenance
CREATE TABLE IF NOT EXISTS element_definitions (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    element_id BIGINT NOT NULL
        REFERENCES patent_elements(id) ON DELETE RESTRICT,
    definition TEXT NOT NULL,
    definition_hash TEXT NOT NULL,
    source_position TEXT,
    source_rows INTEGER[] NOT NULL
        CHECK (cardinality(source_rows) > 0),
    source_provenance JSONB NOT NULL
        CHECK (
            jsonb_typeof(source_provenance) = 'array'
            AND jsonb_array_length(source_provenance) > 0
        ),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (element_id, definition_hash)
);

CREATE INDEX IF NOT EXISTS idx_element_definitions_element_id
    ON element_definitions (element_id);

-- 4. Controlled Turkish synonym mappings for element lookup
CREATE TABLE IF NOT EXISTS element_synonyms (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    canonical_term_norm TEXT NOT NULL,
    synonym_term TEXT NOT NULL,
    synonym_term_norm TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'manual',
    notes TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (canonical_term_norm, synonym_term_norm)
);

CREATE INDEX IF NOT EXISTS idx_element_synonyms_synonym_norm
    ON element_synonyms (synonym_term_norm);

CREATE INDEX IF NOT EXISTS idx_element_synonyms_canonical_norm
    ON element_synonyms (canonical_term_norm);

-- 5. Registered embedding model configurations
CREATE TABLE IF NOT EXISTS embedding_models (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    quantization TEXT NOT NULL,
    dimensions INTEGER NOT NULL CHECK (dimensions > 0),
    runtime TEXT NOT NULL,
    description TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (name, version, quantization, dimensions, runtime)
);

-- 6. Versioned text representation strategies
CREATE TABLE IF NOT EXISTS embedding_representations (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1 CHECK (version > 0),
    scope TEXT NOT NULL DEFAULT 'definition'
        CONSTRAINT chk_embedding_representations_scope
        CHECK (scope IN ('definition', 'patent')),
    description TEXT,
    template TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (name, version)
);

-- 7. Generated dense vectors (untyped VECTOR for Exact KNN across models)
CREATE TABLE IF NOT EXISTS definition_embeddings (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    definition_id BIGINT NOT NULL
        REFERENCES element_definitions(id) ON DELETE CASCADE,
    model_id BIGINT NOT NULL
        REFERENCES embedding_models(id) ON DELETE RESTRICT,
    representation_id BIGINT NOT NULL
        REFERENCES embedding_representations(id) ON DELETE RESTRICT,
    embedded_text TEXT NOT NULL,
    embedding VECTOR NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (definition_id, model_id, representation_id)
);

-- Supports Exact KNN filtering by (model_id, representation_id)
CREATE INDEX IF NOT EXISTS idx_definition_embeddings_model_rep
    ON definition_embeddings (model_id, representation_id);

-- Enforce embedding dimensionality against embedding_models.dimensions
CREATE OR REPLACE FUNCTION validate_embedding_dimensions()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    expected_dims INTEGER;
    actual_dims INTEGER;
BEGIN
    SELECT dimensions
    INTO expected_dims
    FROM embedding_models
    WHERE id = NEW.model_id;

    IF expected_dims IS NULL THEN
        RAISE EXCEPTION 'Unknown model_id: %', NEW.model_id;
    END IF;

    actual_dims := vector_dims(NEW.embedding);

    IF actual_dims <> expected_dims THEN
        RAISE EXCEPTION
            'Embedding dimension mismatch for model_id %: expected %, got %',
            NEW.model_id, expected_dims, actual_dims;
    END IF;

    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_validate_embedding_dimensions ON definition_embeddings;

CREATE TRIGGER trg_validate_embedding_dimensions
    BEFORE INSERT OR UPDATE OF model_id, embedding
    ON definition_embeddings
    FOR EACH ROW
    EXECUTE FUNCTION validate_embedding_dimensions();

-- 8. Patent-level dense vectors (untyped VECTOR for Exact KNN across models)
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

DROP TRIGGER IF EXISTS trg_validate_patent_embedding_dimensions ON patent_embeddings;

CREATE TRIGGER trg_validate_patent_embedding_dimensions
    BEFORE INSERT OR UPDATE OF model_id, embedding
    ON patent_embeddings
    FOR EACH ROW
    EXECUTE FUNCTION validate_embedding_dimensions();

-- Enforce that patent_embeddings only references scope='patent' representations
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
