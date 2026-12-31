-- Exact UTF-8 input identity for embedding persistence.

ALTER TABLE corporate.search_representations
    ADD COLUMN input_sha256 TEXT;

UPDATE corporate.search_representations
SET input_sha256 = encode(
    sha256(convert_to(search_text, 'UTF8')),
    'hex'
);

ALTER TABLE corporate.search_representations
    ALTER COLUMN input_sha256 SET NOT NULL,

    ADD CONSTRAINT search_representation_input_hash_check
        CHECK (
            input_sha256 = encode(
                sha256(convert_to(search_text, 'UTF8')),
                'hex'
            )
        ),

    ADD CONSTRAINT search_representation_input_identity_key
        UNIQUE (id, input_sha256);


CREATE FUNCTION corporate.set_representation_input_sha256()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    NEW.input_sha256 := encode(
        sha256(convert_to(NEW.search_text, 'UTF8')),
        'hex'
    );

    RETURN NEW;
END;
$$;


CREATE TRIGGER search_representation_input_sha256_trigger
BEFORE INSERT OR UPDATE
ON corporate.search_representations
FOR EACH ROW
EXECUTE FUNCTION corporate.set_representation_input_sha256();


-- Immutable embedding model identities.

CREATE TABLE corporate.embedding_models (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    model_id TEXT NOT NULL,

    model_revision TEXT NOT NULL,

    config_fingerprint TEXT NOT NULL,

    artifact_fingerprint TEXT NOT NULL,

    dimension INTEGER NOT NULL,

    normalized BOOLEAN NOT NULL,

    configuration JSONB NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT embedding_model_identity_key
        UNIQUE (
            config_fingerprint,
            artifact_fingerprint
        ),

    CONSTRAINT embedding_model_shape_key
        UNIQUE (
            id,
            dimension,
            normalized
        ),

    CONSTRAINT embedding_model_id_check
        CHECK (btrim(model_id) <> ''),

    CONSTRAINT embedding_model_revision_check
        CHECK (btrim(model_revision) <> ''),

    CONSTRAINT embedding_model_config_hash_check
        CHECK (
            config_fingerprint ~ '^[0-9a-f]{64}$'
        ),

    CONSTRAINT embedding_model_artifact_hash_check
        CHECK (
            artifact_fingerprint ~ '^[0-9a-f]{64}$'
        ),

    CONSTRAINT embedding_model_dimension_check
        CHECK (
            dimension BETWEEN 1 AND 16000
        ),

    CONSTRAINT embedding_model_configuration_check
        CHECK (
            jsonb_typeof(configuration) = 'object'
            AND configuration @> jsonb_build_object(
                'model_id', model_id,
                'revision', model_revision,
                'dimension', dimension,
                'normalized', normalized
            )
        )
);


-- Persistent embedding records.

CREATE TABLE corporate.embedding_records (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    embedding_model_id BIGINT NOT NULL,

    dimension INTEGER NOT NULL,

    normalized BOOLEAN NOT NULL,

    purpose TEXT NOT NULL,

    input_sha256 TEXT NOT NULL,

    embedding public.vector NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT embedding_record_model_fk
        FOREIGN KEY (
            embedding_model_id,
            dimension,
            normalized
        )
        REFERENCES corporate.embedding_models (
            id,
            dimension,
            normalized
        )
        ON DELETE RESTRICT,

    CONSTRAINT embedding_record_identity_key
        UNIQUE (
            embedding_model_id,
            purpose,
            input_sha256
        ),

    CONSTRAINT embedding_record_binding_key
        UNIQUE (
            id,
            embedding_model_id,
            purpose,
            input_sha256
        ),

    CONSTRAINT embedding_record_purpose_check
        CHECK (
            purpose IN ('document', 'query')
        ),

    CONSTRAINT embedding_record_input_hash_check
        CHECK (
            input_sha256 ~ '^[0-9a-f]{64}$'
        ),

    CONSTRAINT embedding_record_dimension_check
        CHECK (
            public.vector_dims(embedding) = dimension
        ),

    CONSTRAINT embedding_record_norm_check
        CHECK (
            public.vector_norm(embedding) > 0
            AND public.vector_norm(embedding)
                < 'Infinity'::double precision
        ),

    CONSTRAINT embedding_record_normalization_check
        CHECK (
            NOT normalized
            OR abs(
                public.vector_norm(embedding) - 1.0
            ) <= 0.001
        )
);


-- Bind source representations to matching document vectors.

CREATE TABLE corporate.representation_embeddings (
    search_representation_id BIGINT NOT NULL,

    embedding_model_id BIGINT NOT NULL,

    embedding_record_id BIGINT NOT NULL,

    purpose TEXT NOT NULL DEFAULT 'document',

    input_sha256 TEXT NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT representation_embedding_pk
        PRIMARY KEY (
            search_representation_id,
            embedding_model_id
        ),

    CONSTRAINT representation_embedding_source_fk
        FOREIGN KEY (
            search_representation_id,
            input_sha256
        )
        REFERENCES corporate.search_representations (
            id,
            input_sha256
        )
        ON DELETE RESTRICT,

    CONSTRAINT representation_embedding_record_fk
        FOREIGN KEY (
            embedding_record_id,
            embedding_model_id,
            purpose,
            input_sha256
        )
        REFERENCES corporate.embedding_records (
            id,
            embedding_model_id,
            purpose,
            input_sha256
        )
        ON DELETE RESTRICT,

    CONSTRAINT representation_embedding_purpose_check
        CHECK (purpose = 'document')
);


CREATE INDEX representation_embeddings_model_idx
    ON corporate.representation_embeddings (
        embedding_model_id,
        search_representation_id
    );


CREATE INDEX representation_embeddings_record_idx
    ON corporate.representation_embeddings (
        embedding_record_id
    );
