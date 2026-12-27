CREATE TABLE corporate.search_representations (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    definition_id BIGINT NOT NULL
        REFERENCES corporate.definitions(id)
        ON DELETE RESTRICT,

    representation_type TEXT NOT NULL,

    representation_version TEXT NOT NULL DEFAULT '1',

    search_text TEXT NOT NULL,

    representation_hash TEXT NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT search_representation_identity_key
        UNIQUE (
            definition_id,
            representation_type,
            representation_version
        ),

    CONSTRAINT search_representation_type_check
        CHECK (
            representation_type IN ('A', 'B', 'C')
        ),

    CONSTRAINT search_representation_version_check
        CHECK (
            representation_version <> ''
            AND representation_version = btrim(
                representation_version,
                E' \t\n\r'
            )
        ),

    CONSTRAINT search_representation_text_check
        CHECK (
            search_text <> ''
            AND search_text = btrim(
                search_text,
                E' \t\n\r'
            )
            AND strpos(search_text, chr(13)) = 0
        ),

    CONSTRAINT search_representation_hash_check
        CHECK (
            representation_hash ~ '^[0-9a-f]{64}$'
        )
);

CREATE INDEX search_representations_type_version_idx
    ON corporate.search_representations (
        representation_type,
        representation_version,
        id
    );

CREATE INDEX search_representations_hash_idx
    ON corporate.search_representations (
        representation_hash
    );
