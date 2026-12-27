CREATE TABLE public.normalized_source_rows (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    source_row_id BIGINT NOT NULL
        REFERENCES public.source_rows(id)
        ON DELETE RESTRICT,

    dataset_type TEXT NOT NULL
        CHECK (dataset_type IN ('primary', 'auxiliary')),

    normalization_version TEXT NOT NULL DEFAULT '1'
        CHECK (btrim(normalization_version) <> ''),

    quality_rule_version TEXT NOT NULL DEFAULT '1'
        CHECK (btrim(quality_rule_version) <> ''),

    reference TEXT,

    element_name TEXT,
    element_name_key TEXT,
    definition TEXT,

    patent_title TEXT,
    patent_title_key TEXT,
    source_file_name TEXT,

    position_text TEXT,
    context_elements_text TEXT,

    common_general_knowledge TEXT,
    case_specific_definition TEXT,

    status TEXT NOT NULL
        CHECK (
            status IN (
                'eligible',
                'excluded',
                'auxiliary_only'
            )
        ),

    exclusion_reasons TEXT[] NOT NULL
        DEFAULT ARRAY[]::TEXT[],

    duplicate_of_source_row_id BIGINT
        REFERENCES public.source_rows(id)
        ON DELETE RESTRICT,

    content_hash TEXT
        CHECK (
            content_hash IS NULL
            OR content_hash ~ '^[0-9a-f]{64}$'
        ),

    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT normalized_source_rows_identity_key
        UNIQUE (
            source_row_id,
            normalization_version,
            quality_rule_version
        ),

    CONSTRAINT normalized_source_rows_no_self_duplicate
        CHECK (
            duplicate_of_source_row_id IS NULL
            OR duplicate_of_source_row_id <> source_row_id
        ),

    CONSTRAINT normalized_source_rows_valid_reasons
        CHECK (
            array_position(
                exclusion_reasons,
                NULL
            ) IS NULL
            AND exclusion_reasons <@ ARRAY[
                'empty_row',
                'missing_element_name',
                'missing_definition',
                'invalid_field_type',
                'quality_error'
            ]::TEXT[]
        ),

    CONSTRAINT normalized_source_rows_element_key_pair
        CHECK (
            (element_name IS NULL)
            = (element_name_key IS NULL)
        ),

    CONSTRAINT normalized_source_rows_title_key_pair
        CHECK (
            (patent_title IS NULL)
            = (patent_title_key IS NULL)
        ),

    CONSTRAINT normalized_source_rows_status_consistency
        CHECK (
            (
                status = 'excluded'
                AND cardinality(exclusion_reasons) > 0
                AND content_hash IS NULL
            )
            OR
            (
                status IN ('eligible', 'auxiliary_only')
                AND cardinality(exclusion_reasons) = 0
                AND element_name IS NOT NULL
                AND btrim(element_name) <> ''
                AND definition IS NOT NULL
                AND btrim(definition) <> ''
                AND content_hash IS NOT NULL
            )
        ),

    CONSTRAINT normalized_source_rows_dataset_consistency
        CHECK (
            (
                dataset_type = 'primary'
                AND status IN ('eligible', 'excluded')
                AND common_general_knowledge IS NULL
                AND case_specific_definition IS NULL
            )
            OR
            (
                dataset_type = 'auxiliary'
                AND status IN ('auxiliary_only', 'excluded')
            )
        )
);

CREATE INDEX idx_normalized_source_rows_status
    ON public.normalized_source_rows(status);

CREATE INDEX idx_normalized_source_rows_content_hash
    ON public.normalized_source_rows(content_hash)
    WHERE content_hash IS NOT NULL;

CREATE INDEX idx_normalized_source_rows_duplicate
    ON public.normalized_source_rows(
        duplicate_of_source_row_id
    )
    WHERE duplicate_of_source_row_id IS NOT NULL;
