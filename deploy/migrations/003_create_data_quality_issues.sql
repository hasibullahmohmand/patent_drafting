
CREATE TABLE public.data_quality_issues (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    source_row_id BIGINT NOT NULL
        REFERENCES public.source_rows(id)
        ON DELETE RESTRICT,

    issue_type TEXT NOT NULL,

    severity TEXT NOT NULL,

    description TEXT NOT NULL,

    affected_columns INTEGER[] NOT NULL
        DEFAULT ARRAY[]::INTEGER[],

    related_source_row_ids BIGINT[] NOT NULL
        DEFAULT ARRAY[]::BIGINT[],

    rule_version TEXT NOT NULL DEFAULT '1',

    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT data_quality_issues_type_check
        CHECK (
            issue_type IN (
                'empty_row',
                'missing_element_name',
                'missing_reference',
                'missing_definition',
                'missing_patent_context',
                'exact_duplicate',
                'inconsistent_context',
                'unverified_position',
                'inconsistent_semantic_split'
            )
        ),

    CONSTRAINT data_quality_issues_severity_check
        CHECK (
            severity IN (
                'info',
                'warning',
                'error'
            )
        ),

    CONSTRAINT data_quality_issues_description_check
        CHECK (btrim(description) <> ''),

    CONSTRAINT data_quality_issues_rule_version_check
        CHECK (btrim(rule_version) <> ''),

    CONSTRAINT data_quality_issues_related_rows_check
        CHECK (
            array_position(
                related_source_row_ids,
                NULL
            ) IS NULL
            AND 0 < ALL(related_source_row_ids)
            AND NOT (
                source_row_id = ANY(related_source_row_ids)
            )
        ),

    CONSTRAINT data_quality_issues_columns_check
        CHECK (
            array_position(affected_columns, NULL) IS NULL
            AND 0 < ALL(affected_columns)
    ),

    CONSTRAINT data_quality_issues_identity_key
        UNIQUE (
            source_row_id,
            issue_type,
            rule_version
        )
);

CREATE INDEX data_quality_issues_type_idx
    ON public.data_quality_issues(issue_type);

CREATE INDEX data_quality_issues_severity_idx
    ON public.data_quality_issues(severity);
