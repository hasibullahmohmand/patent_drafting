
-- Extend source import metadata.

ALTER TABLE public.source_imports
    ADD COLUMN dataset_type text NOT NULL,
    ADD COLUMN file_size_bytes bigint NOT NULL,
    ADD COLUMN schema_version integer NOT NULL DEFAULT 1,
    ADD COLUMN storage_ref text;

ALTER TABLE public.source_imports
    ADD CONSTRAINT source_imports_dataset_type_check
        CHECK (dataset_type IN ('primary', 'auxiliary')),
    ADD CONSTRAINT source_imports_file_size_check
        CHECK (file_size_bytes >= 0),
    ADD CONSTRAINT source_imports_schema_version_check
        CHECK (schema_version >= 1),
    ADD CONSTRAINT source_imports_sha256_check
        CHECK (sha256 ~ '^[a-f0-9]{64}$'),
    ADD CONSTRAINT source_imports_file_name_check
        CHECK (length(file_name) > 0),
    ADD CONSTRAINT source_imports_storage_ref_check
        CHECK (storage_ref IS NULL OR length(storage_ref) > 0);


-- Preserve original spreadsheet rows.

CREATE TABLE public.source_rows (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    import_id bigint NOT NULL
        REFERENCES public.source_imports(id)
        ON DELETE RESTRICT,

    sheet_name text NOT NULL
        CHECK (length(sheet_name) > 0),

    excel_row_number integer NOT NULL
        CHECK (excel_row_number >= 1),

    raw_data jsonb NOT NULL
        CHECK (
            jsonb_typeof(raw_data) = 'array'
            AND jsonb_array_length(raw_data) > 0
        ),

    row_hash text NOT NULL
        CHECK (row_hash ~ '^[a-f0-9]{64}$'),

    created_at timestamptz NOT NULL DEFAULT now(),

    CONSTRAINT source_rows_location_unique
        UNIQUE (import_id, sheet_name, excel_row_number)
);

CREATE INDEX source_rows_row_hash_idx
    ON public.source_rows (row_hash);


-- Record import execution attempts independently.

CREATE TABLE public.source_import_attempts (
    attempt_id uuid PRIMARY KEY,

    import_id bigint
        REFERENCES public.source_imports(id)
        ON DELETE RESTRICT,

    file_name text NOT NULL
        CHECK (length(file_name) > 0),

    sha256 text NOT NULL
        CHECK (sha256 ~ '^[a-f0-9]{64}$'),

    dataset_type text NOT NULL
        CHECK (dataset_type IN ('primary', 'auxiliary')),

    status text NOT NULL
        CHECK (
            status IN (
                'running',
                'succeeded',
                'failed',
                'skipped'
            )
        ),

    started_at timestamptz NOT NULL,

    finished_at timestamptz,

    rows_imported bigint NOT NULL DEFAULT 0
        CHECK (rows_imported >= 0),

    error_code text
        CHECK (error_code IS NULL OR length(error_code) > 0),

    CONSTRAINT source_import_attempts_time_order_check
        CHECK (
            finished_at IS NULL
            OR finished_at >= started_at
        ),

    CONSTRAINT source_import_attempts_completion_check
        CHECK (
            (status = 'running' AND finished_at IS NULL)
            OR
            (status <> 'running' AND finished_at IS NOT NULL)
        ),

    CONSTRAINT source_import_attempts_import_check
        CHECK (
            status NOT IN ('succeeded', 'skipped')
            OR import_id IS NOT NULL
        ),

    CONSTRAINT source_import_attempts_error_check
        CHECK (
            (status = 'failed' AND error_code IS NOT NULL)
            OR
            (status <> 'failed' AND error_code IS NULL)
        ),

    CONSTRAINT source_import_attempts_rows_check
        CHECK (
            status = 'succeeded'
            OR rows_imported = 0
        )
);

CREATE INDEX source_import_attempts_sha256_idx
    ON public.source_import_attempts (sha256);

CREATE INDEX source_import_attempts_import_id_idx
    ON public.source_import_attempts (import_id);

CREATE INDEX source_import_attempts_status_idx
    ON public.source_import_attempts (status, started_at);
