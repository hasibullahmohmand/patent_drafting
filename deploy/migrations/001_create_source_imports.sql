CREATE TABLE source_imports (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    file_name text NOT NULL,
    sha256 text NOT NULL UNIQUE,
    imported_at timestamptz NOT NULL DEFAULT now()
);