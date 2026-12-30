-- Safe to run again: nothing is deleted or overwritten.
CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Corporate knowledge, loaded from the Excel file and never changed by the program
CREATE TABLE IF NOT EXISTS patents (
    code          text PRIMARY KEY,          -- P0257
    title         text NOT NULL,
    leakage_group text NOT NULL,             -- copies and siblings share one group
    all_elements  text NOT NULL
);

CREATE TABLE IF NOT EXISTS definitions (
    source_id        text PRIMARY KEY,       -- P0257-R123 = row 123 of the Excel file
    patent           text NOT NULL REFERENCES patents (code),
    element_name     text NOT NULL,
    name_norm        text NOT NULL,          -- lower case, for comparison
    old_reference    text NOT NULL,          -- never copied into a new claim
    definition       text NOT NULL,          -- without the old numerals
    is_uninformative boolean NOT NULL,
    embedding        vector(768)             -- EmbeddingGemma 2; empty for uninformative ones
);
CREATE INDEX IF NOT EXISTS definitions_name ON definitions (name_norm);

-- 2. New inventions
CREATE TABLE IF NOT EXISTS projects (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    title      text NOT NULL,
    documents  text[] NOT NULL DEFAULT '{}', -- file names only
    status     text NOT NULL CHECK (status IN ('running', 'waiting', 'done', 'error')),
    step       text NOT NULL DEFAULT '',     -- what the expert is asked now
    progress   jsonb NOT NULL DEFAULT '{}',
    error      text NOT NULL DEFAULT '',
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

-- Every approved wording. A changed definition is a new version, the old one stays.
CREATE TABLE IF NOT EXISTS approved_definitions (
    id           bigserial PRIMARY KEY,
    project_id   uuid NOT NULL REFERENCES projects (id) ON DELETE CASCADE,
    element_name text NOT NULL,
    name_norm    text NOT NULL,
    version      integer NOT NULL,
    text         text NOT NULL,
    unchanged    boolean NOT NULL,           -- accepted exactly as the model wrote it
    approved_by  text NOT NULL,
    approved_at  timestamptz NOT NULL DEFAULT now(),
    is_shared    boolean NOT NULL DEFAULT false, -- true = other projects may see it
    embedding    vector(768),
    UNIQUE (project_id, name_norm, version)
);

CREATE TABLE IF NOT EXISTS claim_versions (
    project_id uuid NOT NULL REFERENCES projects (id) ON DELETE CASCADE,
    version    integer NOT NULL,
    claims     jsonb NOT NULL,
    problems   jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (project_id, version)
);

-- Drawings of the inventor. Numbers are not stored: they always come from the current claims.
CREATE TABLE IF NOT EXISTS figures (
    id         bigserial PRIMARY KEY,
    project_id uuid NOT NULL REFERENCES projects (id) ON DELETE CASCADE,
    caption    text NOT NULL DEFAULT '',
    image      bytea NOT NULL,               -- PNG
    marks      jsonb NOT NULL DEFAULT '[]'   -- [{"name": "flanş", "x": 0.4, "y": 0.2}], 0..1 from the top left
);

-- Durations for the evaluation. Contains no text of an invention.
CREATE TABLE IF NOT EXISTS events (
    id         bigserial PRIMARY KEY,
    project_id uuid NOT NULL REFERENCES projects (id) ON DELETE CASCADE,
    name       text NOT NULL,                -- 'model:definitions', 'expert:parts', 'error'
    seconds    real NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
