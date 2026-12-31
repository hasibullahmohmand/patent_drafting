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
    embedding        vector(768)             -- see corpus_revision.embedding_model; empty for uninformative ones
);
CREATE INDEX IF NOT EXISTS definitions_name ON definitions (name_norm);
ALTER TABLE definitions ADD COLUMN IF NOT EXISTS source_title text NOT NULL DEFAULT '';
ALTER TABLE definitions ADD COLUMN IF NOT EXISTS source_elements text NOT NULL DEFAULT '';

-- Only expert-maintained aliases belong here; vector neighbours are not synonyms.
CREATE TABLE IF NOT EXISTS term_aliases (
    alias text PRIMARY KEY,
    canonical text NOT NULL,
    approved_by text NOT NULL,
    approved_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS corpus_revision (
    id integer PRIMARY KEY CHECK (id = 1),
    version bigint NOT NULL DEFAULT 0
);
ALTER TABLE corpus_revision ADD COLUMN IF NOT EXISTS embedding_model text NOT NULL DEFAULT ''; -- vectors of two models cannot be compared
INSERT INTO corpus_revision (id) VALUES (1) ON CONFLICT DO NOTHING;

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

ALTER TABLE projects ADD COLUMN IF NOT EXISTS uses_cloud boolean NOT NULL DEFAULT false; -- invented or published, a cloud model may read it
ALTER TABLE approved_definitions ADD COLUMN IF NOT EXISTS source_ids text[] NOT NULL DEFAULT '{}';
ALTER TABLE claim_versions ADD COLUMN IF NOT EXISTS validation jsonb NOT NULL DEFAULT '{}';

CREATE TABLE IF NOT EXISTS specification_versions (
    project_id uuid NOT NULL REFERENCES projects (id) ON DELETE CASCADE,
    version integer NOT NULL,
    sections jsonb NOT NULL,
    validation jsonb NOT NULL,
    approved boolean NOT NULL DEFAULT false,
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
ALTER TABLE figures ADD COLUMN IF NOT EXISTS original bytea;                       -- picture of the inventor, if `image` was made from it
ALTER TABLE figures ADD COLUMN IF NOT EXISTS detail smallint NOT NULL DEFAULT 0;    -- 0: as sent, 1..3: line drawing with this much detail
ALTER TABLE figures ADD COLUMN IF NOT EXISTS labels jsonb;                         -- old numerals and words in the picture, NULL: not read yet
ALTER TABLE figures ADD COLUMN IF NOT EXISTS whole bytea;                          -- picture of the report, if it was divided into several figures
ALTER TABLE figures ADD COLUMN IF NOT EXISTS part_of bigint;                       -- the figure that keeps this picture
ALTER TABLE figures ADD COLUMN IF NOT EXISTS is_line boolean NOT NULL DEFAULT true; -- false: a colour picture, not allowed in an application

-- Durations for the evaluation. Contains no text of an invention.
CREATE TABLE IF NOT EXISTS events (
    id         bigserial PRIMARY KEY,
    project_id uuid NOT NULL REFERENCES projects (id) ON DELETE CASCADE,
    name       text NOT NULL,                -- 'model:definitions', 'expert:parts', 'error'
    seconds    real NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
