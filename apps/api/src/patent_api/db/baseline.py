
"""Schema verification for the manually applied initial migration."""

from psycopg import Connection
from psycopg.rows import DictRow

EXPECTED_INITIAL_SQL = """
CREATE TABLE source_imports (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    file_name text NOT NULL,
    sha256 text NOT NULL UNIQUE,
    imported_at timestamptz NOT NULL DEFAULT now()
);
"""

EXPECTED_COLUMNS = [
    {
        "column_name": "id",
        "data_type": "bigint",
        "not_null": True,
        "identity_type": "a",
        "default_expression": None,
    },
    {
        "column_name": "file_name",
        "data_type": "text",
        "not_null": True,
        "identity_type": "",
        "default_expression": None,
    },
    {
        "column_name": "sha256",
        "data_type": "text",
        "not_null": True,
        "identity_type": "",
        "default_expression": None,
    },
    {
        "column_name": "imported_at",
        "data_type": "timestamp with time zone",
        "not_null": True,
        "identity_type": "",
        "default_expression": "now()",
    },
]

EXPECTED_CONSTRAINTS = [
    {
        "constraint_type": "p",
        "definition": "PRIMARY KEY (id)",
        "validated": True,
        "deferrable": False,
    },
    {
        "constraint_type": "u",
        "definition": "UNIQUE (sha256)",
        "validated": True,
        "deferrable": False,
    },
]


class BaselineError(RuntimeError):
    """Raised when an existing schema cannot be safely baselined."""


def normalize_sql(sql: str) -> str:
    """Normalize whitespace for initial migration verification."""

    return " ".join(sql.split())


def verify_initial_migration(filename: str, sql: str) -> None:
    """Ensure baseline is restricted to the known initial migration."""

    if filename != "001_create_source_imports.sql":
        raise BaselineError("Unexpected initial migration filename.")

    if normalize_sql(sql) != normalize_sql(EXPECTED_INITIAL_SQL):
        raise BaselineError("Initial migration SQL differs from expected SQL.")


def verify_source_imports_schema(
    connection: Connection[DictRow],
) -> None:
    """Verify the existing source_imports table before baseline."""

    table = connection.execute("""
        SELECT c.relkind AS relation_kind
        FROM pg_catalog.pg_class AS c
        JOIN pg_catalog.pg_namespace AS n
            ON n.oid = c.relnamespace
        WHERE n.nspname = 'public'
          AND c.relname = 'source_imports'
    """).fetchone()

    if table is None or table["relation_kind"] != "r":
        raise BaselineError(
            "Expected public.source_imports table does not exist."
        )

    connection.execute("""
        LOCK TABLE public.source_imports
        IN ACCESS EXCLUSIVE MODE
    """)

    columns = connection.execute("""
        SELECT
            a.attname AS column_name,
            pg_catalog.format_type(
                a.atttypid,
                a.atttypmod
            ) AS data_type,
            a.attnotnull AS not_null,
            a.attidentity AS identity_type,
            pg_catalog.pg_get_expr(
                d.adbin,
                d.adrelid
            ) AS default_expression
        FROM pg_catalog.pg_attribute AS a
        LEFT JOIN pg_catalog.pg_attrdef AS d
            ON d.adrelid = a.attrelid
            AND d.adnum = a.attnum
        WHERE a.attrelid = 'public.source_imports'::regclass
          AND a.attnum > 0
          AND NOT a.attisdropped
        ORDER BY a.attnum
    """).fetchall()

    if columns != EXPECTED_COLUMNS:
        raise BaselineError(
            "Existing source_imports columns differ from expected schema."
        )

    constraints = connection.execute("""
        SELECT
            contype AS constraint_type,
            pg_catalog.pg_get_constraintdef(oid) AS definition,
            convalidated AS validated,
            condeferrable AS deferrable
        FROM pg_catalog.pg_constraint
        WHERE conrelid = 'public.source_imports'::regclass
        ORDER BY contype, conname
    """).fetchall()

    if constraints != EXPECTED_CONSTRAINTS:
        raise BaselineError(
            "Existing source_imports constraints differ from expected schema."
        )
