
"""Integration tests for PostgreSQL migration execution."""

from pathlib import Path

import pytest
from patent_api.db.baseline import (
    EXPECTED_INITIAL_SQL,
    BaselineError,
)
from patent_api.db.connection import connect_database
from patent_api.db.migrations import (
    MIGRATION_LOCK_ID,
    MigrationError,
    discover_migrations,
    get_applied_migrations,
    run_migrations,
)
from psycopg.errors import LockNotAvailable, UndefinedTable

MIGRATION_DIRECTORY = Path("deploy/migrations")


@pytest.fixture
def initial_migrations():
    return discover_migrations(MIGRATION_DIRECTORY)[:1]


def table_exists(connection, table_name):
    row = connection.execute(
        "SELECT to_regclass(%s) IS NOT NULL AS exists",
        (f"public.{table_name}",),
    ).fetchone()

    return row["exists"]


def test_migrations_on_clean_database(
    database_connection,
    initial_migrations,
):
    executed = run_migrations(
        database_connection,
        initial_migrations,
    )

    assert executed == [1]
    assert table_exists(database_connection, "source_imports")
    assert table_exists(database_connection, "schema_migrations")

    history = get_applied_migrations(database_connection)

    assert history[1]["execution_type"] == "applied"
    assert history[1]["checksum"] == initial_migrations[0].checksum


def test_repeated_execution_is_idempotent(
    database_connection,
    initial_migrations,
):
    first = run_migrations(
        database_connection,
        initial_migrations,
    )

    second = run_migrations(
        database_connection,
        initial_migrations,
    )

    assert first == [1]
    assert second == []

    history = get_applied_migrations(database_connection)

    assert len(history) == 1


def test_modified_migration_is_rejected(
    database_connection,
    initial_migrations,
    tmp_path,
):
    run_migrations(
        database_connection,
        initial_migrations,
    )

    initial = initial_migrations[0]

    (tmp_path / initial.filename).write_text(
        initial.sql + "\n-- Modified migration\n",
        encoding="utf-8",
    )

    modified = discover_migrations(tmp_path)

    with pytest.raises(MigrationError, match="checksum"):
        run_migrations(database_connection, modified)

    history = get_applied_migrations(database_connection)

    assert history[1]["checksum"] == initial.checksum


def test_failed_migration_is_rolled_back(
    database_connection,
    initial_migrations,
    tmp_path,
):
    initial = initial_migrations[0]

    (tmp_path / initial.filename).write_text(
        initial.sql,
        encoding="utf-8",
    )

    (tmp_path / "002_failing_migration.sql").write_text(
        """
        CREATE TABLE rollback_probe (
            id bigint PRIMARY KEY
        );

        INSERT INTO missing_table VALUES (1);
        """,
        encoding="utf-8",
    )

    migrations = discover_migrations(tmp_path)

    with pytest.raises(UndefinedTable):
        run_migrations(database_connection, migrations)

    assert table_exists(database_connection, "source_imports")
    assert not table_exists(database_connection, "rollback_probe")

    history = get_applied_migrations(database_connection)

    assert list(history) == [1]

    (tmp_path / "002_failing_migration.sql").write_text(
        "CREATE TABLE rollback_probe (id bigint PRIMARY KEY);",
        encoding="utf-8",
    )

    repaired = discover_migrations(tmp_path)

    assert run_migrations(database_connection, repaired) == [2]
    assert table_exists(database_connection, "rollback_probe")


def test_valid_baseline_preserves_existing_data(
    database_connection,
    initial_migrations,
):
    database_connection.execute(EXPECTED_INITIAL_SQL)

    database_connection.execute(
        """
        INSERT INTO public.source_imports (
            file_name,
            sha256
        )
        VALUES (%s, %s)
        """,
        ("existing.xlsx", "a" * 64),
    )

    executed = run_migrations(
        database_connection,
        initial_migrations,
        baseline_existing_001=True,
    )

    assert executed == []

    history = get_applied_migrations(database_connection)

    assert history[1]["execution_type"] == "baseline"

    row = database_connection.execute("""
        SELECT file_name, sha256
        FROM public.source_imports
    """).fetchone()

    assert row["file_name"] == "existing.xlsx"
    assert row["sha256"] == "a" * 64


def test_invalid_baseline_is_rejected(
    database_connection,
    initial_migrations,
):
    database_connection.execute("""
        CREATE TABLE public.source_imports (
            id bigint PRIMARY KEY
        )
    """)

    with pytest.raises(BaselineError, match="columns"):
        run_migrations(
            database_connection,
            initial_migrations,
            baseline_existing_001=True,
        )

    assert get_applied_migrations(database_connection) == {}


def test_baseline_requires_existing_table(
    database_connection,
    initial_migrations,
):
    with pytest.raises(BaselineError, match="does not exist"):
        run_migrations(
            database_connection,
            initial_migrations,
            baseline_existing_001=True,
        )

    assert get_applied_migrations(database_connection) == {}


def test_baseline_cannot_be_repeated(
    database_connection,
    initial_migrations,
):
    database_connection.execute(EXPECTED_INITIAL_SQL)

    run_migrations(
        database_connection,
        initial_migrations,
        baseline_existing_001=True,
    )

    with pytest.raises(MigrationError, match="empty migration history"):
        run_migrations(
            database_connection,
            initial_migrations,
            baseline_existing_001=True,
        )


def test_advisory_lock_blocks_concurrent_migration(
    database_connection,
    isolated_database_settings,
    initial_migrations,
):
    database_connection.execute(
        "SELECT pg_advisory_lock(%s)",
        (MIGRATION_LOCK_ID,),
    )

    try:
        with connect_database(
            isolated_database_settings,
            autocommit=True,
        ) as second_connection:
            with pytest.raises(LockNotAvailable):
                run_migrations(
                    second_connection,
                    initial_migrations,
                )

        assert not table_exists(
            database_connection,
            "schema_migrations",
        )

    finally:
        database_connection.execute(
            "SELECT pg_advisory_unlock(%s)",
            (MIGRATION_LOCK_ID,),
        )

    assert run_migrations(
        database_connection,
        initial_migrations,
    ) == [1]
