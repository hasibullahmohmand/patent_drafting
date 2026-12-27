
"""Versioned PostgreSQL schema migration runner."""

import argparse
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from psycopg import Connection
from psycopg.rows import DictRow

from patent_api.config import load_database_settings
from patent_api.db.baseline import (
    verify_initial_migration,
    verify_source_imports_schema,
)
from patent_api.db.connection import connect_database

MIGRATION_PATTERN = re.compile(r"^(\d{3,})_([a-z0-9_]+)\.sql$")
MIGRATION_LOCK_ID = 741205001


class MigrationError(RuntimeError):
    """Raised when migration integrity or execution fails."""


@dataclass(frozen=True, slots=True)
class Migration:
    """Immutable representation of a SQL migration file."""

    version: int
    filename: str
    checksum: str
    sql: str


def discover_migrations(directory: Path) -> list[Migration]:
    """Discover, validate and order migration files."""

    if not directory.is_dir():
        raise MigrationError(f"Migration directory not found: {directory}")

    migrations: list[Migration] = []
    versions: set[int] = set()

    for path in directory.glob("*.sql"):
        match = MIGRATION_PATTERN.fullmatch(path.name)

        if match is None:
            raise MigrationError(f"Invalid migration filename: {path.name}")

        version = int(match.group(1))

        if version in versions:
            raise MigrationError(f"Duplicate migration version: {version}")

        sql = path.read_text(encoding="utf-8")

        if not sql.strip():
            raise MigrationError(f"Empty migration: {path.name}")

        checksum = hashlib.sha256(sql.encode("utf-8")).hexdigest()

        migrations.append(
            Migration(
                version=version,
                filename=path.name,
                checksum=checksum,
                sql=sql,
            )
        )

        versions.add(version)

    migrations.sort(key=lambda migration: migration.version)

    if not migrations:
        raise MigrationError("No migration files found.")

    expected = list(range(1, len(migrations) + 1))

    if [migration.version for migration in migrations] != expected:
        raise MigrationError("Migration versions must be consecutive from 1.")

    return migrations


def ensure_migration_history(
    connection: Connection[DictRow],
) -> None:
    """Create the migration history table if necessary."""

    connection.execute("""
        CREATE TABLE IF NOT EXISTS public.schema_migrations (
            version integer PRIMARY KEY CHECK (version > 0),
            filename text NOT NULL UNIQUE,
            checksum text NOT NULL
                CHECK (checksum ~ '^[0-9a-f]{64}$'),
            applied_at timestamptz NOT NULL DEFAULT now(),
            execution_type text NOT NULL
                CHECK (execution_type IN ('applied', 'baseline'))
        )
    """)


def get_applied_migrations(
    connection: Connection[DictRow],
) -> dict[int, DictRow]:
    """Read previously applied migrations."""

    rows = connection.execute("""
        SELECT version, filename, checksum, execution_type
        FROM public.schema_migrations
        ORDER BY version
    """).fetchall()

    return {row["version"]: row for row in rows}


def validate_migration_history(
    migrations: list[Migration],
    applied: dict[int, DictRow],
) -> None:
    """Reject missing, modified or inconsistent migrations."""

    available = {
        migration.version: migration
        for migration in migrations
    }

    if sorted(applied) != list(range(1, len(applied) + 1)):
        raise MigrationError("Applied migration history contains gaps.")

    for version, record in applied.items():
        migration = available.get(version)

        if migration is None:
            raise MigrationError(
                f"Applied migration {version} is missing from disk."
            )

        if migration.filename != record["filename"]:
            raise MigrationError(
                f"Migration filename changed: {version}"
            )

        if migration.checksum != record["checksum"]:
            raise MigrationError(
                f"Migration checksum mismatch: {migration.filename}"
            )


def record_migration(
    connection: Connection[DictRow],
    migration: Migration,
    execution_type: str,
) -> None:
    """Record a successfully applied or verified migration."""

    connection.execute(
        """
        INSERT INTO public.schema_migrations (
            version,
            filename,
            checksum,
            execution_type
        )
        VALUES (%s, %s, %s, %s)
        """,
        (
            migration.version,
            migration.filename,
            migration.checksum,
            execution_type,
        ),
    )



def run_migrations(
    connection: Connection[DictRow],
    migrations: list[Migration],
    *,
    baseline_existing_001: bool = False,
) -> list[int]:
    """Apply pending migrations under a session-level advisory lock."""

    if not connection.autocommit:
        raise MigrationError(
            "Migration runner requires an autocommit connection."
        )

    if not migrations:
        raise MigrationError("No migrations supplied.")

    executed: list[int] = []

    connection.execute(
        "SELECT set_config('lock_timeout', '10000', false)"
    )

    connection.execute(
        "SELECT pg_advisory_lock(%s)",
        (MIGRATION_LOCK_ID,),
    )

    try:
        connection.execute(
            "SET search_path TO public"
        )

        with connection.transaction():
            ensure_migration_history(connection)

        applied = get_applied_migrations(connection)

        validate_migration_history(migrations, applied)

        if baseline_existing_001:
            if applied:
                raise MigrationError(
                    "Baseline requires an empty migration history."
                )

            initial = migrations[0]

            if initial.version != 1:
                raise MigrationError("Initial migration version must be 1.")

            verify_initial_migration(
                initial.filename,
                initial.sql,
            )

            with connection.transaction():
                verify_source_imports_schema(connection)

                record_migration(
                    connection,
                    initial,
                    execution_type="baseline",
                )

            print(f"Baselined {initial.filename}")

            applied = get_applied_migrations(connection)

        for migration in migrations:
            if migration.version in applied:
                continue

            print(f"Applying {migration.filename}...")

            with connection.transaction():
                connection.execute(migration.sql)

                record_migration(
                    connection,
                    migration,
                    execution_type="applied",
                )

            executed.append(migration.version)

            print(f"Applied {migration.filename}")

        return executed

    finally:
        connection.execute(
            "SELECT pg_advisory_unlock(%s)",
            (MIGRATION_LOCK_ID,),
        )



def main() -> None:
    """Command-line entry point."""

    parser = argparse.ArgumentParser(
        description="Apply PostgreSQL schema migrations."
    )

    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("deploy/migrations"),
    )

    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
    )
    parser.add_argument(
    "--baseline-existing-001",
    action="store_true",
    help="Verify and register the manually applied initial migration.",
)

    args = parser.parse_args()

    migrations = discover_migrations(args.directory)
    settings = load_database_settings(args.env_file)

    with connect_database(settings, autocommit=True) as connection:
        executed = run_migrations(
    connection,
    migrations,
    baseline_existing_001=args.baseline_existing_001,
)

    if executed:
        print(f"Applied {len(executed)} migration(s).")
    else:
        print("Database schema is up to date.")


if __name__ == "__main__":
    main()
