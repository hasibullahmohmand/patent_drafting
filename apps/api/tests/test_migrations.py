
"""Unit tests for migration discovery and history validation."""

import pytest
from patent_api.db.migrations import (
    MigrationError,
    discover_migrations,
    validate_migration_history,
)


def create_migration(directory, filename, sql="SELECT 1;"):
    path = directory / filename
    path.write_text(sql, encoding="utf-8")
    return path


def test_migrations_are_sorted(tmp_path):
    create_migration(tmp_path, "002_create_rows.sql")
    create_migration(tmp_path, "001_create_imports.sql")

    migrations = discover_migrations(tmp_path)

    assert [migration.version for migration in migrations] == [1, 2]


def test_checksum_is_deterministic(tmp_path):
    create_migration(tmp_path, "001_initial.sql")

    first = discover_migrations(tmp_path)
    second = discover_migrations(tmp_path)

    assert first[0].checksum == second[0].checksum
    assert len(first[0].checksum) == 64


def test_checksum_changes_when_sql_changes(tmp_path):
    path = create_migration(tmp_path, "001_initial.sql")

    first = discover_migrations(tmp_path)

    path.write_text("SELECT 2;", encoding="utf-8")

    second = discover_migrations(tmp_path)

    assert first[0].checksum != second[0].checksum


def test_line_endings_do_not_change_checksum(tmp_path):
    path = tmp_path / "001_initial.sql"

    path.write_bytes(b"SELECT 1;\r\nSELECT 2;\r\n")
    first = discover_migrations(tmp_path)

    path.write_bytes(b"SELECT 1;\nSELECT 2;\n")
    second = discover_migrations(tmp_path)

    assert first[0].checksum == second[0].checksum


def test_duplicate_versions_are_rejected(tmp_path):
    create_migration(tmp_path, "001_first.sql")
    create_migration(tmp_path, "001_second.sql")

    with pytest.raises(MigrationError, match="Duplicate"):
        discover_migrations(tmp_path)


def test_invalid_filename_is_rejected(tmp_path):
    create_migration(tmp_path, "initial.sql")

    with pytest.raises(MigrationError, match="filename"):
        discover_migrations(tmp_path)


def test_empty_migration_is_rejected(tmp_path):
    create_migration(tmp_path, "001_initial.sql", " ")

    with pytest.raises(MigrationError, match="Empty"):
        discover_migrations(tmp_path)


def test_missing_directory_is_rejected(tmp_path):
    with pytest.raises(MigrationError, match="directory"):
        discover_migrations(tmp_path / "missing")


def test_empty_directory_is_rejected(tmp_path):
    with pytest.raises(MigrationError, match="No migration"):
        discover_migrations(tmp_path)


def test_version_gap_is_rejected(tmp_path):
    create_migration(tmp_path, "001_initial.sql")
    create_migration(tmp_path, "003_third.sql")

    with pytest.raises(MigrationError, match="consecutive"):
        discover_migrations(tmp_path)


def test_version_zero_is_rejected(tmp_path):
    create_migration(tmp_path, "000_initial.sql")

    with pytest.raises(MigrationError, match="consecutive"):
        discover_migrations(tmp_path)


@pytest.fixture
def migration_history(tmp_path):
    create_migration(tmp_path, "001_initial.sql")
    create_migration(tmp_path, "002_second.sql")

    migrations = discover_migrations(tmp_path)

    applied = {
        1: {
            "version": 1,
            "filename": migrations[0].filename,
            "checksum": migrations[0].checksum,
            "execution_type": "applied",
        }
    }

    return migrations, applied


def test_valid_history_is_accepted(migration_history):
    migrations, applied = migration_history

    validate_migration_history(migrations, applied)


def test_empty_history_is_accepted(migration_history):
    migrations, _ = migration_history

    validate_migration_history(migrations, {})


def test_modified_checksum_is_rejected(migration_history):
    migrations, applied = migration_history

    applied[1]["checksum"] = "0" * 64

    with pytest.raises(MigrationError, match="checksum"):
        validate_migration_history(migrations, applied)


def test_renamed_migration_is_rejected(migration_history):
    migrations, applied = migration_history

    applied[1]["filename"] = "001_renamed.sql"

    with pytest.raises(MigrationError, match="filename"):
        validate_migration_history(migrations, applied)


def test_missing_applied_migration_is_rejected(migration_history):
    migrations, applied = migration_history

    with pytest.raises(MigrationError, match="missing"):
        validate_migration_history(migrations[1:], applied)


def test_applied_history_gap_is_rejected(migration_history):
    migrations, applied = migration_history

    applied[3] = applied[1].copy()

    with pytest.raises(MigrationError, match="gaps"):
        validate_migration_history(migrations, applied)
