
"""Tests for initial migration baseline verification."""

import pytest
from patent_api.db.baseline import (
    EXPECTED_INITIAL_SQL,
    BaselineError,
    verify_initial_migration,
)


def test_expected_initial_migration_is_accepted():
    verify_initial_migration(
        "001_create_source_imports.sql",
        EXPECTED_INITIAL_SQL,
    )


def test_whitespace_differences_are_accepted():
    verify_initial_migration(
        "001_create_source_imports.sql",
        " ".join(EXPECTED_INITIAL_SQL.split()),
    )


def test_unexpected_filename_is_rejected():
    with pytest.raises(BaselineError, match="filename"):
        verify_initial_migration(
            "002_create_source_imports.sql",
            EXPECTED_INITIAL_SQL,
        )


def test_modified_column_type_is_rejected():
    modified_sql = EXPECTED_INITIAL_SQL.replace(
        "id bigint",
        "id integer",
    )

    with pytest.raises(BaselineError, match="SQL"):
        verify_initial_migration(
            "001_create_source_imports.sql",
            modified_sql,
        )


def test_missing_unique_constraint_is_rejected():
    modified_sql = EXPECTED_INITIAL_SQL.replace(
        "sha256 text NOT NULL UNIQUE",
        "sha256 text NOT NULL",
    )

    with pytest.raises(BaselineError, match="SQL"):
        verify_initial_migration(
            "001_create_source_imports.sql",
            modified_sql,
        )


def test_additional_sql_is_rejected():
    modified_sql = EXPECTED_INITIAL_SQL + "\nSELECT 1;"

    with pytest.raises(BaselineError, match="SQL"):
        verify_initial_migration(
            "001_create_source_imports.sql",
            modified_sql,
        )
