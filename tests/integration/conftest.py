
"""Fixtures for isolated PostgreSQL integration tests."""

import os
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest
from patent_api.config import load_database_settings
from patent_api.db.connection import connect_database
from psycopg import sql


@pytest.fixture
def database_settings():
    if os.getenv("RUN_POSTGRES_TESTS") != "1":
        pytest.skip("PostgreSQL integration tests are disabled.")

    return load_database_settings(Path(".env"))


@pytest.fixture
def isolated_database_settings(database_settings):
    database_name = f"patent_test_{uuid4().hex}"

    admin_settings = replace(
        database_settings,
        database="postgres",
    )

    test_settings = replace(
        database_settings,
        database=database_name,
    )

    with connect_database(
        admin_settings,
        autocommit=True,
    ) as admin:
        admin.execute(
            sql.SQL("CREATE DATABASE {}").format(
                sql.Identifier(database_name)
            )
        )

        try:
            yield test_settings

        finally:
            admin.execute(
                sql.SQL("DROP DATABASE {} WITH (FORCE)").format(
                    sql.Identifier(database_name)
                )
            )


@pytest.fixture
def database_connection(isolated_database_settings):
    with connect_database(
        isolated_database_settings,
        autocommit=True,
    ) as connection:
        yield connection
