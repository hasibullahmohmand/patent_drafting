
"""Fixtures for isolated PostgreSQL integration tests."""

import os
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest
from openpyxl import Workbook
from patent_api.config import load_database_settings
from patent_api.db.connection import connect_database
from patent_api.db.migrations import (
    discover_migrations,
    run_migrations,
)
from patent_api.repositories.source_unit_of_work import (
    PostgresSourceUnitOfWorkFactory,
)
from psycopg import sql

from packages.domain.enums import SourceDatasetType
from packages.ingestion.corporate_context import (
    CorporateKnowledgeService,
)
from packages.ingestion.data_quality import DataQualityService
from packages.ingestion.excel_parser import PRIMARY_HEADERS
from packages.ingestion.import_service import ImportService
from packages.ingestion.models import ImportRequest
from packages.ingestion.normalization import NormalizationService


@pytest.fixture
def asks_questions(monkeypatch):
    """Turn on the optional gap questions, which are off for the real process."""
    monkeypatch.setenv("PATENT_ASK_MISSING_INFORMATION", "1")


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


@pytest.fixture
def representation_environment(
    isolated_database_settings,
    tmp_path,
):
    settings = isolated_database_settings

    with connect_database(
        settings,
        autocommit=True,
    ) as connection:
        run_migrations(
            connection,
            discover_migrations(
                Path("deploy/migrations")
            ),
        )

    factory = PostgresSourceUnitOfWorkFactory(settings)

    workbook = Workbook()
    sheet = workbook.active

    sheet.append(list(PRIMARY_HEADERS))

    sensor = [
        "10",
        "Sensör",
        "Sıcaklığı ölçen sensör.",
        "Gövde",
        "Bir ölçüm sistemi",
        "P0001.xlsx",
        "Sensör, Gövde",
    ]

    sheet.append(sensor)
    sheet.append(sensor)

    sheet.append([
        "20",
        "Gövde",
        "Unsurları taşıyan gövde.",
        None,
        "Bir ölçüm sistemi",
        "P0001.xlsx",
        "Sensör, Gövde",
    ])

    sheet.append([
        "30",
        "İşlemci",
        "Verileri işleyen işlemci.",
        None,
        "Bir kontrol sistemi",
        "P0002.xlsx",
        "İşlemci, Bağlayıcı",
    ])

    sheet.append([
        "40",
        "Bağlayıcı",
        None,
        None,
        "Bir kontrol sistemi",
        "P0002.xlsx",
        "İşlemci, Bağlayıcı",
    ])

    path = tmp_path / "primary.xlsx"

    workbook.save(path)
    workbook.close()

    imported = ImportService(factory).import_file(
        ImportRequest(
            file_path=path,
            dataset_type=SourceDatasetType.PRIMARY,
        )
    )

    assert imported.succeeded
    assert imported.source is not None
    assert imported.source.id is not None

    import_id = imported.source.id

    DataQualityService(factory).analyze_import(
        import_id,
        persist=True,
    )

    NormalizationService(factory).normalize_import(
        import_id,
        persist=True,
    )

    CorporateKnowledgeService(factory).build_import(
        import_id,
        persist=True,
    )

    return factory, import_id
