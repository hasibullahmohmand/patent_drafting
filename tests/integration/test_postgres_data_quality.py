
"""Integration tests for source data quality persistence."""

from pathlib import Path

import pytest
from openpyxl import Workbook
from patent_api.db.connection import connect_database
from patent_api.db.migrations import (
    discover_migrations,
    run_migrations,
)
from patent_api.repositories.source_unit_of_work import (
    PostgresSourceUnitOfWorkFactory,
)

from packages.domain.enums import (
    DataQualityIssueType,
    SourceDatasetType,
)
from packages.domain.raw_sources import DataQualityIssue
from packages.ingestion.data_quality import DataQualityService
from packages.ingestion.errors import SourceDataIntegrityError
from packages.ingestion.excel_parser import PRIMARY_HEADERS
from packages.ingestion.import_service import ImportService
from packages.ingestion.models import ImportRequest


@pytest.fixture
def quality_context(isolated_database_settings, tmp_path):
    settings = isolated_database_settings

    with connect_database(
        settings,
        autocommit=True,
    ) as connection:
        run_migrations(
            connection,
            discover_migrations(Path("deploy/migrations")),
        )

    factory = PostgresSourceUnitOfWorkFactory(settings)

    path = tmp_path / "quality_test.xlsx"

    workbook = Workbook()
    sheet = workbook.active

    sheet.append(list(PRIMARY_HEADERS))

    clean_row = [
        10,
        "Sensör",
        "Sıcaklığı ölçen sensör.",
        "Gövde",
        "Bir ölçüm sistemi",
        "P0001.xlsx",
        "Sensör, gövde",
    ]

    missing_definition = clean_row.copy()
    missing_definition[2] = None

    sheet.append(clean_row)
    sheet.append(clean_row)
    sheet.append(missing_definition)
    sheet.append([None] * 7)

    workbook.save(path)
    workbook.close()

    import_service = ImportService(factory)

    result = import_service.import_file(
        ImportRequest(
            file_path=path,
            dataset_type=SourceDatasetType.PRIMARY,
        )
    )

    assert result.succeeded
    assert result.source is not None
    assert result.source.id is not None

    return factory, result.source.id


def test_dry_run_does_not_persist(quality_context):
    factory, import_id = quality_context

    service = DataQualityService(factory)
    result = service.analyze_import(import_id)

    assert result.analysis.rows_analyzed == 4
    assert result.analysis.issue_count == 3
    assert result.inserted_count == 0
    assert result.persisted is False
    assert result.existing_count is None

    with factory() as uow:
        assert uow.repository.list_quality_issues(import_id) == ()


def test_persist_quality_issues(quality_context):
    factory, import_id = quality_context

    service = DataQualityService(factory)

    result = service.analyze_import(
        import_id,
        persist=True,
    )

    assert result.persisted
    assert result.inserted_count == 3
    assert result.existing_count == 0

    with factory() as uow:
        stored = uow.repository.list_quality_issues(import_id)

    assert len(stored) == 3

    assert all(issue.id is not None for issue in stored)

    assert {
        issue.issue_type for issue in stored
    } == {
        DataQualityIssueType.EMPTY_ROW,
        DataQualityIssueType.MISSING_DEFINITION,
        DataQualityIssueType.EXACT_DUPLICATE,
    }


def test_persistence_is_idempotent(quality_context):
    factory, import_id = quality_context

    service = DataQualityService(factory)

    first = service.analyze_import(
        import_id,
        persist=True,
    )

    second = service.analyze_import(
        import_id,
        persist=True,
    )

    assert first.inserted_count == 3
    assert second.inserted_count == 0
    assert second.existing_count == 3
    assert first.analysis == second.analysis

    with factory() as uow:
        assert len(
            uow.repository.list_quality_issues(import_id)
        ) == 3


def test_quality_issue_roundtrip(quality_context):
    factory, import_id = quality_context

    service = DataQualityService(factory)

    result = service.analyze_import(
        import_id,
        persist=True,
    )

    with factory() as uow:
        stored = uow.repository.list_quality_issues(import_id)

    expected = {
        (issue.source_row_id, issue.issue_type):
        issue.model_dump(exclude={"id"})
        for issue in result.analysis.issues
    }

    actual = {
        (issue.source_row_id, issue.issue_type):
        issue.model_dump(exclude={"id"})
        for issue in stored
    }

    assert expected == actual


def test_raw_rows_are_unchanged(quality_context):
    factory, import_id = quality_context

    with factory() as uow:
        before = uow.repository.list_rows(import_id)

    DataQualityService(factory).analyze_import(
        import_id,
        persist=True,
    )

    with factory() as uow:
        after = uow.repository.list_rows(import_id)

    assert before == after


def test_rollback_quality_issues(quality_context):
    factory, import_id = quality_context

    service = DataQualityService(factory)
    analysis = service.analyze_import(import_id).analysis

    with factory() as uow:
        inserted = uow.repository.insert_quality_issues(
            import_id,
            analysis.issues,
        )

        assert inserted == 3

        # No commit: unit of work must roll back.

    with factory() as uow:
        assert uow.repository.list_quality_issues(import_id) == ()


def test_reject_unknown_import(quality_context):
    factory, _ = quality_context

    with pytest.raises(SourceDataIntegrityError):
        DataQualityService(factory).analyze_import(
            999999,
            persist=True,
        )


def test_reject_unknown_source_row(quality_context):
    factory, import_id = quality_context

    analysis = DataQualityService(factory).analyze_import(
        import_id
    ).analysis

    data = analysis.issues[0].model_dump()
    data["source_row_id"] = 999999

    issue = DataQualityIssue.model_validate(data)

    with factory() as uow:
        with pytest.raises(SourceDataIntegrityError):
            uow.repository.insert_quality_issues(
                import_id,
                (issue,),
            )


def test_reject_unknown_related_row(quality_context):
    factory, import_id = quality_context

    analysis = DataQualityService(factory).analyze_import(
        import_id
    ).analysis

    duplicate = next(
        issue for issue in analysis.issues
        if issue.issue_type == DataQualityIssueType.EXACT_DUPLICATE
    )

    data = duplicate.model_dump()
    data["related_source_row_ids"] = (999999,)

    issue = DataQualityIssue.model_validate(data)

    with factory() as uow:
        with pytest.raises(SourceDataIntegrityError):
            uow.repository.insert_quality_issues(
                import_id,
                (issue,),
            )


def test_reject_invalid_column_number(quality_context):
    factory, import_id = quality_context

    analysis = DataQualityService(factory).analyze_import(
        import_id
    ).analysis

    original = next(
        issue for issue in analysis.issues
        if issue.issue_type == DataQualityIssueType.MISSING_DEFINITION
    )

    data = original.model_dump()
    data["affected_columns"] = (99,)

    issue = DataQualityIssue.model_validate(data)

    with factory() as uow:
        with pytest.raises(SourceDataIntegrityError):
            uow.repository.insert_quality_issues(
                import_id,
                (issue,),
            )


def test_reject_duplicate_input(quality_context):
    factory, import_id = quality_context

    analysis = DataQualityService(factory).analyze_import(
        import_id
    ).analysis

    issue = analysis.issues[0]

    with factory() as uow:
        with pytest.raises(SourceDataIntegrityError):
            uow.repository.insert_quality_issues(
                import_id,
                (issue, issue),
            )


def test_reject_changed_issue_same_version(quality_context):
    factory, import_id = quality_context

    service = DataQualityService(factory)

    result = service.analyze_import(
        import_id,
        persist=True,
    )

    data = result.analysis.issues[0].model_dump()
    data["description"] = "Changed rule description."

    changed = DataQualityIssue.model_validate(data)

    with factory() as uow:
        with pytest.raises(SourceDataIntegrityError):
            uow.repository.insert_quality_issues(
                import_id,
                (changed,),
            )


def test_preserve_previous_rule_version(quality_context):
    factory, import_id = quality_context

    result = DataQualityService(factory).analyze_import(
        import_id,
        persist=True,
    )

    data = result.analysis.issues[0].model_dump()
    data["rule_version"] = "2"

    updated = DataQualityIssue.model_validate(data)

    with factory() as uow:
        inserted = uow.repository.insert_quality_issues(
            import_id,
            (updated,),
        )

        assert inserted == 1
        uow.commit()

    with factory() as uow:
        version_one = uow.repository.list_quality_issues(
            import_id,
            rule_version="1",
        )

        version_two = uow.repository.list_quality_issues(
            import_id,
            rule_version="2",
        )

    assert len(version_one) == 3
    assert len(version_two) == 1
