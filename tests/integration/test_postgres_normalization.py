"""Integration tests for transactional source normalization."""

from pathlib import Path

import pytest
from openpyxl import Workbook
from patent_api.db.connection import connect_database
from patent_api.db.migrations import (
    discover_migrations,
    run_migrations,
)
from patent_api.repositories.source_repository import (
    PostgresSourceRepository,
)
from patent_api.repositories.source_unit_of_work import (
    PostgresSourceUnitOfWorkFactory,
)

from packages.domain.enums import SourceDatasetType
from packages.ingestion.data_quality import DataQualityService
from packages.ingestion.errors import SourceDataIntegrityError
from packages.ingestion.excel_parser import (
    AUXILIARY_HEADERS,
    PRIMARY_HEADERS,
)
from packages.ingestion.import_service import ImportService
from packages.ingestion.models import ImportRequest
from packages.ingestion.normalization import NormalizationService


@pytest.fixture
def normalization_context(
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

    factory = PostgresSourceUnitOfWorkFactory(
        settings
    )

    import_service = ImportService(factory)

    clean = [
        10,
        "  Sensör  ",
        "En az bir sensör (10) sıcaklığı ölçer.",
        "Gövde",
        "Bir ölçüm sistemi",
        "P0001.xlsx",
        "Sensör, gövde",
    ]

    primary_path = tmp_path / "primary.xlsx"

    workbook = Workbook()
    sheet = workbook.active

    sheet.append(list(PRIMARY_HEADERS))
    sheet.append(clean)
    sheet.append(clean)

    missing_definition = clean.copy()
    missing_definition[2] = None

    sheet.append(missing_definition)

    # An internal blank row avoids trailing-row ambiguity.
    sheet.append([None] * 7)

    another = clean.copy()
    another[0] = 11
    another[1] = "Gövde"
    another[2] = "Sensörü taşıyan gövde."

    sheet.append(another)

    workbook.save(primary_path)
    workbook.close()

    primary = import_service.import_file(
        ImportRequest(
            file_path=primary_path,
            dataset_type=SourceDatasetType.PRIMARY,
        )
    )

    assert primary.succeeded
    assert primary.source is not None
    assert primary.source.id is not None

    auxiliary_path = tmp_path / "auxiliary.xlsx"

    workbook = Workbook()
    sheet = workbook.active

    sheet.append(list(AUXILIARY_HEADERS))

    sheet.append(
        clean
        + [
            "Fiziksel büyüklükleri algılayan unsur.",
            None,
        ]
    )

    workbook.save(auxiliary_path)
    workbook.close()

    auxiliary = import_service.import_file(
        ImportRequest(
            file_path=auxiliary_path,
            dataset_type=SourceDatasetType.AUXILIARY,
        )
    )

    assert auxiliary.succeeded
    assert auxiliary.source is not None
    assert auxiliary.source.id is not None

    return (
        factory,
        primary.source.id,
        auxiliary.source.id,
    )


@pytest.fixture
def ready_context(normalization_context):
    factory, primary_id, auxiliary_id = (
        normalization_context
    )

    quality = DataQualityService(factory)

    for import_id in (primary_id, auxiliary_id):
        quality.analyze_import(
            import_id,
            persist=True,
        )

    return normalization_context


def test_requires_complete_quality_analysis(
    normalization_context,
):
    factory, primary_id, _ = normalization_context

    with pytest.raises(SourceDataIntegrityError):
        NormalizationService(factory).normalize_import(
            primary_id,
            persist=True,
        )

    with factory() as uow:
        assert (
            uow.repository.count_normalized_rows(
                primary_id
            )
            == 0
        )


def test_dry_run_does_not_persist(ready_context):
    factory, primary_id, _ = ready_context

    result = NormalizationService(
        factory
    ).normalize_import(primary_id)

    assert result.normalization.row_count == 5
    assert result.normalization.eligible_count == 3
    assert result.normalization.excluded_count == 2
    assert result.normalization.duplicate_count == 1

    assert result.inserted_count == 0
    assert not result.persisted

    with factory() as uow:
        assert (
            uow.repository.count_normalized_rows(
                primary_id
            )
            == 0
        )


def test_persist_primary_rows(ready_context):
    factory, primary_id, _ = ready_context

    result = NormalizationService(
        factory
    ).normalize_import(
        primary_id,
        persist=True,
        batch_size=2,
    )

    assert result.persisted
    assert result.inserted_count == 5
    assert result.existing_count == 0

    with factory() as uow:
        stored = uow.repository.list_normalized_rows(
            primary_id
        )

    assert len(stored) == 5
    assert all(row.id is not None for row in stored)

    assert sum(row.is_eligible for row in stored) == 3
    assert sum(row.is_excluded for row in stored) == 2


def test_persist_auxiliary_rows(ready_context):
    factory, _, auxiliary_id = ready_context

    result = NormalizationService(
        factory
    ).normalize_import(
        auxiliary_id,
        persist=True,
    )

    assert result.inserted_count == 1

    with factory() as uow:
        stored = uow.repository.list_normalized_rows(
            auxiliary_id
        )

    row = stored[0]

    assert row.is_auxiliary_only
    assert not row.is_eligible
    assert row.common_general_knowledge is not None
    assert row.case_specific_definition is None


def test_normalization_idempotency(ready_context):
    factory, primary_id, _ = ready_context

    service = NormalizationService(factory)

    first = service.normalize_import(
        primary_id,
        persist=True,
    )

    second = service.normalize_import(
        primary_id,
        persist=True,
        batch_size=2,
    )

    assert first.inserted_count == 5
    assert second.inserted_count == 0
    assert second.existing_count == 5

    assert first.normalization == second.normalization


def test_normalized_roundtrip(ready_context):
    factory, primary_id, _ = ready_context

    result = NormalizationService(
        factory
    ).normalize_import(
        primary_id,
        persist=True,
    )

    with factory() as uow:
        stored = uow.repository.list_normalized_rows(
            primary_id
        )

    expected = {
        row.source_row_id:
            row.model_dump(exclude={"id"})
        for row in result.normalization.rows
    }

    actual = {
        row.source_row_id:
            row.model_dump(exclude={"id"})
        for row in stored
    }

    assert actual == expected


def test_raw_rows_remain_unchanged(ready_context):
    factory, primary_id, _ = ready_context

    with factory() as uow:
        before = uow.repository.list_rows(primary_id)

    NormalizationService(factory).normalize_import(
        primary_id,
        persist=True,
    )

    with factory() as uow:
        after = uow.repository.list_rows(primary_id)

    assert before == after


def test_quality_issues_remain_unchanged(
    ready_context,
):
    factory, primary_id, _ = ready_context

    with factory() as uow:
        before = uow.repository.list_quality_issues(
            primary_id
        )

    NormalizationService(factory).normalize_import(
        primary_id,
        persist=True,
    )

    with factory() as uow:
        after = uow.repository.list_quality_issues(
            primary_id
        )

    assert before == after


def test_rollback_after_batch_failure(
    ready_context,
    monkeypatch,
):
    factory, primary_id, _ = ready_context

    original = (
        PostgresSourceRepository.insert_normalized_rows
    )

    calls = 0

    def fail_second_batch(self, import_id, rows):
        nonlocal calls

        calls += 1

        if calls == 2:
            raise SourceDataIntegrityError(
                "Simulated batch failure."
            )

        return original(self, import_id, rows)

    monkeypatch.setattr(
        PostgresSourceRepository,
        "insert_normalized_rows",
        fail_second_batch,
    )

    with pytest.raises(
        SourceDataIntegrityError,
        match="Simulated batch failure",
    ):
        NormalizationService(
            factory
        ).normalize_import(
            primary_id,
            persist=True,
            batch_size=2,
        )

    assert calls == 2

    with factory() as uow:
        assert (
            uow.repository.count_normalized_rows(
                primary_id
            )
            == 0
        )


def test_rollback_after_verification_failure(
    ready_context,
    monkeypatch,
):
    factory, primary_id, _ = ready_context

    def fail_verification(repo, result):
        raise SourceDataIntegrityError(
            "Simulated verification failure."
        )

    monkeypatch.setattr(
        NormalizationService,
        "_verify_persisted_rows",
        staticmethod(fail_verification),
    )

    with pytest.raises(
        SourceDataIntegrityError,
        match="Simulated verification failure",
    ):
        NormalizationService(
            factory
        ).normalize_import(
            primary_id,
            persist=True,
        )

    with factory() as uow:
        assert (
            uow.repository.count_normalized_rows(
                primary_id
            )
            == 0
        )


def test_reject_invalid_content_hash(ready_context):
    factory, primary_id, _ = ready_context

    result = NormalizationService(
        factory
    ).normalize_import(primary_id)

    row = result.normalization.rows[0]

    invalid = row.model_copy(
        update={"content_hash": "0" * 64}
    )

    with factory() as uow:
        with pytest.raises(SourceDataIntegrityError):
            uow.repository.insert_normalized_rows(
                primary_id,
                (invalid,),
            )


def test_reject_invalid_search_key(ready_context):
    factory, primary_id, _ = ready_context

    result = NormalizationService(
        factory
    ).normalize_import(primary_id)

    invalid = result.normalization.rows[0].model_copy(
        update={"element_name_key": "incorrect"}
    )

    with factory() as uow:
        with pytest.raises(SourceDataIntegrityError):
            uow.repository.insert_normalized_rows(
                primary_id,
                (invalid,),
            )


def test_reject_unknown_source_row(ready_context):
    factory, primary_id, _ = ready_context

    result = NormalizationService(
        factory
    ).normalize_import(primary_id)

    invalid = result.normalization.rows[0].model_copy(
        update={"source_row_id": 999999}
    )

    with factory() as uow:
        with pytest.raises(SourceDataIntegrityError):
            uow.repository.insert_normalized_rows(
                primary_id,
                (invalid,),
            )


def test_reject_foreign_source_row(ready_context):
    factory, primary_id, auxiliary_id = ready_context

    service = NormalizationService(factory)

    primary = service.normalize_import(primary_id)
    auxiliary = service.normalize_import(auxiliary_id)

    invalid = primary.normalization.rows[0].model_copy(
        update={
            "source_row_id":
                auxiliary.normalization.rows[0].source_row_id
        }
    )

    with factory() as uow:
        with pytest.raises(SourceDataIntegrityError):
            uow.repository.insert_normalized_rows(
                primary_id,
                (invalid,),
            )


def test_reject_changed_content_same_version(
    ready_context,
):
    factory, primary_id, _ = ready_context

    result = NormalizationService(
        factory
    ).normalize_import(
        primary_id,
        persist=True,
    )

    changed = result.normalization.rows[0].model_copy(
        update={
            "position_text": "Changed position."
        }
    )

    with factory() as uow:
        with pytest.raises(
            SourceDataIntegrityError,
            match="processing version update",
        ):
            uow.repository.insert_normalized_rows(
                primary_id,
                (changed,),
            )


def test_reject_unsupported_normalization_version(
    ready_context,
):
    factory, primary_id, _ = ready_context

    result = NormalizationService(
        factory
    ).normalize_import(primary_id)

    changed = result.normalization.rows[0].model_copy(
        update={
            "normalization_version": "999"
        }
    )

    with factory() as uow:
        with pytest.raises(SourceDataIntegrityError):
            uow.repository.insert_normalized_rows(
                primary_id,
                (changed,),
            )


def test_normalized_row_pagination(ready_context):
    factory, primary_id, _ = ready_context

    NormalizationService(factory).normalize_import(
        primary_id,
        persist=True,
    )

    rows = []
    after_id = 0

    with factory() as uow:
        while True:
            batch = uow.repository.list_normalized_rows(
                primary_id,
                after_id=after_id,
                limit=2,
            )

            if not batch:
                break

            assert batch[-1].id is not None
            assert batch[-1].id > after_id

            rows.extend(batch)
            after_id = batch[-1].id

    assert len(rows) == 5
    assert len({row.id for row in rows}) == 5


def test_reject_unknown_import(ready_context):
    factory, _, _ = ready_context

    with pytest.raises(SourceDataIntegrityError):
        NormalizationService(
            factory
        ).normalize_import(999999)


@pytest.mark.parametrize(
    "batch_size",
    [0, -1, 10001],
)
def test_reject_invalid_batch_size(
    ready_context,
    batch_size,
):
    factory, primary_id, _ = ready_context

    with pytest.raises(ValueError):
        NormalizationService(
            factory
        ).normalize_import(
            primary_id,
            batch_size=batch_size,
        )
