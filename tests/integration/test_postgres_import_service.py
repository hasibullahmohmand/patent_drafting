
"""End-to-end integration tests for Excel imports."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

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

from packages.domain.enums import (
    ImportStatus,
    SourceDatasetType,
)
from packages.ingestion.errors import SourceDataIntegrityError
from packages.ingestion.excel_parser import (
    AUXILIARY_HEADERS,
    PRIMARY_HEADERS,
)
from packages.ingestion.import_service import ImportService
from packages.ingestion.models import ImportRequest


@pytest.fixture
def import_context(isolated_database_settings):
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

    return ImportService(factory), factory, settings


def create_workbook(
    path,
    *,
    auxiliary=False,
    invalid_headers=False,
):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Sheet1"

    headers = (
        AUXILIARY_HEADERS
        if auxiliary
        else PRIMARY_HEADERS
    )

    if invalid_headers:
        headers = ("Invalid header", *headers[1:])

    sheet.append(headers)

    row = [
        10,
        " sample element ",
        "Synthetic definition",
        None,
        "Synthetic invention",
        "synthetic.xlsx",
        "sample element",
    ]

    if auxiliary:
        row.extend(["General knowledge", None])

    sheet.append(row)
    sheet.append(row)
    sheet.append([None] * len(headers))
    sheet.append(row)

    workbook.save(path)
    workbook.close()

    return path


@pytest.fixture
def primary_file(tmp_path):
    return create_workbook(
        tmp_path / "primary.xlsx"
    )


def make_request(
    path,
    dataset_type=SourceDatasetType.PRIMARY,
    batch_size=2,
):
    return ImportRequest(
        file_path=path,
        dataset_type=dataset_type,
        batch_size=batch_size,
    )


def database_counts(settings):
    with connect_database(
        settings,
        autocommit=True,
    ) as connection:
        result = connection.execute(
            """
            SELECT
                (SELECT COUNT(*)
                 FROM public.source_imports) AS imports,
                (SELECT COUNT(*)
                 FROM public.source_rows) AS rows,
                (SELECT COUNT(*)
                 FROM public.source_import_attempts) AS attempts
            """
        ).fetchone()

    return result


def test_successful_primary_import(
    import_context,
    primary_file,
):
    service, factory, settings = import_context

    result = service.import_file(
        make_request(primary_file)
    )

    assert result.succeeded
    assert result.rows_detected == 4
    assert result.empty_rows_detected == 1
    assert result.attempt.rows_imported == 4

    assert database_counts(settings) == {
        "imports": 1,
        "rows": 4,
        "attempts": 1,
    }

    with factory() as uow:
        rows = uow.repository.list_rows(
            result.source.id
        )

        assert len(rows) == 4

        assert rows[0].row_hash == rows[1].row_hash
        assert rows[0].id != rows[1].id

        assert rows[2].is_empty

        assert (
            rows[0].cells[1].value
            == " sample element "
        )


def test_successful_auxiliary_import(
    import_context,
    tmp_path,
):
    service, factory, _ = import_context

    path = create_workbook(
        tmp_path / "auxiliary.xlsx",
        auxiliary=True,
    )

    result = service.import_file(
        make_request(
            path,
            SourceDatasetType.AUXILIARY,
        )
    )

    assert result.succeeded
    assert result.attempt.rows_imported == 4

    with factory() as uow:
        rows = uow.repository.list_rows(
            result.source.id
        )

        assert len(rows[0].cells) == 9
        assert rows[0].cells[7].value == "General knowledge"
        assert rows[0].cells[8].value is None


def test_repeated_import_is_skipped(
    import_context,
    primary_file,
):
    service, _, settings = import_context

    request = make_request(primary_file)

    first = service.import_file(request)
    second = service.import_file(request)

    assert first.succeeded
    assert second.skipped
    assert first.source.id == second.source.id
    assert second.attempt.rows_imported == 0

    assert database_counts(settings) == {
        "imports": 1,
        "rows": 4,
        "attempts": 2,
    }


def test_renamed_file_is_skipped(
    import_context,
    primary_file,
    tmp_path,
):
    service, _, settings = import_context

    first = service.import_file(
        make_request(primary_file)
    )

    renamed = tmp_path / "renamed.xlsx"
    renamed.write_bytes(primary_file.read_bytes())

    second = service.import_file(
        make_request(renamed)
    )

    assert second.skipped
    assert first.source.id == second.source.id

    assert second.attempt.file_name == "renamed.xlsx"
    assert second.source.file_name == "primary.xlsx"

    assert database_counts(settings)["rows"] == 4


def test_dataset_type_mismatch(
    import_context,
    primary_file,
):
    service, _, settings = import_context

    first = service.import_file(
        make_request(primary_file)
    )

    second = service.import_file(
        make_request(
            primary_file,
            SourceDatasetType.AUXILIARY,
        )
    )

    assert first.succeeded
    assert second.failed
    assert second.attempt.error_code == "DATASET_TYPE_MISMATCH"

    assert database_counts(settings) == {
        "imports": 1,
        "rows": 4,
        "attempts": 2,
    }


def test_invalid_headers_are_recorded(
    import_context,
    tmp_path,
):
    service, factory, settings = import_context

    path = create_workbook(
        tmp_path / "invalid.xlsx",
        invalid_headers=True,
    )

    result = service.import_file(
        make_request(path)
    )

    assert result.failed
    assert result.attempt.error_code == "SCHEMA_ERROR"

    assert database_counts(settings) == {
        "imports": 0,
        "rows": 0,
        "attempts": 1,
    }

    with factory() as uow:
        stored = uow.repository.get_attempt(
            result.attempt.attempt_id
        )

        assert stored.status == ImportStatus.FAILED


def test_corrupted_workbook_is_recorded(
    import_context,
    tmp_path,
):
    service, _, settings = import_context

    path = tmp_path / "corrupted.xlsx"
    path.write_bytes(b"not a valid workbook")

    result = service.import_file(
        make_request(path)
    )

    assert result.failed
    assert result.attempt.error_code == "PARSER_ERROR"

    assert database_counts(settings) == {
        "imports": 0,
        "rows": 0,
        "attempts": 1,
    }


def test_batch_failure_rolls_back_all_rows(
    import_context,
    primary_file,
    monkeypatch,
):
    service, factory, settings = import_context

    original = PostgresSourceRepository.insert_rows

    calls = 0

    def failing_insert(self, rows):
        nonlocal calls
        calls += 1

        if calls == 2:
            raise SourceDataIntegrityError(
                "Synthetic batch failure."
            )

        return original(self, rows)

    monkeypatch.setattr(
        PostgresSourceRepository,
        "insert_rows",
        failing_insert,
    )

    result = service.import_file(
        make_request(primary_file, batch_size=2)
    )

    assert calls == 2
    assert result.failed
    assert result.attempt.error_code == "DATA_INTEGRITY_ERROR"

    assert database_counts(settings) == {
        "imports": 0,
        "rows": 0,
        "attempts": 1,
    }

    with factory() as uow:
        attempt = uow.repository.get_attempt(
            result.attempt.attempt_id
        )

        assert attempt.status == ImportStatus.FAILED


def test_failed_import_can_be_retried(
    import_context,
    primary_file,
    monkeypatch,
):
    service, _, settings = import_context

    def failing_insert(self, rows):
        raise SourceDataIntegrityError(
            "Synthetic temporary failure."
        )

    with monkeypatch.context() as patch:
        patch.setattr(
            PostgresSourceRepository,
            "insert_rows",
            failing_insert,
        )

        failed = service.import_file(
            make_request(primary_file)
        )

    succeeded = service.import_file(
        make_request(primary_file)
    )

    assert failed.failed
    assert succeeded.succeeded

    assert database_counts(settings) == {
        "imports": 1,
        "rows": 4,
        "attempts": 2,
    }


def test_concurrent_imports_store_one_copy(
    import_context,
    primary_file,
    monkeypatch,
):
    service, _, settings = import_context

    original = PostgresSourceRepository.create_import
    barrier = Barrier(2)

    def synchronized_create(self, source):
        barrier.wait(timeout=15)
        return original(self, source)

    monkeypatch.setattr(
        PostgresSourceRepository,
        "create_import",
        synchronized_create,
    )

    request = make_request(primary_file)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(
            service.import_file,
            request,
        )

        second = executor.submit(
            service.import_file,
            request,
        )

        results = [
            first.result(timeout=30),
            second.result(timeout=30),
        ]

    assert sum(result.succeeded for result in results) == 1
    assert sum(result.skipped for result in results) == 1

    assert results[0].source.id == results[1].source.id

    assert database_counts(settings) == {
        "imports": 1,
        "rows": 4,
        "attempts": 2,
    }


def test_unit_of_work_rolls_back_without_commit(
    import_context,
    primary_file,
):
    service, factory, _ = import_context

    result = service.import_file(
        make_request(primary_file)
    )

    with factory() as uow:
        source = uow.repository.get_import(
            result.source.id
        )

        values = source.model_dump()

        values.update(
            id=None,
            imported_at=None,
            sha256="b" * 64,
        )

        new_source = type(source).model_validate(values)

        uow.repository.create_import(new_source)

        # No commit.

    with factory() as uow:
        assert (
            uow.repository.find_import_by_hash("b" * 64)
            is None
        )


def test_completed_unit_of_work_cannot_be_reused(
    import_context,
):
    _, factory, _ = import_context

    uow = factory()

    with uow:
        uow.commit()

        with pytest.raises(RuntimeError):
            _ = uow.repository

    with pytest.raises(RuntimeError):
        with uow:
            pass



def test_cli_successful_import(
    import_context,
    primary_file,
    monkeypatch,
    capsys,
):
    import json

    from patent_api import import_cli

    _, _, settings = import_context

    monkeypatch.setattr(
        import_cli,
        "load_database_settings",
        lambda _: settings,
    )

    exit_code = import_cli.main(
        [
            str(primary_file),
            "--dataset-type",
            "primary",
        ]
    )

    output = capsys.readouterr()
    payload = json.loads(output.out)

    assert exit_code == 0
    assert payload["attempt"]["status"] == "succeeded"
    assert payload["attempt"]["rows_imported"] == 4
    assert output.err == ""


def test_cli_repeated_import(
    import_context,
    primary_file,
    monkeypatch,
    capsys,
):
    import json

    from patent_api import import_cli

    _, _, settings = import_context

    monkeypatch.setattr(
        import_cli,
        "load_database_settings",
        lambda _: settings,
    )

    arguments = [
        str(primary_file),
        "--dataset-type",
        "primary",
    ]

    assert import_cli.main(arguments) == 0
    capsys.readouterr()

    assert import_cli.main(arguments) == 0

    payload = json.loads(
        capsys.readouterr().out
    )

    assert payload["attempt"]["status"] == "skipped"


def test_cli_failed_import(
    import_context,
    tmp_path,
    monkeypatch,
    capsys,
):
    import json

    from patent_api import import_cli

    _, _, settings = import_context

    monkeypatch.setattr(
        import_cli,
        "load_database_settings",
        lambda _: settings,
    )

    path = create_workbook(
        tmp_path / "invalid.xlsx",
        invalid_headers=True,
    )

    exit_code = import_cli.main(
        [
            str(path),
            "--dataset-type",
            "primary",
        ]
    )

    payload = json.loads(
        capsys.readouterr().out
    )

    assert exit_code == 1
    assert payload["attempt"]["status"] == "failed"


def test_cli_invalid_request(
    primary_file,
    capsys,
):
    import json

    from patent_api import import_cli

    exit_code = import_cli.main(
        [
            str(primary_file),
            "--dataset-type",
            "primary",
            "--batch-size",
            "0",
        ]
    )

    payload = json.loads(
        capsys.readouterr().err
    )

    assert exit_code == 2
    assert payload["error_code"] == "INVALID_REQUEST"
