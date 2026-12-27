
"""Integration tests for PostgreSQL source persistence."""

from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from patent_api.db.connection import connect_database
from patent_api.db.migrations import (
    discover_migrations,
    run_migrations,
)
from patent_api.repositories.source_repository import (
    PostgresSourceRepository,
)
from psycopg.errors import ForeignKeyViolation, UniqueViolation
from psycopg.types.json import Jsonb

from packages.domain.enums import ImportStatus, SourceDatasetType
from packages.domain.raw_sources import (
    RawCell,
    SourceImport,
    SourceImportAttempt,
    SourceRow,
)
from packages.ingestion.errors import (
    DuplicateSourceImportError,
    ImportAttemptStateError,
    SourceDataIntegrityError,
)
from packages.ingestion.hashing import (
    calculate_row_hash,
    serialize_cells,
)

MIGRATION_DIRECTORY = Path("deploy/migrations")


@pytest.fixture
def repository(isolated_database_settings):
    with connect_database(
        isolated_database_settings,
        autocommit=True,
    ) as migration_connection:
        run_migrations(
            migration_connection,
            discover_migrations(MIGRATION_DIRECTORY),
        )

    connection = connect_database(
        isolated_database_settings
    )

    try:
        yield PostgresSourceRepository(connection), connection
    finally:
        connection.rollback()
        connection.close()


def make_source(**overrides):
    values = {
        "file_name": "synthetic.xlsx",
        "sha256": uuid4().hex + uuid4().hex,
        "dataset_type": SourceDatasetType.PRIMARY,
        "file_size_bytes": 1024,
        "schema_version": 1,
        "storage_ref": None,
    }

    values.update(overrides)

    return SourceImport(**values)


def make_cells(value=" sample element "):
    return (
        RawCell(
            column_number=1,
            header="Reference",
            data_type="n",
            value=10,
        ),
        RawCell(
            column_number=2,
            header="Name",
            data_type="s",
            value=value,
        ),
        RawCell(
            column_number=3,
            header="Definition",
            data_type="n",
            value=None,
        ),
    )


def make_row(import_id, row_number=2, cells=None):
    if cells is None:
        cells = make_cells()

    return SourceRow(
        import_id=import_id,
        sheet_name="Sheet1",
        excel_row_number=row_number,
        cells=cells,
        row_hash=calculate_row_hash(cells),
    )


def make_attempt(source):
    return SourceImportAttempt(
        attempt_id=uuid4(),
        file_name=source.file_name,
        sha256=source.sha256,
        dataset_type=source.dataset_type,
        status=ImportStatus.RUNNING,
        started_at=datetime.now(UTC),
    )


def terminal_attempt(attempt, status, **overrides):
    values = attempt.model_dump()

    values.update(
        status=status,
        finished_at=datetime.now(UTC),
    )

    values.update(overrides)

    return SourceImportAttempt(**values)


def test_create_and_read_import(repository):
    repo, _ = repository

    source = repo.create_import(make_source())

    assert source.id is not None
    assert source.imported_at is not None
    assert repo.get_import(source.id) == source
    assert repo.find_import_by_hash(source.sha256) == source


def test_missing_import_returns_none(repository):
    repo, _ = repository

    assert repo.get_import(999999) is None
    assert repo.find_import_by_hash("a" * 64) is None


def test_duplicate_import_is_rejected(repository):
    repo, connection = repository

    source = make_source()

    repo.create_import(source)

    with pytest.raises(DuplicateSourceImportError):
        with connection.transaction():
            repo.create_import(source)

    assert repo.find_import_by_hash(source.sha256) is not None


def test_insert_and_read_rows(repository):
    repo, _ = repository

    source = repo.create_import(make_source())

    rows = (
        make_row(source.id, 2),
        make_row(source.id, 3),
    )

    assert repo.insert_rows(rows) == 2
    assert repo.count_rows(source.id) == 2

    restored = repo.list_rows(source.id)

    assert len(restored) == 2
    assert restored[0].cells == rows[0].cells
    assert restored[1].cells == rows[1].cells
    assert repo.get_row(restored[0].id) == restored[0]


def test_duplicate_row_content_is_preserved(repository):
    repo, _ = repository

    source = repo.create_import(make_source())

    repo.insert_rows(
        (
            make_row(source.id, 2),
            make_row(source.id, 3),
        )
    )

    first, second = repo.list_rows(source.id)

    assert first.id != second.id
    assert first.row_hash == second.row_hash
    assert first.excel_row_number != second.excel_row_number


def test_duplicate_excel_location_is_rejected(repository):
    repo, connection = repository

    source = repo.create_import(make_source())
    row = make_row(source.id)

    repo.insert_rows((row,))

    with pytest.raises(UniqueViolation):
        with connection.transaction():
            repo.insert_rows((row,))

    assert repo.count_rows(source.id) == 1


def test_invalid_import_reference_is_rejected(repository):
    repo, connection = repository

    with pytest.raises(ForeignKeyViolation):
        with connection.transaction():
            repo.insert_rows(
                (make_row(999999),)
            )


def test_empty_batch(repository):
    repo, _ = repository

    assert repo.insert_rows(()) == 0


def test_empty_row_is_preserved(repository):
    repo, _ = repository

    source = repo.create_import(make_source())

    cells = tuple(
        RawCell(
            column_number=number,
            header=f"Column {number}",
            data_type="n",
            value=None,
        )
        for number in range(1, 8)
    )

    repo.insert_rows(
        (make_row(source.id, cells=cells),)
    )

    restored = repo.list_rows(source.id)[0]

    assert restored.is_empty
    assert restored.cells == cells


def test_missing_row_returns_none(repository):
    repo, _ = repository

    assert repo.get_row(999999) is None


def test_keyset_pagination(repository):
    repo, _ = repository

    source = repo.create_import(make_source())

    repo.insert_rows(
        tuple(
            make_row(source.id, number)
            for number in range(2, 7)
        )
    )

    first = repo.list_rows(source.id, limit=2)

    second = repo.list_rows(
        source.id,
        after_id=first[-1].id,
        limit=2,
    )

    third = repo.list_rows(
        source.id,
        after_id=second[-1].id,
        limit=2,
    )

    restored = first + second + third

    assert len(restored) == 5

    assert [
        row.excel_row_number for row in restored
    ] == [2, 3, 4, 5, 6]


def test_rows_are_scoped_to_import(repository):
    repo, _ = repository

    first = repo.create_import(make_source())
    second = repo.create_import(make_source())

    repo.insert_rows(
        (
            make_row(first.id),
            make_row(second.id),
        )
    )

    assert repo.count_rows(first.id) == 1
    assert repo.count_rows(second.id) == 1

    assert repo.list_rows(first.id)[0].import_id == first.id
    assert repo.list_rows(second.id)[0].import_id == second.id


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        " sample ",
        "0010",
        10,
        10.0,
        -0.0,
        1e-200,
        1e200,
        True,
        False,
        date(2026, 1, 1),
        datetime(2026, 1, 1, 12, 30),
        time(12, 30),
        timedelta(hours=2),
        "=1+2",
    ],
)
def test_jsonb_round_trip(repository, value):
    repo, _ = repository

    source = repo.create_import(make_source())

    cells = make_cells(value)

    original = make_row(source.id, cells=cells)

    repo.insert_rows((original,))

    restored = repo.list_rows(source.id)[0]

    assert restored.cells == original.cells
    assert restored.row_hash == original.row_hash

    assert type(restored.cells[1].value) is type(value)

    if isinstance(value, float):
        assert restored.cells[1].value.hex() == value.hex()


def test_invalid_incoming_hash_is_rejected(repository):
    repo, _ = repository

    source = repo.create_import(make_source())

    row = make_row(source.id)

    values = row.model_dump()
    values["row_hash"] = "0" * 64

    invalid = SourceRow.model_validate(values)

    with pytest.raises(SourceDataIntegrityError):
        repo.insert_rows((invalid,))

    assert repo.count_rows(source.id) == 0


def test_modified_stored_data_is_detected(repository):
    repo, connection = repository

    source = repo.create_import(make_source())

    repo.insert_rows((make_row(source.id),))

    row = repo.list_rows(source.id)[0]

    modified_cells = make_cells("modified content")

    connection.execute(
        """
        UPDATE public.source_rows
        SET raw_data = %s
        WHERE id = %s
        """,
        (
            Jsonb(serialize_cells(modified_cells)),
            row.id,
        ),
    )

    with pytest.raises(SourceDataIntegrityError):
        repo.get_row(row.id)


def test_import_transaction_rollback(repository):
    repo, connection = repository

    source = repo.create_import(make_source())

    repo.insert_rows((make_row(source.id),))

    source_id = source.id

    connection.rollback()

    assert repo.get_import(source_id) is None
    assert repo.count_rows(source_id) == 0


def test_create_running_attempt(repository):
    repo, _ = repository

    attempt = make_attempt(make_source())

    restored = repo.create_attempt(attempt)

    assert restored == attempt
    assert repo.get_attempt(attempt.attempt_id) == attempt


def test_successful_attempt(repository):
    repo, _ = repository

    source = make_source()

    attempt = repo.create_attempt(
        make_attempt(source)
    )

    stored = repo.create_import(source)

    repo.insert_rows(
        (make_row(stored.id),)
    )

    finished = terminal_attempt(
        attempt,
        ImportStatus.SUCCEEDED,
        import_id=stored.id,
        rows_imported=1,
    )

    assert repo.finish_attempt(finished) == finished
    assert repo.get_attempt(attempt.attempt_id) == finished


def test_failed_attempt(repository):
    repo, _ = repository

    attempt = repo.create_attempt(
        make_attempt(make_source())
    )

    finished = terminal_attempt(
        attempt,
        ImportStatus.FAILED,
        error_code="PARSER_ERROR",
    )

    assert repo.finish_attempt(finished) == finished
    assert finished.import_id is None
    assert finished.rows_imported == 0


def test_skipped_attempt(repository):
    repo, _ = repository

    source = repo.create_import(make_source())

    attempt = repo.create_attempt(
        make_attempt(source)
    )

    finished = terminal_attempt(
        attempt,
        ImportStatus.SKIPPED,
        import_id=source.id,
    )

    assert repo.finish_attempt(finished) == finished


def test_terminal_attempt_cannot_be_finished_twice(repository):
    repo, _ = repository

    attempt = repo.create_attempt(
        make_attempt(make_source())
    )

    finished = terminal_attempt(
        attempt,
        ImportStatus.FAILED,
        error_code="PARSER_ERROR",
    )

    repo.finish_attempt(finished)

    with pytest.raises(ImportAttemptStateError):
        repo.finish_attempt(finished)


def test_incorrect_attempt_row_count_is_rejected(repository):
    repo, _ = repository

    source = make_source()

    attempt = repo.create_attempt(
        make_attempt(source)
    )

    stored = repo.create_import(source)

    finished = terminal_attempt(
        attempt,
        ImportStatus.SUCCEEDED,
        import_id=stored.id,
        rows_imported=5,
    )

    with pytest.raises(SourceDataIntegrityError):
        repo.finish_attempt(finished)

    assert repo.get_attempt(
        attempt.attempt_id
    ).status == ImportStatus.RUNNING


def test_attempt_source_mismatch_is_rejected(repository):
    repo, _ = repository

    attempt = repo.create_attempt(
        make_attempt(make_source())
    )

    unrelated = repo.create_import(make_source())

    finished = terminal_attempt(
        attempt,
        ImportStatus.SKIPPED,
        import_id=unrelated.id,
    )

    with pytest.raises(SourceDataIntegrityError):
        repo.finish_attempt(finished)


def test_failed_attempt_survives_data_rollback(repository):
    repo, connection = repository

    source = make_source()

    attempt = repo.create_attempt(
        make_attempt(source)
    )

    connection.commit()

    stored = repo.create_import(source)

    repo.insert_rows(
        (make_row(stored.id),)
    )

    connection.rollback()

    finished = terminal_attempt(
        attempt,
        ImportStatus.FAILED,
        error_code="IMPORT_ERROR",
    )

    repo.finish_attempt(finished)

    connection.commit()

    assert repo.get_import(stored.id) is None
    assert repo.count_rows(stored.id) == 0

    assert repo.get_attempt(
        attempt.attempt_id
    ).status == ImportStatus.FAILED
