"""Unit tests for database connection config, repositories, and relational ingestion pipeline."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from packages.rag.database.connection import build_database_url
from packages.rag.database.repositories import (
    SCHEMA_TABLES,
    fetch_table_counts,
    upsert_definitions,
    upsert_elements,
    upsert_patents,
)
from packages.rag.ingestion.excel_loader import CORE_COLUMNS, WorkbookSheet
from packages.rag.ingestion.pipeline import run_relational_ingestion
from packages.rag.ingestion.preprocessing import (
    CleanedDefinition,
    CleanedElement,
    CleanedPatent,
)


class _FakeCursor:
    """In-memory fake psycopg cursor mimicking executemany(returning=True) and table counts."""

    def __init__(self) -> None:
        self.patents: dict[str, tuple[int, tuple[object, ...]]] = {}
        self.elements: dict[tuple[int, str, str], tuple[int, tuple[object, ...]]] = {}
        self.definitions: dict[tuple[int, str], tuple[int, tuple[object, ...]]] = {}
        self._next_ids = {"patents": 1, "elements": 1, "definitions": 1}
        self._result_sets: list[list[tuple[object, ...]]] = []
        self._rs_idx = 0
        self._row_idx = 0

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def executemany(self, sql: str, params_seq: list[tuple[object, ...]], returning: bool = False) -> None:
        self._result_sets = []
        self._rs_idx = 0
        self._row_idx = 0

        if "INSERT INTO patents" in sql:
            for p in params_seq:
                _, file_name, *_ = p
                key = str(file_name)
                if key not in self.patents:
                    pid = self._next_ids["patents"]
                    self._next_ids["patents"] += 1
                else:
                    pid = self.patents[key][0]
                self.patents[key] = (pid, p)
                if returning:
                    self._result_sets.append([(pid, file_name)])
        elif "INSERT INTO patent_elements" in sql:
            for p in params_seq:
                patent_id, ref, name, _ = p
                key = (int(patent_id), str(ref), str(name))  # type: ignore[arg-type]
                if key not in self.elements:
                    eid = self._next_ids["elements"]
                    self._next_ids["elements"] += 1
                else:
                    eid = self.elements[key][0]
                self.elements[key] = (eid, p)
                if returning:
                    self._result_sets.append([(eid, patent_id, ref, name)])
        elif "INSERT INTO element_definitions" in sql:
            for p in params_seq:
                element_id, _, def_hash, *_ = p
                key = (int(element_id), str(def_hash))  # type: ignore[arg-type]
                if key not in self.definitions:
                    did = self._next_ids["definitions"]
                    self._next_ids["definitions"] += 1
                else:
                    did = self.definitions[key][0]
                self.definitions[key] = (did, p)
        else:
            raise AssertionError(f"Unexpected SQL in executemany: {sql}")

    def execute(self, sql: str) -> None:
        self._rs_idx = 0
        self._row_idx = 0
        for tbl in SCHEMA_TABLES:
            if sql.strip() == f"SELECT COUNT(*) FROM {tbl};":
                count = {
                    "patents": len(self.patents),
                    "patent_elements": len(self.elements),
                    "element_definitions": len(self.definitions),
                }.get(tbl, 0)
                self._result_sets = [[(count,)]]
                return
        raise AssertionError(f"Unexpected SQL in execute: {sql}")

    def fetchone(self) -> tuple[object, ...] | None:
        if self._rs_idx >= len(self._result_sets):
            return None
        current = self._result_sets[self._rs_idx]
        if self._row_idx >= len(current):
            return None
        row = current[self._row_idx]
        self._row_idx += 1
        return row

    def nextset(self) -> bool:
        if self._rs_idx + 1 < len(self._result_sets):
            self._rs_idx += 1
            self._row_idx = 0
            return True
        return False


class _FakeTransaction:
    def __enter__(self) -> "_FakeTransaction":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _FakeConnection:
    def __init__(self, cursor: _FakeCursor) -> None:
        self._cursor = cursor

    def __enter__(self) -> "_FakeConnection":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def transaction(self) -> _FakeTransaction:
        return _FakeTransaction()

    def cursor(self) -> _FakeCursor:
        return self._cursor


class TestConnectionConfig(unittest.TestCase):
    def test_build_database_url_from_env_file_and_url_encoding(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / ".env"
            env_path.write_text(
                "POSTGRES_USER=rag_user\n"
                "POSTGRES_PASSWORD=p@ss:w/ord\n"
                "POSTGRES_HOST=127.0.0.1\n"
                "POSTGRES_PORT=5432\n"
                "POSTGRES_DB=patent_rag\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                dsn = build_database_url(env_file=env_path)
                self.assertEqual(
                    dsn,
                    "postgresql://rag_user:p%40ss%3Aw%2Ford@127.0.0.1:5432/patent_rag",
                )

    def test_build_database_url_prefers_direct_database_url(self) -> None:
        with patch.dict(os.environ, {"DATABASE_URL": "postgresql://u:p@localhost:5432/db"}, clear=True):
            self.assertEqual(build_database_url(env_file=Path("nonexistent.env")), "postgresql://u:p@localhost:5432/db")

    def test_build_database_url_raises_when_missing(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                build_database_url(env_file=Path("nonexistent.env"))


class TestRepositoriesAndPipeline(unittest.TestCase):
    def test_upserts_are_idempotent_and_preserve_jsonb_provenance(self) -> None:
        cur = _FakeCursor()
        patents = [
            CleanedPatent(
                patent_code="P0119",
                file_name="P0119_Isıl Şekillendirme Sistemi.xlsx",
                title="Isıl Şekillendirme Sistemi",
                all_elements=["plaka", "kalıp"],
                all_elements_source="original_column_g",
            )
        ]
        elements = [
            CleanedElement(
                patent_file_name="P0119_Isıl Şekillendirme Sistemi.xlsx",
                reference_number="2",
                element_name="plaka",
                element_name_norm="plaka",
            )
        ]
        provenance = [{"row": 747, "position": "(0, 0)"}, {"row": 748, "position": "(14, 0)"}]
        definitions = [
            CleanedDefinition(
                patent_file_name="P0119_Isıl Şekillendirme Sistemi.xlsx",
                reference_number="2",
                element_name="plaka",
                definition="Kompozit bir plaka (2)",
                definition_hash="abc123",
                source_position="(0, 0)",
                source_rows=[747, 748],
                source_provenance=provenance,
            )
        ]

        # Run twice to assert idempotency
        for _ in range(2):
            p_ids = upsert_patents(cur, patents)
            e_ids = upsert_elements(cur, elements, p_ids)
            d_cnt = upsert_definitions(cur, definitions, e_ids)
            self.assertEqual(d_cnt, 1)

        counts = fetch_table_counts(cur)
        self.assertEqual(counts["patents"], 1)
        self.assertEqual(counts["patent_elements"], 1)
        self.assertEqual(counts["element_definitions"], 1)

        stored_def = next(iter(cur.definitions.values()))[1]
        self.assertEqual(json.loads(str(stored_def[5])), provenance)

    def test_pipeline_dry_run_and_transactional_commit(self) -> None:
        sheet = WorkbookSheet(
            sheet_name="Sheet1",
            headers=list(CORE_COLUMNS),
            rows=[
                {
                    "Unsur Referansı": "10",
                    "Unsur İsmi": "gövde",
                    "Tanım": "Bir gövde (10)",
                    "Konum": "(6, 0)",
                    "Tarifname Başlığı": "Hava Aracı",
                    "File Name": "P0022_Bir Hava Aracı.xlsx",
                    "Tarifnamede Geçen Tüm Unsurlar": "gövde",
                }
            ],
            total_xml_rows=2,
            empty_row_numbers=[],
        )

        with patch("packages.rag.ingestion.pipeline.read_xlsx_sheet", return_value=sheet):
            dry = run_relational_ingestion("dummy.xlsx", dry_run=True)
            self.assertTrue(dry.dry_run)
            self.assertIsNone(dry.db_counts)
            self.assertEqual((dry.patents_upserted, dry.elements_upserted, dry.definitions_upserted), (1, 1, 1))

            fake_cur = _FakeCursor()
            with patch(
                "packages.rag.ingestion.pipeline.get_connection",
                return_value=_FakeConnection(fake_cur),
            ):
                committed = run_relational_ingestion("dummy.xlsx", dry_run=False)
                self.assertFalse(committed.dry_run)
                assert committed.db_counts is not None
                self.assertEqual(committed.db_counts["patents"], 1)
                self.assertEqual(committed.db_counts["patent_elements"], 1)
                self.assertEqual(committed.db_counts["element_definitions"], 1)
                self.assertEqual(committed.db_counts["embedding_models"], 0)


if __name__ == "__main__":
    unittest.main()
