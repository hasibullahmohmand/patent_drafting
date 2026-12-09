"""Idempotent PostgreSQL repositories for relational patent RAG ingestion."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from packages.rag.ingestion.preprocessing import (
    CleanedDefinition,
    CleanedElement,
    CleanedPatent,
)

SCHEMA_TABLES: tuple[str, ...] = (
    "patents",
    "patent_elements",
    "element_definitions",
    "element_synonyms",
    "embedding_models",
    "embedding_representations",
    "definition_embeddings",
)

_UPSERT_PATENTS_SQL = """
INSERT INTO patents (
    patent_code,
    file_name,
    title,
    all_elements,
    all_elements_source
)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (file_name) DO UPDATE SET
    patent_code = EXCLUDED.patent_code,
    title = EXCLUDED.title,
    all_elements = EXCLUDED.all_elements,
    all_elements_source = EXCLUDED.all_elements_source
RETURNING id, file_name;
"""

_UPSERT_ELEMENTS_SQL = """
INSERT INTO patent_elements (
    patent_id,
    reference_number,
    element_name,
    element_name_norm
)
VALUES (%s, %s, %s, %s)
ON CONFLICT (patent_id, reference_number, element_name) DO UPDATE SET
    element_name_norm = EXCLUDED.element_name_norm
RETURNING id, patent_id, reference_number, element_name;
"""

_UPSERT_DEFINITIONS_SQL = """
INSERT INTO element_definitions (
    element_id,
    definition,
    definition_hash,
    source_position,
    source_rows,
    source_provenance
)
VALUES (%s, %s, %s, %s, %s, %s::jsonb)
ON CONFLICT (element_id, definition_hash) DO UPDATE SET
    definition = EXCLUDED.definition,
    source_position = EXCLUDED.source_position,
    source_rows = EXCLUDED.source_rows,
    source_provenance = EXCLUDED.source_provenance;
"""


def _executemany_returning(
    cur: Any,
    sql: str,
    params: Sequence[tuple[Any, ...]],
) -> list[tuple[Any, ...]]:
    """Execute a parameterized statement with ``RETURNING`` and collect all rows."""
    if not params:
        return []
    cur.executemany(sql, params, returning=True)
    rows: list[tuple[Any, ...]] = []
    while True:
        row = cur.fetchone()
        if row is not None:
            rows.append(row)
        if not cur.nextset():
            break
    return rows


def upsert_patents(
    cur: Any,
    patents: Sequence[CleanedPatent],
) -> dict[str, int]:
    """Idempotently upsert ``patents`` rows and return ``{file_name: patent_id}``."""
    params = [
        (p.patent_code, p.file_name, p.title, p.all_elements, p.all_elements_source)
        for p in patents
    ]
    returned = _executemany_returning(cur, _UPSERT_PATENTS_SQL, params)
    return {str(file_name): int(patent_id) for patent_id, file_name in returned}


def upsert_elements(
    cur: Any,
    elements: Sequence[CleanedElement],
    patent_ids: Mapping[str, int],
) -> dict[tuple[str, str, str], int]:
    """Idempotently upsert ``patent_elements`` and return ``{(file_name, ref, name): id}``."""
    pid_to_file: dict[int, str] = {}
    params: list[tuple[Any, ...]] = []
    for elem in elements:
        if elem.patent_file_name not in patent_ids:
            raise KeyError(f"Missing patent_id for file_name={elem.patent_file_name!r}")
        patent_id = patent_ids[elem.patent_file_name]
        pid_to_file[patent_id] = elem.patent_file_name
        params.append(
            (patent_id, elem.reference_number, elem.element_name, elem.element_name_norm)
        )

    returned = _executemany_returning(cur, _UPSERT_ELEMENTS_SQL, params)
    return {
        (pid_to_file[int(patent_id)], str(ref), str(name)): int(elem_id)
        for elem_id, patent_id, ref, name in returned
    }


def upsert_definitions(
    cur: Any,
    definitions: Sequence[CleanedDefinition],
    element_ids: Mapping[tuple[str, str, str], int],
) -> int:
    """Idempotently upsert ``element_definitions`` and return the processed count."""
    if not definitions:
        return 0

    params: list[tuple[Any, ...]] = []
    for item in definitions:
        elem_key = (item.patent_file_name, item.reference_number, item.element_name)
        if elem_key not in element_ids:
            raise KeyError(f"Missing element_id for element key={elem_key!r}")
        element_id = element_ids[elem_key]
        provenance_json = json.dumps(item.source_provenance, ensure_ascii=False)
        params.append(
            (
                element_id,
                item.definition,
                item.definition_hash,
                item.source_position,
                item.source_rows,
                provenance_json,
            )
        )

    cur.executemany(_UPSERT_DEFINITIONS_SQL, params)
    return len(params)


def fetch_table_counts(cur: Any) -> dict[str, int]:
    """Return exact row counts for all seven schema tables."""
    counts: dict[str, int] = {}
    for table in SCHEMA_TABLES:
        cur.execute(f"SELECT COUNT(*) FROM {table};")
        counts[table] = int(cur.fetchone()[0])
    return counts
