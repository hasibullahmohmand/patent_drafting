"""Idempotent PostgreSQL repositories for relational patent RAG ingestion."""

from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

from packages.models.embeddings.base import EmbeddingModelSpec
from packages.rag.ingestion.preprocessing import (
    CleanedDefinition,
    CleanedElement,
    CleanedPatent,
)
from packages.rag.ingestion.text_builder import (
    DefinitionRecord,
    PatentRecord,
    RepresentationSpec,
)

SCHEMA_TABLES: tuple[str, ...] = (
    "patents",
    "patent_elements",
    "element_definitions",
    "element_synonyms",
    "embedding_models",
    "embedding_representations",
    "definition_embeddings",
    "patent_embeddings",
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


_UPSERT_EMBEDDING_MODEL_SQL = """
INSERT INTO embedding_models (
    name,
    version,
    quantization,
    dimensions,
    runtime,
    description
)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (name, version, quantization, dimensions, runtime) DO UPDATE SET
    description = EXCLUDED.description
RETURNING id;
"""

_UPSERT_EMBEDDING_REPRESENTATION_SQL = """
INSERT INTO embedding_representations (
    name,
    version,
    scope,
    description,
    template
)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (name, version) DO UPDATE SET
    description = EXCLUDED.description
RETURNING id;
"""

_SELECT_EMBEDDING_REPRESENTATION_SQL = """
SELECT id, scope, template
FROM embedding_representations
WHERE name = %s AND version = %s;
"""

_UPSERT_PATENT_EMBEDDING_SQL = """
INSERT INTO patent_embeddings (
    patent_id,
    model_id,
    representation_id,
    embedded_text,
    source_hash,
    embedding
)
VALUES (%s, %s, %s, %s, %s, %s::vector)
ON CONFLICT (patent_id, model_id, representation_id) DO UPDATE SET
    embedded_text = EXCLUDED.embedded_text,
    source_hash = EXCLUDED.source_hash,
    embedding = EXCLUDED.embedding,
    updated_at = NOW();
"""

_UPSERT_DEFINITION_EMBEDDING_SQL = """
INSERT INTO definition_embeddings (
    definition_id,
    model_id,
    representation_id,
    embedded_text,
    embedding
)
VALUES (%s, %s, %s, %s, %s::vector)
ON CONFLICT (definition_id, model_id, representation_id) DO UPDATE SET
    embedded_text = EXCLUDED.embedded_text,
    embedding = EXCLUDED.embedding;
"""


def format_pgvector(vector: Sequence[float]) -> str:
    """Format a finite numeric vector as a pgvector literal ``[v1,v2,...]``."""
    if not vector:
        raise ValueError("Cannot format an empty embedding vector for pgvector.")
    parts: list[str] = []
    for value in vector:
        num = float(value)
        if not math.isfinite(num):
            raise ValueError("Cannot format non-finite value (NaN/Inf) for pgvector.")
        parts.append(repr(num))
    return "[" + ",".join(parts) + "]"


def upsert_embedding_model(cur: Any, spec: EmbeddingModelSpec) -> int:
    """Idempotently upsert a row into ``embedding_models`` and return its ``id``."""
    cur.execute(
        _UPSERT_EMBEDDING_MODEL_SQL,
        (
            spec.name,
            spec.version,
            spec.quantization,
            spec.dimensions,
            spec.runtime,
            spec.description,
        ),
    )
    row = cur.fetchone()
    if row is None:
        raise RuntimeError(f"Failed to upsert embedding_models row for {spec.key!r}.")
    return int(row[0])


def upsert_embedding_representation(cur: Any, spec: RepresentationSpec) -> int:
    """Idempotently register a representation and raise on semantic ``scope``/``template`` conflict."""
    cur.execute(
        _SELECT_EMBEDDING_REPRESENTATION_SQL,
        (spec.name, spec.version),
    )
    existing = cur.fetchone()
    if existing is not None:
        existing_id, existing_scope, existing_template = (
            int(existing[0]),
            str(existing[1]),
            str(existing[2]),
        )
        if existing_scope != spec.scope or existing_template != spec.template:
            raise ValueError(
                f"Conflict for embedding_representations ({spec.name!r} v{spec.version}): "
                f"existing (scope={existing_scope!r}, template={existing_template!r}) differs "
                f"from requested (scope={spec.scope!r}, template={spec.template!r})."
            )
        return existing_id

    cur.execute(
        _UPSERT_EMBEDDING_REPRESENTATION_SQL,
        (
            spec.name,
            spec.version,
            spec.scope,
            spec.description,
            spec.template,
        ),
    )
    row = cur.fetchone()
    if row is None:
        raise RuntimeError(
            f"Failed to upsert embedding_representations row for {spec.name!r} v{spec.version}."
        )
    return int(row[0])


def count_element_definitions(cur: Any) -> int:
    """Return total count of rows in ``element_definitions``."""
    cur.execute("SELECT COUNT(*) FROM element_definitions;")
    row = cur.fetchone()
    return int(row[0]) if row is not None else 0


def count_existing_embeddings(
    cur: Any,
    *,
    model_id: int,
    representation_id: int,
) -> int:
    """Return existing embedding count for a ``(model_id, representation_id)`` pair."""
    cur.execute(
        """
        SELECT COUNT(*)
        FROM definition_embeddings
        WHERE model_id = %s AND representation_id = %s;
        """,
        (model_id, representation_id),
    )
    row = cur.fetchone()
    return int(row[0]) if row is not None else 0


def fetch_definitions_for_embedding(
    cur: Any,
    *,
    model_id: int | None = None,
    representation_id: int | None = None,
    only_missing: bool = True,
    limit: int | None = None,
) -> list[DefinitionRecord]:
    """Load joined definition records ordered by ``ed.id``, optionally skipping existing embeddings."""
    if only_missing and (model_id is None or representation_id is None):
        raise ValueError(
            "model_id and representation_id are required when only_missing=True."
        )
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be positive when provided, got {limit}.")

    params: list[Any] = []
    join_clause = ""
    where_clause = ""
    if only_missing:
        join_clause = (
            "LEFT JOIN definition_embeddings de "
            "ON de.definition_id = ed.id "
            "AND de.model_id = %s "
            "AND de.representation_id = %s"
        )
        where_clause = "WHERE de.id IS NULL"
        params.extend([model_id, representation_id])

    limit_clause = ""
    if limit is not None:
        limit_clause = "LIMIT %s"
        params.append(limit)

    sql = f"""
        SELECT
            ed.id,
            pe.id,
            p.id,
            p.patent_code,
            p.file_name,
            pe.reference_number,
            pe.element_name,
            pe.element_name_norm,
            ed.definition,
            p.title,
            p.all_elements
        FROM element_definitions ed
        JOIN patent_elements pe ON pe.id = ed.element_id
        JOIN patents p ON p.id = pe.patent_id
        {join_clause}
        {where_clause}
        ORDER BY ed.id ASC
        {limit_clause};
    """
    cur.execute(sql, tuple(params))
    rows = cur.fetchall()
    return [
        DefinitionRecord(
            definition_id=int(row[0]),
            element_id=int(row[1]),
            patent_id=int(row[2]),
            patent_code=str(row[3]),
            file_name=str(row[4]),
            reference_number=str(row[5]),
            element_name=str(row[6]),
            element_name_norm=str(row[7]),
            definition=str(row[8]),
            title=str(row[9]) if row[9] is not None else None,
            all_elements=tuple(str(elem) for elem in (row[10] or ())),
        )
        for row in rows
    ]


def upsert_definition_embeddings(
    cur: Any,
    rows: Sequence[tuple[int, int, int, str, Sequence[float]]],
) -> int:
    """Idempotently upsert dense vectors into ``definition_embeddings``."""
    if not rows:
        return 0
    params = [
        (
            int(definition_id),
            int(model_id),
            int(representation_id),
            embedded_text,
            format_pgvector(vector),
        )
        for definition_id, model_id, representation_id, embedded_text, vector in rows
    ]
    cur.executemany(_UPSERT_DEFINITION_EMBEDDING_SQL, params)
    return len(params)


def fetch_embedding_coverage(cur: Any) -> list[dict[str, Any]]:
    """Return vector counts and observed min/max dimensions per model and representation."""
    cur.execute(
        """
        SELECT
            em.id,
            em.name,
            em.version,
            em.runtime,
            em.quantization,
            em.dimensions,
            er.id,
            er.name,
            er.version,
            COUNT(de.id) AS vector_count,
            MIN(vector_dims(de.embedding)) AS min_dims,
            MAX(vector_dims(de.embedding)) AS max_dims
        FROM definition_embeddings de
        JOIN embedding_models em ON em.id = de.model_id
        JOIN embedding_representations er ON er.id = de.representation_id
        GROUP BY
            em.id, em.name, em.version, em.runtime, em.quantization, em.dimensions,
            er.id, er.name, er.version
        ORDER BY em.id ASC, er.id ASC;
        """
    )
    return [
        {
            "model_id": int(row[0]),
            "model_name": str(row[1]),
            "model_version": str(row[2]),
            "runtime": str(row[3]),
            "quantization": str(row[4]),
            "expected_dimensions": int(row[5]),
            "representation_id": int(row[6]),
            "representation_name": str(row[7]),
            "representation_version": int(row[8]),
            "vector_count": int(row[9]),
            "min_dims": int(row[10]) if row[10] is not None else None,
            "max_dims": int(row[11]) if row[11] is not None else None,
        }
        for row in cur.fetchall()
    ]


def fetch_patents_for_embedding(
    cur: Any,
    *,
    limit: int | None = None,
) -> list[PatentRecord]:
    """Load patent records deterministically ordered by ``(file_name, id)``."""
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be positive when provided, got {limit}.")
    params: list[Any] = []
    limit_clause = ""
    if limit is not None:
        limit_clause = "LIMIT %s"
        params.append(limit)
    cur.execute(
        f"""
        SELECT
            id,
            patent_code,
            file_name,
            title,
            all_elements,
            all_elements_source
        FROM patents
        ORDER BY file_name ASC, id ASC
        {limit_clause};
        """,
        tuple(params),
    )
    return [
        PatentRecord(
            patent_id=int(row[0]),
            patent_code=str(row[1]),
            file_name=str(row[2]),
            title=str(row[3]) if row[3] is not None else None,
            all_elements=tuple(str(elem) for elem in (row[4] or ())),
            all_elements_source=str(row[5]),
        )
        for row in cur.fetchall()
    ]


def fetch_patents_by_file_names(
    cur: Any,
    file_names: Sequence[str],
) -> dict[str, PatentRecord]:
    """Fetch ``patents`` rows matching the provided stable ``file_name`` keys."""
    unique_names = list(dict.fromkeys(str(name) for name in file_names))
    if not unique_names:
        return {}
    cur.execute(
        """
        SELECT
            id,
            patent_code,
            file_name,
            title,
            all_elements,
            all_elements_source
        FROM patents
        WHERE file_name = ANY(%s)
        ORDER BY file_name ASC, id ASC;
        """,
        (unique_names,),
    )
    return {
        str(row[2]): PatentRecord(
            patent_id=int(row[0]),
            patent_code=str(row[1]),
            file_name=str(row[2]),
            title=str(row[3]) if row[3] is not None else None,
            all_elements=tuple(str(elem) for elem in (row[4] or ())),
            all_elements_source=str(row[5]),
        )
        for row in cur.fetchall()
    }


def fetch_existing_patent_embeddings_meta(
    cur: Any,
    *,
    model_id: int,
    representation_id: int,
) -> dict[int, tuple[str, str]]:
    """Return ``{patent_id: (source_hash, embedded_text)}`` for an existing pair."""
    cur.execute(
        """
        SELECT patent_id, source_hash, embedded_text
        FROM patent_embeddings
        WHERE model_id = %s AND representation_id = %s;
        """,
        (int(model_id), int(representation_id)),
    )
    return {
        int(row[0]): (str(row[1]), str(row[2]))
        for row in cur.fetchall()
    }


def upsert_patent_embeddings(
    cur: Any,
    rows: Sequence[tuple[int, int, int, str, str, Sequence[float]]],
) -> int:
    """Idempotently upsert dense vectors into ``patent_embeddings``."""
    if not rows:
        return 0
    params = [
        (
            int(patent_id),
            int(model_id),
            int(representation_id),
            str(embedded_text),
            str(source_hash),
            format_pgvector(vector),
        )
        for patent_id, model_id, representation_id, embedded_text, source_hash, vector in rows
    ]
    cur.executemany(_UPSERT_PATENT_EMBEDDING_SQL, params)
    return len(params)


def fetch_patent_embedding_coverage(cur: Any) -> list[dict[str, Any]]:
    """Return patent-level vector counts and observed min/max dims per model and representation."""
    cur.execute(
        """
        SELECT
            em.id,
            em.name,
            em.version,
            em.runtime,
            em.quantization,
            em.dimensions,
            er.id,
            er.name,
            er.version,
            er.scope,
            COUNT(pe.id) AS vector_count,
            MIN(vector_dims(pe.embedding)) AS min_dims,
            MAX(vector_dims(pe.embedding)) AS max_dims
        FROM patent_embeddings pe
        JOIN embedding_models em ON em.id = pe.model_id
        JOIN embedding_representations er ON er.id = pe.representation_id
        GROUP BY
            em.id, em.name, em.version, em.runtime, em.quantization, em.dimensions,
            er.id, er.name, er.version, er.scope
        ORDER BY em.id ASC, er.id ASC;
        """
    )
    return [
        {
            "model_id": int(row[0]),
            "model_name": str(row[1]),
            "model_version": str(row[2]),
            "runtime": str(row[3]),
            "quantization": str(row[4]),
            "expected_dimensions": int(row[5]),
            "representation_id": int(row[6]),
            "representation_name": str(row[7]),
            "representation_version": int(row[8]),
            "representation_scope": str(row[9]),
            "vector_count": int(row[10]),
            "min_dims": int(row[11]) if row[11] is not None else None,
            "max_dims": int(row[12]) if row[12] is not None else None,
        }
        for row in cur.fetchall()
    ]


def search_similar_patents_knn(
    cur: Any,
    *,
    model_id: int,
    representation_id: int,
    query_vector: Sequence[float],
    top_k: int = 10,
    patent_ids: Sequence[int] | None = None,
    exclude_patent_ids: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    """Run Exact KNN cosine-distance search on ``patent_embeddings`` with deterministic ties."""
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")
    vec_literal = format_pgvector(query_vector)
    if patent_ids is None and exclude_patent_ids is None:
        cur.execute(
            """
            SELECT
                p.id,
                p.patent_code,
                p.file_name,
                p.title,
                p.all_elements,
                p.all_elements_source,
                pe.embedded_text,
                (pe.embedding <=> %s::vector) AS cosine_distance,
                (1.0 - (pe.embedding <=> %s::vector)) AS cosine_similarity
            FROM patent_embeddings pe
            JOIN patents p ON p.id = pe.patent_id
            WHERE pe.model_id = %s
              AND pe.representation_id = %s
            ORDER BY cosine_distance ASC, p.id ASC
            LIMIT %s;
            """,
            (vec_literal, vec_literal, int(model_id), int(representation_id), int(top_k)),
        )
    else:
        where_parts = ["pe.model_id = %s", "pe.representation_id = %s"]
        params: list[Any] = [vec_literal, vec_literal, int(model_id), int(representation_id)]
        if patent_ids is not None:
            include_ids = [int(pid) for pid in dict.fromkeys(patent_ids)]
            if not include_ids:
                return []
            where_parts.append("p.id = ANY(%s)")
            params.append(include_ids)
        if exclude_patent_ids is not None:
            excluded_ids = [int(pid) for pid in dict.fromkeys(exclude_patent_ids)]
            if excluded_ids:
                where_parts.append("NOT (p.id = ANY(%s))")
                params.append(excluded_ids)
        params.append(int(top_k))
        where_sql = " AND ".join(where_parts)
        cur.execute(
            f"""
            SELECT
                p.id,
                p.patent_code,
                p.file_name,
                p.title,
                p.all_elements,
                p.all_elements_source,
                pe.embedded_text,
                (pe.embedding <=> %s::vector) AS cosine_distance,
                (1.0 - (pe.embedding <=> %s::vector)) AS cosine_similarity
            FROM patent_embeddings pe
            JOIN patents p ON p.id = pe.patent_id
            WHERE {where_sql}
            ORDER BY cosine_distance ASC, p.id ASC
            LIMIT %s;
            """,
            tuple(params),
        )
    return [
        {
            "patent_id": int(row[0]),
            "patent_code": str(row[1]),
            "file_name": str(row[2]),
            "title": str(row[3]) if row[3] is not None else None,
            "all_elements": tuple(str(elem) for elem in (row[4] or ())),
            "all_elements_source": str(row[5]),
            "embedded_text": str(row[6]),
            "cosine_distance": float(row[7]),
            "cosine_similarity": float(row[8]),
        }
        for row in cur.fetchall()
    ]


def search_similar_elements_knn(
    cur: Any,
    *,
    model_id: int,
    representation_id: int,
    query_vector: Sequence[float],
    top_k: int = 10,
    patent_ids: Sequence[int] | None = None,
    exclude_patent_ids: Sequence[int] | None = None,
    exclude_element_ids: Sequence[int] | None = None,
    deduplicate_by_element: bool = True,
) -> list[dict[str, Any]]:
    """Run Exact KNN cosine-distance search on ``definition_embeddings``.

    When ``deduplicate_by_element`` is ``True`` (default), distinct
    ``patent_elements`` rows are ranked by their minimum cosine distance and
    all stored ``element_definitions`` rows for each element are attached as
    metadata. Optional ``exclude_patent_ids`` and ``exclude_element_ids``
    filters prevent self-retrieval bias in cross-patent element benchmarks.
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")
    vec_literal = format_pgvector(query_vector)
    filter_parts: list[str] = []
    filter_params: list[Any] = []
    if patent_ids is not None:
        include_ids = [int(pid) for pid in dict.fromkeys(patent_ids)]
        if not include_ids:
            return []
        filter_parts.append("p.id = ANY(%s)")
        filter_params.append(include_ids)
    if exclude_patent_ids is not None:
        excluded_pids = [int(pid) for pid in dict.fromkeys(exclude_patent_ids)]
        if excluded_pids:
            filter_parts.append("NOT (p.id = ANY(%s))")
            filter_params.append(excluded_pids)
    if exclude_element_ids is not None:
        excluded_eids = [int(eid) for eid in dict.fromkeys(exclude_element_ids)]
        if excluded_eids:
            filter_parts.append("NOT (pe.id = ANY(%s))")
            filter_params.append(excluded_eids)
    filter_sql = (" AND " + " AND ".join(filter_parts)) if filter_parts else ""

    if deduplicate_by_element:
        cur.execute(
            f"""
            WITH ranked AS (
                SELECT DISTINCT ON (pe.id)
                    pe.id AS element_id,
                    pe.element_name,
                    pe.reference_number,
                    p.id AS patent_id,
                    p.patent_code,
                    p.file_name,
                    p.title,
                    de.definition_id,
                    de.embedded_text,
                    (de.embedding <=> %s::vector) AS cosine_distance,
                    (1.0 - (de.embedding <=> %s::vector)) AS cosine_similarity,
                    p.all_elements
                FROM definition_embeddings de
                JOIN element_definitions ed ON ed.id = de.definition_id
                JOIN patent_elements pe ON pe.id = ed.element_id
                JOIN patents p ON p.id = pe.patent_id
                WHERE de.model_id = %s
                  AND de.representation_id = %s
                  {filter_sql}
                ORDER BY pe.id ASC, cosine_distance ASC, de.definition_id ASC
            )
            SELECT
                element_id,
                element_name,
                reference_number,
                patent_id,
                patent_code,
                file_name,
                title,
                definition_id,
                embedded_text,
                cosine_distance,
                cosine_similarity,
                all_elements
            FROM ranked
            ORDER BY cosine_distance ASC, element_id ASC
            LIMIT %s;
            """,
            tuple(
                [vec_literal, vec_literal, int(model_id), int(representation_id), *filter_params, int(top_k)]
            ),
        )
        ranked_rows = cur.fetchall()
        if not ranked_rows:
            return []
        element_ids = [int(row[0]) for row in ranked_rows]
        cur.execute(
            """
            SELECT
                element_id,
                id,
                definition,
                source_position,
                source_rows,
                source_provenance
            FROM element_definitions
            WHERE element_id = ANY(%s)
            ORDER BY element_id ASC, id ASC;
            """,
            (element_ids,),
        )
        defs_by_element: dict[int, list[dict[str, Any]]] = {}
        for drow in cur.fetchall():
            eid = int(drow[0])
            defs_by_element.setdefault(eid, []).append(
                {
                    "definition_id": int(drow[1]),
                    "definition": str(drow[2]),
                    "source_position": str(drow[3]) if drow[3] is not None else None,
                    "source_rows": [int(x) for x in (drow[4] or ())],
                    "source_provenance": drow[5] if isinstance(drow[5], list) else [],
                }
            )
        return [
            {
                "element_id": int(row[0]),
                "element_name": str(row[1]),
                "reference_number": str(row[2]),
                "patent_id": int(row[3]),
                "patent_code": str(row[4]),
                "file_name": str(row[5]),
                "title": str(row[6]) if row[6] is not None else None,
                "matched_definition_id": int(row[7]),
                "embedded_text": str(row[8]),
                "cosine_distance": float(row[9]),
                "cosine_similarity": float(row[10]),
                "all_elements": tuple(str(e) for e in (row[11] or ())) if len(row) > 11 else (),
                "definitions": defs_by_element.get(int(row[0]), []),
            }
            for row in ranked_rows
        ]

    cur.execute(
        f"""
        SELECT
            pe.id AS element_id,
            pe.element_name,
            pe.reference_number,
            p.id AS patent_id,
            p.patent_code,
            p.file_name,
            p.title,
            ed.id AS definition_id,
            de.embedded_text,
            (de.embedding <=> %s::vector) AS cosine_distance,
            (1.0 - (de.embedding <=> %s::vector)) AS cosine_similarity,
            ed.definition,
            ed.source_position,
            ed.source_rows,
            ed.source_provenance,
            p.all_elements
        FROM definition_embeddings de
        JOIN element_definitions ed ON ed.id = de.definition_id
        JOIN patent_elements pe ON pe.id = ed.element_id
        JOIN patents p ON p.id = pe.patent_id
        WHERE de.model_id = %s
          AND de.representation_id = %s
          {filter_sql}
        ORDER BY cosine_distance ASC, ed.id ASC
        LIMIT %s;
        """,
        tuple(
            [vec_literal, vec_literal, int(model_id), int(representation_id), *filter_params, int(top_k)]
        ),
    )
    return [
        {
            "element_id": int(row[0]),
            "element_name": str(row[1]),
            "reference_number": str(row[2]),
            "patent_id": int(row[3]),
            "patent_code": str(row[4]),
            "file_name": str(row[5]),
            "title": str(row[6]) if row[6] is not None else None,
            "matched_definition_id": int(row[7]),
            "embedded_text": str(row[8]),
            "cosine_distance": float(row[9]),
            "cosine_similarity": float(row[10]),
            "all_elements": tuple(str(e) for e in (row[15] or ())) if len(row) > 15 else (),
            "definitions": [
                {
                    "definition_id": int(row[7]),
                    "definition": str(row[11]),
                    "source_position": str(row[12]) if row[12] is not None else None,
                    "source_rows": [int(x) for x in (row[13] or ())],
                    "source_provenance": row[14] if isinstance(row[14], list) else [],
                }
            ],
        }
        for row in cur.fetchall()
    ]


def fetch_stored_embedding_samples(
    cur: Any,
    *,
    model_id: int,
    representation_id: int,
    scope: str,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Fetch a read-only sample of stored embeddings and exact ``embedded_text``."""
    if limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}.")
    if scope == "patent":
        cur.execute(
            """
            SELECT
                pe.patent_id,
                p.patent_code,
                p.file_name,
                pe.embedded_text,
                pe.embedding::text
            FROM patent_embeddings pe
            JOIN patents p ON p.id = pe.patent_id
            WHERE pe.model_id = %s
              AND pe.representation_id = %s
            ORDER BY pe.patent_id ASC
            LIMIT %s;
            """,
            (int(model_id), int(representation_id), int(limit)),
        )
        return [
            {
                "entity_id": int(row[0]),
                "patent_code": str(row[1]),
                "file_name": str(row[2]),
                "embedded_text": str(row[3]),
                "vector": [float(x) for x in json.loads(str(row[4]))],
            }
            for row in cur.fetchall()
        ]
    if scope == "definition":
        cur.execute(
            """
            SELECT
                de.definition_id,
                p.patent_code,
                pe.element_name,
                de.embedded_text,
                de.embedding::text
            FROM definition_embeddings de
            JOIN element_definitions ed ON ed.id = de.definition_id
            JOIN patent_elements pe ON pe.id = ed.element_id
            JOIN patents p ON p.id = pe.patent_id
            WHERE de.model_id = %s
              AND de.representation_id = %s
            ORDER BY de.definition_id ASC
            LIMIT %s;
            """,
            (int(model_id), int(representation_id), int(limit)),
        )
        return [
            {
                "entity_id": int(row[0]),
                "patent_code": str(row[1]),
                "element_name": str(row[2]),
                "embedded_text": str(row[3]),
                "vector": [float(x) for x in json.loads(str(row[4]))],
            }
            for row in cur.fetchall()
        ]
    raise ValueError(f"Unsupported embedding scope {scope!r}; expected 'patent' or 'definition'.")
