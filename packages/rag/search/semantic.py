"""Minimal Exact KNN semantic search smoke test for ARIES Level-1 patent embeddings."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from packages.models.embeddings.base import validate_vectors
from packages.models.embeddings.factory import get_model_spec
from packages.rag.database.connection import get_connection
from packages.rag.database.repositories import (
    search_similar_elements_knn,
    search_similar_patents_knn,
)
from packages.rag.ingestion.text_builder import (
    DefinitionRecord,
    PatentRecord,
    dedupe_elements_preserve_order,
    get_patent_representation_spec,
    get_representation_spec,
    normalize_surface_text,
    render_patent_representation,
    render_representation,
)


@dataclass(frozen=True)
class PatentSearchResult:
    """One ranked patent returned by Exact KNN similarity search."""

    rank: int
    patent_id: int
    patent_code: str
    file_name: str
    title: str | None
    all_elements: tuple[str, ...]
    all_elements_source: str
    embedded_text: str
    cosine_distance: float
    cosine_similarity: float
    model_id: int | None = None
    representation_id: int | None = None
    model_key: str | None = None
    representation_name: str | None = None


@dataclass(frozen=True)
class ElementSearchResult:
    """One ranked patent element returned by Exact KNN similarity search."""

    rank: int
    element_id: int
    element_name: str
    reference_number: str
    patent_id: int
    patent_code: str
    file_name: str
    title: str | None
    matched_definition_id: int
    definitions: tuple[dict[str, Any], ...]
    embedded_text: str
    cosine_distance: float
    cosine_similarity: float
    model_id: int | None = None
    representation_id: int | None = None
    model_key: str | None = None
    representation_name: str | None = None
    all_elements: tuple[str, ...] = ()


def _resolve_model_id(cur: Any, model_key: str) -> tuple[int, int]:
    spec = get_model_spec(model_key)
    cur.execute(
        """
        SELECT id, dimensions
        FROM embedding_models
        WHERE name = %s
          AND version = %s
          AND quantization = %s
          AND dimensions = %s
          AND runtime = %s;
        """,
        (spec.name, spec.version, spec.quantization, spec.dimensions, spec.runtime),
    )
    row = cur.fetchone()
    if row is None:
        raise KeyError(
            f"Embedding model {model_key!r} is not registered in embedding_models."
        )
    return int(row[0]), int(row[1])


def _resolve_patent_representation_id(
    cur: Any,
    representation_name: str,
    representation_version: int,
) -> int:
    spec = get_patent_representation_spec(representation_name, version=representation_version)
    cur.execute(
        """
        SELECT id, scope
        FROM embedding_representations
        WHERE name = %s AND version = %s;
        """,
        (spec.name, spec.version),
    )
    row = cur.fetchone()
    if row is None:
        raise KeyError(
            f"Representation {representation_name!r} v{representation_version} is not "
            "registered in embedding_representations."
        )
    rep_id, scope = int(row[0]), str(row[1])
    if scope != "patent":
        raise ValueError(
            f"Representation {representation_name!r} v{representation_version} has "
            f"scope={scope!r}; expected 'patent'."
        )
    return rep_id


def _resolve_definition_representation_id(
    cur: Any,
    representation_name: str,
    representation_version: int,
) -> int:
    spec = get_representation_spec(
        representation_name,
        version=representation_version,
        scope="definition",
    )
    cur.execute(
        """
        SELECT id, scope
        FROM embedding_representations
        WHERE name = %s AND version = %s;
        """,
        (spec.name, spec.version),
    )
    row = cur.fetchone()
    if row is None:
        raise KeyError(
            f"Representation {representation_name!r} v{representation_version} is not "
            "registered in embedding_representations."
        )
    rep_id, scope = int(row[0]), str(row[1])
    if scope != "definition":
        raise ValueError(
            f"Representation {representation_name!r} v{representation_version} has "
            f"scope={scope!r}; expected 'definition'."
        )
    return rep_id


PATENT_QUERY_FORMULATIONS: tuple[str, ...] = (
    "all_elements",
    "title_all_elements",
)

ELEMENT_QUERY_FORMULATIONS: tuple[str, ...] = (
    "element_name_only",
    "element_plus_all_elements",
)


def format_patent_query_text(
    elements: Sequence[str],
    *,
    representation_name: str = "all_elements",
    title: str | None = None,
) -> str:
    """Deterministically format an approved Unsur list to match stored patent representations.

    Never includes generated ``Tanım`` definitions. Reuses ``text_builder`` Turkish
    normalization and deduplication rules.
    """
    deduped = dedupe_elements_preserve_order(elements)
    if not deduped:
        raise ValueError("elements must contain at least one non-blank Unsur name.")
    spec = get_patent_representation_spec(representation_name)
    record = PatentRecord(
        patent_id=0,
        patent_code="QUERY",
        file_name="QUERY",
        title=normalize_surface_text(title) if title else None,
        all_elements=tuple(deduped),
    )
    return render_patent_representation(record, spec)


def format_element_query_for_formulation(
    element_name: str,
    *,
    query_formulation: str = "element_name_only",
    patent_elements: Sequence[str] | None = None,
) -> str:
    """Format an element-level query strictly without target ``Tanım`` text.

    Supported formulations:
      - ``"element_name_only"``: ``"Unsur İsmi: {element_name}"``
      - ``"element_plus_all_elements"``:
        ``"Unsur İsmi: {element_name}\\nTarifnamede Geçen Tüm Unsurlar: {all_elements}"``
    """
    cleaned_name = normalize_surface_text(element_name)
    if not cleaned_name:
        raise ValueError("element_name must be a non-blank string.")
    if query_formulation == "element_name_only":
        return f"Unsur İsmi: {cleaned_name}"
    if query_formulation == "element_plus_all_elements":
        deduped = dedupe_elements_preserve_order(patent_elements or ())
        if not deduped:
            raise ValueError(
                "query_formulation='element_plus_all_elements' requires a non-empty "
                "patent_elements sequence."
            )
        return (
            f"Unsur İsmi: {cleaned_name}\n"
            f"Tarifnamede Geçen Tüm Unsurlar: {', '.join(deduped)}"
        )
    available = ", ".join(ELEMENT_QUERY_FORMULATIONS)
    raise ValueError(
        f"Unsupported query_formulation {query_formulation!r}. Available: {available}"
    )


def format_element_query_text(
    element_name: str,
    *,
    representation_name: str = "name_only",
    patent_title: str | None = None,
    patent_elements: Sequence[str] | None = None,
) -> str:
    """Deterministically format an element-level query matching definition representations."""
    cleaned_name = normalize_surface_text(element_name)
    if not cleaned_name:
        raise ValueError("element_name must be a non-blank string.")
    spec = get_representation_spec(representation_name, scope="definition")
    if representation_name == "name_only":
        record = DefinitionRecord(
            definition_id=0,
            element_id=0,
            patent_id=0,
            patent_code="QUERY",
            file_name="QUERY",
            reference_number="0",
            element_name=cleaned_name,
            element_name_norm=cleaned_name,
            definition="",
            title=normalize_surface_text(patent_title) if patent_title else None,
            all_elements=tuple(dedupe_elements_preserve_order(patent_elements or ())),
        )
        return render_representation(record, spec)
    raise ValueError(
        f"Element name-only query formatting currently supports representation='name_only', "
        f"got {representation_name!r}. Combined definition representations require a 'Tanım' "
        "field and should not be assumed equivalent to name-only queries."
    )


def search_similar_patents(
    cur: Any,
    *,
    model_key: str,
    representation_name: str,
    query_vector: Sequence[float],
    representation_version: int = 1,
    top_k: int = 10,
    patent_ids: Sequence[int] | None = None,
    exclude_patent_ids: Sequence[int] | None = None,
) -> list[PatentSearchResult]:
    """Run Exact KNN cosine similarity search filtered by model and patent representation.

    Validates representation scope (``'patent'``), vector finiteness/non-zero norm,
    and exact dimensionality before querying pgvector. Uses deterministic tie-breaking
    (``cosine_distance ASC, p.id ASC``).
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")

    model_id, expected_dims = _resolve_model_id(cur, model_key)
    rep_id = _resolve_patent_representation_id(
        cur, representation_name, representation_version
    )
    spec = get_model_spec(model_key)

    validated = validate_vectors(
        [query_vector],
        expected_count=1,
        expected_dimensions=expected_dims,
        normalize=spec.normalize,
    )[0]

    rows = search_similar_patents_knn(
        cur,
        model_id=model_id,
        representation_id=rep_id,
        query_vector=validated,
        top_k=top_k,
        patent_ids=patent_ids,
        exclude_patent_ids=exclude_patent_ids,
    )
    return [
        PatentSearchResult(
            rank=idx,
            patent_id=r["patent_id"],
            patent_code=r["patent_code"],
            file_name=r["file_name"],
            title=r["title"],
            all_elements=r["all_elements"],
            all_elements_source=r["all_elements_source"],
            embedded_text=r["embedded_text"],
            cosine_distance=r["cosine_distance"],
            cosine_similarity=r["cosine_similarity"],
            model_id=model_id,
            representation_id=rep_id,
            model_key=model_key,
            representation_name=representation_name,
        )
        for idx, r in enumerate(rows, start=1)
    ]


def search_similar_elements(
    cur: Any,
    *,
    model_key: str,
    representation_name: str = "name_only",
    query_vector: Sequence[float],
    representation_version: int = 1,
    top_k: int = 10,
    patent_ids: Sequence[int] | None = None,
    exclude_patent_ids: Sequence[int] | None = None,
    exclude_element_ids: Sequence[int] | None = None,
    deduplicate_by_element: bool = True,
) -> list[ElementSearchResult]:
    """Run Exact KNN cosine similarity search over stored element representations.

    Validates model registration, definition representation scope, vector
    finiteness/normalization, and exact dimensionality before querying pgvector.
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")

    model_id, expected_dims = _resolve_model_id(cur, model_key)
    rep_id = _resolve_definition_representation_id(
        cur, representation_name, representation_version
    )
    spec = get_model_spec(model_key)

    validated = validate_vectors(
        [query_vector],
        expected_count=1,
        expected_dimensions=expected_dims,
        normalize=spec.normalize,
    )[0]

    rows = search_similar_elements_knn(
        cur,
        model_id=model_id,
        representation_id=rep_id,
        query_vector=validated,
        top_k=top_k,
        patent_ids=patent_ids,
        exclude_patent_ids=exclude_patent_ids,
        exclude_element_ids=exclude_element_ids,
        deduplicate_by_element=deduplicate_by_element,
    )
    return [
        ElementSearchResult(
            rank=idx,
            element_id=r["element_id"],
            element_name=r["element_name"],
            reference_number=r["reference_number"],
            patent_id=r["patent_id"],
            patent_code=r["patent_code"],
            file_name=r["file_name"],
            title=r["title"],
            matched_definition_id=r["matched_definition_id"],
            definitions=tuple(r["definitions"]),
            embedded_text=r["embedded_text"],
            cosine_distance=r["cosine_distance"],
            cosine_similarity=r["cosine_similarity"],
            model_id=model_id,
            representation_id=rep_id,
            model_key=model_key,
            representation_name=representation_name,
            all_elements=tuple(r.get("all_elements") or ()),
        )
        for idx, r in enumerate(rows, start=1)
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Smoke test Exact KNN search over patent_embeddings using a stored vector."
    )
    parser.add_argument("--model", required=True, help="Registered model key.")
    parser.add_argument("--representation", required=True, help="Patent representation name.")
    parser.add_argument("--version", type=int, default=1, help="Representation version.")
    parser.add_argument("--patent-file", required=True, help="Stable patents.file_name to query with.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results to return.")
    parser.add_argument("--env-file", type=Path, default=Path(".env"), help="Path to .env file.")
    args = parser.parse_args(argv)

    with get_connection(env_file=args.env_file) as conn:
        with conn.cursor() as cur:
            model_id, _ = _resolve_model_id(cur, args.model)
            rep_id = _resolve_patent_representation_id(cur, args.representation, args.version)
            cur.execute(
                """
                SELECT pe.embedding::text
                FROM patent_embeddings pe
                JOIN patents p ON p.id = pe.patent_id
                WHERE pe.model_id = %s
                  AND pe.representation_id = %s
                  AND p.file_name = %s;
                """,
                (model_id, rep_id, args.patent_file),
            )
            row = cur.fetchone()
            if row is None:
                raise SystemExit(
                    f"No stored patent embedding found for model={args.model!r}, "
                    f"rep={args.representation!r} v{args.version}, file_name={args.patent_file!r}."
                )
            import json

            query_vec = [float(x) for x in json.loads(str(row[0]))]
            results = search_similar_patents(
                cur,
                model_key=args.model,
                representation_name=args.representation,
                representation_version=args.version,
                query_vector=query_vec,
                top_k=args.top_k,
            )

    print(
        f"Exact KNN Smoke Test | model={args.model} | rep={args.representation} v{args.version} "
        f"| query={args.patent_file}"
    )
    for res in results:
        print(
            f"  #{res.rank} sim={res.cosine_similarity:.6f} dist={res.cosine_distance:.6f} "
            f"| {res.patent_code} | {res.file_name} | title={res.title!r}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
