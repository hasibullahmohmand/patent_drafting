"""Minimal Exact KNN semantic search smoke test for ARIES Level-1 patent embeddings."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from packages.models.embeddings.base import validate_vectors
from packages.models.embeddings.factory import get_model_spec
from packages.rag.database.connection import get_connection
from packages.rag.database.repositories import search_similar_patents_knn
from packages.rag.ingestion.text_builder import get_patent_representation_spec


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


def search_similar_patents(
    cur: Any,
    *,
    model_key: str,
    representation_name: str,
    query_vector: Sequence[float],
    representation_version: int = 1,
    top_k: int = 10,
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
