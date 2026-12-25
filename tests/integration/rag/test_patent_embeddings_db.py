"""Live PostgreSQL + pgvector integration tests for ARIES Phase 1 patent_embeddings.

All mutating checks run inside transactions that explicitly roll back, leaving
production corporate rows (patents, definition_embeddings, etc.) untouched.
Skipped cleanly when PostgreSQL is unreachable.
"""

from __future__ import annotations

import unittest

from packages.rag.database.connection import check_database_health, get_connection
from packages.rag.database.repositories import (
    fetch_patents_for_embedding,
    format_pgvector,
    upsert_patent_embeddings,
)
from packages.rag.ingestion.text_builder import (
    compute_patent_source_hash,
    get_patent_representation_spec,
    render_patent_representation,
)
from packages.rag.search.semantic import search_similar_patents


class _RollbackTest(Exception):
    """Sentinel exception to trigger clean PostgreSQL transaction rollback."""


class TestPatentEmbeddingsLiveDB(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            check_database_health()
        except Exception as exc:
            raise unittest.SkipTest(f"PostgreSQL not reachable: {exc}")

    def test_schema_triggers_upsert_and_exact_knn_in_rolled_back_tx(self) -> None:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM definition_embeddings;")
                defs_before = int(cur.fetchone()[0])

                cur.execute(
                    """
                    SELECT id, dimensions
                    FROM embedding_models
                    WHERE name = 'PatentSBERTa'
                      AND version = 'AI-Growth-Lab/PatentSBERTa'
                      AND quantization = 'fp16'
                      AND runtime = 'sentence_transformers';
                    """
                )
                model_row = cur.fetchone()
                self.assertIsNotNone(model_row, "Expected active PatentSBERTa fp16 model row.")
                model_id, dims = int(model_row[0]), int(model_row[1])

                cur.execute(
                    "SELECT id, scope FROM embedding_representations WHERE name = 'all_elements' AND version = 1;"
                )
                patent_rep_row = cur.fetchone()
                self.assertIsNotNone(patent_rep_row)
                patent_rep_id, patent_scope = int(patent_rep_row[0]), str(patent_rep_row[1])
                self.assertEqual(patent_scope, "patent")

                cur.execute(
                    "SELECT id, scope FROM embedding_representations WHERE name = 'name_only' AND version = 1;"
                )
                def_rep_row = cur.fetchone()
                self.assertIsNotNone(def_rep_row)
                def_rep_id, def_scope = int(def_rep_row[0]), str(def_rep_row[1])
                self.assertEqual(def_scope, "definition")

                patents = fetch_patents_for_embedding(cur, limit=2)
                self.assertEqual(len(patents), 2)

            rep_spec = get_patent_representation_spec("all_elements")
            vec_a = [1.0] + [0.0] * (dims - 1)
            vec_b = [0.0, 1.0] + [0.0] * (dims - 2)

            try:
                with conn.transaction():
                    with conn.cursor() as cur:
                        # 1. Dimension validation trigger must reject wrong-dimension vector
                        with self.assertRaises(Exception):
                            with conn.transaction():
                                cur.execute(
                                    """
                                    INSERT INTO patent_embeddings (
                                        patent_id, model_id, representation_id,
                                        embedded_text, source_hash, embedding
                                    )
                                    VALUES (%s, %s, %s, %s, %s, %s::vector);
                                    """,
                                    (
                                        patents[0].patent_id,
                                        model_id,
                                        patent_rep_id,
                                        "bad dim",
                                        "hash",
                                        format_pgvector([1.0, 0.0, 0.0]),
                                    ),
                                )

                        # 2. Scope trigger must reject definition-level representation_id
                        with self.assertRaises(Exception):
                            with conn.transaction():
                                cur.execute(
                                    """
                                    INSERT INTO patent_embeddings (
                                        patent_id, model_id, representation_id,
                                        embedded_text, source_hash, embedding
                                    )
                                    VALUES (%s, %s, %s, %s, %s, %s::vector);
                                    """,
                                    (
                                        patents[0].patent_id,
                                        model_id,
                                        def_rep_id,
                                        "wrong scope",
                                        "hash",
                                        format_pgvector(vec_a),
                                    ),
                                )

                        # 3. Valid idempotent upsert & updated_at refresh
                        rows = []
                        for p, v in zip(patents, (vec_a, vec_b)):
                            txt = render_patent_representation(p, rep_spec)
                            sh = compute_patent_source_hash(
                                p,
                                representation_name=rep_spec.name,
                                representation_version=rep_spec.version,
                                embedded_text=txt,
                            )
                            rows.append((p.patent_id, model_id, patent_rep_id, txt, sh, v))

                        upsert_patent_embeddings(cur, rows)
                        upsert_patent_embeddings(cur, rows)
                        cur.execute("SELECT COUNT(*) FROM patent_embeddings WHERE model_id = %s AND representation_id = %s;", (model_id, patent_rep_id))
                        self.assertEqual(int(cur.fetchone()[0]), 2)

                        # 4. Unique constraint blocks duplicate raw INSERT
                        with self.assertRaises(Exception):
                            with conn.transaction():
                                cur.execute(
                                    """
                                    INSERT INTO patent_embeddings (
                                        patent_id, model_id, representation_id,
                                        embedded_text, source_hash, embedding
                                    )
                                    VALUES (%s, %s, %s, %s, %s, %s::vector);
                                    """,
                                    (
                                        patents[0].patent_id,
                                        model_id,
                                        patent_rep_id,
                                        "dup",
                                        "dup",
                                        format_pgvector(vec_a),
                                    ),
                                )

                        # 5. Real pgvector Exact KNN search & incompatible dimension guard
                        with self.assertRaises(ValueError):
                            search_similar_patents(
                                cur,
                                model_key="patentsberta-fp16",
                                representation_name="all_elements",
                                query_vector=[1.0] + [0.0] * 1023,
                            )

                        results = search_similar_patents(
                            cur,
                            model_key="patentsberta-fp16",
                            representation_name="all_elements",
                            query_vector=vec_a,
                            top_k=2,
                        )
                        self.assertEqual(len(results), 2)
                        self.assertEqual(results[0].patent_id, patents[0].patent_id)
                        self.assertAlmostEqual(results[0].cosine_similarity, 1.0, places=5)
                        self.assertAlmostEqual(results[1].cosine_similarity, 0.0, places=5)

                        # 6. Verify definition_embeddings unchanged inside tx
                        cur.execute("SELECT COUNT(*) FROM definition_embeddings;")
                        self.assertEqual(int(cur.fetchone()[0]), defs_before)

                    raise _RollbackTest()
            except _RollbackTest:
                pass

            # Confirm clean rollback left production DB untouched
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM patent_embeddings;")
                self.assertEqual(int(cur.fetchone()[0]), 0)
                cur.execute("SELECT COUNT(*) FROM definition_embeddings;")
                self.assertEqual(int(cur.fetchone()[0]), defs_before)


if __name__ == "__main__":
    unittest.main()
