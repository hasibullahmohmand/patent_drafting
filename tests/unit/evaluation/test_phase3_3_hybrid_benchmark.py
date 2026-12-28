"""Unit tests for Phase 3.3 hybrid benchmark runner, qrels_v2 expansion, and overlap."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from packages.evaluation.hybrid_benchmark import (
    compute_candidate_overlap,
    expand_candidate_pool_and_qrels,
    run_phase33_benchmark,
)
from packages.rag.search.bm25 import BM25Document, BM25SearchService


class TestPhase33HybridBenchmark(unittest.TestCase):
    def test_qrels_v2_expansion_preserves_phase32_and_blinds_new(self) -> None:
        queries = [{
            "query_id": "PQ001", "serialized_query": "Unsurlar: pompa, hazne",
            "normalized_unsur_list": ["pompa", "hazne"], "technical_domain": "fluid_thermal_propulsion",
        }]
        base_pool = {
            "queries": [{
                "query_id": "PQ001",
                "candidates": [{
                    "candidate_id": "PAT_2", "candidate_name": "P0002 — A",
                    "candidate_technical_context": "pompa", "proposed_relevance_grade": 2,
                    "evidence_source": "ai_assisted_contextual_assessment",
                    "relevance_justification": "orig", "confidence": "low",
                }],
            }]
        }
        base_qrels = {
            "judgments": [{
                "query_id": "PQ001", "candidate_id": "PAT_2", "relevance_grade": 2,
                "judgment_source": "human_review", "evidence": "model_top20",
                "justification": "kept", "confidence": "high", "human_review_status": "confirmed",
            }]
        }
        new_rankings = {
            "bm25": {"PQ001": [
                {"candidate_id": "PAT_2", "patent_id": 2, "patent_code": "P0002", "title": "A", "all_elements": ["pompa"], "bm25_score": 9.9, "rank": 1},
                {"candidate_id": "PAT_3", "patent_id": 3, "patent_code": "P0003", "title": "B", "all_elements": ["ekran", "radar"], "bm25_score": 4.2, "rank": 2},
            ]}
        }
        pool_doc, qrels_v2, csv_rows = expand_candidate_pool_and_qrels(
            queries=queries, base_pool_doc=base_pool, base_qrels_doc=base_qrels,
            new_rankings_by_method=new_rankings, is_patent=True, pool_depth=20,
        )
        self.assertEqual(pool_doc["base_judgments_preserved"], 1)
        self.assertEqual(pool_doc["new_candidates_added"], 1)
        by_cid = {r["candidate_id"]: r for r in qrels_v2["judgments"]}
        # Original confirmed judgment preserved intact
        self.assertEqual(by_cid["PAT_2"]["human_review_status"], "confirmed")
        self.assertEqual(by_cid["PAT_2"]["relevance_grade"], 2)
        self.assertEqual(by_cid["PAT_2"]["pool_version"], "phase_3_2_v1")
        # New candidate added as pending, blinded
        self.assertEqual(by_cid["PAT_3"]["human_review_status"], "pending")
        self.assertEqual(by_cid["PAT_3"]["pool_version"], "phase_3_3_v2_added")
        for c in pool_doc["queries"][0]["candidates"]:
            self.assertNotIn("bm25_score", c)
            self.assertNotIn("rank", c)
        self.assertEqual(len(csv_rows), 2)

    def test_candidate_overlap_metrics(self) -> None:
        ov = compute_candidate_overlap(
            query_ids=["Q1"],
            semantic_rankings_by_model={
                "qwen3": {"Q1": ["A", "B"]},
                "patentsberta": {"Q1": ["A", "C"]},
                "embeddinggemma": {"Q1": ["B", "D"]},
            },
            bm25_rankings={"Q1": ["B", "C"]},
            qrels_map={"Q1": {"A": 2, "B": 3, "C": 2, "D": 0}},
            ks=(2,),
        )
        q2 = ov["qwen3"]["by_k"]["2"]
        self.assertEqual(q2["avg_intersection"], 1.0)
        self.assertEqual(q2["avg_union"], 3.0)
        self.assertAlmostEqual(q2["mean_jaccard"], 1.0 / 3.0, places=4)
        self.assertEqual(q2["total_semantic_only_relevant"], 1)  # A
        self.assertEqual(q2["total_bm25_only_relevant"], 1)  # C
        self.assertEqual(q2["total_shared_relevant"], 1)  # B

    def test_reproducible_end_to_end_offline_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p32 = root / "p32"
            out = root / "p33"
            (p32 / "patent_level" / "rankings").mkdir(parents=True)
            (p32 / "element_level" / "rankings").mkdir(parents=True)

            p_queries = {
                "controlled_queries": [{
                    "query_id": "PQ001", "query_type": "controlled_expert",
                    "source_patent_id": 1, "source_patent_code": "P0001",
                    "exclude_patent_ids": [1], "technical_domain": "fluid_thermal_propulsion",
                    "original_unsur_list": ["pompa", "hazne"],
                    "normalized_unsur_list": ["pompa", "hazne"],
                    "serialized_query": "Unsurlar: pompa, hazne",
                }],
                "end_to_end_ai_queries": [],
            }
            e_queries = {
                "queries": [{
                    "query_id": "EQ001", "query_category": "exact_element_name",
                    "query_text": "pompa", "anchor_element_name_norm": "pompa",
                    "contextually_ambiguous": False, "exclude_patent_ids": [1],
                    "exclude_element_ids": [10], "technical_context": "Patent P0001 | pompa",
                }]
            }
            p_q_path = p32 / "patent_level" / "queries.json"
            e_q_path = p32 / "element_level" / "queries.json"
            p_q_path.write_text(json.dumps(p_queries), encoding="utf-8")
            e_q_path.write_text(json.dumps(e_queries), encoding="utf-8")
            manifest = {
                "schema_version": "phase_3_2_v1", "seed": 42,
                "artifact_hashes": {
                    "patent_level/queries.json": hashlib.sha256(p_q_path.read_bytes()).hexdigest(),
                    "element_level/queries.json": hashlib.sha256(e_q_path.read_bytes()).hexdigest(),
                },
            }
            (p32 / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (p32 / "patent_level" / "candidate_pool.json").write_text(json.dumps({"queries": [{"query_id": "PQ001", "candidates": []}]}), encoding="utf-8")
            (p32 / "element_level" / "candidate_pool.json").write_text(json.dumps({"queries": [{"query_id": "EQ001", "candidates": []}]}), encoding="utf-8")
            (p32 / "patent_level" / "qrels.json").write_text(json.dumps({"summary": {"total_records": 0}, "judgments": []}), encoding="utf-8")
            (p32 / "element_level" / "qrels.json").write_text(json.dumps({"summary": {"total_records": 0}, "judgments": []}), encoding="utf-8")

            for short in ("qwen3", "patentsberta", "embeddinggemma"):
                (p32 / "patent_level" / "rankings" / f"{short}.json").write_text(json.dumps({
                    "queries": [{"query_id": "PQ001", "results": [{"rank": 1, "candidate_id": "PAT_2", "patent_id": 2, "patent_code": "P0002", "title": "yağ", "all_elements": ["pompa", "hazne"], "cosine_similarity": 0.8}]}]
                }), encoding="utf-8")
                (p32 / "element_level" / "rankings" / f"{short}.json").write_text(json.dumps({
                    "queries": [{"query_id": "EQ001", "results": [{"rank": 1, "candidate_id": "ELEM_20", "element_id": 20, "element_name": "pompa", "patent_id": 2, "patent_code": "P0002", "title": "yağ", "definition_preview": "akışkan", "cosine_similarity": 0.9}]}]
                }), encoding="utf-8")

            bm25_svc = BM25SearchService.from_records(
                patent_docs=[
                    BM25Document("PAT_1", 1, 1, "pompa hazne", {"patent_id": 1, "patent_code": "P0001", "title": "src", "all_elements": ["pompa", "hazne"]}),
                    BM25Document("PAT_2", 2, 2, "pompa hazne", {"patent_id": 2, "patent_code": "P0002", "title": "yağ", "all_elements": ["pompa", "hazne"]}),
                ],
                element_docs=[
                    BM25Document("ELEM_10", 10, 1, "pompa", {"element_id": 10, "patent_id": 1, "element_name": "pompa", "patent_code": "P0001", "title": "src", "definition_preview": ""}),
                    BM25Document("ELEM_20", 20, 2, "pompa", {"element_id": 20, "patent_id": 2, "element_name": "pompa", "patent_code": "P0002", "title": "yağ", "definition_preview": "akışkan"}),
                ],
            )
            res = run_phase33_benchmark(
                phase32_dir=p32, output_dir=out, bm25_service=bm25_svc, patent_def_ctx={}, skip_db_audit=True
            )
            self.assertEqual(res["patent_qrels_v2"]["added_phase33_count"], 1)
            self.assertEqual(res["element_qrels_v2"]["added_phase33_count"], 1)
            self.assertTrue((out / "benchmark_report.md").is_file())
            self.assertTrue((out / "candidate_overlap_report.md").is_file())
            self.assertTrue((out / "performance_report.md").is_file())
            self.assertTrue((out / "semantic_vs_bm25_vs_hybrid.csv").is_file())


if __name__ == "__main__":
    unittest.main()
