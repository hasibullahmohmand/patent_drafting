"""Unit tests for Phase 3.3 Turkish-aware BM25Okapi, RRF fusion, and hybrid search."""

from __future__ import annotations

import math
import unittest

from packages.rag.search.bm25 import (
    BM25Config,
    BM25Document,
    BM25Index,
    BM25SearchService,
    tokenize_turkish_patent_text,
)
from packages.rag.search.fusion import RRFConfig, reciprocal_rank_fusion
from packages.rag.search.hybrid import HybridRetrievalService, fuse_precomputed_rankings


class TestTurkishTokenizerAndBM25(unittest.TestCase):
    def test_turkish_case_folding_diacritics_and_compounds(self) -> None:
        toks = tokenize_turkish_patent_text("Unsurlar: İletim Hattı, V-Kuyruk, IŞIK, A129, O-Ring!")
        self.assertNotIn("unsurlar", toks)
        self.assertIn("iletim", toks)
        self.assertIn("hattı", toks)
        self.assertIn("v-kuyruk", toks)
        self.assertIn("kuyruk", toks)
        self.assertIn("ışık", toks)  # Turkish I -> ı, preserved diacritics
        self.assertIn("a129", toks)
        self.assertIn("o-ring", toks)
        self.assertIn("ring", toks)

    def test_bm25_exact_formula_positive_idf_and_length_norm(self) -> None:
        docs = [
            BM25Document("PAT_1", 1, 1, "gövde pompa hazne"),
            BM25Document("PAT_2", 2, 2, "gövde sensör radar ekran işlemci"),
            BM25Document("PAT_3", 3, 3, "gövde braket"),
        ]
        idx = BM25Index(docs, representation="all_elements", config=BM25Config(k1=1.5, b=0.75))
        # 'gövde' appears in 3/3 docs -> Lucene IDF still strictly positive
        self.assertGreater(idx.idf("gövde"), 0.0)
        self.assertGreater(idx.idf("pompa"), idx.idf("gövde"))

        # Hand-check score for PAT_1 on query "pompa"
        # N=3, df=1, idf = ln(1 + (3 - 1 + 0.5)/(1 + 0.5)) = ln(1 + 2.5/1.5)
        expected_idf = math.log(1.0 + 2.5 / 1.5)
        avgdl = (3 + 5 + 2) / 3.0
        dl = 3
        expected_score = expected_idf * ((1 * 2.5) / (1 + 1.5 * (1 - 0.75 + 0.75 * (dl / avgdl))))
        hits = idx.search("pompa", top_k=5)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].candidate_id, "PAT_1")
        self.assertAlmostEqual(hits[0].bm25_score, expected_score, places=6)

    def test_bm25_empty_query_empty_corpus_zero_overlap_and_exclusions(self) -> None:
        empty = BM25Index([], representation="all_elements")
        self.assertEqual(empty.search("pompa"), [])

        docs = [
            BM25Document("PAT_1", 1, 1, "flanş pompa"),
            BM25Document("PAT_2", 2, 2, "flanş pompa"),
            BM25Document("PAT_3", 3, 3, "ekran radar"),
        ]
        idx = BM25Index(docs, representation="all_elements")
        self.assertEqual(idx.search(""), [])
        self.assertEqual(idx.search("katadioptrik"), [])  # zero overlap omitted

        # Deterministic tie-breaking by entity_id ASC + pre-Top-K exclusion
        hits = idx.search("flanş pompa", top_k=2)
        self.assertEqual([h.candidate_id for h in hits], ["PAT_1", "PAT_2"])

        hits_excl = idx.search("flanş pompa", top_k=2, exclude_patent_ids=[1])
        self.assertEqual([h.candidate_id for h in hits_excl], ["PAT_2"])

    def test_bm25_rejects_duplicate_canonical_ids(self) -> None:
        docs = [
            BM25Document("ELEM_10", 10, 1, "flanş"),
            BM25Document("ELEM_10", 10, 1, "flanş"),
        ]
        with self.assertRaises(ValueError):
            BM25Index(docs, representation="name_only")

    def test_bm25_service_independent_patent_and_element_corpora(self) -> None:
        svc = BM25SearchService.from_records(
            patent_docs=[
                BM25Document("PAT_1", 1, 1, "pompa hazne", {"patent_code": "P0001"}),
                BM25Document("PAT_2", 2, 2, "eyleyici valf", {"patent_code": "P0002"}),
            ],
            element_docs=[
                BM25Document("ELEM_10", 10, 1, "pompa", {"element_name": "pompa"}),
                BM25Document("ELEM_20", 20, 2, "valf", {"element_name": "valf"}),
            ],
        )
        p_hits = svc.search_patents(["pompa"], top_k=5)
        e_hits = svc.search_elements("valf", top_k=5)
        self.assertEqual(p_hits[0].candidate_id, "PAT_1")
        self.assertEqual(p_hits[0].representation, "all_elements")
        self.assertEqual(e_hits[0].candidate_id, "ELEM_20")
        self.assertEqual(e_hits[0].representation, "name_only")


class TestRRFFusionAndHybrid(unittest.TestCase):
    def test_rrf_hand_calculated_scores_and_provenance(self) -> None:
        sem = [
            {"candidate_id": "A", "cosine_similarity": 0.90},
            {"candidate_id": "B", "cosine_similarity": 0.80},
            {"candidate_id": "A", "cosine_similarity": 0.70},  # duplicate ignored
        ]
        bm25 = [
            {"candidate_id": "B", "bm25_score": 12.0},
            {"candidate_id": "C", "bm25_score": 8.0},
        ]
        cfg = RRFConfig(k_rrf=60, semantic_weight=1.0, bm25_weight=1.0, semantic_candidate_depth=50, bm25_candidate_depth=50)
        fused = reciprocal_rank_fusion(sem, bm25, config=cfg, top_k=10)
        # B: 1/62 + 1/61, A: 1/61, C: 1/62
        self.assertEqual([c.candidate_id for c in fused], ["B", "A", "C"])
        self.assertAlmostEqual(fused[0].rrf_score, (1.0 / 62.0) + (1.0 / 61.0), places=8)
        self.assertEqual(fused[0].provenance, "both")
        self.assertEqual(fused[0].semantic_rank, 2)
        self.assertEqual(fused[0].bm25_rank, 1)
        self.assertEqual(fused[1].provenance, "semantic_only")
        self.assertIsNone(fused[1].bm25_rank)
        self.assertAlmostEqual(fused[1].bm25_contribution, 0.0)
        self.assertEqual(fused[2].provenance, "bm25_only")
        self.assertIsNone(fused[2].semantic_rank)

    def test_rrf_weighted_and_depth_truncation(self) -> None:
        sem = [{"candidate_id": "A"}, {"candidate_id": "B"}]
        bm25 = [{"candidate_id": "C"}, {"candidate_id": "D"}]
        cfg = RRFConfig(k_rrf=60, semantic_weight=2.0, bm25_weight=1.0, semantic_candidate_depth=1, bm25_candidate_depth=1)
        fused = reciprocal_rank_fusion(sem, bm25, config=cfg, top_k=10)
        self.assertEqual([c.candidate_id for c in fused], ["A", "C"])
        self.assertAlmostEqual(fused[0].rrf_score, 2.0 / 61.0, places=8)
        self.assertAlmostEqual(fused[1].rrf_score, 1.0 / 61.0, places=8)

    def test_hybrid_precomputed_and_missing_semantic_service_guard(self) -> None:
        resp = fuse_precomputed_rankings(
            [{"candidate_id": "PAT_1", "cosine_similarity": 0.85}],
            [{"candidate_id": "PAT_1", "bm25_score": 5.0}],
            scope="patent",
            representation="all_elements",
            semantic_model="qwen3",
            top_k=5,
        )
        self.assertEqual(resp.retrieval_method, "hybrid_rrf")
        self.assertEqual(resp.results[0].provenance, "both")

        bm25_svc = BM25SearchService.from_records(patent_docs=[], element_docs=[])
        hyb_svc = HybridRetrievalService(bm25_service=bm25_svc, semantic_service=None)
        with self.assertRaises(RuntimeError):
            hyb_svc.retrieve_similar_patents(["gövde"], model_key="qwen3-embedding-0.6b-hf-fp16")


if __name__ == "__main__":
    unittest.main()
