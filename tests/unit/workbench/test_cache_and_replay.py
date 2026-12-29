"""Tests for persistent stage caching, URL-independence, unknown-revision safety & session replay."""

from __future__ import annotations

import tempfile
import unittest

from apps.developer_workbench.services.cache_store import (
    WorkbenchCacheStore,
    compute_stage_cache_key,
)
from apps.developer_workbench.services.session_store import (
    compare_two_rankings,
    list_saved_sessions,
    load_saved_session,
    save_session,
)
from apps.developer_workbench.state.session_state import WorkbenchSession


class TestCacheAndReplay(unittest.TestCase):
    def test_cache_key_ignores_cloudflare_url_and_secrets(self) -> None:
        k1 = compute_stage_cache_key(
            "patent_retrieval",
            {"query": "flanş", "model": "qwen3", "api_base_url": "https://a.trycloudflare.com", "api_key": "secret1"},
        )
        k2 = compute_stage_cache_key(
            "patent_retrieval",
            {"query": "flanş", "model": "qwen3", "api_base_url": "https://b.trycloudflare.com", "api_key": "secret2"},
        )
        self.assertEqual(k1, k2)

    def test_unknown_revision_mismatch_blocks_silent_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = WorkbenchCacheStore(root_dir=tmp)
            payload = {"query": "valf", "model": "qwen3"}
            store.save_stage(
                "patent_retrieval",
                payload,
                {"final_ranking": []},
                model_revision=None,
                instance_fingerprint={"gpu": "T4", "precision": "fp16"},
            )
            hit_same = store.check_stage(
                "patent_retrieval",
                payload,
                model_revision=None,
                instance_fingerprint={"gpu": "T4", "precision": "fp16"},
            )
            self.assertEqual(hit_same.status, "HIT")

            mismatch = store.check_stage(
                "patent_retrieval",
                payload,
                model_revision=None,
                instance_fingerprint={"gpu": "A100", "precision": "fp32"},
            )
            self.assertEqual(mismatch.status, "UNKNOWN_REVISION_MISMATCH")

    def test_query_vector_cache_reuses_across_candidate_representations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = WorkbenchCacheStore(root_dir=tmp)
            store.save_query_vector(
                model_key="qwen3-embedding-0.6b-hf-fp16",
                model_identity="Qwen/Qwen3-Embedding-0.6B",
                model_revision="rev1",
                formatted_query_text="Unsurlar: flanş, valf",
                vector=[0.1, 0.2, 0.3],
            )
            hit = store.get_query_vector(
                model_key="qwen3-embedding-0.6b-hf-fp16",
                model_identity="Qwen/Qwen3-Embedding-0.6B",
                model_revision="rev1",
                formatted_query_text="Unsurlar: flanş, valf",
            )
            self.assertEqual(hit.status, "HIT")
            self.assertEqual(hit.payload, [0.1, 0.2, 0.3])

    def test_session_save_reload_and_compare(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sess = WorkbenchSession(entry_mode="completed_case", source_patent_code="P0257")
            sess.retrieval_input_provenance = "ai_approved_hitl"
            sess.approved_elements = [{"element_id": "E1", "canonical_name": "Flanş"}]
            sess.patent_retrieval_result = {
                "final_ranking": [
                    {"candidate_id": "PAT_1", "patent_id": 1, "patent_code": "P0001", "final_rank": 1},
                    {"candidate_id": "PAT_2", "patent_id": 2, "patent_code": "P0002", "final_rank": 2},
                ]
            }
            path = save_session(sess, label="run_a", sessions_dir=tmp)
            self.assertEqual(len(list_saved_sessions(tmp)), 1)
            reloaded = load_saved_session(path)
            self.assertEqual(reloaded.source_patent_code, "P0257")
            self.assertEqual(reloaded.retrieval_input_provenance, "ai_approved_hitl")

            diff = compare_two_rankings(
                sess.patent_retrieval_result["final_ranking"],
                [
                    {"candidate_id": "PAT_2", "patent_id": 2, "patent_code": "P0002", "final_rank": 1},
                    {"candidate_id": "PAT_3", "patent_id": 3, "patent_code": "P0003", "final_rank": 2},
                ],
            )
            self.assertEqual(diff["overlap_count"], 1)
            self.assertAlmostEqual(diff["jaccard"], 1 / 3, places=3)


if __name__ == "__main__":
    unittest.main()
