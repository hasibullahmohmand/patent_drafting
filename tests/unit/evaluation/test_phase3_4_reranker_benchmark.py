"""Mocked unit tests for Phase 3.4 reranker benchmark runner, recovery, leakage & qrels_v3."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from packages.evaluation.reranker_benchmark import (
    _expand_qrels_v3,
    _paired_bootstrap_ci,
    audit_checkpoint,
    evaluate_reranking,
    prepare_pairs,
    run_rerank,
)
from packages.models.rerankers.base import (
    RerankerBatchResult,
    RerankerConnectionError,
    RerankerPairScore,
)
from packages.models.rerankers.remote_provider import RemoteRerankerHealth


def _build_fixture(root: Path) -> tuple[Path, Path, Path]:
    p32, p33, out = root / "p32", root / "p33", root / "p34"
    (p32 / "patent_level" / "rankings").mkdir(parents=True)
    (p32 / "element_level" / "rankings").mkdir(parents=True)
    (p33 / "patent_level").mkdir(parents=True)
    (p33 / "element_level").mkdir(parents=True)

    pq = {
        "controlled_queries": [
            {"query_id": "PQ001", "query_type": "controlled_expert", "technical_domain": "fluid", "original_unsur_list": ["pompa", "hazne"]},
            {"query_id": "PQ002", "query_type": "controlled_expert", "technical_domain": "fluid", "original_unsur_list": ["valf", "boru"]},
        ],
        "end_to_end_ai_queries": [
            {"query_id": "PQAI01", "query_type": "ai_generated_phase2_6", "technical_domain": "fluid", "original_unsur_list": ["pompa", "sensör"]},
        ],
    }
    eq = {
        "queries": [
            {"query_id": "EQ001", "query_category": "exact_element_name", "query_text": "pompa"},
            {"query_id": "EQ002", "query_category": "semantic_equivalent", "query_text": "bağlayıcı"},
        ]
    }
    pqp = p32 / "patent_level" / "queries.json"
    eqp = p32 / "element_level" / "queries.json"
    pqp.write_text(json.dumps(pq), encoding="utf-8")
    eqp.write_text(json.dumps(eq), encoding="utf-8")
    (p32 / "dataset_manifest.json").write_text(json.dumps({
        "artifact_hashes": {
            "patent_level/queries.json": hashlib.sha256(pqp.read_bytes()).hexdigest(),
            "element_level/queries.json": hashlib.sha256(eqp.read_bytes()).hexdigest(),
        }
    }), encoding="utf-8")

    p_entries = [
        {"query_id": "PQ001", "results": [{"rank": 1, "candidate_id": "PAT_2"}, {"rank": 2, "candidate_id": "PAT_3"}]},
        {"query_id": "PQ002", "results": [{"rank": 1, "candidate_id": "PAT_2"}, {"rank": 2, "candidate_id": "PAT_3"}]},
        {"query_id": "PQAI01", "results": [{"rank": 1, "candidate_id": "PAT_3"}, {"rank": 2, "candidate_id": "PAT_2"}]},
    ]
    e_entries = [
        {"query_id": "EQ001", "results": [{"rank": 1, "candidate_id": "ELEM_20"}, {"rank": 2, "candidate_id": "ELEM_21"}]},
        {"query_id": "EQ002", "results": [{"rank": 1, "candidate_id": "ELEM_21"}, {"rank": 2, "candidate_id": "ELEM_20"}]},
    ]
    for name in ("bm25", "hybrid_qwen3", "hybrid_embeddinggemma"):
        (p33 / "patent_level" / f"{name}_rankings.json").write_text(json.dumps({"queries": p_entries}), encoding="utf-8")
    (p32 / "element_level" / "rankings" / "qwen3.json").write_text(json.dumps({"queries": e_entries}), encoding="utf-8")
    for name in ("hybrid_qwen3", "hybrid_embeddinggemma"):
        (p33 / "element_level" / f"{name}_rankings.json").write_text(json.dumps({"queries": e_entries}), encoding="utf-8")

    # Seed Phase 3.3 qrels_v2 & expanded_candidate_pool
    (p33 / "patent_level" / "expanded_candidate_pool.json").write_text(json.dumps({}), encoding="utf-8")
    (p33 / "element_level" / "expanded_candidate_pool.json").write_text(json.dumps({}), encoding="utf-8")
    (p33 / "patent_level" / "qrels_v2.json").write_text(json.dumps({
        "judgments": [
            {"query_id": "PQ001", "candidate_id": "PAT_2", "relevance_grade": 1, "judgment_source": "ai_assisted_contextual_assessment", "human_review_status": "pending"},
            {"query_id": "PQ001", "candidate_id": "PAT_3", "relevance_grade": 3, "judgment_source": "human_review", "human_review_status": "confirmed"},
            {"query_id": "PQ002", "candidate_id": "PAT_2", "relevance_grade": 2, "judgment_source": "ai_assisted_contextual_assessment", "human_review_status": "pending"},
            {"query_id": "PQ002", "candidate_id": "PAT_3", "relevance_grade": 0, "judgment_source": "ai_assisted_contextual_assessment", "human_review_status": "pending"},
            {"query_id": "PQAI01", "candidate_id": "PAT_3", "relevance_grade": 2, "judgment_source": "ai_assisted_contextual_assessment", "human_review_status": "pending"},
            {"query_id": "PQAI01", "candidate_id": "PAT_2", "relevance_grade": 0, "judgment_source": "ai_assisted_contextual_assessment", "human_review_status": "pending"},
        ]
    }), encoding="utf-8")
    (p33 / "element_level" / "qrels_v2.json").write_text(json.dumps({
        "judgments": [
            {"query_id": "EQ001", "candidate_id": "ELEM_20", "relevance_grade": 0, "judgment_source": "ai_assisted_contextual_assessment", "human_review_status": "pending"},
            {"query_id": "EQ001", "candidate_id": "ELEM_21", "relevance_grade": 3, "judgment_source": "ai_assisted_contextual_assessment", "human_review_status": "pending"},
            {"query_id": "EQ002", "candidate_id": "ELEM_21", "relevance_grade": 2, "judgment_source": "ai_assisted_contextual_assessment", "human_review_status": "pending"},
            {"query_id": "EQ002", "candidate_id": "ELEM_20", "relevance_grade": 1, "judgment_source": "ai_assisted_contextual_assessment", "human_review_status": "pending"},
        ]
    }), encoding="utf-8")

    prepare_pairs(
        phase32_dir=p32, phase33_dir=p33, output_dir=out, skip_db_audit=True,
        patent_texts={"PAT_2": {"text": "pompa, hazne"}, "PAT_3": {"text": "valf, boru"}},
        element_texts={"ELEM_20": {"text": "pompa"}, "ELEM_21": {"text": "bağlayıcı"}},
    )
    return p32, p33, out


class _FakeProvider:
    def __init__(self, fail_on_call: int | None = None) -> None:
        self.calls = 0
        self.fail_on_call = fail_on_call
        self.client = mock.MagicMock(total_retries_used=0)

    def health_check(self) -> RemoteRerankerHealth:
        return RemoteRerankerHealth(
            status="ok", device="cuda", gpu="NVIDIA L4",
            model="BAAI/bge-reranker-v2-m3", model_revision="rev1",
            precision="fp16", max_length=1024, loaded=True,
            endpoint_url="https://demo.trycloudflare.com", latency_seconds=0.05,
            auth_required=False, gpu_memory_allocated_mb=3920.0,
        )

    def rerank_documents(self, query, documents, *, max_length=1024, normalize=False):
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise RerankerConnectionError("Simulated mid-run tunnel drop")
        results = tuple(
            RerankerPairScore(
                candidate_id=cid,
                score=5.0 if cid in {"PAT_3", "ELEM_21"} else -1.0,
                token_length=24, query_token_length=6,
                candidate_token_length=14, untruncated_token_length=24,
                truncated=False, query_truncated=False, candidate_truncated=False,
                telemetry_source="tokenizer",
            )
            for cid, _ in documents
        )
        return RerankerBatchResult(
            model="BAAI/bge-reranker-v2-m3", model_revision="rev1",
            precision="fp16", max_length=max_length, normalized=normalize,
            latency_seconds=0.02, results=results,
            server_inference_seconds=0.01, gpu_memory_allocated_mb=3950.0,
        )


class TestPhase34RerankerBenchmark(unittest.TestCase):
    def test_run_rerank_requires_explicit_candidate_authorization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PermissionError):
                run_rerank(output_dir=tmp, authorized_remote_candidates=False)

    def test_prepare_pairs_has_no_leakage_and_checkpoint_audit_works(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, _, out = _build_fixture(Path(tmp))
            p_doc = json.loads((out / "patent_level" / "query_candidate_pairs.json").read_text(encoding="utf-8"))
            self.assertEqual(set(p_doc["pairs"][0].keys()), {"query_id", "candidate_id", "query_text", "candidate_text", "configs_containing"})

            chk = audit_checkpoint(output_dir=out)
            self.assertTrue(chk["stage1_manifest_present"])
            self.assertFalse(chk["stage2_started"])
            self.assertEqual(chk["cached_score_entries"], 0)
            self.assertEqual(chk["remaining_unique_pairs"], chk["total_unique_pairs"])
            self.assertTrue((out / "checkpoint_recovery_summary.md").is_file())

    def test_interrupted_run_preserves_cache_and_resumes_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, _, out = _build_fixture(Path(tmp))
            failing_prov = _FakeProvider(fail_on_call=2)
            with self.assertRaises(RerankerConnectionError):
                run_rerank(output_dir=out, authorized_remote_candidates=True, provider=failing_prov, progress_every=0)

            meta = json.loads((out / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["status"], "interrupted")
            self.assertGreater(meta["cache_entries_preserved"], 0)

            chk = audit_checkpoint(output_dir=out)
            self.assertTrue(chk["stage2_started"])
            self.assertEqual(chk["cached_score_entries"], 2)  # query 1 (2 pairs) saved atomically

            resuming_prov = _FakeProvider()
            perf = run_rerank(output_dir=out, authorized_remote_candidates=True, provider=resuming_prov, progress_every=0)
            self.assertEqual(perf["status"], "completed")
            # 10 total unique pairs (6 patent + 4 element) - 2 cached = 8 newly scored (4 queries)
            self.assertEqual(perf["total_new_scored_pairs"], 8)
            self.assertGreaterEqual(perf["total_cache_hits"], 2)

    def test_evaluate_produces_all_artifacts_separate_ai_e2e_bootstrap_and_charts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p32, p33, out = _build_fixture(Path(tmp))
            prov = _FakeProvider()
            run_rerank(output_dir=out, authorized_remote_candidates=True, provider=prov, progress_every=0)
            summary = evaluate_reranking(phase32_dir=p32, phase33_dir=p33, output_dir=out)

            # Controlled and AI-E2E kept strictly separate
            self.assertIn("patent_level_controlled", summary)
            self.assertIn("patent_level_ai_e2e", summary)
            self.assertEqual(summary["patent_level_controlled"]["configs"]["bm25"]["baseline"]["overall"]["queries_total"], 2)
            self.assertEqual(summary["patent_level_ai_e2e"]["configs"]["bm25"]["baseline"]["overall"]["queries_total"], 1)

            # Integrity report verifies exact membership & Recall@50 invariance
            integ = json.loads((out / "integrity_report.json").read_text(encoding="utf-8"))
            self.assertTrue(integ["all_checks_passed"])

            # Existing human-confirmed judgment preserved verbatim
            p_qrels = json.loads((out / "patent_level" / "qrels_v3.json").read_text(encoding="utf-8"))
            by_key = {(r["query_id"], r["candidate_id"]): r for r in p_qrels["judgments"]}
            self.assertEqual(by_key[("PQ001", "PAT_3")]["human_review_status"], "confirmed")

            # Deterministic paired bootstrap CI
            c1 = _paired_bootstrap_ci([0.1, -0.05, 0.2, 0.0], n_bootstrap=500, seed=42)
            c2 = _paired_bootstrap_ci([0.1, -0.05, 0.2, 0.0], n_bootstrap=500, seed=42)
            self.assertEqual(c1, c2)

            # Verify required artifacts & SVG charts exist
            for fname in (
                "benchmark_report.md", "benchmark_summary.json",
                "reranking_comparison.csv", "before_after_comparison.csv",
                "query_level_comparison.csv", "category_breakdown.csv",
                "ranking_changes.json", "performance_report.md",
                "truncation_report.md", "depth_sensitivity_report.md",
                "error_analysis.md", "integrity_report.json",
            ):
                self.assertTrue((out / fname).is_file(), f"Missing artifact: {fname}")
            charts = list((out / "charts").glob("*.svg"))
            self.assertGreaterEqual(len(charts), 5)

    def test_qrels_v3_expansion_preserves_confirmed_status(self) -> None:
        _, qrels_v3, _ = _expand_qrels_v3(
            queries=[{"query_id": "PQ001", "normalized_unsur_list": ["pompa"], "technical_domain": "fluid_thermal_propulsion"}],
            base_pool_doc={},
            base_qrels_doc={"judgments": [{"query_id": "PQ001", "candidate_id": "PAT_2", "relevance_grade": 3, "judgment_source": "human_review", "human_review_status": "confirmed"}]},
            reranked_configs={"hybrid_embeddinggemma": [{"query_id": "PQ001", "results": [{"candidate_id": "PAT_2"}, {"candidate_id": "PAT_3", "title": "radar", "all_elements": ["ekran"]}]}]},
            is_patent=True,
        )
        self.assertEqual(qrels_v3["summary"]["preserved_phase33_count"], 1)
        self.assertEqual(qrels_v3["summary"]["added_phase34_count"], 1)
        by_cid = {r["candidate_id"]: r for r in qrels_v3["judgments"]}
        self.assertEqual(by_cid["PAT_2"]["human_review_status"], "confirmed")
        self.assertEqual(by_cid["PAT_3"]["human_review_status"], "pending")


if __name__ == "__main__":
    unittest.main()
