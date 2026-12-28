"""Mocked unit tests for Phase 3.4 reranker provider, validation, cache, and reranking."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from urllib import error as urllib_error

from notebooks import colab_reranker_server
from packages.models.rerankers import (
    RerankerConfig,
    RerankerModelUnavailableError,
    RerankerResponseValidationError,
    RerankerServiceError,
    RemoteRerankerProvider,
    load_reranker_config,
    validate_reranker_endpoint_url,
    validate_scores,
)
from packages.rag.search.reranking import (
    CrossEncoderRerankingService,
    RerankerScoreCache,
    compute_reranker_cache_key,
    rerank_candidates_with_scores,
    rerank_prefix_with_scores,
)


class _FakeHTTPResponse:
    def __init__(self, body: str) -> None:
        self._body = body.encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestRerankerConfigAndClient(unittest.TestCase):
    def test_colab_server_pydantic_models_resolve_at_module_scope(self) -> None:
        req = colab_reranker_server.RerankRequest(
            model="BAAI/bge-reranker-v2-m3",
            query="Basınç tahliye valfi",
            documents=[colab_reranker_server.DocItem(id="c1", text="Yüksek basınç emniyet valfi")],
            max_length=1024,
            normalize=False,
        )
        self.assertEqual(req.documents[0].id, "c1")
        self.assertEqual(req.max_length, 1024)
        self.assertFalse(req.normalize)

    def test_url_validation_and_secret_redaction(self) -> None:
        self.assertEqual(
            validate_reranker_endpoint_url("https://rerank-demo.trycloudflare.com/"),
            "https://rerank-demo.trycloudflare.com",
        )
        for bad in ("", "ftp://x.com", "https://colab.research.google.com/drive/abc", "https://x.com?a=1"):
            with self.assertRaises(ValueError):
                validate_reranker_endpoint_url(bad)

        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / ".env"
            env.write_text(
                "RERANKER_ENABLED=true\n"
                "RERANKER_API_BASE_URL=https://rerank-demo.trycloudflare.com\n"
                "RERANKER_API_KEY=secret-tok-999\n"
                "RERANKER_BATCH_SIZE=8\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                cfg = load_reranker_config(env_file=env, require_base_url=True)
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.batch_size, 8)
        self.assertNotIn("secret-tok-999", repr(cfg))
        self.assertTrue(cfg.to_safe_dict()["api_key_configured"])

    def test_optional_auth_header_and_401_handling(self) -> None:
        seen_headers: list[dict[str, str]] = []

        def fake_urlopen(req, timeout=0):
            seen_headers.append(dict(req.header_items()))
            return _FakeHTTPResponse(json.dumps({
                "status": "ok", "device": "cuda", "gpu": "NVIDIA L4",
                "model": "BAAI/bge-reranker-v2-m3", "precision": "fp16",
                "max_length": 1024, "loaded": True, "auth_required": False,
            }))

        cfg_no_auth = RerankerConfig(api_base_url="https://rerank-demo.trycloudflare.com", api_key=None)
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            h = RemoteRerankerProvider(cfg_no_auth).health_check()
        self.assertFalse(h.auth_required)
        self.assertNotIn("Authorization", seen_headers[0])

        cfg_auth = RerankerConfig(api_base_url="https://rerank-demo.trycloudflare.com", api_key="tok-123", max_retries=0)
        with mock.patch("urllib.request.urlopen", side_effect=urllib_error.HTTPError("u", 401, "Unauthorized", {}, None)):
            with self.assertRaises(RerankerServiceError):
                RemoteRerankerProvider(cfg_auth).rerank_documents("q", [("C1", "t")])

    def test_score_validation_rejects_bad_values(self) -> None:
        self.assertEqual(validate_scores([1.2, -0.5, 0], expected_count=3), [1.2, -0.5, 0.0])
        with self.assertRaises(RerankerResponseValidationError):
            validate_scores([1.0], expected_count=2)
        with self.assertRaises(RerankerResponseValidationError):
            validate_scores([float("nan")], expected_count=1)
        with self.assertRaises(RerankerResponseValidationError):
            validate_scores([True], expected_count=1)

    def test_remote_request_batching_order_tokenizer_telemetry_and_backward_compat(self) -> None:
        captured: list[tuple[dict[str, str], dict]] = []

        def fake_urlopen(req, timeout=0):
            body = json.loads(req.data.decode("utf-8"))
            captured.append((dict(req.header_items()), body))
            # Return reversed order to verify ID mapping + tokenizer-derived telemetry
            return _FakeHTTPResponse(json.dumps({
                "model": "BAAI/bge-reranker-v2-m3",
                "model_revision": "rev123",
                "precision": "fp16",
                "max_length": 1024,
                "normalized": False,
                "inference_seconds": 0.045,
                "gpu_memory_allocated_mb": 3950.5,
                "truncation_stats": {"telemetry_source": "tokenizer"},
                "results": [
                    {
                        "id": d["id"], "score": float(10 - i),
                        "token_length": 32, "query_token_length": 8,
                        "candidate_token_length": 20, "untruncated_token_length": 32,
                        "truncated": False, "query_truncated": False, "candidate_truncated": False,
                    }
                    for i, d in reversed(list(enumerate(body["documents"])))
                ],
            }))

        cfg = RerankerConfig(
            api_base_url="https://rerank-demo.trycloudflare.com",
            api_key="rk-secret",
            batch_size=2,
            max_retries=1,
        )
        prov = RemoteRerankerProvider(cfg)
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = prov.rerank_documents("pompa", [("C1", "yağ pompası"), ("C2", "ekran"), ("C3", "valf")])

        self.assertEqual(len(captured), 2)
        self.assertEqual(captured[0][0].get("Authorization"), "Bearer rk-secret")
        self.assertEqual([r.candidate_id for r in res.results], ["C1", "C2", "C3"])
        self.assertEqual([r.score for r in res.results], [10.0, 9.0, 10.0])
        self.assertEqual(res.model_revision, "rev123")
        self.assertEqual(res.results[0].query_token_length, 8)
        self.assertEqual(res.results[0].telemetry_source, "tokenizer")
        self.assertAlmostEqual(res.server_inference_seconds or 0.0, 0.09, places=4)
        self.assertEqual(res.gpu_memory_allocated_mb, 3950.5)

        # Backward compatibility: older payload omitting optional fields still parses cleanly
        with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(json.dumps({
            "model": "BAAI/bge-reranker-v2-m3",
            "results": [{"id": "C1", "score": 2.5}],
        }))):
            legacy_res = prov.rerank_documents("pompa", [("C1", "yağ pompası")])
        self.assertEqual(legacy_res.results[0].score, 2.5)
        self.assertIsNone(legacy_res.results[0].query_token_length)
        self.assertIsNone(legacy_res.server_inference_seconds)

    def test_rejects_model_substitution_missing_ids_and_http_404(self) -> None:
        cfg = RerankerConfig(api_base_url="https://rerank-demo.trycloudflare.com", max_retries=0)
        prov = RemoteRerankerProvider(cfg)

        with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(json.dumps({
            "model": "other-reranker", "results": [{"id": "C1", "score": 1.0}]
        }))):
            with self.assertRaises(RerankerResponseValidationError):
                prov.rerank_documents("q", [("C1", "t")])

        with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(json.dumps({
            "model": "BAAI/bge-reranker-v2-m3", "results": [{"id": "WRONG", "score": 1.0}]
        }))):
            with self.assertRaises(RerankerResponseValidationError):
                prov.rerank_documents("q", [("C1", "t")])

        with mock.patch("urllib.request.urlopen", side_effect=urllib_error.HTTPError("u", 404, "Not Found", {}, None)):
            with self.assertRaises(RerankerModelUnavailableError):
                prov.rerank_documents("q", [("C1", "t")])


class TestRerankingServiceAndCache(unittest.TestCase):
    def test_candidate_set_preservation_and_deterministic_tie_break(self) -> None:
        cands = [
            {"candidate_id": "PAT_1", "rank": 1, "cosine_similarity": 0.9, "provenance": "both"},
            {"candidate_id": "PAT_2", "rank": 2, "bm25_score": 5.0, "provenance": "bm25_only"},
            {"candidate_id": "PAT_3", "rank": 3, "rrf_score": 0.015, "provenance": "semantic_only"},
        ]
        scores = {"PAT_1": 1.0, "PAT_2": 3.5, "PAT_3": 3.5}
        ranked = rerank_candidates_with_scores(cands, scores)
        self.assertEqual([r.candidate_id for r in ranked], ["PAT_2", "PAT_3", "PAT_1"])
        self.assertEqual(ranked[0].original_rank, 2)
        self.assertEqual(ranked[0].reranked_rank, 1)
        self.assertEqual(ranked[0].retrieval_provenance, "bm25_only")

        with self.assertRaises(ValueError):
            rerank_candidates_with_scores(cands, {"PAT_1": 1.0})

    def test_rerank_prefix_preserves_tail_order_and_membership(self) -> None:
        cands = [{"candidate_id": f"C{i}", "rank": i} for i in range(1, 6)]
        scores = {"C1": 0.1, "C2": 5.0, "C3": 2.0, "C4": 99.0, "C5": 100.0}
        out_3 = rerank_prefix_with_scores(cands, scores, rerank_depth=3)
        self.assertEqual(out_3, ["C2", "C3", "C1", "C4", "C5"])
        self.assertEqual(set(out_3), {f"C{i}" for i in range(1, 6)})

        out_5 = rerank_prefix_with_scores(cands, scores, rerank_depth=5)
        self.assertEqual(out_5, ["C5", "C4", "C2", "C3", "C1"])

    def test_cache_invalidation_and_url_independence(self) -> None:
        base_kwargs = dict(
            reranker_model_id="BAAI/bge-reranker-v2-m3",
            model_revision="rev1",
            numerical_precision="fp16",
            inference_configuration="primary",
            max_sequence_length=1024,
            score_normalization=False,
            query_text="pompa",
            candidate_text="yağ pompası",
        )
        k_base = compute_reranker_cache_key(**base_kwargs)
        # Same key regardless of endpoint URL (URL is not even part of cache key)
        self.assertEqual(k_base, compute_reranker_cache_key(**base_kwargs))
        # Different revision / precision / max_length / normalize MUST produce distinct keys
        for field_name, alt_val in (
            ("model_revision", "rev2"),
            ("numerical_precision", "fp32"),
            ("max_sequence_length", 512),
            ("score_normalization", True),
        ):
            altered = dict(base_kwargs, **{field_name: alt_val})
            self.assertNotEqual(k_base, compute_reranker_cache_key(**altered))

        with tempfile.TemporaryDirectory() as tmp:
            cache = RerankerScoreCache(Path(tmp) / "cache.json")
            prov = mock.MagicMock()
            prov.rerank_documents.return_value = mock.MagicMock(
                latency_seconds=0.1, model_revision="rev1", precision="fp16",
                server_inference_seconds=0.05, gpu_memory_allocated_mb=3900.0,
                results=(mock.MagicMock(
                    candidate_id="PAT_2", score=4.2, token_length=20,
                    truncated=False, query_truncated=False, candidate_truncated=False,
                    query_token_length=5, candidate_token_length=11,
                    untruncated_token_length=20, telemetry_source="tokenizer",
                ),),
            )
            svc = CrossEncoderRerankingService(
                prov, model_id="BAAI/bge-reranker-v2-m3", max_length=1024,
                normalize=False, model_revision="rev1", precision="fp16", cache=cache,
            )
            _, t1 = svc.rerank("pompa", [{"candidate_id": "PAT_2", "rank": 1}], {"PAT_2": "yağ pompası"})
            self.assertEqual(t1["scored_pairs"], 1)
            self.assertEqual(prov.rerank_documents.call_count, 1)

            _, t2 = svc.rerank("pompa", [{"candidate_id": "PAT_2", "rank": 5, "provenance": "bm25_only"}], {"PAT_2": "yağ pompası"})
            self.assertEqual(t2["cache_hits"], 1)
            self.assertEqual(t2["scored_pairs"], 0)
            self.assertEqual(prov.rerank_documents.call_count, 1)

    def test_intra_query_duplicate_text_deduplication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = RerankerScoreCache(Path(tmp) / "cache.json")
            prov = mock.MagicMock()
            prov.rerank_documents.return_value = mock.MagicMock(
                latency_seconds=0.05, model_revision="rev1", precision="fp16",
                server_inference_seconds=None, gpu_memory_allocated_mb=None,
                results=(mock.MagicMock(
                    candidate_id="ELEM_1", score=3.25, token_length=12,
                    truncated=False, query_truncated=False, candidate_truncated=False,
                    query_token_length=None, candidate_token_length=None,
                    untruncated_token_length=None, telemetry_source=None,
                ),),
            )
            svc = CrossEncoderRerankingService(
                prov, model_id="BAAI/bge-reranker-v2-m3", max_length=1024,
                normalize=False, model_revision="rev1", precision="fp16", cache=cache,
            )
            cands = [
                {"candidate_id": "ELEM_1", "rank": 1, "provenance": "both"},
                {"candidate_id": "ELEM_2", "rank": 2, "provenance": "semantic_only"},
            ]
            texts = {"ELEM_1": "bağlantı elemanı", "ELEM_2": "bağlantı elemanı"}
            ranked, tel = svc.rerank("bağlantı elemanı", cands, texts)
            # Only 1 unique text pair should be sent over the wire
            sent_docs = prov.rerank_documents.call_args[0][1]
            self.assertEqual(len(sent_docs), 1)
            self.assertEqual(tel["scored_pairs"], 1)
            self.assertEqual(tel["cache_hits"], 1)
            self.assertEqual([r.candidate_id for r in ranked], ["ELEM_1", "ELEM_2"])
            self.assertEqual(ranked[0].reranker_score, ranked[1].reranker_score)


if __name__ == "__main__":
    unittest.main()
