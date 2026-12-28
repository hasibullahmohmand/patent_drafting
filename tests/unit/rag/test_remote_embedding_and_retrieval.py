"""Unit tests for Phase 3.1 remote embedding provider, pgvector search, and HITL boundary."""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence
import unittest
from unittest import mock
from urllib import error as urllib_error

from packages.models.embeddings import (
    DEFAULT_QWEN_PATENT_QUERY_INSTRUCTION,
    DEFAULT_QWEN_QUERY_INSTRUCTION,
    EmbeddingConfig,
    EmbeddingConnectionError,
    EmbeddingModelUnavailableError,
    EmbeddingResponseValidationError,
    EmbeddingTimeoutError,
    RemoteEmbeddingProvider,
    RemoteHttpEmbeddingClient,
    create_embedder,
    load_embedding_config,
    validate_embedding_endpoint_url,
    verify_remote_models_match_registry,
)
from packages.rag.retrieval import (
    SemanticRetrievalService,
    extract_approved_element_names,
    retrieve_for_approved_workflow,
)
from packages.rag.search.semantic import (
    format_element_query_text,
    format_patent_query_text,
    search_similar_elements,
    search_similar_patents,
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


def _make_unit_vec(dims: int, seed: float = 1.0) -> list[float]:
    raw = [seed if i == 0 else (0.1 if i == 1 else 0.0) for i in range(dims)]
    norm = math.sqrt(sum(v * v for v in raw))
    return [v / norm for v in raw]


class TestEmbeddingConfig(unittest.TestCase):
    def test_validate_endpoint_url_accepts_https_and_strips_slash(self) -> None:
        url = validate_embedding_endpoint_url("https://demo-tunnel.trycloudflare.com/")
        self.assertEqual(url, "https://demo-tunnel.trycloudflare.com")

    def test_validate_endpoint_url_rejects_colab_notebook_urls(self) -> None:
        for bad in (
            "https://colab.research.google.com/drive/12345",
            "https://colab.sandbox.google.com/notebooks/empty.ipynb",
            "https://example.com/notebook.ipynb",
        ):
            with self.assertRaises(ValueError):
                validate_embedding_endpoint_url(bad)

    def test_validate_endpoint_url_rejects_invalid_scheme_or_empty(self) -> None:
        for bad in ("", "ftp://example.com", "not-a-url", "https://example.com?x=1"):
            with self.assertRaises(ValueError):
                validate_embedding_endpoint_url(bad)

    def test_load_embedding_config_from_env_and_secret_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "EMBEDDING_PROVIDER=remote_http\n"
                "EMBEDDING_API_BASE_URL=https://unit-test.trycloudflare.com/\n"
                "EMBEDDING_API_KEY=super-secret-token\n"
                "EMBEDDING_TIMEOUT_SECONDS=45\n"
                "EMBEDDING_MAX_RETRIES=3\n"
                "EMBEDDING_DEFAULT_MODEL=patentsberta-fp16\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                cfg = load_embedding_config(env_file=env_path, require_base_url=True)
        self.assertEqual(cfg.provider, "remote_http")
        self.assertEqual(cfg.api_base_url, "https://unit-test.trycloudflare.com")
        self.assertEqual(cfg.api_key, "super-secret-token")
        self.assertNotIn("super-secret-token", repr(cfg))
        self.assertEqual(cfg.timeout_seconds, 45.0)
        self.assertEqual(cfg.max_retries, 3)
        self.assertEqual(cfg.default_model, "patentsberta-fp16")


class TestRemoteEmbeddingProvider(unittest.TestCase):
    def _config(self, *, api_key: str | None = None, max_retries: int = 2) -> EmbeddingConfig:
        return EmbeddingConfig(
            provider="remote_http",
            api_base_url="https://remote-test.trycloudflare.com",
            api_key=api_key,
            timeout_seconds=10.0,
            max_retries=max_retries,
            default_model="qwen3-embedding-0.6b-hf-fp16",
        )

    def test_request_construction_bearer_auth_and_single_format(self) -> None:
        captured: list[tuple[str, dict[str, str], dict[str, Any]]] = []

        def fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
            body = json.loads(req.data.decode("utf-8"))
            captured.append((req.full_url, dict(req.header_items()), body))
            return _FakeHTTPResponse(
                json.dumps(
                    {
                        "object": "list",
                        "model": "qwen3-embedding-0.6b-hf-fp16",
                        "data": [{"index": 0, "embedding": _make_unit_vec(1024)}],
                    }
                )
            )

        provider = RemoteEmbeddingProvider(self._config(api_key="tok-123"))
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            vec = provider.embed_query("Gövde", "qwen3-embedding-0.6b-hf-fp16")

        self.assertEqual(len(vec), 1024)
        url, headers, payload = captured[0]
        self.assertEqual(url, "https://remote-test.trycloudflare.com/v1/embeddings")
        self.assertEqual(headers.get("Authorization"), "Bearer tok-123")
        self.assertEqual(payload["input_type"], "raw")
        self.assertEqual(
            payload["input"][0],
            f"Instruct: {DEFAULT_QWEN_QUERY_INSTRUCTION}\nQuery: Gövde",
        )

    def test_batch_request_for_gemma_applies_doc_and_query_prefixes(self) -> None:
        sent_inputs: list[list[str]] = []

        def fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
            body = json.loads(req.data.decode("utf-8"))
            sent_inputs.append(body["input"])
            return _FakeHTTPResponse(
                json.dumps(
                    {
                        "model": "embeddinggemma-2-hf-fp32",
                        "data": [
                            {"index": 1, "embedding": _make_unit_vec(768, 2.0)},
                            {"index": 0, "embedding": _make_unit_vec(768, 1.0)},
                        ],
                    }
                )
            )

        provider = RemoteEmbeddingProvider(self._config())
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            vecs = provider.embed_documents(
                ["birinci metin", "title: mevcut | text: ikinci"],
                "embeddinggemma-2-hf-fp32",
            )
            q_vecs = provider.embed_queries(
                ["Gövde", "Valf"],
                "embeddinggemma-2-hf-fp32",
            )

        self.assertEqual(len(vecs), 2)
        self.assertEqual(
            sent_inputs[0],
            ["title: none | text: birinci metin", "title: mevcut | text: ikinci"],
        )
        self.assertEqual(
            sent_inputs[1],
            ["task: search result | query: Gövde", "task: search result | query: Valf"],
        )
        # Reordered index=0 must come before index=1.
        self.assertGreater(vecs[1][0], 0.0)
        self.assertAlmostEqual(vecs[0][0], _make_unit_vec(768, 1.0)[0], places=6)
        self.assertEqual(len(q_vecs), 2)

    def test_retries_on_transient_error_then_succeeds(self) -> None:
        calls = {"n": 0}

        def fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib_error.URLError("temporary reset")
            return _FakeHTTPResponse(
                json.dumps(
                    {
                        "model": "patentsberta-fp16",
                        "data": [{"index": 0, "embedding": _make_unit_vec(768)}],
                    }
                )
            )

        provider = RemoteEmbeddingProvider(self._config(max_retries=2))
        with (
            mock.patch("urllib.request.urlopen", side_effect=fake_urlopen),
            mock.patch("time.sleep"),
        ):
            vec = provider.embed_query("Gövde", "patentsberta-fp16")
        self.assertEqual(calls["n"], 2)
        self.assertEqual(len(vec), 768)

    def test_no_retry_on_404_model_unavailable_and_secret_redacted(self) -> None:
        calls = {"n": 0}

        def fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
            calls["n"] += 1
            raise urllib_error.HTTPError(
                req.full_url,
                404,
                "Not Found",
                {},
                io.BytesIO(b'{"detail":"missing secret-xyz"}'),
            )

        client = RemoteHttpEmbeddingClient(self._config(api_key="secret-xyz", max_retries=2))
        with self.assertRaises(EmbeddingModelUnavailableError) as ctx:
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                client.request_embeddings("patentsberta-fp16", ["test"])
        self.assertEqual(calls["n"], 1)
        self.assertNotIn("secret-xyz", str(ctx.exception))
        self.assertIn("[REDACTED]", str(ctx.exception))

    def test_rejects_unavailable_ollama_model_without_fallback(self) -> None:
        provider = RemoteEmbeddingProvider(self._config())
        with self.assertRaises(EmbeddingModelUnavailableError):
            provider.embed_query("Gövde", "qwen3-embedding-0.6b")

    def test_rejects_timeout_and_connection_errors(self) -> None:
        provider = RemoteEmbeddingProvider(self._config(max_retries=0))
        with mock.patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            with self.assertRaises(EmbeddingTimeoutError):
                provider.embed_query("Gövde", "patentsberta-fp16")

        with mock.patch(
            "urllib.request.urlopen",
            side_effect=urllib_error.URLError("connection refused"),
        ):
            with self.assertRaises(EmbeddingConnectionError):
                provider.embed_query("Gövde", "patentsberta-fp16")

    def test_rejects_dimension_mismatch_non_finite_and_model_substitution(self) -> None:
        provider = RemoteEmbeddingProvider(self._config())

        # Wrong dimension
        with mock.patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse(
                json.dumps(
                    {
                        "model": "patentsberta-fp16",
                        "data": [{"index": 0, "embedding": _make_unit_vec(128)}],
                    }
                )
            ),
        ):
            with self.assertRaises(EmbeddingResponseValidationError):
                provider.embed_query("Gövde", "patentsberta-fp16")

        # NaN string / non-finite
        with mock.patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse('{"model":"patentsberta-fp16","data":[{"index":0,"embedding":[NaN,1.0]}]}'),
        ):
            with self.assertRaises(EmbeddingResponseValidationError):
                provider.embed_query("Gövde", "patentsberta-fp16")

        # Silent model substitution
        with mock.patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse(
                json.dumps(
                    {
                        "model": "qwen3-embedding-0.6b-hf-fp16",
                        "data": [{"index": 0, "embedding": _make_unit_vec(768)}],
                    }
                )
            ),
        ):
            with self.assertRaises(EmbeddingResponseValidationError):
                provider.embed_query("Gövde", "patentsberta-fp16")

    def test_create_embedder_factory_and_registry_compatibility_report(self) -> None:
        embedder = create_embedder("patentsberta-fp16", provider="remote_http", config=self._config())
        self.assertEqual(embedder.spec.dimensions, 768)

        report = verify_remote_models_match_registry(
            {
                "loaded_models": {
                    "qwen3-embedding-0.6b-hf-fp16": {
                        "model_id": "Qwen/Qwen3-Embedding-0.6B",
                        "dimensions": 1024,
                        "quantization": "fp16",
                        "db_id": 7,
                    },
                    "patentsberta-fp16": {
                        "model_id": "AI-Growth-Lab/PatentSBERTa",
                        "dimensions": 512,  # mismatch
                        "quantization": "fp16",
                        "db_id": 9,
                    },
                }
            }
        )
        by_key = {row["model_key"]: row for row in report}
        self.assertTrue(by_key["qwen3-embedding-0.6b-hf-fp16"]["compatible"])
        self.assertFalse(by_key["patentsberta-fp16"]["compatible"])
        self.assertFalse(by_key["embeddinggemma-2-hf-fp32"]["available"])


class TestQueryFormattingAndWorkflowBoundary(unittest.TestCase):
    def test_turkish_normalization_and_deterministic_unsur_list_formatting(self) -> None:
        formatted = format_patent_query_text(
            ["  Gövde ", "İkinci kapak", "gövde", "BAĞLANTI   ELEMANI", "bağlantı elemanı"],
            representation_name="all_elements",
        )
        self.assertEqual(formatted, "Unsurlar: Gövde, İkinci kapak, BAĞLANTI ELEMANI")

        with_title = format_patent_query_text(
            ["Gövde", "Valf"],
            representation_name="title_all_elements",
            title="  Basınç   Sistemi ",
        )
        self.assertEqual(with_title, "Başlık: Basınç Sistemi\nUnsurlar: Gövde, Valf")

    def test_element_query_formatting_refuses_combined_definition_rep(self) -> None:
        self.assertEqual(
            format_element_query_text("  Bağlantı   elemanı "),
            "Unsur İsmi: Bağlantı elemanı",
        )
        with self.assertRaises(ValueError):
            format_element_query_text("Bağlantı elemanı", representation_name="name_definition")

    def test_hitl_workflow_boundary_allows_only_approved_elements(self) -> None:
        for status in ("pending", "revise_requested", "cancelled", None):
            with self.assertRaises(ValueError):
                extract_approved_element_names(
                    {
                        "review_status": status,
                        "approved_elements": [{"name": "Gövde"}],
                    }
                )

        names = extract_approved_element_names(
            {
                "review_status": "approved",
                "approved_elements": [{"name": "Gövde"}, {"name": "gövde"}, {"name": "Tutucu"}],
            }
        )
        self.assertEqual(names, ["Gövde", "Tutucu"])

        class _FakeProvider:
            def embed_query(self, text: str, model_id: str, *, instruction: str | None = None) -> list[float]:
                self.last = (text, model_id, instruction)
                return _make_unit_vec(1024)

        provider = _FakeProvider()
        svc = SemanticRetrievalService(
            provider=provider,  # type: ignore[arg-type]
            config=EmbeddingConfig(
                provider="remote_http",
                api_base_url="https://fake.trycloudflare.com",
                default_model="qwen3-embedding-0.6b-hf-fp16",
            ),
        )
        fake_conn = mock.MagicMock()
        with (
            mock.patch("packages.rag.retrieval.get_connection") as mock_get_conn,
            mock.patch("packages.rag.retrieval.search_similar_patents", return_value=[]) as mock_search,
        ):
            mock_get_conn.return_value.__enter__.return_value = fake_conn
            resp = retrieve_for_approved_workflow(
                {
                    "review_status": "approved",
                    "approved_elements": [{"name": "Gövde"}, {"name": "Tutucu"}],
                },
                svc,
                top_k=5,
            )
        self.assertEqual(provider.last[2], DEFAULT_QWEN_PATENT_QUERY_INSTRUCTION)
        self.assertEqual(resp.input_elements, ("Gövde", "Tutucu"))
        mock_search.assert_called_once()


class _RecordingCursor:
    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.queries: list[tuple[str, tuple[Any, ...]]] = []
        self._rows: list[tuple[Any, ...]] = []

    def execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        self.queries.append((sql, tuple(params)))
        s = " ".join(sql.split())
        if "FROM embedding_models" in s:
            self._rows = [(9, 768)]
        elif "FROM embedding_representations" in s:
            self._rows = [(28, "patent")] if self.mode == "patent" else [(1, "definition")]
        elif "FROM patent_embeddings pe" in s:
            self._rows = [
                (10, "P0010", "P0010.xlsx", "Başlık", ["Gövde"], "original_column_g", "Unsurlar: Gövde", 0.1, 0.9),
            ]
        elif "FROM element_definitions WHERE element_id = ANY" in s:
            self._rows = [
                (100, 501, "Birinci tanım", "3", [12], [{"row": 12}]),
                (100, 502, "İkinci tanım", "4", [13], [{"row": 13}]),
            ]
        elif "WITH ranked AS" in s or "FROM definition_embeddings de" in s:
            if self.mode == "element_dedup":
                self._rows = [
                    (100, "bağlantı elemanı", "12", 10, "P0010", "P0010.xlsx", "Başlık", 501, "Unsur İsmi: bağlantı elemanı", 0.05, 0.95),
                ]
            else:
                self._rows = [
                    (100, "bağlantı elemanı", "12", 10, "P0010", "P0010.xlsx", "Başlık", 501, "Unsur İsmi: bağlantı elemanı", 0.05, 0.95, "Tanım", "3", [12], [{"row": 12}]),
                ]
        else:
            self._rows = []

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


class TestParameterizedSearchSQL(unittest.TestCase):
    def test_patent_search_with_include_and_exclude_filters_is_parameterized(self) -> None:
        cur = _RecordingCursor("patent")
        results = search_similar_patents(
            cur,
            model_key="patentsberta-fp16",
            representation_name="all_elements",
            query_vector=_make_unit_vec(768),
            top_k=5,
            patent_ids=[10, 11],
            exclude_patent_ids=[12],
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].model_id, 9)
        self.assertEqual(results[0].representation_id, 28)
        sql, params = cur.queries[-1]
        self.assertIn("p.id = ANY(%s)", sql)
        self.assertIn("NOT (p.id = ANY(%s))", sql)
        self.assertIn([10, 11], params)
        self.assertIn([12], params)

    def test_element_search_deduplicates_and_attaches_definitions(self) -> None:
        cur = _RecordingCursor("element_dedup")
        results = search_similar_elements(
            cur,
            model_key="patentsberta-fp16",
            representation_name="name_only",
            query_vector=_make_unit_vec(768),
            top_k=3,
            patent_ids=[10],
            deduplicate_by_element=True,
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].element_id, 100)
        self.assertEqual(len(results[0].definitions), 2)
        search_sql, search_params = cur.queries[-2]
        self.assertIn("DISTINCT ON (pe.id)", search_sql)
        self.assertIn("p.id = ANY(%s)", search_sql)
        self.assertIn([10], search_params)
