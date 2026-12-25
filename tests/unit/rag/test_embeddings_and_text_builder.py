"""Unit tests for embedding models, text builder, repositories, and generator pipeline."""

from __future__ import annotations

import gzip
import io
import json
import math
from pathlib import Path
import struct
import tempfile
from typing import Any, Sequence
import unittest
from unittest.mock import patch
from urllib import error as urllib_error
import zipfile

from packages.models.embeddings import (
    DEFAULT_COMPARISON_MODEL_KEYS,
    MODEL_REGISTRY,
    BaseEmbedder,
    EmbeddingGemmaOllamaEmbedder,
    EmbeddingModelSpec,
    OllamaEmbedder,
    PatentSBERTaEmbedder,
    Qwen3OllamaEmbedder,
    create_embedder,
    get_model_spec,
    list_model_specs,
)
from packages.rag.database.repositories import SCHEMA_TABLES, format_pgvector
from packages.rag.ingestion.embedding_generator import (
    export_texts_for_embedding,
    import_embeddings_from_file,
    run_embedding_generation,
)
from packages.rag.ingestion.text_builder import (
    REPRESENTATION_REGISTRY,
    DefinitionRecord,
    get_representation_spec,
    list_representation_specs,
    render_representation,
)


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _FakeEmbedder(BaseEmbedder):
    """Deterministic unit-test embedder tracking formatted inputs."""

    def __init__(self, spec: EmbeddingModelSpec) -> None:
        super().__init__(spec)
        self.calls: list[list[str]] = []

    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        batch = list(texts)
        self.calls.append(batch)
        vectors: list[list[float]] = []
        for idx, text in enumerate(batch):
            base = [0.0] * self.spec.dimensions
            base[0] = float(len(text) + idx + 1)
            base[1] = 2.0
            vectors.append(base)
        return vectors


class _FakeEmbeddingCursor:
    """In-memory fake psycopg cursor supporting İP2 registry and embedding queries."""

    def __init__(self, records: Sequence[DefinitionRecord]) -> None:
        self.records = list(records)
        self.models: dict[tuple[str, str, str, int, str], tuple[int, str]] = {}
        self.representations: dict[tuple[str, int], tuple[int, str, str, str]] = {}
        self.embeddings: dict[tuple[int, int, int], tuple[str, str]] = {}
        self._next_ids = {"models": 1, "reps": 1}
        self._rows: list[tuple[Any, ...]] = []

    def __enter__(self) -> "_FakeEmbeddingCursor":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        normalized = " ".join(sql.split())
        self._rows = []

        if normalized.startswith("INSERT INTO embedding_models"):
            name, version, quant, dims, runtime, desc = params
            key = (str(name), str(version), str(quant), int(dims), str(runtime))
            if key not in self.models:
                mid = self._next_ids["models"]
                self._next_ids["models"] += 1
            else:
                mid = self.models[key][0]
            self.models[key] = (mid, str(desc))
            self._rows = [(mid,)]
            return

        if normalized.startswith("SELECT id, scope, template FROM embedding_representations"):
            name, version = params
            key = (str(name), int(version))
            if key in self.representations:
                rid, scope, _desc, template = self.representations[key]
                self._rows = [(rid, scope, template)]
            return

        if normalized.startswith("INSERT INTO embedding_representations"):
            if len(params) == 5:
                name, version, scope, desc, template = params
            else:
                name, version, desc, template = params
                scope = "definition"
            key = (str(name), int(version))
            if key not in self.representations:
                rid = self._next_ids["reps"]
                self._next_ids["reps"] += 1
            else:
                rid = self.representations[key][0]
            self.representations[key] = (rid, str(scope), str(desc), str(template))
            self._rows = [(rid,)]
            return

        if "FROM embedding_models WHERE name =" in normalized:
            name, version, quant, dims, runtime = params
            key = (str(name), str(version), str(quant), int(dims), str(runtime))
            if key in self.models:
                self._rows = [(self.models[key][0],)]
            return

        if "FROM embedding_representations WHERE name =" in normalized:
            name, version = params
            key = (str(name), int(version))
            if key in self.representations:
                self._rows = [(self.representations[key][0],)]
            return

        if normalized == "SELECT COUNT(*) FROM element_definitions;":
            self._rows = [(len(self.records),)]
            return

        if normalized.startswith("SELECT COUNT(*) FROM definition_embeddings WHERE"):
            model_id, rep_id = int(params[0]), int(params[1])
            cnt = sum(
                1
                for (_, mid, rid) in self.embeddings
                if mid == model_id and rid == rep_id
            )
            self._rows = [(cnt,)]
            return

        if "FROM element_definitions ed JOIN patent_elements pe" in normalized:
            idx = 0
            only_missing = "LEFT JOIN definition_embeddings de" in normalized
            model_id = rep_id = None
            if only_missing:
                model_id = int(params[idx])
                rep_id = int(params[idx + 1])
                idx += 2
            limit = int(params[idx]) if "LIMIT %s" in normalized else None

            selected = sorted(self.records, key=lambda r: r.definition_id)
            if only_missing:
                assert model_id is not None and rep_id is not None
                selected = [
                    r
                    for r in selected
                    if (r.definition_id, model_id, rep_id) not in self.embeddings
                ]
            if limit is not None:
                selected = selected[:limit]

            self._rows = [
                (
                    r.definition_id,
                    r.element_id,
                    r.patent_id,
                    r.patent_code,
                    r.file_name,
                    r.reference_number,
                    r.element_name,
                    r.element_name_norm,
                    r.definition,
                    r.title,
                    list(r.all_elements),
                )
                for r in selected
            ]
            return

        for tbl in SCHEMA_TABLES:
            if normalized == f"SELECT COUNT(*) FROM {tbl};":
                count_map = {
                    "patents": len({r.patent_id for r in self.records}),
                    "patent_elements": len({r.element_id for r in self.records}),
                    "element_definitions": len(self.records),
                    "element_synonyms": 0,
                    "embedding_models": len(self.models),
                    "embedding_representations": len(self.representations),
                    "definition_embeddings": len(self.embeddings),
                    "patent_embeddings": 0,
                }
                self._rows = [(count_map[tbl],)]
                return

        raise AssertionError(f"Unexpected SQL in execute: {sql}")

    def executemany(
        self,
        sql: str,
        params_seq: Sequence[tuple[Any, ...]],
    ) -> None:
        normalized = " ".join(sql.split())
        if normalized.startswith("INSERT INTO definition_embeddings"):
            for def_id, model_id, rep_id, text, vec_literal in params_seq:
                key = (int(def_id), int(model_id), int(rep_id))
                self.embeddings[key] = (str(text), str(vec_literal))
            return
        raise AssertionError(f"Unexpected SQL in executemany: {sql}")

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


class _FakeTransaction:
    def __enter__(self) -> "_FakeTransaction":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _FakeConnection:
    def __init__(self, cursor: _FakeEmbeddingCursor) -> None:
        self._cursor = cursor

    def __enter__(self) -> "_FakeConnection":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def transaction(self) -> _FakeTransaction:
        return _FakeTransaction()

    def cursor(self) -> _FakeEmbeddingCursor:
        return self._cursor


def _sample_record(
    *,
    definition_id: int = 1,
    title: str | None = "İnsansız Hava Aracı İniş Takımı",
    element_name: str = "gövde",
    definition: str = "Isıl işlem görmüş {alaşım} gövde (10)",
    all_elements: tuple[str, ...] = ("gövde", "kanatçık", "iniş takımı"),
) -> DefinitionRecord:
    return DefinitionRecord(
        definition_id=definition_id,
        element_id=definition_id * 10,
        patent_id=100,
        patent_code="P0022",
        file_name="P0022_IHA.xlsx",
        reference_number="10",
        element_name=element_name,
        element_name_norm="gövde",
        definition=definition,
        title=title,
        all_elements=all_elements,
    )


class TestTextBuilder(unittest.TestCase):
    def test_all_five_representations_render_cleanly_with_turkish_and_braces(self) -> None:
        record = _sample_record()
        self.assertEqual(len(REPRESENTATION_REGISTRY), 5)
        self.assertEqual(len(list_representation_specs()), 5)

        self.assertEqual(
            render_representation(record, "name_only"),
            "Unsur İsmi: gövde",
        )
        self.assertEqual(
            render_representation(record, "name_definition"),
            "Unsur İsmi: gövde\nTanım: Isıl işlem görmüş {alaşım} gövde (10)",
        )
        self.assertEqual(
            render_representation(record, "name_definition_title"),
            (
                "Tarifname Başlığı: İnsansız Hava Aracı İniş Takımı\n"
                "Unsur İsmi: gövde\n"
                "Tanım: Isıl işlem görmüş {alaşım} gövde (10)"
            ),
        )
        self.assertEqual(
            render_representation(record, "name_definition_elements"),
            (
                "Unsur İsmi: gövde\n"
                "Tanım: Isıl işlem görmüş {alaşım} gövde (10)\n"
                "Tarifnamede Geçen Tüm Unsurlar: gövde, kanatçık, iniş takımı"
            ),
        )
        self.assertEqual(
            render_representation(record, "full_context"),
            (
                "Tarifname Başlığı: İnsansız Hava Aracı İniş Takımı\n"
                "Unsur İsmi: gövde\n"
                "Tanım: Isıl işlem görmüş {alaşım} gövde (10)\n"
                "Tarifnamede Geçen Tüm Unsurlar: gövde, kanatçık, iniş takımı"
            ),
        )

    def test_omits_empty_optional_lines_and_rejects_empty_required_fields(self) -> None:
        record = _sample_record(title="   ", all_elements=())
        self.assertEqual(
            render_representation(record, "full_context"),
            "Unsur İsmi: gövde\nTanım: Isıl işlem görmüş {alaşım} gövde (10)",
        )

        with self.assertRaises(ValueError):
            render_representation(_sample_record(element_name="   "), "name_only")

        with self.assertRaises(ValueError):
            render_representation(_sample_record(definition="  "), "name_definition")

        with self.assertRaises(KeyError):
            get_representation_spec("unknown_rep")


class TestModelRegistryAndEmbedders(unittest.TestCase):
    def test_registry_and_factory_cover_comparison_and_hf_models(self) -> None:
        self.assertEqual(
            DEFAULT_COMPARISON_MODEL_KEYS,
            ("qwen3-embedding-0.6b", "embeddinggemma-2", "patentsberta"),
        )
        self.assertEqual(len(list_model_specs(comparison_only=True)), 3)
        self.assertEqual(len(MODEL_REGISTRY), 8)

        qwen_fp16 = create_embedder("qwen3-embedding-0.6b-hf-fp16")
        self.assertEqual(qwen_fp16.spec.quantization, "fp16")
        self.assertEqual(qwen_fp16.spec.dimensions, 1024)

        gemma_fp32 = create_embedder("embeddinggemma-2-hf-fp32")
        self.assertEqual(gemma_fp32.spec.quantization, "fp32")
        self.assertEqual(gemma_fp32.spec.dimensions, 768)
        self.assertEqual(
            gemma_fp32.config_kwargs,
            {"vision_config": None, "audio_config": None},
        )

        qwen = create_embedder("qwen3-embedding-0.6b")
        self.assertIsInstance(qwen, Qwen3OllamaEmbedder)
        self.assertEqual(qwen.spec.dimensions, 1024)
        self.assertEqual(qwen.format_document("Unsur İsmi: gövde"), "Unsur İsmi: gövde")
        self.assertTrue(qwen.format_query("gövde").startswith("Instruct: "))
        self.assertIn("\nQuery: gövde", qwen.format_query("gövde"))

        gemma = create_embedder("embeddinggemma-2")
        self.assertIsInstance(gemma, EmbeddingGemmaOllamaEmbedder)
        self.assertEqual(gemma.spec.dimensions, 768)
        self.assertEqual(gemma.format_document("abc"), "title: none | text: abc")
        self.assertEqual(gemma.format_query("abc"), "task: search result | query: abc")

        sberta = create_embedder("patentsberta")
        self.assertIsInstance(sberta, PatentSBERTaEmbedder)
        self.assertEqual(sberta.spec.dimensions, 768)
        self.assertEqual(sberta.format_document("abc"), "abc")
        self.assertEqual(sberta.format_query("abc"), "abc")

        with self.assertRaises(KeyError):
            get_model_spec("nonexistent-model")

    def test_ollama_embedder_batches_normalizes_and_validates(self) -> None:
        spec = EmbeddingModelSpec(
            key="test-ollama",
            name="Test",
            version="test:1",
            quantization="q8_0",
            dimensions=3,
            runtime="ollama",
            description="test",
            model_id="test:1",
            max_tokens=512,
            normalize=True,
            default_batch_size=2,
        )
        embedder = Qwen3OllamaEmbedder(spec, base_url="http://127.0.0.1:11434/")
        captured_payloads: list[dict[str, Any]] = []

        def fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
            del timeout
            payload = json.loads(req.data.decode("utf-8"))
            captured_payloads.append(payload)
            return _FakeHTTPResponse(
                {"embeddings": [[3.0, 4.0, 0.0] for _ in payload["input"]]}
            )

        with patch("packages.models.embeddings.base.urllib_request.urlopen", side_effect=fake_urlopen):
            vecs = embedder.embed_documents(["a", "b", "c"], batch_size=2)

        self.assertEqual(len(captured_payloads), 2)
        self.assertEqual(captured_payloads[0]["input"], ["a", "b"])
        self.assertEqual(captured_payloads[1]["input"], ["c"])
        self.assertEqual(len(vecs), 3)
        self.assertAlmostEqual(vecs[0][0], 0.6, places=6)
        self.assertAlmostEqual(vecs[0][1], 0.8, places=6)
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in vecs[0])), 1.0, places=6)

        # Wrong dimensions must raise ValueError
        def wrong_dim_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
            del req, timeout
            return _FakeHTTPResponse({"embeddings": [[1.0, 2.0]]})

        with patch("packages.models.embeddings.base.urllib_request.urlopen", side_effect=wrong_dim_urlopen):
            with self.assertRaises(ValueError):
                embedder.embed_documents(["a"], batch_size=1)

        # NaN values must raise ValueError
        def nan_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
            del req, timeout
            return _FakeHTTPResponse({"embeddings": [[1.0, float("nan"), 0.0]]})

        with patch("packages.models.embeddings.base.urllib_request.urlopen", side_effect=nan_urlopen):
            with self.assertRaises(ValueError):
                embedder.embed_documents(["a"], batch_size=1)

        # HTTP error must surface actionable RuntimeError
        def http_err_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
            del req, timeout
            raise urllib_error.HTTPError(
                url="http://127.0.0.1:11434/api/embed",
                code=404,
                msg="Not Found",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error":"model not found"}'),
            )

        with patch("packages.models.embeddings.base.urllib_request.urlopen", side_effect=http_err_urlopen):
            with self.assertRaises(RuntimeError) as ctx:
                embedder.embed_documents(["a"], batch_size=1)
            self.assertIn("ollama pull test:1", str(ctx.exception))


class TestPgvectorAndGeneratorPipeline(unittest.TestCase):
    def test_format_pgvector(self) -> None:
        self.assertEqual(format_pgvector([1, -0.5, 0.25]), "[1.0,-0.5,0.25]")
        with self.assertRaises(ValueError):
            format_pgvector([])
        with self.assertRaises(ValueError):
            format_pgvector([0.1, float("inf")])

    def test_embedding_generation_resumable_and_idempotent(self) -> None:
        records = [
            _sample_record(definition_id=1, element_name="gövde", definition="Bir gövde (10)"),
            _sample_record(definition_id=2, element_name="kanat", definition="Bir kanat (20)"),
            _sample_record(definition_id=3, element_name="plaka", definition="Bir plaka (30)"),
        ]
        cur = _FakeEmbeddingCursor(records)
        spec = get_model_spec("qwen3-embedding-0.6b")
        fake_embedder = _FakeEmbedder(spec)

        with patch(
            "packages.rag.ingestion.embedding_generator.get_connection",
            return_value=_FakeConnection(cur),
        ):
            # Dry run must not populate registries or embeddings or invoke embedder
            dry = run_embedding_generation(
                model_key="qwen3-embedding-0.6b",
                representation_names=("name_definition", "full_context"),
                dry_run=True,
                embedder=fake_embedder,
                show_progress=False,
            )
            self.assertTrue(dry.dry_run)
            self.assertEqual(len(fake_embedder.calls), 0)
            self.assertEqual(len(cur.embeddings), 0)
            self.assertEqual([r.embedded_count for r in dry.representations], [3, 3])

            # First full run with sync_catalog=True
            first = run_embedding_generation(
                model_key="qwen3-embedding-0.6b",
                representation_names=("name_definition", "full_context"),
                batch_size=2,
                sync_catalog=True,
                embedder=fake_embedder,
                show_progress=False,
            )
            self.assertFalse(first.dry_run)
            assert first.db_counts is not None
            self.assertEqual(first.db_counts["embedding_models"], 3)
            self.assertEqual(first.db_counts["embedding_representations"], 5)
            self.assertEqual(first.db_counts["definition_embeddings"], 6)
            self.assertEqual([r.embedded_count for r in first.representations], [3, 3])
            self.assertEqual([r.skipped_existing for r in first.representations], [0, 0])

            # Verify stored text for name_definition
            model_id = first.model_id
            rep_nd_id = first.representations[0].representation_id
            stored_text, stored_vec = cur.embeddings[(1, model_id, rep_nd_id)]
            self.assertEqual(stored_text, "Unsur İsmi: gövde\nTanım: Bir gövde (10)")
            self.assertTrue(stored_vec.startswith("[") and stored_vec.endswith("]"))

            # Re-run with overwrite=False must skip everything
            calls_before = len(fake_embedder.calls)
            resumed = run_embedding_generation(
                model_key="qwen3-embedding-0.6b",
                representation_names=("name_definition", "full_context"),
                batch_size=2,
                overwrite=False,
                embedder=fake_embedder,
                show_progress=False,
            )
            self.assertEqual(len(fake_embedder.calls), calls_before)
            self.assertEqual([r.embedded_count for r in resumed.representations], [0, 0])
            self.assertEqual([r.skipped_existing for r in resumed.representations], [3, 3])

            # Re-run with overwrite=True updates rows without creating duplicates
            overwritten = run_embedding_generation(
                model_key="qwen3-embedding-0.6b",
                representation_names=("name_definition",),
                batch_size=2,
                overwrite=True,
                embedder=fake_embedder,
                show_progress=False,
            )
            assert overwritten.db_counts is not None
            self.assertEqual(overwritten.representations[0].embedded_count, 3)
            self.assertEqual(overwritten.db_counts["definition_embeddings"], 6)

    def test_export_and_zip_import_roundtrip_and_validation(self) -> None:
        records = [
            _sample_record(definition_id=1, element_name="gövde", definition="Bir gövde (10)"),
            _sample_record(definition_id=2, element_name="kanat", definition="Bir kanat (20)"),
        ]
        cur = _FakeEmbeddingCursor(records)
        spec = get_model_spec("qwen3-embedding-0.6b-hf-fp16")

        with tempfile.TemporaryDirectory() as tmpdir:
            export_path = Path(tmpdir) / "texts.jsonl.gz"
            zip_path = Path(tmpdir) / "bundle.zip"
            bad_dim_zip = Path(tmpdir) / "bad_dim.zip"

            with patch(
                "packages.rag.ingestion.embedding_generator.get_connection",
                return_value=_FakeConnection(cur),
            ):
                export_summary = export_texts_for_embedding(
                    export_path,
                    representation_names=("name_definition", "full_context"),
                )
                self.assertEqual(export_summary.exported_rows, 4)

                with gzip.open(export_path, "rt", encoding="utf-8") as handle:
                    exported_lines = [json.loads(line) for line in handle]
                self.assertEqual(len(exported_lines), 4)
                self.assertEqual(
                    exported_lines[0]["embedded_text"],
                    "Unsur İsmi: gövde\nTanım: Bir gövde (10)",
                )

                # Build valid .zip bundle (non-unit norm vectors to verify L2 normalization on import)
                raw_vectors: list[float] = []
                for idx in range(len(exported_lines)):
                    vec = [0.0] * spec.dimensions
                    vec[0] = 3.0
                    vec[1] = 4.0
                    vec[2] = float(idx)
                    raw_vectors.extend(vec)

                manifest = {
                    "format": "patent_rag_embeddings_v1",
                    "model_key": spec.key,
                    "dimensions": spec.dimensions,
                    "dtype": "float32",
                    "count": len(exported_lines),
                }
                with zipfile.ZipFile(zip_path, "w") as zf:
                    zf.writestr("manifest.json", json.dumps(manifest))
                    zf.writestr(
                        "records.jsonl",
                        "\n".join(json.dumps(x, ensure_ascii=False) for x in exported_lines) + "\n",
                    )
                    zf.writestr("vectors.f32", struct.pack(f"<{len(raw_vectors)}f", *raw_vectors))

                # Import twice to verify idempotency
                for _ in range(2):
                    imp = import_embeddings_from_file(zip_path, batch_size=2, show_progress=False)
                    self.assertEqual(imp.model_key, spec.key)
                    self.assertEqual(imp.imported_rows, 4)
                    self.assertEqual(imp.representation_counts, {"name_definition": 2, "full_context": 2})
                    self.assertEqual(imp.db_counts["definition_embeddings"], 4)

                # Verify stored vector was L2-normalized
                rep_nd_id = cur.representations[("name_definition", 1)][0]
                _, vec_literal = cur.embeddings[(1, imp.model_id, rep_nd_id)]
                parsed_vec = json.loads(vec_literal)
                self.assertAlmostEqual(parsed_vec[0], 0.6, places=5)
                self.assertAlmostEqual(parsed_vec[1], 0.8, places=5)

                # Import from extracted bundle directory as well
                bundle_dir = Path(tmpdir) / "extracted_embeddings"
                bundle_dir.mkdir()
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zf.extractall(bundle_dir)
                dir_imp = import_embeddings_from_file(bundle_dir, batch_size=2, show_progress=False)
                self.assertEqual(dir_imp.model_key, spec.key)
                self.assertEqual(dir_imp.imported_rows, 4)
                self.assertEqual(dir_imp.db_counts["definition_embeddings"], 4)

                # Reject mismatched --model override
                with self.assertRaises(ValueError):
                    import_embeddings_from_file(
                        zip_path,
                        model_key="patentsberta",
                        show_progress=False,
                    )

                # Reject wrong dimensions in manifest
                bad_manifest = dict(manifest, dimensions=768)
                with zipfile.ZipFile(bad_dim_zip, "w") as zf:
                    zf.writestr("manifest.json", json.dumps(bad_manifest))
                    zf.writestr("records.jsonl", "{}\n")
                    zf.writestr("vectors.f32", b"\x00" * (4 * 768))
                with self.assertRaises(ValueError):
                    import_embeddings_from_file(bad_dim_zip, show_progress=False)

    def test_colab_notebook_is_valid_nbformat_json(self) -> None:
        nb_path = Path("notebooks/colab_generate_embeddings.ipynb")
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 5)
        joined_source = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("qwen3-embedding-0.6b-hf-fp16", joined_source)
        self.assertIn("patentsberta-fp16", joined_source)
        self.assertIn("embeddinggemma-2-hf", joined_source)
        self.assertIn("texts_all_5reps.jsonl.gz", joined_source)
        self.assertIn("patent_rag_embeddings_v1", joined_source)


if __name__ == "__main__":
    unittest.main()
