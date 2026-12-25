"""Unit tests for the unified embedding pipeline (patent scope, bundle IO, and Exact KNN)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Sequence
import unittest
from unittest.mock import patch
import zipfile

from packages.models.embeddings import (
    DEFAULT_PATENT_MODEL_KEYS,
    DEFAULT_QWEN_PATENT_QUERY_INSTRUCTION,
    DEFAULT_QWEN_QUERY_INSTRUCTION,
    BaseEmbedder,
    EmbeddingModelSpec,
    find_model_spec_by_identity,
)
from packages.rag.ingestion.embedding_bundle import (
    BUNDLE_FORMAT,
    audit_token_lengths,
    encode_exported_texts_to_bundle,
    load_embedding_bundle,
    package_colab_runtime,
    write_embedding_bundle,
)
from packages.rag.ingestion.embedding_generator import (
    export_texts_for_embedding,
    import_embeddings_from_file,
    run_embedding_generation,
)
from packages.rag.ingestion.text_builder import (
    PatentRecord,
    dedupe_elements_preserve_order,
    get_patent_representation_spec,
    get_representation_spec,
    list_patent_representation_specs,
    list_representation_specs,
    render_patent_representation,
)
from packages.rag.search.semantic import search_similar_patents


class _FakeEmbedder(BaseEmbedder):
    def __init__(self, spec: EmbeddingModelSpec, *, token_mult: int = 1, bad: bool = False) -> None:
        super().__init__(spec)
        self.token_mult = token_mult
        self.bad = bad
        self.unloaded = False
        self.calls: list[list[str]] = []

    def count_tokens(self, text: str) -> int | None:
        return len(text) * self.token_mult

    def unload(self) -> None:
        self.unloaded = True

    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        out = []
        for idx, text in enumerate(texts):
            vec = [0.0] * self.spec.dimensions
            vec[0] = float("nan") if self.bad else float(len(text) + idx + 1)
            vec[1] = 2.0
            out.append(vec)
        return out


class _FakeCursor:
    """Minimal in-memory cursor for patent export/import/KNN unit tests."""

    def __init__(self, patents: Sequence[PatentRecord], *, fail_upsert: bool = False) -> None:
        self.patents = {p.file_name: p for p in patents}
        self.by_id = {p.patent_id: p for p in patents}
        self.models: dict[tuple[Any, ...], int] = {}
        self.model_dims: dict[int, int] = {}
        self.reps: dict[tuple[str, int], tuple[int, str, str]] = {
            ("name_only", 1): (1, "definition", "Unsur İsmi: {element_name}"),
        }
        self.patent_vecs: dict[tuple[int, int, int], tuple[str, str, list[float]]] = {}
        self.def_count = 137760
        self.fail_upsert = fail_upsert
        self._rows: list[tuple[Any, ...]] = []
        self._snap: dict[tuple[int, int, int], tuple[str, str, list[float]]] | None = None

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        s = " ".join(sql.split())
        self._rows = []
        if s == "SELECT COUNT(*) FROM definition_embeddings;":
            self._rows = [(self.def_count,)]
        elif "FROM patents WHERE file_name = ANY(%s)" in s:
            items = sorted((self.patents[n] for n in params[0] if n in self.patents), key=lambda r: (r.file_name, r.patent_id))
            self._rows = [(p.patent_id, p.patent_code, p.file_name, p.title, list(p.all_elements), p.all_elements_source) for p in items]
        elif "FROM patents ORDER BY file_name ASC" in s:
            items = sorted(self.patents.values(), key=lambda r: (r.file_name, r.patent_id))
            self._rows = [(p.patent_id, p.patent_code, p.file_name, p.title, list(p.all_elements), p.all_elements_source) for p in items]
        elif s.startswith("SELECT id, scope, template FROM embedding_representations"):
            hit = self.reps.get((str(params[0]), int(params[1])))
            self._rows = [(hit[0], hit[1], hit[2])] if hit else []
        elif s.startswith("SELECT id, scope FROM embedding_representations"):
            hit = self.reps.get((str(params[0]), int(params[1])))
            self._rows = [(hit[0], hit[1])] if hit else []
        elif s.startswith("INSERT INTO embedding_representations"):
            rid = len(self.reps) + 10
            self.reps[(str(params[0]), int(params[1]))] = (rid, str(params[2]), str(params[4]))
            self._rows = [(rid,)]
        elif s.startswith("INSERT INTO embedding_models"):
            key = (str(params[0]), str(params[1]), str(params[2]), int(params[3]), str(params[4]))
            if key not in self.models:
                mid = len(self.models) + 10
                self.models[key] = mid
                self.model_dims[mid] = int(params[3])
            self._rows = [(self.models[key],)]
        elif "SELECT id, dimensions FROM embedding_models WHERE name =" in s:
            key = (str(params[0]), str(params[1]), str(params[2]), int(params[3]), str(params[4]))
            if key in self.models:
                mid = self.models[key]
                self._rows = [(mid, self.model_dims[mid])]
        elif s.startswith("SELECT patent_id, source_hash, embedded_text FROM patent_embeddings"):
            self._rows = [
                (pid, sh, txt)
                for (pid, m, r), (txt, sh, _) in self.patent_vecs.items()
                if m == int(params[0]) and r == int(params[1])
            ]
        elif "pe.embedding <=> %s::vector" in s:
            qv = json.loads(str(params[0]))
            mid, rid, top_k = int(params[2]), int(params[3]), int(params[4])
            scored = []
            for (pid, m, r), (txt, _, vec) in self.patent_vecs.items():
                if m != mid or r != rid:
                    continue
                dot = sum(a * b for a, b in zip(qv, vec))
                dist = 1.0 - (dot / (math.sqrt(sum(a * a for a in qv)) * math.sqrt(sum(b * b for b in vec))))
                scored.append((dist, pid, self.by_id[pid], txt))
            scored.sort(key=lambda x: (x[0], x[1]))
            self._rows = [
                (p.patent_id, p.patent_code, p.file_name, p.title, list(p.all_elements), p.all_elements_source, txt, dist, 1.0 - dist)
                for dist, _, p, txt in scored[:top_k]
            ]
        elif s.startswith("SELECT COUNT(*) FROM "):
            tbl = s.split()[-1].rstrip(";")
            counts = {
                "patents": len(self.patents),
                "patent_elements": 0,
                "element_definitions": 0,
                "element_synonyms": 0,
                "embedding_models": len(self.models),
                "embedding_representations": len(self.reps),
                "definition_embeddings": self.def_count,
                "patent_embeddings": len(self.patent_vecs),
            }
            self._rows = [(counts[tbl],)]
        else:
            raise AssertionError(f"Unexpected SQL: {sql}")

    def executemany(self, sql: str, params_seq: Sequence[tuple[Any, ...]]) -> None:
        if "INSERT INTO patent_embeddings" not in sql:
            raise AssertionError(f"Unexpected executemany SQL: {sql}")
        if self.fail_upsert:
            raise RuntimeError("Simulated DB error")
        for pid, mid, rid, txt, sh, vec_lit in params_seq:
            self.patent_vecs[(int(pid), int(mid), int(rid))] = (str(txt), str(sh), json.loads(str(vec_lit)))

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


class _FakeTx:
    def __init__(self, cur: _FakeCursor) -> None:
        self._cur = cur

    def __enter__(self) -> "_FakeTx":
        self._cur._snap = dict(self._cur.patent_vecs)
        return self

    def __exit__(self, exc_type: Any, *args: object) -> None:
        if exc_type is not None and self._cur._snap is not None:
            self._cur.patent_vecs = self._cur._snap
        self._cur._snap = None


class _FakeConn:
    def __init__(self, cur: _FakeCursor) -> None:
        self._cur = cur

    def __enter__(self) -> "_FakeConn":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def transaction(self) -> _FakeTx:
        return _FakeTx(self._cur)

    def cursor(self) -> _FakeCursor:
        return self._cur


def _sample_patents() -> list[PatentRecord]:
    return [
        PatentRecord(1, "P0022", "P0022_IHA.xlsx", "Bir İnsansız Hava Aracı", ("Gövde", "pompa", "Isıtıcı", "ısıtıcı")),
        PatentRecord(2, "P0313", "P0313_2_Hava.xlsx", "Hava Aracı", ("gövde", "sensör", "algılayıcı"), "selected_highest_overlap"),
    ]


class TestUnifiedPatentEmbeddings(unittest.TestCase):
    def test_representations_turkish_nfc_casing_order_and_scope(self) -> None:
        self.assertEqual(len(list_representation_specs()), 5)
        self.assertEqual(len(list_patent_representation_specs()), 2)
        self.assertEqual(len(list_representation_specs(scope="all")), 7)
        self.assertNotEqual(DEFAULT_QWEN_PATENT_QUERY_INSTRUCTION, DEFAULT_QWEN_QUERY_INSTRUCTION)
        self.assertEqual(
            find_model_spec_by_identity(
                name="PatentSBERTa",
                version="AI-Growth-Lab/PatentSBERTa",
                quantization="fp16",
                dimensions=768,
                runtime="sentence_transformers",
            ).key,  # type: ignore[union-attr]
            "patentsberta-fp16",
        )

        rec = PatentRecord(10, "P9", "P9.xlsx", "  I\u0307nsansız   Hava  ", ("Gövde", "gövde", "ISITICI", "ısıtıcı", "Pompa"))
        self.assertEqual(dedupe_elements_preserve_order(rec.all_elements), ["Gövde", "ISITICI", "Pompa"])
        self.assertEqual(render_patent_representation(rec, "all_elements"), "Unsurlar: Gövde, ISITICI, Pompa")
        self.assertEqual(render_patent_representation(rec, "title_all_elements"), "Başlık: İnsansız Hava\nUnsurlar: Gövde, ISITICI, Pompa")

        no_title = PatentRecord(1, "P1", "P1.xlsx", "   ", ("gövde",))
        self.assertEqual(render_patent_representation(no_title, "title_all_elements"), "Unsurlar: gövde")
        with self.assertRaises(ValueError):
            render_patent_representation(PatentRecord(2, "P2", "P2.xlsx", "T", ("  ",)), "all_elements")
        with self.assertRaises(ValueError):
            render_patent_representation(rec, get_representation_spec("name_only"))

    def test_bundle_roundtrip_truncation_warning_and_validation(self) -> None:
        from packages.models.embeddings import get_model_spec

        spec = get_model_spec("patentsberta-fp16")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            texts_path = tmp / "patent_texts.jsonl.gz"
            out_zip = tmp / "out.zip"
            cur = _FakeCursor(_sample_patents())
            with patch("packages.rag.ingestion.embedding_generator.get_connection", return_value=_FakeConn(cur)):
                exp = export_texts_for_embedding(texts_path, scope="patent")
            self.assertEqual(exp.scope, "patent")
            self.assertEqual(exp.exported_rows, 4)

            emb = _FakeEmbedder(spec, token_mult=20)
            manifest = encode_exported_texts_to_bundle(
                texts_path, model_key=spec.key, output_zip=out_zip, embedder=emb, show_progress=False
            )
            self.assertTrue(emb.unloaded)
            self.assertEqual(manifest["format"], BUNDLE_FORMAT)
            self.assertEqual(manifest["scope"], "patent")
            self.assertEqual(len(manifest["truncation_warnings"]), 4)

            loaded_spec, scope, _, recs, _ = load_embedding_bundle(out_zip, expected_scope="patent")
            self.assertEqual((loaded_spec.key, scope, len(recs)), (spec.key, "patent", 4))

            with self.assertRaises(ValueError):
                load_embedding_bundle(out_zip, expected_scope="definition")
            with self.assertRaises(ValueError):
                write_embedding_bundle(
                    tmp / "bad.zip",
                    model_spec=spec,
                    records=recs[:1],
                    vectors=[[float("nan")] * spec.dimensions],
                    scope="patent",
                )
            with self.assertRaises(ValueError):
                write_embedding_bundle(
                    tmp / "dup.zip",
                    model_spec=spec,
                    records=[recs[0], recs[0]],
                    vectors=[[1.0] + [0.0] * (spec.dimensions - 1)] * 2,
                    scope="patent",
                )

    def test_runtime_zip_imports_in_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ex = Path(tmpdir) / "rt"
            rz = package_colab_runtime(Path("."), Path(tmpdir) / "patent_embed_runtime.zip")
            with zipfile.ZipFile(rz, "r") as zf:
                zf.extractall(ex)
            code = (
                f"import sys; sys.path = [{str(ex)!r}] + [p for p in sys.path if 'patent_drafting' not in p]; "
                "from packages.rag.ingestion.embedding_bundle import encode_exported_texts_to_bundle, load_embedding_bundle; "
                "print('ISOLATED_OK')"
            )
            proc = subprocess.run([sys.executable, "-c", code], cwd=str(ex), capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("ISOLATED_OK", proc.stdout)

    def test_import_idempotent_stale_rollback_direct_gen_and_knn(self) -> None:
        from packages.models.embeddings import get_model_spec

        patents = _sample_patents()
        shifted = [PatentRecord(p.patent_id + 50, p.patent_code, p.file_name, p.title, p.all_elements, p.all_elements_source) for p in patents]
        spec = get_model_spec("patentsberta-fp16")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            texts_path = tmp / "patent_texts.jsonl.gz"
            out_zip = tmp / "sberta.zip"
            src_cur = _FakeCursor(patents)
            with patch("packages.rag.ingestion.embedding_generator.get_connection", return_value=_FakeConn(src_cur)):
                export_texts_for_embedding(texts_path, scope="patent")
            encode_exported_texts_to_bundle(
                texts_path, model_key=spec.key, output_zip=out_zip, embedder=_FakeEmbedder(spec), show_progress=False
            )

            # Import remaps numeric patent_id via stable file_name and is idempotent
            db_cur = _FakeCursor(shifted)
            with patch("packages.rag.ingestion.embedding_generator.get_connection", return_value=_FakeConn(db_cur)):
                s1 = import_embeddings_from_file(out_zip, scope="patent", show_progress=False)
                self.assertEqual((s1.imported_rows, s1.skipped_unchanged, s1.id_remapped_warnings), (4, 0, 4))
                self.assertEqual(s1.db_counts["definition_embeddings"], 137760)
                s2 = import_embeddings_from_file(out_zip, scope="patent", show_progress=False)
                self.assertEqual((s2.imported_rows, s2.skipped_unchanged), (0, 4))

            # Stale source_hash must raise without modifying DB
            mutated = [PatentRecord(patents[0].patent_id, patents[0].patent_code, patents[0].file_name, "Yeni Başlık", patents[0].all_elements), patents[1]]
            stale_cur = _FakeCursor(mutated)
            with patch("packages.rag.ingestion.embedding_generator.get_connection", return_value=_FakeConn(stale_cur)):
                with self.assertRaises(ValueError):
                    import_embeddings_from_file(out_zip, scope="patent", show_progress=False)
                self.assertEqual(len(stale_cur.patent_vecs), 0)

            # DB write error rolls back atomically
            fail_cur = _FakeCursor(patents, fail_upsert=True)
            with patch("packages.rag.ingestion.embedding_generator.get_connection", return_value=_FakeConn(fail_cur)):
                with self.assertRaises(RuntimeError):
                    import_embeddings_from_file(out_zip, scope="patent", show_progress=False)
                self.assertEqual(len(fail_cur.patent_vecs), 0)

            # Direct local run_embedding_generation(..., scope="patent") is resumable/idempotent
            direct_cur = _FakeCursor(patents)
            fake_emb = _FakeEmbedder(spec)
            with patch("packages.rag.ingestion.embedding_generator.get_connection", return_value=_FakeConn(direct_cur)):
                r1 = run_embedding_generation(model_key=spec.key, scope="patent", embedder=fake_emb, show_progress=False)
                self.assertEqual([r.embedded_count for r in r1.representations], [2, 2])
                r2 = run_embedding_generation(model_key=spec.key, scope="patent", embedder=fake_emb, show_progress=False)
                self.assertEqual([r.skipped_existing for r in r2.representations], [2, 2])

            # Exact KNN guards dimensions/scope and breaks ties deterministically
            with self.assertRaises(ValueError):
                search_similar_patents(direct_cur, model_key=spec.key, representation_name="all_elements", query_vector=[1.0] + [0.0] * 1023)
            with self.assertRaises(KeyError):
                search_similar_patents(direct_cur, model_key=spec.key, representation_name="name_only", query_vector=[1.0] + [0.0] * 767)

            mid = direct_cur.models[("PatentSBERTa", "AI-Growth-Lab/PatentSBERTa", "fp16", 768, "sentence_transformers")]
            rid = direct_cur.reps[("all_elements", 1)][0]
            tied = [1.0] + [0.0] * 767
            direct_cur.patent_vecs[(1, mid, rid)] = ("t1", "h1", tied)
            direct_cur.patent_vecs[(2, mid, rid)] = ("t2", "h2", tied)
            hits = search_similar_patents(direct_cur, model_key=spec.key, representation_name="all_elements", query_vector=tied, top_k=2)
            self.assertEqual([h.patent_id for h in hits], [1, 2])

    def test_colab_notebook_reuses_shared_embedding_bundle(self) -> None:
        nb = json.loads(Path("notebooks/colab_generate_patent_embeddings.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        src = "\n".join("".join(c["source"]) for c in nb["cells"])
        for marker in ("patent_embed_runtime.zip", "patent_texts_2reps.jsonl.gz", "encode_exported_texts_to_bundle", "load_embedding_bundle", "DEFAULT_PATENT_MODEL_KEYS"):
            self.assertIn(marker, src)


if __name__ == "__main__":
    unittest.main()
