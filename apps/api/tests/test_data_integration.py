"""Data integration checks: every upload type x role, OCR/caption/page metadata, path safety, real-KB isolation.

No model calls. Real-KB tests read only ignored data/ files, assert on counts and ids, print no definition text
and skip when the real corpus is absent.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "apps" / "api" / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from patent_api.main import app  # noqa: E402
from patent_api.services import documents, retrieval  # noqa: E402

client = TestClient(app)
ROLES = tuple(documents.UPLOAD_ROLES)
TEXT = "## Tekniğin bilinen durumu\nEski çözüm.\n## Unsurlar\nBir plaka (1) ve bir vida (2)."


@pytest.fixture()
def files(tmp_path):
    from PIL import Image

    from evaluation.benchmarks import synthetic_drawings as SD

    fig = SD.draw_case("synthetic:P9102", tmp_path / "d")
    png = Path(fig["path"])
    buf = io.BytesIO()
    with Image.open(png) as im:
        im.convert("RGB").save(buf, "JPEG", quality=90)
    return {"pdf": SD.write_pdf("synthetic:P9102", fig, tmp_path / "d" / "b.pdf").read_bytes(),
            "docx": SD.write_docx("synthetic:P9102", fig, tmp_path / "d" / "b.docx").read_bytes(),
            "png": png.read_bytes(), "jpg": buf.getvalue(), "txt": TEXT.encode(), "md": TEXT.encode()}


def _post(name, raw, role, cls="synthetic", title=""):
    return client.post("/api/documents", files={"file": (name, raw)}, data={"role": role, "data_classification": cls, "title": title})


def test_roles_endpoint_lists_the_five_roles():
    assert len(ROLES) == 5 and set(documents.PRIMARY_ROLES + documents.SUPPLEMENTARY_ROLES + ("technical_drawings",)) == set(ROLES)


@pytest.mark.parametrize("role", ROLES)
def test_every_file_type_with_every_role(monkeypatch, tmp_path, files, role):
    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path / "up")
    for ext, raw in files.items():
        r = _post(f"f.{ext}", raw, role, title="Şekil 1 - kanat")
        if role == "technical_drawings" and ext in ("txt", "md"):
            assert r.status_code == 400 and "technical drawings" in r.json()["detail"]
            continue
        assert r.status_code == 200, (ext, role, r.text)
        meta = r.json()
        prev = client.get(f"/api/documents/{meta['document_id']}").json()
        ex = prev["extraction"]
        assert meta["file_type"] == ext and meta["role"] == role and meta["data_classification"] == "synthetic"
        assert meta["usable_as_primary_text"] == (role in documents.PRIMARY_ROLES and bool(prev["text"].strip()))
        if ext in ("txt", "md"):
            assert ex["blocks"] and "plaka (1)" in prev["text"]
        if ext in ("pdf", "docx"):
            assert ex["blocks"] and "kilit mandalı (11)" in prev["text"] and ex["images"][0]["caption"].startswith("Şekil 1")
        if ext == "pdf":
            assert ex["pages"] and all(b.get("page") for b in ex["blocks"]) and ex["images"][0]["page"] == 2
        if ext == "docx":
            assert ex["tables"]
        if ext in ("png", "jpg"):
            im = ex["images"][0]
            assert im["origin"] == "uploaded_image" and im["width"] > 0 and im["caption"] == "Şekil 1 - kanat"
        for im in ex["images"]:
            assert "status" in im["ocr"]  # OCR recorded for every image (ok / engine unavailable / unsupported format)


def test_rejections_and_nothing_kept(monkeypatch, tmp_path):
    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path / "up")
    for name, raw, role in (("x.pdf", b"%PDF-broken", "research_report"), ("x.docx", b"PK-not-zip", "inventor_qa"),
                            ("x.png", b"not a png", "technical_drawings"), ("x.jpg", b"\xff\xd8junk", "technical_drawings"),
                            ("x.exe", b"MZ", "research_report"), ("x.html", b"<p>", "research_report"), ("x.txt", b"a", "final_patent")):
        assert _post(name, raw, role).status_code == 400, name
    assert not (tmp_path / "up").exists() or not list((tmp_path / "up").glob("doc_*"))  # corrupt uploads leave nothing behind
    assert _post("x.txt", b"a", "research_report", cls="not_a_class").status_code == 400


def test_path_traversal_and_bad_ids(monkeypatch, tmp_path, files):
    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path / "up")
    doc = _post("f.png", files["png"], "technical_drawings").json()["document_id"]
    for p in ("../meta.json", "../../up", "images/../meta.json", "original.png/../../x.png", str(tmp_path / "up" / doc / "meta.json"), "text.txt"):
        assert client.get(f"/api/documents/{doc}/image", params={"path": p}).status_code == 404, p
    assert client.get(f"/api/documents/{doc}/image", params={"path": "images/figure_1.png"}).status_code == 200
    for bad in ("..", "doc_../x", "doc_ZZZZZZZZZZ", "doc_0000000000"):
        assert client.get(f"/api/documents/{bad}").status_code in (404, 422), bad


# ------------------------------------------------------------------ historical knowledge base (real, local only)
REAL = retrieval._real_paths()[0]
needs_real = pytest.mark.skipif(not REAL.exists(), reason="real knowledge base not present under data/processed (ignored)")


@needs_real
def test_real_kb_counts_and_leakage_audit():
    s = client.get("/api/retrieval/real/status").json()
    a = s["audit"]
    assert s["corpus_size"] == 9034 and s["mode"] == "real_local_only" and s["excluded_benchmark_families"] == 6
    assert a["excluded_held_out_families"] == 120 and a["excluded_exact_duplicates"] == 34 and a["allowed"] == 8880
    assert s["dense_available"] is False and "never" in s["external_models"]


@needs_real
def test_real_search_never_returns_benchmark_family_or_duplicate_definitions():
    env = retrieval.real_environment()
    pol, by_id = env["policy"], {e.definition_id: e for e in env["corpus"]}
    assert len(pol.held_out_families) == 6
    seen = 0
    for q in ("menteşe", "yay", "vida", "rulman", "sensör", "kanat", "gövde", "conta", "mil", "pim"):
        res = client.get("/api/retrieval/real/search", params={"q": q, "k": 20}).json()
        assert res["mode"] == "real_local_only"
        for m in res["methods"].values():
            for hit in m.get("results", []):
                e = by_id[hit["definition_id"]]
                assert e.family_key not in pol.held_out_families and e.definition_text_normalized not in pol.protected_texts
                seen += 1
    assert seen > 0
    dense = client.get("/api/retrieval/real/search", params={"q": "yay", "methods": "R3_dense"}).json()
    assert "error" in dense["methods"]["R3_dense"]  # no silent dense substitute


@needs_real
def test_synthetic_and_real_corpora_are_isolated():
    syn, real = retrieval.environment(), retrieval.real_environment()
    assert syn["index"] is not real["index"] and syn["corpus"] is not real["corpus"]
    assert not {e.definition_id for e in syn["corpus"]} & {e.definition_id for e in real["corpus"]}
    assert "synthetic" in retrieval.status()["knowledge_base"]


def test_generation_paths_never_reference_the_real_corpus():
    """Static guard: live sessions and the drafting graph only use the synthetic retrieval environment."""
    for f in (ROOT / "apps/api/src/patent_api/services/sessions.py", ROOT / "packages/graphs/drafting/e2e.py",
              ROOT / "apps/api/src/patent_api/services/evaluation.py"):
        src = f.read_text(encoding="utf-8")
        assert "real_environment" not in src and "real_search" not in src and "definitions.jsonl" not in src, f.name
