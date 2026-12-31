"""Local API tests (no model calls). Replay tests use the saved demo run when it exists locally (data/ is not versioned)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ["ARIES_DISABLE_DENSE"] = "1"  # lexical retrieval only: no encoder load in tests

from fastapi.testclient import TestClient  # noqa: E402

from patent_api import config  # noqa: E402
from patent_api.main import app  # noqa: E402
from patent_api.services import documents  # noqa: E402

client = TestClient(app)
SAVED = config.DEMO_DIR / "e2e_20261231_093629"
needs_saved = pytest.mark.skipif(not SAVED.exists(), reason="saved demo run not present on this machine")


def test_health_reports_local_tracing_and_switches():
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and "no LangSmith" in h["tracing"] and h["default_model"].endswith(":free")


def test_live_session_refused_when_external_calls_disabled(monkeypatch):
    monkeypatch.delenv("ARIES_ALLOW_EXTERNAL_CALLS", raising=False)
    r = client.post("/api/sessions", json={"source_type": "synthetic", "case_id": "synthetic:P9102"})
    assert r.status_code == 409 and "replay" in r.json()["detail"]


def test_upload_defaults_to_corporate_and_rejects_final_patents(monkeypatch, tmp_path):
    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path)
    ok = client.post("/api/documents", files={"file": ("buluş.txt", "## Tekniğin bilinen durumu\nEski.\n## Unsurlar\nBir plaka (1).".encode())}).json()
    assert ok["data_classification"] == "corporate_confidential" and ok["external_calls_allowed"] is False
    prev = client.get(f"/api/documents/{ok['document_id']}").json()
    assert prev["prior_art_text"] == "Eski." and "plaka (1)" in prev["invention_text"]
    bad = client.post("/api/documents", files={"file": ("p.txt", b"x")}, data={"role": "final_patent"})
    assert bad.status_code == 400 and "final patents" in bad.json()["detail"]
    bad = client.post("/api/documents", files={"file": ("p.pdf", b"x")})
    assert bad.status_code == 400 and "cannot be read" in bad.json()["detail"]  # corrupt PDF: clear error, nothing kept
    assert client.post("/api/documents", files={"file": ("p.exe", b"x")}).status_code == 400


def test_pdf_docx_and_drawing_uploads_are_extracted_with_figures(monkeypatch, tmp_path):
    from evaluation.benchmarks import synthetic_drawings as SD

    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path / "up")
    fig = SD.draw_case("synthetic:P9102", tmp_path / "d")
    pdf, docx = SD.write_pdf("synthetic:P9102", fig, tmp_path / "d" / "b.pdf"), SD.write_docx("synthetic:P9102", fig, tmp_path / "d" / "b.docx")
    for path, role, kind in ((pdf, "invention_disclosure_form", "pdf"), (docx, "invention_disclosure_form", "docx"), (Path(fig["path"]), "technical_drawings", "png")):
        meta = client.post("/api/documents", files={"file": (path.name, path.read_bytes())}, data={"role": role, "data_classification": "synthetic"}).json()
        prev = client.get(f"/api/documents/{meta['document_id']}").json()
        ims = prev["extraction"]["images"]
        assert meta["file_type"] == kind and len(ims) == 1 and ims[0]["figure_id"] in ("Şekil 1",)
        if kind != "png":
            assert "kilit mandalı (11)" in prev["text"] and ims[0]["caption"].startswith("Şekil 1")
        if kind == "pdf":
            assert ims[0]["page"] == 2
        if kind == "docx":
            assert prev["extraction"]["tables"]  # the reference table is kept
        img = client.get(f"/api/documents/{meta['document_id']}/image", params={"path": ims[0]["path"]})
        assert img.status_code == 200 and len(img.content) > 1000
    assert client.get(f"/api/documents/{meta['document_id']}/image", params={"path": "../meta.json"}).status_code == 404


def test_retrieval_search_excludes_active_family_lexical():
    r = client.get("/api/retrieval/search", params={"q": "taşıyıcı plaka", "element_name": "taşıyıcı plaka", "case_id": "synthetic:P9101",
                                                     "methods": "R1_exact_name,R2_bm25,R3_dense"}).json()
    ids = {x["definition_id"] for m in ("R1_exact_name", "R2_bm25") for x in r["methods"][m]["results"]}
    assert "sdef_005" not in ids and "sdef_001" in ids and r["excluded_family"] == "P9101"
    assert "error" in r["methods"]["R3_dense"]  # semantic disabled in this test: reported, not faked


@needs_saved
def test_replay_view_is_labelled_and_rechecks_p9102_leak():
    v = client.get("/api/runs/e2e_20261231_093629/cases/synthetic:P9102").json()
    assert v["mode"] == "saved_replay" and "SAVED REPLAY" in v["label"]
    status = {s["node"]: s["status"] for s in v["steps"]}
    assert status["element_naming"] == "not_in_saved_run" and status["claims_grounding_gate"] == "offline_recheck"
    rc = v["grounding_recheck"]
    assert "OFFLINE RE-CHECK" in rc["label"] and {"yuvaya", "geçen"} <= set(rc["claims_first_draft"][0]["historical_only"])
    assert v["state"]["element_review"]["reviewer"] == "auto_policy:not_human_reviewed"  # recorded label, not presented as human


@needs_saved
def test_experiments_include_token_measurements():
    e = client.get("/api/experiments").json()
    runs = {(r["run"], r["case_id"]): r for r in e["token_optimisation"]["runs"]}
    assert runs[("e2e_20261231_092648", "synthetic:P9101")]["totals"]["output_tokens"] == 22889
    assert runs[("e2e_20261231_093629", "synthetic:P9101")]["totals"]["output_tokens"] == 12118
    assert any(m["run"] == "smoke_20261231_083952" and m["status"] == "finished" for m in e["model_comparisons"])


@needs_saved
def test_spans_for_saved_case():
    sp = client.get("/api/runs/e2e_20261231_093629/cases/synthetic:P9102/spans").json()
    assert sp["spans"] and all(s["trace_id"] in sp["trace_ids"] for s in sp["spans"])
