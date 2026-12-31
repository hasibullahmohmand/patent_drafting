"""Upload panel API: per-file removal, confidential refusal at run start, leakage-exclusion ID (no model calls)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "apps" / "api" / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from patent_api import main  # noqa: E402
from patent_api.main import app  # noqa: E402
from patent_api.services import documents, sessions  # noqa: E402

client = TestClient(app)
TEXT = "Buluş; kanadı gövdeye bağlayan bir menteşe (10) içerir.".encode("utf-8")


def _up(cls: str, role: str = "invention_disclosure_form"):
    r = client.post("/api/documents", files={"file": ("bbf.txt", TEXT, "text/plain")},
                    data={"role": role, "data_classification": cls, "title": ""})
    assert r.status_code == 200, r.text
    return r.json()["document_id"]


def test_delete_removes_only_that_upload(monkeypatch, tmp_path):
    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path / "up")
    a, b = _up("synthetic"), _up("synthetic", "inventor_qa")
    assert client.delete(f"/api/documents/{a}").json() == {"deleted": a}
    assert not (tmp_path / "up" / a).exists() and (tmp_path / "up" / b).exists()
    assert client.get(f"/api/documents/{a}").status_code == 404
    assert client.delete(f"/api/documents/{a}").status_code == 404


def test_delete_rejects_bad_ids(monkeypatch, tmp_path):
    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path / "up")
    (tmp_path / "keep").mkdir(parents=True)
    for bad in ("..", "doc_../keep", "doc_ZZZZZZZZZZ", "meta.json"):
        assert client.delete(f"/api/documents/{bad}").status_code in (404, 405)
    assert (tmp_path / "keep").exists()


def test_confidential_document_refused_before_any_model_call(monkeypatch, tmp_path):
    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path / "up")
    monkeypatch.setattr(main, "external_calls_enabled", lambda: True)
    called = []
    monkeypatch.setattr(sessions, "create", lambda *a, **k: called.append(a))
    doc = _up("corporate_confidential")
    r = client.post("/api/sessions", json={"source_type": "documents", "document_ids": [doc]})
    assert r.status_code == 403 and "never sent" in r.json()["detail"] and not called


def test_exclusion_id_reaches_session_source(monkeypatch, tmp_path):
    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path / "up")
    monkeypatch.setattr(main, "external_calls_enabled", lambda: True)
    seen = {}

    def fake_create(source, *a, **k):
        seen.update(source)
        raise ValueError("stop before model setup")
    monkeypatch.setattr(sessions, "create", fake_create)
    doc = _up("synthetic")
    r = client.post("/api/sessions", json={"source_type": "documents", "document_ids": [doc], "exclude_family": " P9102 "})
    assert r.status_code == 400 and seen["exclude_family"] == "P9102"


def test_uploaded_case_uses_exclusion_id_as_family_and_holds_out_its_definitions(monkeypatch, tmp_path):
    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path / "up")
    doc = _up("synthetic")
    _, _, case = sessions.Session._case({"type": "documents", "document_ids": [doc], "exclude_family": "P9101"})
    assert case.family_key == "P9101" and len(case.held_out_texts) == 1  # the synthetic corpus has one P9101-family definition
    _, _, none = sessions.Session._case({"type": "documents", "document_ids": [doc]})
    assert none.family_key is None and not none.held_out_texts


STATEMENT = main.AUTH_STATEMENT


def _capture(monkeypatch):
    seen = {}

    def fake_create(source, *a, **k):
        seen.update(source)
        raise ValueError("stop before model setup")
    monkeypatch.setattr(sessions, "create", fake_create)
    monkeypatch.setattr(main, "external_calls_enabled", lambda: True)
    return seen


def test_upload_and_preview_need_no_external_calls(monkeypatch, tmp_path):
    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path / "up")
    monkeypatch.setattr(main, "external_calls_enabled", lambda: False)
    doc = _up("corporate_confidential")
    assert client.get(f"/api/documents/{doc}").status_code == 200


def test_local_mode_is_refused_honestly(monkeypatch, tmp_path):
    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path / "up")
    doc = _up("corporate_confidential")
    r = client.post("/api/sessions", json={"source_type": "documents", "document_ids": [doc], "execution_mode": "local"})
    assert r.status_code == 501 and "Yerel" in r.json()["detail"]


def test_declared_authorization_is_recorded_and_unlocks_external(monkeypatch, tmp_path):
    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path / "up")
    seen = _capture(monkeypatch)
    doc = _up("corporate_confidential")
    r = client.post("/api/sessions", json={"source_type": "documents", "document_ids": [doc], "execution_mode": "openrouter",
                                           "authorization": {"name": "Test Kullanıcı", "statement": STATEMENT, "declared_classification": "public_authorized"}})
    assert r.status_code == 400 and "stop before model setup" in r.json()["detail"]  # reached session creation
    assert seen["authorization"]["declared_classification"] == "public_authorized" and seen["authorization"]["timestamp"]
    _, _, case = sessions.Session._case(seen)
    assert case.data_classification.value == "public_authorized"


def test_incomplete_authorization_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(documents, "UPLOAD_DIR", tmp_path / "up")
    seen = _capture(monkeypatch)
    doc = _up("corporate_confidential")
    for bad in ({"name": "", "statement": STATEMENT, "declared_classification": "synthetic"},
                {"name": "x", "statement": "ok", "declared_classification": "synthetic"},
                {"name": "x", "statement": STATEMENT, "declared_classification": "corporate_confidential"}):
        r = client.post("/api/sessions", json={"source_type": "documents", "document_ids": [doc], "authorization": bad})
        assert r.status_code == 400 and "authorization requires" in r.json()["detail"]
    assert not seen
    r = client.post("/api/sessions", json={"source_type": "documents", "document_ids": [doc]})
    assert r.status_code == 403 and not seen  # confidential without declaration stays blocked
