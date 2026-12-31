import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from patent_api.services import visual_review as VR  # noqa: E402

SID = "live_20261231_120000_abcdef"


def client(tmp_path, monkeypatch):
    (tmp_path / SID).mkdir()
    monkeypatch.setattr(VR, "BASE_DIR", tmp_path)
    app = FastAPI()
    app.include_router(VR.router)
    return TestClient(app)


def test_decisions_are_stored_separately(tmp_path, monkeypatch):
    c = client(tmp_path, monkeypatch)
    assert c.get(f"/api/sessions/{SID}/visual-review").json()["decisions"] == []
    r = c.post(f"/api/sessions/{SID}/visual-review", json={"element_id": "E1", "image_id": "doc_x/images/a.png", "action": "draw",
                                                           "box": {"x1": 1, "y1": 2, "x2": 30, "y2": 40}, "reviewer": "tester"})
    assert r.status_code == 200 and r.json()["saved"]["source"] == "human_review"
    c.post(f"/api/sessions/{SID}/visual-review", json={"element_id": "E2", "image_id": "i", "action": "confirm", "reviewer": "tester"})
    d = c.get(f"/api/sessions/{SID}/visual-review").json()["decisions"]
    assert [x["action"] for x in d] == ["draw", "confirm"] and (tmp_path / SID / "visual_review.json").exists()


def test_validation_and_traversal(tmp_path, monkeypatch):
    c = client(tmp_path, monkeypatch)
    base = {"element_id": "E1", "image_id": "i", "reviewer": "t"}
    assert c.post(f"/api/sessions/{SID}/visual-review", json={**base, "action": "draw"}).status_code == 400
    assert c.post(f"/api/sessions/{SID}/visual-review", json={**base, "action": "reassign"}).status_code == 400
    assert c.post(f"/api/sessions/{SID}/visual-review", json={**base, "action": "draw", "box": {"x1": 5, "y1": 0, "x2": 1, "y2": 3}}).status_code == 422
    assert c.post(f"/api/sessions/{SID}/visual-review", json={**base, "action": "confirm", "reviewer": ""}).status_code == 422
    assert c.get("/api/sessions/..%2F..%2Fetc/visual-review").status_code in (404, 422)
    assert c.get("/api/sessions/live_20261231_120000_ffffff/visual-review").status_code == 404
