"""The whole program with a real database and a test model.

Needs an empty PostgreSQL database with pgvector:
    TEST_DATABASE_URL=postgresql://patent:patent@127.0.0.1:5433/patent_test
"""

import io
import os
import time

import docx
import numpy as np
import pandas as pd
import psycopg
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from packages.rag.clean_data import COLUMNS, build
from packages.rag.corporate_search import CorporateSearch
from patent_api.config import Settings
from patent_api.db.connection import open_pool
from patent_api.db.load import load
from patent_api.main import create_app
from patent_api.repositories.corporate import DatabaseSearch

URL = os.getenv("TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif("test" not in URL, reason="TEST_DATABASE_URL is not set")
TEXT = "Gövdeye bir menteşe takılıyor. Kanat bu menteşe ile katlanıyor. Mühendis: 12345678901, a@b.com"


class LetterEmbedder:
    """Counts letters: similar words get similar vectors."""

    name = "letters"

    def query(self, text):
        vector = np.zeros(768, dtype=np.float32)
        for letter in text.lower():
            vector[ord(letter) % 768] += 1
        return vector / np.linalg.norm(vector)

    def documents(self, texts):
        return np.stack([self.query(text) for text in texts])


class Model:
    broken = False

    def with_structured_output(self, schema, include_raw):
        def answer(messages):
            if self.broken:
                raise ConnectionError("secret text")
            request = messages[1].content
            name = request.split("Unsur: ")[1].split("\n")[0] if "Unsur: " in request else "kanat"
            data = {
                "FoundElements": {"elements": [{"name": n, "function": "işlevi", "sentence": 1} for n in ("gövde", "kanat", "menteşe")]},
                "PartNames": {"names": []},
                "DefinitionSuggestions": {"element_name": name, "suggestions": [{"text": f"{t} {name}"} for t in ("takılan", "katlanan", "tutan")]},
                "SupportCheck": {"unsupported": []},
                "Background": {"problem": "Sorun.", "purpose": "Bu buluşun amacı."},
                "ClaimPlan": {"independent": ["gövde", "kanat"], "new": ["kanat"]},
                "Rewrite": {"text": f"yeniden yazılan {request.split('UNSUR: ')[-1].split(chr(10))[0]}"},
            }[schema.__name__]
            return {"raw": AIMessage(""), "parsed": schema(**data), "parsing_error": None}

        return RunnableLambda(answer)


@pytest.fixture
def clean_table(tmp_path):
    rows = [
        ("8", "kanat", "taşıma sağlayan kanat (8)", "(0, 0)", "uçak", "P0001_a.xlsx", "kanat, gövde"),
        ("2", "gövde", "yük taşıyan gövde (2)", "(0, 1)", "uçak", "P0001_a.xlsx", "kanat, gövde"),
        ("3", "kanat", "katlanan kanat (3)", "(0, 0)", "füze", "P0002_b.xlsx", "kanat, menteşe"),
        ("4", "menteşe", "kanadı döndüren menteşe (4)", "(0, 1)", "füze", "P0002_b.xlsx", "kanat, menteşe"),
    ]
    pd.DataFrame(rows, columns=list(COLUMNS)).to_excel(tmp_path / "raw.xlsx", index=False)
    build(tmp_path / "raw.xlsx").to_csv(tmp_path / "clean.csv", index=False, encoding="utf-8-sig")
    return tmp_path / "clean.csv"


@pytest.fixture
def pool(clean_table):
    with psycopg.connect(URL, autocommit=True) as connection:
        connection.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public")
    with open_pool(URL) as opened:
        assert load(opened, str(clean_table), LetterEmbedder()) == (2, 4)
        assert load(opened, str(clean_table), LetterEmbedder()) == (2, 4)  # again: no duplicates
        yield opened


@pytest.fixture
def model():
    return Model()


@pytest.fixture
def client(pool, model):
    with TestClient(create_app(Settings(database_url=URL), model, LetterEmbedder())) as opened:
        yield opened


def wait(client, project_id):
    for _ in range(200):
        project = client.get(f"/api/projects/{project_id}").json()
        if project["status"] != "running":
            return project
        time.sleep(0.05)
    raise AssertionError("still running")


def answer(client, project_id, step, value):
    response = client.post(f"/api/projects/{project_id}/answer", json={"step": step, "answer": value})
    assert response.status_code == 200, response.text
    return wait(client, project_id)


def complete(client, changed="uzmanın yazdığı gövde"):
    project_id = client.post("/api/projects", json={"title": "Katlanır Kanat", "text": TEXT, "documents": ["rapor.docx"]}).json()["id"]
    project = wait(client, project_id)
    assert project["step"] == "parts" and project["status"] == "waiting"
    project = answer(client, project_id, "parts", project["state"]["candidates"])
    chosen = [{"name": s["name"], "text": s["options"][2]["text"]} for s in project["state"]["suggestions"]]
    chosen[0]["text"] = changed
    project = answer(client, project_id, "definitions", chosen)
    project = answer(client, project_id, "plan", {**project["state"]["plan"], "style": "two_part"})
    return answer(client, project_id, "claims", project["state"]["claims"])


def test_database_search_finds_the_same_as_the_file_search(pool, clean_table):
    files, database = CorporateSearch(clean_table, LetterEmbedder()), DatabaseSearch(pool, LetterEmbedder())
    for name, function, excluded in [("kanat", "katlanır", set()), ("kanat", "katlanır", {"P0002"}), ("pervane", "döner", set())]:
        expected = files.search(name, function=function, exclude_patents=excluded)
        found = database.search(name, function=function, exclude_patents=excluded)
        assert found[0].source_id == expected[0].source_id
        assert {r.source_id for r in found} == {r.source_id for r in expected}
        assert not any(r.patent in excluded for r in found)


def test_project_from_text_to_word_file(client):
    project = complete(client)
    assert project["status"] == "done" and len(project["state"]["specification"]) == 6
    assert "olup, özelliği;" in project["state"]["claims"][0]["text"]
    assert "12345678901" not in str(project) and "a@b.com" not in str(project)

    file = client.get(f"/api/projects/{project['id']}/word")
    text = "\n".join(p.text for p in docx.Document(io.BytesIO(file.content)).paragraphs)
    assert "TARİFNAME" in text and "1. " + project["state"]["claims"][0]["text"] in text

    history = client.get(f"/api/projects/{project['id']}/history").json()
    assert [d["unchanged"] for d in history["definitions"]].count(False) == 1
    assert client.get("/api/metrics").json()["accepted_unchanged"] == 2


def test_memory_is_private_until_it_is_shared(client):
    project = complete(client)
    search = client.app.state.search
    assert not any(r.approved_memory for r in search.search("gövde"))
    assert client.post(f"/api/projects/{project['id']}/share").json() == {"shared": 3}
    assert any(r.approved_memory and r.definition == "uzmanın yazdığı gövde" for r in search.search("gövde", function="uzmanın yazdığı gövde"))
    assert len(client.get("/api/memory").json()) == 3


def test_going_back_writes_a_new_version(client):
    project = complete(client)
    project_id = project["id"]
    assert client.post(f"/api/projects/{project_id}/reopen/definitions").status_code == 200
    project = wait(client, project_id)
    assert project["step"] == "definitions"
    chosen = project["state"]["definitions"]
    chosen[0]["text"] = "ikinci kez değişen gövde"
    answer(client, project_id, "definitions", chosen)
    versions = [d["version"] for d in client.get(f"/api/projects/{project_id}/history").json()["definitions"]]
    assert sorted(versions) == [1, 1, 1, 2]  # only the changed one


def test_failed_step_can_be_repeated_and_the_reason_has_no_content(client, model):
    model.broken = True
    project_id = client.post("/api/projects", json={"title": "Katlanır Kanat", "text": TEXT}).json()["id"]
    project = wait(client, project_id)
    assert project["status"] == "error" and "Ollama" in project["error"] and "secret" not in project["error"]
    model.broken = False
    assert client.post(f"/api/projects/{project_id}/retry").status_code == 200
    assert wait(client, project_id)["step"] == "parts"


def test_project_survives_a_restart(pool, model):
    app = lambda: TestClient(create_app(Settings(database_url=URL), model, LetterEmbedder()))  # noqa: E731
    with app() as client:
        project_id = client.post("/api/projects", json={"title": "Katlanır Kanat", "text": TEXT}).json()["id"]
        candidates = wait(client, project_id)["state"]["candidates"]
    with app() as client:
        assert answer(client, project_id, "parts", candidates)["step"] == "definitions"


def test_wrong_requests_are_refused(client):
    project_id = client.post("/api/projects", json={"title": "Katlanır Kanat", "text": TEXT}).json()["id"]
    wait(client, project_id)
    post = lambda path, body=None: client.post(f"/api/projects/{project_id}/{path}", json=body).status_code  # noqa: E731
    assert post("answer", {"step": "parts", "answer": []}) == 422
    assert post("answer", {"step": "plan", "answer": {"independent": ["gövde"]}}) == 409
    assert post("reopen/claims") == 409 and post("share") == 409 and post("retry") == 409
    assert client.get(f"/api/projects/{project_id}/word").status_code == 409
    assert client.get("/api/projects/00000000-0000-0000-0000-000000000000").status_code == 404
    assert client.post("/api/projects", json={"title": "x", "text": "kısa"}).status_code == 422


def test_rewrite_delete_and_file_reading(client):
    project_id = client.post("/api/projects", json={"title": "Katlanır Kanat", "text": TEXT}).json()["id"]
    wait(client, project_id)
    result = client.post(f"/api/projects/{project_id}/rewrite", json={"name": "pim", "text": "tutan pim", "direction": "kısa"}).json()
    assert result == {"text": "yeniden yazılan pim", "warnings": [], "is_safe": True}
    assert client.delete(f"/api/projects/{project_id}").status_code == 204
    assert client.get("/api/projects").json() == []

    document = docx.Document()
    document.add_paragraph("Buluşçu: 12345678901, 0532 123 45 67")
    document.add_table(1, 2).rows[0].cells[0].text = "gövde"
    content = io.BytesIO()
    document.save(content)
    read = client.post("/api/projects/read-file", files={"file": ("rapor.docx", content.getvalue())}).json()
    assert "[KİMLİK NO]" in read["text"] and "[TELEFON]" in read["text"] and "gövde" in read["text"]
    for name, data in (("a.exe", b"x"), ("a.docx", b"broken"), ("a.txt", b"  "), ("a.txt", b"\xff\xfe\xfa")):
        assert client.post("/api/projects/read-file", files={"file": (name, data)}).status_code == 422


def test_excluded_patent_is_not_shown_to_the_model(client):
    body = {"title": "Katlanır Kanat", "text": TEXT, "exclude_patents": ["P0002"]}
    project_id = client.post("/api/projects", json=body).json()["id"]
    project = answer(client, project_id, "parts", wait(client, project_id)["state"]["candidates"])
    patents = {r["patent"] for s in project["state"]["suggestions"] for r in s["records"]}
    assert patents == {"P0001"}


def test_drawing_gets_the_numerals_of_the_claims(client):
    project = complete(client)
    base = f"/api/projects/{project['id']}/figures"
    picture = io.BytesIO()
    Image.new("RGB", (400, 900), "white").save(picture, "PNG")
    figure = client.post(base, files={"file": ("a.png", picture.getvalue())}).json()[0]
    body = {"caption": "Kanadın görünümü", "marks": [{"name": "gövde", "x": 0.5, "y": 0.5}]}
    assert client.put(f"{base}/{figure['id']}", json=body).json()[0]["marks"] == body["marks"]

    sections = client.get(f"/api/projects/{project['id']}").json()["state"]["specification"]
    assert ["Şekil 1: Kanadın görünümü"] in [section["paragraphs"] for section in sections]
    document = docx.Document(io.BytesIO(client.get(f"/api/projects/{project['id']}/word").content))
    assert len(document.inline_shapes) == 1 and any(p.text == "Şekil 1" for p in document.paragraphs)

    assert client.get(f"{base}/{figure['id']}").headers["content-type"] == "image/png"
    assert client.post(base, files={"file": ("a.png", b"not a picture")}).status_code == 422
    assert client.put(f"{base}/999", json=body).status_code == 404
    assert client.delete(f"{base}/{figure['id']}").json() == []


def test_corporate_use_of_a_name(client):
    search = client.app.state.search
    assert search.term_status("Kanat")["patents"] == 2
    unknown = search.term_status("kanatlar")
    assert unknown["patents"] == 0 and unknown["alternatives"][0] == {"name": "kanat", "patents": 2}
