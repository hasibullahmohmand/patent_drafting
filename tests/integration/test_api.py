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
from PIL import Image, ImageDraw
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from packages.rag.clean_data import COLUMNS, build
from packages.rag.corporate_search import CorporateSearch
from patent_api.config import Settings
from patent_api.db.connection import open_pool
from patent_api.db.load import load
from patent_api.main import create_app
from patent_api.repositories.corporate import DatabaseSearch, WithoutMemory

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
            request = messages[min(1, len(messages) - 1)].content
            if isinstance(request, list):  # text and a picture
                request = request[1]["text"]
            name = request.split("Unsur: ")[1].split("\n")[0] if "Unsur: " in request else "kanat"
            data = {
                "FoundElements": {"elements": [{"name": n, "function": "işlevi", "sentence": 1} for n in ("gövde", "kanat", "menteşe")]},
                "TidyList": {"rows": [{"number": 1, "name": "gövde"}]},
                "NameMatches": {"rows": []},
                "Subjects": {"rows": []},
                "PartNames": {"names": ["pim"] if "pim" in request.lower() else []},
                "Description": {"function": "kanadı kilitler", "sentence": 1},
                "Looks": {"parts": []}, "AreaNumber": {"number": 1 if 'the part "kanat"' in request else 0},
                "AreaNumbers": {"parts": [{"name": "kanat", "number": 1}]},
                "Questions": {"questions": ["Kanat kaç derece dönüyor?"]},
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


def approve_parts(client, project_id, parts):
    assert answer(client, project_id, "parts", parts)["step"] == "questions"
    return choose_patents(client, answer(client, project_id, "questions", []))


def choose_patents(client, project):
    """All similar patents are accepted; there is no such step without a similar patent."""
    if project["step"] != "patents":
        return project
    return answer(client, project["id"], "patents", {"chosen": [p["code"] for p in project["state"]["patents"]]})


def complete(client, changed="uzmanın yazdığı gövde"):
    project_id = client.post("/api/projects", json={"title": "Katlanır Kanat", "text": TEXT, "documents": ["rapor.docx"]}).json()["id"]
    project = wait(client, project_id)
    assert project["step"] == "parts" and project["status"] == "waiting"
    project = approve_parts(client, project_id, project["state"]["candidates"])
    chosen = [{"name": s["name"], "text": s["options"][-1]["text"], "source_ids": s["options"][-1].get("source_ids", [])} for s in project["state"]["suggestions"]]
    chosen[0]["text"] = changed
    project = answer(client, project_id, "definitions", chosen)
    project = answer(client, project_id, "plan", {**project["state"]["plan"], "style": "two_part"})
    project = answer(client, project_id, "claims", project["state"]["claims"])
    assert project["step"] == "specification"
    return approve_specification(client, project)


def approve_specification(client, project):
    """The expert fills in the open fields and approves the description."""
    sections = [{**s, "paragraphs": ["Uzman bu alanı doldurdu." if "[UZMAN" in p else p for p in s["paragraphs"]]}
                for s in project["state"]["specification"]]
    return answer(client, project["id"], "specification", sections)


def test_database_search_finds_the_same_as_the_file_search(pool, clean_table):
    files, database = CorporateSearch(clean_table, LetterEmbedder()), DatabaseSearch(pool, LetterEmbedder())
    for name, function, excluded in [("kanat", "katlanır", set()), ("kanat", "katlanır", {"P0002"}), ("pervane", "döner", set())]:
        expected = files.search(name, function=function, exclude_patents=excluded)
        found = database.search(name, function=function, exclude_patents=excluded)
        assert [r.source_id for r in found] == [r.source_id for r in expected]
        assert {r.source_id for r in found} == {r.source_id for r in expected}
        assert not any(r.patent in excluded for r in found)


def test_definition_context_survives_documents_sharing_a_patent_code(pool, tmp_path):
    rows = [
        ("2", "lazer", "parçaları hizalayan lazer", "", "montaj fikstürü", "P0005_a.xlsx", "lazer, fikstür"),
        ("2", "lazer", "metal tozunu eriten lazer", "", "eklemeli imalat", "P0005_b.xlsx", "lazer, toz haznesi"),
    ]
    pd.DataFrame(rows, columns=list(COLUMNS)).to_excel(tmp_path / "raw.xlsx", index=False)
    table = tmp_path / "context.csv"
    build(tmp_path / "raw.xlsx").to_csv(table, index=False, encoding="utf-8-sig")
    assert load(pool, str(table), LetterEmbedder()) == (1, 2)
    search = DatabaseSearch(pool, LetterEmbedder())
    assert search.search("lazer", title="montaj fikstürü", other_elements=["fikstür"])[0].title == "montaj fikstürü"
    assert search.search("lazer", title="eklemeli imalat", other_elements=["toz haznesi"])[0].title == "eklemeli imalat"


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
        assert approve_parts(client, project_id, candidates)["step"] == "definitions"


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
    project = approve_parts(client, project_id, wait(client, project_id)["state"]["candidates"])
    patents = {r["patent"] for s in project["state"]["suggestions"] for r in s["records"]}
    assert patents == {"P0001"}


def test_drawing_gets_the_numerals_of_the_claims(client):
    project = complete(client)
    base = f"/api/projects/{project['id']}/figures"
    picture = io.BytesIO()
    Image.new("RGB", (400, 900), "white").save(picture, "PNG")
    figure = client.post(base, files={"file": ("a.png", picture.getvalue())}).json()[0]
    body = {"caption": "Kanadın görünümü", "marks": [{"name": "gövde", "x": 0.5, "y": 0.5, "suggested": False}]}
    assert client.put(f"{base}/{figure['id']}", json=body).json()[0]["marks"] == body["marks"]

    sections = client.get(f"/api/projects/{project['id']}").json()["state"]["specification"]
    assert ["Şekil 1: Kanadın görünümü"] in [section["paragraphs"] for section in sections]
    document = docx.Document(io.BytesIO(client.get(f"/api/projects/{project['id']}/word").content))
    assert len(document.inline_shapes) == 1 and any(p.text.startswith("Şekil 1") for p in document.paragraphs)

    assert client.get(f"{base}/{figure['id']}").headers["content-type"] == "image/png"
    assert client.post(base, files={"file": ("a.png", b"not a picture")}).status_code == 422
    assert client.put(f"{base}/999", json=body).status_code == 404
    assert client.delete(f"{base}/{figure['id']}").json() == []


def test_corporate_use_of_a_name(client):
    search = client.app.state.search
    assert search.term_status("Kanat")["patents"] == 2
    unknown = search.term_status("kanatlar")
    assert unknown["patents"] == 0 and unknown["alternatives"][0] == {"name": "kanat", "patents": 2}


def test_questions_go_to_the_inventor_and_come_back_as_a_word_file(client):
    project_id = client.post("/api/projects", json={"title": "Katlanır Kanat", "text": TEXT}).json()["id"]
    base = f"/api/projects/{project_id}"
    assert client.get(f"{base}/questions/word").status_code == 409
    project = answer(client, project_id, "parts", wait(client, project_id)["state"]["candidates"])
    question = project["state"]["questions"][-1]["question"]

    document = docx.Document(io.BytesIO(client.get(f"{base}/questions/word").content))
    table = next(t for t in document.tables if question in t.cell(0, 0).text)
    table.cell(1, 0).text = "Kanat pim ile kilitlenerek doksan derece dönüyor. a@b.com"
    filled = io.BytesIO()
    document.save(filled)
    read = client.post(f"{base}/questions/word", files={"file": ("cevap.docx", filled.getvalue())}).json()["answers"]
    assert read[-1]["answer"].startswith("Kanat pim ile") and "[E-POSTA]" in read[-1]["answer"]
    for wrong in (b"broken", empty_word()):
        assert client.post(f"{base}/questions/word", files={"file": ("a.docx", wrong)}).status_code == 422

    assert client.post(f"{base}/reopen/revision").status_code == 409
    project = answer(client, project_id, "questions", read)
    assert project["step"] == "revision" and "pim" in project["state"]["changed"]
    assert "pim" in [term["name"] for term in client.get(f"{base}/terms").json()]
    assert choose_patents(client, answer(client, project_id, "revision", project["state"]["revised"]))["step"] == "definitions"


def empty_word():
    output = io.BytesIO()
    docx.Document().save(output)
    return output.getvalue()


def test_drawings_are_found_in_the_report(client):
    document = docx.Document()
    document.add_paragraph("Gövde kanadı taşıyor.")
    for size in ((500, 400), (60, 60)):  # a drawing and a logo
        picture = io.BytesIO()
        Image.new("RGB", size, "gray").save(picture, "PNG")
        document.add_picture(picture)
    content = io.BytesIO()
    document.save(content)
    read = client.post("/api/projects/read-file", files={"file": ("rapor.docx", content.getvalue())}).json()
    assert [p["role"] for p in read["pictures"]] == ["unknown"]  # not one of the company templates

    page = io.BytesIO()
    Image.new("RGB", (500, 400), "gray").save(page, "PDF")
    from patent_api.services.document_pictures import pictures
    assert len(pictures("rapor.pdf", page.getvalue())) == 1


def test_report_decides_the_first_proposal_of_the_roles(client):
    elements = [{"number": 1, "text": "kanadı taşıyan gövde", "novelty": False, "inventive_step": False},
                {"number": 2, "text": "kanadı katlayan menteşe", "novelty": True, "inventive_step": True}]
    body = {"title": "Katlanır Kanat", "text": TEXT, "report": elements, "report_documents": ["US1234567"]}
    project = wait(client, client.post("/api/projects", json=body).json()["id"])
    assert {p["name"]: p["role"] for p in project["state"]["candidates"]} == {"gövde": "known", "menteşe": "new", "kanat": ""}
    assert {p["name"]: p["report_numbers"] for p in project["state"]["candidates"]} == {"gövde": [1], "menteşe": [2], "kanat": [1, 2]}


def test_report_without_positive_decision_waits_for_explained_expert_override(client):
    report = [{"number": n, "text": name, "novelty": False, "inventive_step": False,
               "verdict": "Yenilik ve buluş basamağı içermediği değerlendirilmiştir."}
              for n, name in enumerate(("gövde", "menteşe", "kanat"), start=1)]
    project = wait(client, client.post("/api/projects", json={"title": "Test sistemi", "text": TEXT, "report": report}).json()["id"])
    project = approve_parts(client, project["id"], project["state"]["candidates"])
    chosen = [{"name": s["name"], "text": s["options"][-1]["text"], "source_ids": s["options"][-1].get("source_ids", [])}
              for s in project["state"]["suggestions"]]
    project = answer(client, project["id"], "definitions", chosen)
    assert project["state"]["plan"]["new"] == [] and project["state"]["plan_warnings"]
    plan = {"independent": [c["name"] for c in chosen], "new": [chosen[0]["name"]]}
    url = f"/api/projects/{project['id']}"
    assert client.post(f"{url}/answer", json={"step": "plan", "answer": plan}).status_code == 422
    assert client.get(url).json()["status"] == "waiting"
    reason = "Uzman yeni dayanak belgeyle koruma tercihini güncelledi."
    project = answer(client, project["id"], "plan", {**plan, "decision_reason": reason})
    assert project["state"]["plan_decision_reason"] == reason
    assert all(feature["novelty"] is False for feature in project["state"]["report"])


def test_selected_source_ids_are_validated_and_saved_in_history(client):
    project = wait(client, client.post("/api/projects", json={"title": "Test sistemi", "text": TEXT}).json()["id"])
    project = approve_parts(client, project["id"], project["state"]["candidates"])
    chosen = [{"name": s["name"], "text": s["options"][-1]["text"], "source_ids": s["options"][-1].get("source_ids", [])}
              for s in project["state"]["suggestions"]]
    assert any(c["source_ids"] for c in chosen)
    invalid = [{**chosen[0], "source_ids": ["P9999-R999"]}, *chosen[1:]]
    url = f"/api/projects/{project['id']}"
    assert client.post(f"{url}/answer", json={"step": "definitions", "answer": invalid}).status_code == 422
    assert client.get(url).json()["status"] == "waiting"
    project = answer(client, project["id"], "definitions", chosen)
    history = client.get(f"{url}/history").json()["definitions"]
    assert {r["element_name"]: r["source_ids"] for r in history} == {r["name"]: r["source_ids"] for r in chosen}


def test_model_proposes_places_and_only_accepted_ones_are_exported(client):
    project = complete(client)
    base = f"/api/projects/{project['id']}"
    picture = io.BytesIO()
    page = Image.new("RGB", (400, 400), "white")
    ImageDraw.Draw(page).rectangle((20, 20, 100, 100), outline="black", width=3)
    page.save(picture, "PNG")
    figure = client.post(f"{base}/figures", files={"file": ("a.png", picture.getvalue())}).json()[0]
    accepted = {"name": "gövde", "x": 0.9, "y": 0.9, "suggested": False}
    client.put(f"{base}/figures/{figure['id']}", json={"marks": [accepted]})

    read = client.post(f"{base}/figures/{figure['id']}/read").json()[0]
    assert read["marks"][0] == accepted and [m["name"] for m in read["marks"]] == ["gövde", "kanat"]
    assert abs(read["marks"][1]["x"] - 0.15) < 0.02 and read["marks"][1]["suggested"]

    from patent_api.services.figures import with_numerals
    references = client.get(base).json()["state"]["references"]
    with Image.open(io.BytesIO(with_numerals(picture.getvalue(), read["marks"], references))) as page:
        assert page.crop((30, 30, 90, 90)).getcolors() == [(3600, (255, 255, 255))]  # the proposal is not there
        assert len(page.crop((320, 320, 400, 400)).getcolors()) > 1


def test_picture_becomes_a_line_drawing_and_can_be_restored(client):
    project_id = client.post("/api/projects", json={"title": "Katlanır Kanat", "text": TEXT}).json()["id"]
    wait(client, project_id)
    base = f"/api/projects/{project_id}/figures"
    page = Image.new("RGB", (400, 400), "lightblue")
    page.paste("red", (100, 100, 300, 300))
    picture = io.BytesIO()
    page.save(picture, "PNG")
    figure = client.post(base, files={"file": ("a.png", picture.getvalue())}).json()[0]
    assert figure["is_line"] is False and figure["detail"] == 0
    url = f"{base}/{figure['id']}"
    before = client.get(url).content

    assert client.post(f"{url}/lines", json={"detail": 2}).json()[0]["detail"] == 2
    with Image.open(io.BytesIO(client.get(url).content)) as drawing:
        assert drawing.convert("RGB").getpixel((800, 800)) == (255, 255, 255)  # the red area is empty now
    client.post(f"{url}/lines", json={"detail": 1})
    client.post(f"{url}/lines", json={"detail": 0})
    assert client.get(url).content == before
    assert client.post(f"{url}/lines", json={"detail": 9}).status_code == 422
    assert client.post(f"{base}/999/lines", json={"detail": 1}).status_code == 404


def test_drawings_can_change_after_the_approval_without_running_the_model(client, model):
    project = complete(client)
    base = f"/api/projects/{project['id']}"
    picture = io.BytesIO()
    Image.new("RGB", (400, 400), "white").save(picture, "PNG")
    figure = client.post(f"{base}/figures", files={"file": ("a.png", picture.getvalue())}).json()[0]
    client.put(f"{base}/figures/{figure['id']}", json={"caption": "Kanat", "marks": []})
    after = client.get(base).json()
    assert after["status"] == "done" and after["state"]["specification_approved"]
    assert after["state"]["specification"][3]["paragraphs"] == ["Şekil 1: Kanat"]


def test_definitions_can_be_written_for_this_invention_when_there_are_records(client):
    project = wait(client, client.post("/api/projects", json={"title": "Katlanır Kanat", "text": TEXT}).json()["id"])
    project = approve_parts(client, project["id"], project["state"]["candidates"])
    url = f"/api/projects/{project['id']}/suggest"
    written = client.post(url, json={"name": "kanat"}).json()["options"]
    assert len(written) == 3 and all(option["source_ids"] == [] for option in written)
    assert client.post(url, json={"name": "yok"}).status_code == 404


def test_scanned_form_is_read_page_by_page(client, monkeypatch):
    pages = [Image.new("RGB", (800, 1100), color) for color in ("white", "gray")]
    scan = io.BytesIO()
    pages[0].save(scan, "PDF", save_all=True, append_images=pages[1:])
    file = {"file": ("form.pdf", scan.getvalue())}
    read = client.post("/api/projects/read-file", files=file).json()
    assert read["kind"] == "scan" and read["scanned_pages"] == 2 and read["text"] == ""

    monkeypatch.setattr("patent_api.routes.projects.read_scan", lambda llm, page: "Kapak yuvayı kapatır. a@b.com")
    text = client.post("/api/projects/read-scan?page=1", files=file).json()["text"]
    assert text == "Kapak yuvayı kapatır. [E-POSTA]"
    assert client.post("/api/projects/read-scan?page=2", files=file).status_code == 404
    assert client.post("/api/projects/read-text", json={"name": "form.pdf", "text": text}).json()["text"] == text


def test_cloud_model_is_used_only_for_projects_that_allow_it(client, model, monkeypatch):
    used = []

    class Cloud(Model):
        def with_structured_output(self, schema, include_raw):
            used.append(schema.__name__)
            return super().with_structured_output(schema, include_raw)

    body = {"title": "Katlanır Kanat", "text": TEXT}
    assert client.get("/api/status").json()["cloud_model"] == ""
    assert client.post("/api/projects", json={**body, "uses_cloud": True}).status_code == 409  # there is no key

    app = create_app(Settings(database_url=URL), model, LetterEmbedder(), cloud_llm=Cloud())
    with TestClient(app) as both:
        local = wait(both, both.post("/api/projects", json=body).json()["id"])
        both.post(f"/api/projects/{local['id']}/suggest", json={"name": "kanat"})
        assert used == [] and local["uses_cloud"] is False

        cloud = wait(both, both.post("/api/projects", json={**body, "uses_cloud": True}).json()["id"])
        assert cloud["step"] == "parts" and cloud["uses_cloud"] is True and "FoundElements" in used
        assert "PartNames" not in used  # a large model reads the text once
        assert cloud["state"]["left_out"] == {} and "TidyList" in used  # the web page needs it


def test_new_embedding_model_also_changes_the_approved_memory(client, pool, clean_table):
    class Other(LetterEmbedder):
        name = "other"

        def query(self, text):
            return np.roll(super().query(text), 1)

    project = complete(client)
    client.post(f"/api/projects/{project['id']}/share")
    with pytest.raises(RuntimeError, match="start.ps1"):
        DatabaseSearch(pool, Other()).check_model()
    load(pool, str(clean_table), Other())
    search = DatabaseSearch(pool, Other())
    search.check_model()
    with pool.connection() as connection:
        row = connection.execute("SELECT name_norm, text, embedding FROM approved_definitions WHERE is_shared LIMIT 1").fetchone()
    vector = row["embedding"].to_numpy() if hasattr(row["embedding"], "to_numpy") else np.asarray(row["embedding"])
    assert np.allclose(vector, Other().query(f"{row['name_norm']}: {row['text']}"), atol=1e-5)


def test_cloud_project_never_sees_the_approved_memory(client):
    project = complete(client)
    assert client.post(f"/api/projects/{project['id']}/share").status_code == 200
    search = client.app.state.search
    assert any(r.approved_memory for r in search.search("gövde", limit=50))
    records = WithoutMemory(search).search("gövde", limit=50)
    assert not any(r.approved_memory for r in records)


def test_any_question_and_answer_document_can_be_used(client):
    project_id = client.post("/api/projects", json={"title": "Katlanır Kanat", "text": TEXT}).json()["id"]
    answer(client, project_id, "parts", wait(client, project_id)["state"]["candidates"])
    document, output = docx.Document(), io.BytesIO()
    for line in ("Soru 1: Pim çelik mi?", "Cevap: Kanadı kilitleyen pim yay ile itiliyor. a@b.com", "Yay nereye bağlı?", "Yay gövdeye bağlanıyor"):
        document.add_paragraph(line)
    document.save(output)
    read = client.post(f"/api/projects/{project_id}/questions/word", files={"file": ("gorusme.docx", output.getvalue())}).json()
    assert read == {"answers": [], "said": "Kanadı kilitleyen pim yay ile itiliyor. [E-POSTA].\nYay gövdeye bağlanıyor."}
    given = [{"part": "", "kind": "general", "question": "Başka?", "answer": read["said"]}]
    assert "pim" in answer(client, project_id, "questions", given)["state"]["changed"]


def test_new_name_of_a_part_is_found_in_the_text(client):
    project_id = client.post("/api/projects", json={"title": "Katlanır Kanat", "text": TEXT}).json()["id"]
    parts = wait(client, project_id)["state"]["candidates"]
    parts = [{**p, "name": "mafsal", "text_name": "menteşe"} if p["name"] == "menteşe" else p for p in parts]
    state = answer(client, project_id, "parts", parts)["state"]
    assert any(e["name"] == "mafsal" and "mafsal (menteşe)" in e["evidence"] for e in state["elements"])


def test_a_picture_with_two_drawings_becomes_two_figures(client, monkeypatch):
    from patent_api.routes import projects as route
    from tests.unit.test_figure_split import LABELS, two_drawings

    project = complete(client)
    base = f"/api/projects/{project['id']}/figures"
    monkeypatch.setattr(route, "read_labels", lambda image: [dict(label, name="") for label in LABELS])
    monkeypatch.setattr(route, "label_meanings", lambda *args: {"5": "gövde", "PLATE": "kanat"})
    picture = io.BytesIO()
    two_drawings().save(picture, "PNG")
    client.post(base, files={"file": ("a.png", picture.getvalue())})
    for _ in range(2):  # a second time starts from the picture of the report and does not divide the parts again
        figures = client.post(f"{base}/prepare").json()
        assert [(f["number"], f["caption"], f["part_of"] is None) for f in figures] == [(1, "Gövde görünümü", True), (2, "Kanat görünümü", False)]
        monkeypatch.setattr(route, "label_meanings", lambda *args: pytest.fail("what was decided is not asked again"))
    word = docx.Document(io.BytesIO(client.get(f"/api/projects/{project['id']}/word").content))
    assert len(word.inline_shapes) == 2 and any(p.text == "Şekil 2: Kanat görünümü" for p in word.paragraphs)
    assert client.get(f"{base}/{figures[1]['id']}").status_code == 200
    left = client.delete(f"{base}/{figures[0]['id']}").json()
    assert [f["part_of"] for f in left] == [None]
    monkeypatch.setattr(route, "label_meanings", lambda llm, pictures, texts, parts: {"5": "gövde"} if texts == ["5"] else pytest.fail(str(texts)))
    assert len(client.post(f"{base}/prepare").json()) == 2  # the picture of the report was kept
