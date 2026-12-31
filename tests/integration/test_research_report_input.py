"""The three inputs of the process: research report, question-answer notes and drawings."""

import base64
from pathlib import Path

import pytest
from patent_api.db.connection import connect_database
from patent_api.db.migrations import discover_migrations, run_migrations
from patent_api.main import AnalysisReviewRequest, CreateProjectRequest, PersistentWorkspaceService

from packages.documents.parsing import DocumentParserService, ProjectSourceRegistry
from packages.documents.research_report import scope_report_spans, split_report_spans
from tests.integration.docx_files import write_docx

ACTOR = "expert"
PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)
REPORT: list[str | bytes] = [
    "YÖNETİCİ ÖZETİ",
    "Söz konusu buluş akış hattındaki basıncı ayarlar.",
    "Sensör (12) akış hattındaki basıncı ölçer.",
    "Valf (30) sistemde akışkan debisini sınırlar.",
    PIXEL,
    "Şekil 1: Sistem şematiği",
    "AMAÇ",
    "Bu çalışmanın amacı “Akış Hattı Basınç Ayar Sistemi” ile ilgili buluşu değerlendirmektir.",
    "ANAHTAR KELİMELER",
    "Rotor (97) manifold (98) lubricat*",
    "BULUŞTA YER ALAN UNSURLARIN MEVCUT PATENTLER İLE İLGİLİ İLİŞKİSİ",
    "US4620680A numaralı patent dokümanında bir kam anlatılır.",
    "Kompresör (70) havayı sıkıştırır.",
    PIXEL + b"2",
    "Şekil 2: US4620680A – Device for Carrying",
]


@pytest.fixture
def service(isolated_database_settings, tmp_path: Path) -> PersistentWorkspaceService:
    with connect_database(isolated_database_settings, autocommit=True) as conn:
        run_migrations(conn, discover_migrations(Path("deploy/migrations")))
    return PersistentWorkspaceService(isolated_database_settings, storage_root=tmp_path / "s")


def _start(service, tmp_path: Path) -> dict:
    service.create_project(CreateProjectRequest(project_key="R-1"), actor_id=ACTOR)
    report = write_docx(tmp_path / "rapor.docx", REPORT).read_bytes()
    for name, content, role in (
        ("rapor.docx", report, "research_report"),
        (
            "soru-cevap.txt",
            "S1) Vana (88) kullanılıyor mu?\n\nC1) Gövde (40) sensörü taşır.".encode(),
            "inventor_qa",
        ),
    ):
        service.upload_and_parse_source(
            project_key="R-1", file_name=name, content=content, actor_id=ACTOR, source_role=role
        )
    service.advance_workflow_via_langgraph(project_key="R-1", actor_id=ACTOR)
    return service.get_analysis(project_key="R-1", actor_id=ACTOR)["analysis"]["snapshot"]


def test_report_and_answers_are_enough(service, tmp_path):
    snapshot = _start(service, tmp_path)
    assert snapshot["title"] == "Akış Hattı Basınç Ayar Sistemi"
    numbers = {n for e in snapshot["elements"] for n in e["reference_numbers"]}
    assert {"12", "30", "40"} <= numbers
    # Search words, a cited patent and an open question are not parts of the invention.
    assert not {"97", "98", "70", "88"} & numbers


def test_figures_keep_their_own_caption_and_role(service, tmp_path):
    _start(service, tmp_path)
    listed = service.list_sources(project_key="R-1", actor_id=ACTOR)["sources"]
    roles = [s["source_role"] for s in listed if s["file_name"].startswith("docx_fig")]
    assert sorted(roles) == ["prior_art_reference", "technical_drawing"]


def test_expert_can_correct_the_title(service, tmp_path):
    _start(service, tmp_path)
    service.review_analysis(
        project_key="R-1",
        review=AnalysisReviewRequest(title="Bir Basınç Ayar Sistemi"),
        actor_id=ACTOR,
    )
    analysis = service.get_analysis(project_key="R-1", actor_id=ACTOR)["analysis"]
    assert analysis["snapshot"]["title"] == "Bir Basınç Ayar Sistemi"
    assert service.get_project("R-1", actor_id=ACTOR)["title"] == "Bir Basınç Ayar Sistemi"


def test_pictures_follow_the_text_order_not_the_file_names(tmp_path):
    content = [x for n in range(1, 12) for x in (PIXEL + bytes([n]), f"Şekil {n}: görünüm {n}")]
    path = write_docx(tmp_path / "a.docx", content)
    source, _ = ProjectSourceRegistry(tmp_path / "s").register_bytes(
        project_key="K", file_name="a.docx", content=path.read_bytes()
    )
    visuals = DocumentParserService().parse(source).extracted_visuals
    assert [v.caption for v in visuals] == [f"Şekil {n}: görünüm {n}" for n in range(1, 12)]


def test_the_word_system_is_not_the_word_claim(tmp_path):
    source, _ = ProjectSourceRegistry(tmp_path / "s").register_bytes(
        project_key="K",
        file_name="a.txt",
        content="Sistemde bir pompa vardır.\n\nPompa istemde korunur.".encode(),
    )
    spans = split_report_spans(DocumentParserService().parse(source).spans)
    assert [scope for _, scope in scope_report_spans(spans)] == ["invention", "protection_decision"]
