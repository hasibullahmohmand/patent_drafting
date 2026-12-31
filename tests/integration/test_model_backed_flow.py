"""The workflow with a model behind it: checked quotes, drawings, parts, two-branch definitions."""

import base64
from pathlib import Path

import pytest
from patent_api.db.connection import connect_database
from patent_api.main import (
    AnalysisReviewRequest,
    CreateProjectRequest,
    PersistentWorkspaceService,
    TerminologyReviewRequest,
    _derived_visual_role,
)
from patent_api.repositories.project_repository import PostgresProjectRepository

from packages.drafting.claims import ProtectionTarget
from packages.governance.security import DataClassification
from packages.models.llm_gateway import OpenRouterLLMProvider
from packages.rag.representations import SearchRepresentationService
from tests.integration.fake_model import SUMMARY, FakeModel

ACTOR = "expert"

PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)
TEXT = (
    "Sensör (12) akış hattındaki sıcaklığı ölçer.\n\n"
    "Gövde (40) sensörü taşır.\n\n"
    "Kablo (55) sensörün verisini taşır."
)


@pytest.fixture
def model(monkeypatch) -> FakeModel:
    fake = FakeModel()
    monkeypatch.setattr(
        OpenRouterLLMProvider,
        "generate_json",
        lambda self, request, *, timeout_seconds: fake.generate_json(
            self, request, timeout_seconds=timeout_seconds
        ),
    )
    for key, value in {
        "PATENT_LLM_PROVIDER": "openrouter",
        "OPENROUTER_API_KEY": "test",
        "OPENROUTER_GENERATOR_MODEL": "firma/model",
        "OPENROUTER_VISION_MODEL": "firma/model",
        "OPENROUTER_BUDGET_USD": "5",
        "OPENROUTER_GENERATOR_SEES_IMAGES": "1",
        "PATENT_SHARE_CORPORATE_DEFINITIONS": "1",
        "PATENT_LLM_PARALLEL": "1",
        "PATENT_RETRIEVAL_MODE": "bm25",
    }.items():
        monkeypatch.setenv(key, value)
    return fake


@pytest.fixture
def service(
    representation_environment, isolated_database_settings, model, tmp_path: Path
) -> PersistentWorkspaceService:
    factory, import_id = representation_environment
    SearchRepresentationService(factory).build_import(import_id, persist=True)
    return PersistentWorkspaceService(isolated_database_settings, storage_root=tmp_path / "s")


def _advance(service) -> dict:
    return service.advance_workflow_via_langgraph(project_key="B-1", actor_id=ACTOR)


def _start(service, *, known_patent: str | None = None) -> None:
    service.create_project(
        CreateProjectRequest(
            project_key="B-1",
            title="Akış hattı ölçümü",
            data_classification=DataClassification.PUBLIC,
            known_patent=known_patent,
        ),
        actor_id=ACTOR,
    )
    for name, data, role in (
        ("bildirim.txt", TEXT.encode(), "invention_disclosure"),
        ("sekil.png", PIXEL, "technical_drawing"),
    ):
        service.upload_and_parse_source(
            project_key="B-1", file_name=name, content=data, actor_id=ACTOR, source_role=role
        )
    _advance(service)


def _elements(service) -> dict[str, dict]:
    analysis = service.get_analysis(project_key="B-1", actor_id=ACTOR)["analysis"]
    return {e["canonical_name"]: e for e in analysis["snapshot"]["elements"]}


def _artifact(service, kind: str) -> dict:
    with connect_database(service._settings) as conn:
        repo = PostgresProjectRepository(conn)
        project = repo.get_project_by_key("B-1")
        return repo.get_latest_agent_artifact(project_id=project["id"], artifact_type=kind)[
            "payload"
        ]


def _approve(service, **changes) -> None:
    service.review_analysis(
        project_key="B-1", review=AnalysisReviewRequest(**changes), actor_id=ACTOR
    )


def test_extraction_reads_the_drawing_and_drops_an_unproven_part(service, model):
    _start(service)
    request = next(r for r in model.requests if r.output_schema_name == "ExtractionOutput")
    assert request.prompt_version == "technical_extraction.v5" and len(request.images) == 1

    elements = _elements(service)
    assert "Lazer Modülü" not in elements
    flange = elements["Bağlantı Flanşı"]
    assert flange["evidence"][0]["evidence_type"] == "visual_observation"
    assert elements["Sensör"]["parent_element_id"] == elements["Gövde"]["element_id"]

    record = _artifact(service, "extraction_provenance")
    rejected = [c for c in record["evidence_checks"] if c["outcome"] == "rejected"]
    assert [c["name"] for c in rejected] == ["Lazer Modülü"]
    assert "Lazer modülü hattı tarar." in rejected[0]["note"]
    assert record["excluded_candidates"][0]["name"] == "Kompresör"
    assert record["figures_sent"] == ["sekil.png"]


def test_definition_has_two_separate_origins_and_is_written_once(service, model):
    _start(service)
    _approve(service)
    _advance(service)
    sensor = _elements(service)["Sensör"]["element_id"]
    proposal = _artifact(service, "element_definitions")["definitions_by_element"][sensor]
    assert proposal["general_concept_basis"] == "corporate_definitions"
    assert proposal["general"]["definition_ids"]
    assert "gövde (40)" in proposal["proposed_definition"].lower()
    assert proposal["proposed_definition"].endswith("sensör (12)")

    # Neither branch saw the other one's material.
    general = next(r for r in model.requests if r.output_schema_name == "GeneralDefinitionsOutput")
    case = next(r for r in model.requests if r.output_schema_name == "CaseDefinitionsOutput")
    assert "Sıcaklığı ölçen sensör" in general.user_prompt
    assert "akış hattındaki sıcaklığı ölçer.\n" not in general.user_prompt.split("kurumsal")[1]
    assert "Sıcaklığı ölçen sensör" not in case.user_prompt

    # The expert sees the joined wording as the open proposal.
    decisions = service.list_retrieval_and_terminology(project_key="B-1", actor_id=ACTOR)[
        "terminology_decisions"
    ]
    newest = max(
        (d for d in decisions if d["element_id"] == sensor), key=lambda d: d["version_number"]
    )
    assert newest["status"] == "proposed"
    assert newest["definition_text"] == proposal["proposed_definition"]

    asked = len(model.requests)
    _advance(service)
    assert len(model.requests) == asked


def test_summary_and_approved_definitions_reach_the_claims_and_the_specification(service, model):
    _start(service)
    snapshot = service.get_analysis(project_key="B-1", actor_id=ACTOR)["analysis"]["snapshot"]
    assert snapshot["summary"] == SUMMARY
    flange = _elements(service)["Bağlantı Flanşı"]["element_id"]
    edited = f"{SUMMARY} Kablo veriyi taşır."
    _approve(service, updated_functions={flange: "Gövdeyi hatta bağlar."}, summary=edited)
    _advance(service)
    proposals = _artifact(service, "element_definitions")["definitions_by_element"]
    for element_id, proposal in proposals.items():
        service.review_terminology(
            project_key="B-1",
            payload=TerminologyReviewRequest(
                element_id=element_id,
                canonical_term=proposal["canonical_term"],
                definition_text=proposal["proposed_definition"]
                or proposal["case_specific_definition"],
                decision="approved",
            ),
            actor_id=ACTOR,
        )
    _advance(service)
    offered = service.get_strategy_alternatives(project_key="B-1", actor_id=ACTOR)
    assert offered["planned"] and len(offered["alternatives"]) == 1
    plan = offered["alternatives"][0]
    asked = len(model.requests)
    _advance(service)
    assert len(model.requests) == asked  # an unchanged plan is not written again
    draft = service.approve_strategy_and_assemble(
        project_key="B-1",
        targets=tuple(ProtectionTarget.model_validate(t, strict=False) for t in plan["targets"]),
        actor_id=ACTOR,
    )
    assert draft["validation"]["passed"], draft["validation"]
    service.approve_final_draft(project_key="B-1", actor_id=ACTOR)
    _advance(service)
    spec = service.get_specification(project_key="B-1", actor_id=ACTOR)["specification"]
    detail = next(s for s in spec["sections"] if s["section_key"] == "detailed_description")
    sensor = proposals[_elements(service)["Sensör"]["element_id"]]["proposed_definition"]
    assert "Sensör (12)" in detail["content"]
    written = [r for r in model.requests if r.output_schema_name == "SpecificationBodyLLMOutput"]
    assert sensor in written[-1].user_prompt and edited in written[-1].user_prompt
    background = next(s for s in spec["sections"] if s["section_key"] == "background")
    assert "Dayanaksız" not in background["content"] and "Dayanaksız" in background["notes"][0]
    first, second = (c["assembled_text"] for c in draft["draft"]["claims"][:2])
    assert " içeren, " in first
    assert first.endswith("ile karakterize edilen bir akış hattı ölçüm sistemi.")
    assert second.endswith("istem 1'deki gibi bir akış hattı ölçüm sistemi.")
    asked = [r for r in model.requests if r.prompt_version == "claim_generation.v4"][-1]
    assert edited in asked.user_prompt and sensor in asked.user_prompt
    assert spec["validation_summary"]["passed"], spec["validation_summary"]


@pytest.mark.parametrize("told_at", ["start", "review"])
def test_an_invention_already_in_the_corpus_does_not_find_itself(service, model, told_at):
    _start(service, known_patent="P0001" if told_at == "start" else None)
    _approve(service, **({"known_patent": "p0001"} if told_at == "review" else {}))
    _advance(service)
    runs = service.list_retrieval_and_terminology(project_key="B-1", actor_id=ACTOR)[
        "retrieval_runs"
    ]
    assert runs and all(r["query_payload"]["excluded_patents"] == ["P0001.xlsx"] for r in runs)
    assert not [c for r in runs for c in r["results"] if c["source_file_name"] == "P0001.xlsx"]


def test_corporate_definitions_stay_home_without_permission(service, model, monkeypatch, tmp_path):
    monkeypatch.setenv("PATENT_SHARE_CORPORATE_DEFINITIONS", "0")
    closed = PersistentWorkspaceService(service._settings, storage_root=tmp_path / "s")
    _start(closed)
    _approve(closed)
    _advance(closed)
    assert "GeneralDefinitionsOutput" not in model.names()
    assert not [r for r in model.requests if "Sıcaklığı ölçen sensör" in r.user_prompt]
    proposals = _artifact(closed, "element_definitions")["definitions_by_element"].values()
    assert all(p["general_concept_definition"] is None for p in proposals)
    assert any("izin verilmedi" in p["general"]["note"] for p in proposals)


def test_cross_encoder_orders_the_corporate_records(service, monkeypatch, tmp_path):
    class LongestFirst:
        name = "test-cross-encoder"

        def scores(self, query: str, texts: tuple[str, ...]) -> tuple[float, ...]:
            return tuple(float(len(t)) for t in texts)

    monkeypatch.setattr(
        "patent_api.services.corporate_retrieval._configured_reranker", LongestFirst
    )
    reading = PersistentWorkspaceService(service._settings, storage_root=tmp_path / "s")
    _start(reading)
    _approve(reading)
    _advance(reading)
    runs = reading.list_retrieval_and_terminology(project_key="B-1", actor_id=ACTOR)[
        "retrieval_runs"
    ]
    assert {r["query_payload"]["reranker"] for r in runs} == {"test-cross-encoder"}
    lists = [[c["rerank_score"] for c in r["results"]] for r in runs]
    assert max(map(len, lists)) > 1
    assert all(scores == sorted(scores, reverse=True) for scores in lists)


def test_nothing_is_asked_because_answers_arrive_as_a_document(service, model):
    _start(service)
    asked = service.list_or_generate_questions(project_key="B-1", actor_id=ACTOR)
    assert asked == {"questions": [], "has_blocking_gaps": False}
    assert "reconciliation" not in " ".join(r.prompt_version for r in model.requests)


def test_search_scope_is_chosen_kept_and_widened(service, model):
    _start(service)
    _approve(service)
    _advance(service)

    def runs() -> list[dict]:
        listing = service.list_retrieval_and_terminology(project_key="B-1", actor_id=ACTOR)
        newest: dict[str, dict] = {}
        for run in listing["retrieval_runs"]:
            newest.setdefault(run["element_id"], run)
        return list(newest.values())

    assert {r["query_payload"]["search_scope"] for r in runs()} == {"nearest"}
    for run in runs():
        near = {p["file_name"] for p in run["query_payload"]["selected_patents"]}
        found = {c["source_file_name"] for c in run["results"]} - {None}
        assert run["query_payload"]["widened"] or found <= near

    out = service.run_corporate_retrieval(project_key="B-1", actor_id=ACTOR, search_scope="all")
    assert out["reused_elements"] == []
    _advance(service)
    assert {r["query_payload"]["search_scope"] for r in runs()} == {"all"}


def test_image_route_serves_pictures_of_the_project_only(service, model):
    _start(service)
    state = service.list_sources(project_key="B-1", actor_id=ACTOR)
    keys = {s["file_name"]: s["source_key"] for s in state["sources"]}
    path, media_type = service.source_image(
        project_key="B-1", source_key=keys["sekil.png"], actor_id=ACTOR
    )
    assert media_type == "image/png" and path.read_bytes() == PIXEL
    with pytest.raises(KeyError):
        service.source_image(project_key="B-1", source_key=keys["bildirim.txt"], actor_id=ACTOR)


@pytest.mark.parametrize(
    ("caption", "role"),
    [
        ("Şekil 11: Akış yönlendirme kanalları (14)", "technical_drawing"),
        ("Şekil 8: EP2690318B1 – Direct drive rotation device", "prior_art_reference"),
        ("Şekil 3: Tekniğin bilinen durumunda kullanılan kelepçe", "prior_art_reference"),
        ("Şekil 1.", "reference_specification"),
        ("", "reference_specification"),
    ],
)
def test_later_report_drawing_belongs_to_the_invention_unless_a_patent_is_named(caption, role):
    assert _derived_visual_role("research_report", caption) == role


def test_expert_chooses_the_patents_to_search_in(service, model):
    _start(service)
    with pytest.raises(ValueError, match="Approved technical analysis"):
        service.nearest_patents(project_key="B-1", actor_id=ACTOR)
    _approve(service)
    _advance(service)
    listed = service.nearest_patents(project_key="B-1", actor_id=ACTOR)["patents"]
    assert listed and listed[0]["rank"] == 1 and listed[0]["element_names"]
    wanted = listed[-1]["file_name"]
    with pytest.raises(ValueError, match="Choose at least one"):
        service.run_corporate_retrieval(
            project_key="B-1", actor_id=ACTOR, search_scope="chosen", chosen_patents=("yok.xlsx",)
        )
    service.run_corporate_retrieval(
        project_key="B-1", actor_id=ACTOR, search_scope="chosen", chosen_patents=(wanted,)
    )
    _advance(service)  # The workflow keeps the expert's choice.
    listing = service.list_retrieval_and_terminology(project_key="B-1", actor_id=ACTOR)
    newest = {}
    for run in listing["retrieval_runs"]:
        newest.setdefault(run["element_id"], run)
    for run in newest.values():
        assert run["query_payload"]["search_scope"] == "chosen"
        assert {c["source_file_name"] for c in run["results"]} <= {wanted, "", None}


def test_expert_feedback_reaches_the_extraction(service, model):
    _start(service)
    first = next(r for r in model.requests if r.output_schema_name == "ExtractionOutput")
    assert SUMMARY in first.user_prompt and "Uzman geri bildirimi" not in first.user_prompt
    out = service.run_extraction(
        project_key="B-1", actor_id=ACTOR, feedback="Kablo ayrı unsur olmasın."
    )
    assert out
    again = [r for r in model.requests if r.output_schema_name == "ExtractionOutput"][-1]
    assert "Uzman geri bildirimi: Kablo ayrı unsur olmasın." in again.user_prompt
    assert "Önceki liste:" in again.user_prompt and "Sensör" in again.user_prompt
    assert _artifact(service, "extraction_provenance")["feedback"] == "Kablo ayrı unsur olmasın."


def test_a_refused_definition_gets_one_second_chance(service, model, monkeypatch):
    from tests.integration import fake_model

    plain = fake_model.answer
    refused = []

    def first_time_wrong(request):
        out = plain(request)
        if request.output_schema_name == "CaseDefinitionsOutput" and (
            "düzeltilecek" not in request.user_prompt
        ):
            refused.append(request)
            for item in out["definitions"]:
                item.update(sufficient=True, case_definition="99 bar basınçta çalışan")
        return out

    monkeypatch.setattr(fake_model, "answer", first_time_wrong)
    _start(service)
    _approve(service)
    _advance(service)
    sensor = _elements(service)["Sensör"]["element_id"]
    proposal = _artifact(service, "element_definitions")["definitions_by_element"][sensor]
    assert refused and "99" not in proposal["proposed_definition"]
    assert proposal["case"]["note"] is None


def test_the_model_reads_the_documents_whole_and_writes_all_definitions_in_one_request(
    service, model
):
    _start(service)
    extraction = next(r for r in model.requests if r.output_schema_name == "ExtractionOutput")
    # Short sentence numbers instead of long internal ids, and one block per document.
    assert "[P1] " in extraction.user_prompt and ":para:" not in extraction.user_prompt
    # The names that several corporate patents use are offered to the model.
    _approve(service)
    _advance(service)
    asked = [r for r in model.requests if r.output_schema_name == "CaseDefinitionsOutput"]
    assert len(asked) == 1
    for element in _elements(service).values():
        assert f'"ad": "{element["canonical_name"]}"' in asked[0].user_prompt
    # A definition is written from the documents, not only from the sentence behind an element.
    assert extraction.user_prompt.split("[P1] ")[1].split("\n")[0] in asked[0].user_prompt


def test_the_expert_can_ask_for_a_different_claim_plan(service, model):
    _start(service)
    with pytest.raises(ValueError, match="Approved technical analysis"):
        service.plan_claims(project_key="B-1", actor_id=ACTOR)
    _approve(service)
    service.plan_claims(project_key="B-1", actor_id=ACTOR)
    service.plan_claims(project_key="B-1", actor_id=ACTOR, feedback="Kabloyu 1. isteme al.")
    request = model.requests[-1]
    assert request.output_schema_name == "ClaimPlanLLMOutput"
    assert "Kabloyu 1. isteme al." in request.user_prompt and "şimdiki_plan" in request.user_prompt
    assert service.get_strategy_alternatives(project_key="B-1", actor_id=ACTOR)["planned"]


def test_an_analysis_approved_without_numbers_gets_them_and_keeps_its_terms(
    service, model, monkeypatch
):
    _start(service)
    with monkeypatch.context() as older:
        older.setattr("patent_api.main.with_numerals", lambda snapshot, **_: snapshot)
        _approve(service)
    flange = _elements(service)["Bağlantı Flanşı"]
    assert flange["reference_numbers"] == []
    _advance(service)
    service.review_terminology(
        project_key="B-1",
        payload=TerminologyReviewRequest(
            element_id=flange["element_id"],
            canonical_term="Bağlantı Flanşı",
            definition_text="Hattı gövdeye bağlayan bir Bağlantı Flanşı",
            decision="approved",
        ),
        actor_id=ACTOR,
    )

    service.review_analysis(project_key="B-1", review=AnalysisReviewRequest(), actor_id=ACTOR)
    assert _elements(service)["Bağlantı Flanşı"]["reference_numbers"] == ["56"]
    assert _elements(service)["Sensör"]["reference_numbers"] == ["12"]
    _advance(service)
    decisions = service.list_retrieval_and_terminology(project_key="B-1", actor_id=ACTOR)[
        "terminology_decisions"
    ]
    newest = max(
        (d for d in decisions if d["element_id"] == flange["element_id"]),
        key=lambda d: d["version_number"],
    )
    assert newest["status"] == "approved"
    assert newest["definition_text"] == "Hattı gövdeye bağlayan bir Bağlantı Flanşı (56)"
