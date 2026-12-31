"""The architecture guide's rules checked on the production path, without a language model."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from patent_api.auth import AuthBoundary
from patent_api.db.connection import connect_database
from patent_api.db.migrations import discover_migrations, run_migrations
from patent_api.main import (
    AdvanceWorkflowRequest,
    AnalysisReviewRequest,
    CorporatePromotionRequest,
    CreateProjectRequest,
    PersistentWorkspaceService,
    SelectExpressionRequest,
    TerminologyReviewRequest,
    create_app,
)
from patent_api.services.workspace_rules import claim_repair_target

from packages.drafting.claims import ProtectionTarget

ACTOR = "expert"
BBF = (
    "Buluşçu: Ad Soyad\n\n"
    "Sensör (12) akış hattındaki basıncı ölçer.\n\n"
    "Kontrolör (20) sensör verisine göre valfi ayarlar.\n\n"
    "Valf (30) akışkan debisini sınırlar."
)
REPORT = (
    "D1 belgesi yalnızca kompresör anlatmaktadır. Sensör (12) ile Kontrolör (20) "
    "kombinasyonu savunulmalıdır. Valf (30) bağımlı istemde korunabilir."
)


@pytest.fixture
def service(isolated_database_settings, tmp_path: Path) -> PersistentWorkspaceService:
    with connect_database(isolated_database_settings, autocommit=True) as conn:
        run_migrations(conn, discover_migrations(Path("deploy/migrations")))
    return PersistentWorkspaceService(isolated_database_settings, storage_root=tmp_path / "s")


def _create(svc: PersistentWorkspaceService, key: str) -> None:
    svc.create_project(
        CreateProjectRequest(project_key=key, title="Basınç Kontrol Sistemi"), actor_id=ACTOR
    )


def _upload(svc, key: str, name: str, text: str, role: str) -> dict:
    return svc.upload_and_parse_source(
        project_key=key,
        file_name=name,
        content=text.encode(),
        actor_id=ACTOR,
        source_role=role,
    )


def _elements(svc, key: str) -> list[dict]:
    return svc.get_analysis(project_key=key, actor_id=ACTOR)["analysis"]["snapshot"]["elements"]


def _advance(svc, key: str, **kwargs) -> dict:
    return svc.advance_workflow_via_langgraph(project_key=key, actor_id=ACTOR, **kwargs)


def _approve_terms(svc, key: str) -> None:
    for el in _elements(svc, key):
        svc.review_terminology(
            project_key=key,
            payload=TerminologyReviewRequest(
                element_id=el["element_id"],
                canonical_term=el["canonical_name"],
                definition_text=el["technical_function"],
                decision="approved",
            ),
            actor_id=ACTOR,
        )


def _seed_corporate_memory(svc) -> None:
    """Approved terms of an earlier project stand in for the corporate corpus."""
    _create(svc, "OLD")
    _upload(svc, "OLD", "old.txt", BBF, "invention_disclosure")
    svc.run_extraction(project_key="OLD", actor_id=ACTOR)
    svc.review_analysis(project_key="OLD", review=AnalysisReviewRequest(), actor_id=ACTOR)
    _approve_terms(svc, "OLD")
    for el in _elements(svc, "OLD"):
        svc.promote_to_corporate_memory(
            project_key="OLD",
            payload=CorporatePromotionRequest(
                element_id=el["element_id"],
                canonical_term=el["canonical_name"],
                definition_text=el["technical_function"],
            ),
            actor_id=ACTOR,
        )


def _to_strategy_gate(svc, key: str = "NEW") -> None:
    _seed_corporate_memory(svc)
    _create(svc, key)
    _upload(svc, key, "bbf.txt", BBF, "invention_disclosure")
    _upload(svc, key, "rapor.txt", REPORT, "research_report")
    _upload(svc, key, "d1.txt", "Kompresör (99) havayı sıkıştırır.", "prior_art_reference")
    assert _advance(svc, key)["current_stage"] == "expert_technical_review"
    svc.review_analysis(project_key=key, review=AnalysisReviewRequest(), actor_id=ACTOR)
    assert _advance(svc, key)["current_stage"] == "terminology_review"
    _approve_terms(svc, key)
    assert _advance(svc, key)["current_stage"] == "protection_strategy_review"


def _assemble(svc, key: str = "NEW") -> dict:
    alternatives = svc.get_strategy_alternatives(project_key=key, actor_id=ACTOR)["alternatives"]
    return svc.approve_strategy_and_assemble(
        project_key=key,
        targets=tuple(
            ProtectionTarget.model_validate(t, strict=False) for t in alternatives[0]["targets"]
        ),
        actor_id=ACTOR,
    )


def test_workflow_reaches_completion_and_recomputes_only_the_changed_branch(service) -> None:
    svc = service
    _to_strategy_gate(svc)

    # Prior-art content and form fields about people never become invention elements.
    names = {e["canonical_name"] for e in _elements(svc, "NEW")}
    assert names == {"Sensör", "Kontrolör", "Valf"}

    # The report decides the core of the independent claim.
    out = _assemble(svc)
    assert out["validation"]["passed"], out["validation"]
    independent, dependent = out["draft"]["claims"][:2]
    assert "sensör" in independent["assembled_text"]
    assert "Kontrolör" in independent["assembled_text"]
    assert "Valf (" not in independent["assembled_text"]
    assert "Valf" in dependent["assembled_text"]

    # Wording options are sourced, validated and at most four per module.
    listing = svc.list_claim_expressions(project_key="NEW", actor_id=ACTOR)
    assert all(1 <= len(m["options"]) <= 4 for m in listing["modules"])
    module = listing["modules"][0]
    svc.select_claim_expression(
        project_key="NEW",
        payload=SelectExpressionRequest(option_id=module["options"][-1]["option_id"]),
        actor_id=ACTOR,
    )
    chosen = module["options"][-1]["text"]

    paused = _advance(
        svc,
        "NEW",
        options=AdvanceWorkflowRequest(paraphrase_claims=True, paraphrase_specification=True),
    )
    assert paused["current_stage"] == "final_expert_review"
    statuses = paused["state_payload"]["stage_statuses"]
    for stage in ("claim_paraphrase", "claim_critic", "specification_validation"):
        assert statuses[stage] == "completed", stage

    svc.approve_final_draft(project_key="NEW", actor_id=ACTOR)
    assert _advance(svc, "NEW")["current_stage"] == "final_expert_review"
    svc.approve_specification(project_key="NEW", actor_id=ACTOR)
    assert _advance(svc, "NEW")["current_stage"] == "completed"

    metrics = svc.get_quality_metrics(project_key="NEW", actor_id=ACTOR)
    assert metrics["term_consistency"]["value"] == 1.0
    assert metrics["acceptance_rate_by_kind"]["claim_expression"]["value"] == 1.0
    assert metrics["part_function_accuracy"] is None

    # One changed function reopens a completed project at the first affected gate.
    valve = next(e for e in _elements(svc, "NEW") if e["canonical_name"] == "Valf")
    changed = svc.review_analysis(
        project_key="NEW",
        review=AnalysisReviewRequest(
            updated_functions={valve["element_id"]: "akışkan debisini kademeli olarak sınırlar"}
        ),
        actor_id=ACTOR,
    )
    assert valve["element_id"] not in changed["carried_forward"]["terminology"]
    assert len(changed["carried_forward"]["terminology"]) == 2
    reopened = _advance(svc, "NEW")
    assert reopened["current_stage"] == "terminology_review"
    note = reopened["state_payload"]["stage_notes"]["corporate_retrieval"]
    assert "1 element(s) searched, 2 unchanged run(s) reused" in note

    # The expert's wording of the untouched independent claim survives regeneration.
    _approve_terms(svc, "NEW")
    kept = _assemble(svc)
    assert kept["preserved_modules"]
    assert chosen in kept["draft"]["claims"][0]["assembled_text"]


def test_second_identical_search_reuses_every_run(service) -> None:
    _to_strategy_gate(service)
    out = service.run_corporate_retrieval(project_key="NEW", actor_id=ACTOR)
    assert out["recomputed_elements"] == []
    assert len(out["reused_elements"]) == 3


def test_new_invention_source_invalidates_an_earlier_expert_approval(service) -> None:
    _to_strategy_gate(service)
    _upload(service, "NEW", "ek.txt", "Filtre (40) akışkanı süzer.", "invention_disclosure")
    state = _advance(service, "NEW")
    assert state["current_stage"] == "expert_technical_review"
    assert state["waiting_for_expert"] is True


def test_wrong_document_role_is_corrected_and_prior_art_leaves_the_invention(service) -> None:
    svc = service
    _create(svc, "ROLE")
    _upload(svc, "ROLE", "bbf.txt", BBF, "invention_disclosure")
    wrong = _upload(
        svc, "ROLE", "d1.txt", "Kompresör (99) havayı sıkıştırır.", "invention_disclosure"
    )
    _advance(svc, "ROLE")
    assert "Kompresör" in {e["canonical_name"] for e in _elements(svc, "ROLE")}
    svc.change_source_role(
        project_key="ROLE",
        source_key=wrong["source_id"],
        new_role="prior_art_reference",
        actor_id=ACTOR,
        reason="D1 belgesi",
    )
    _advance(svc, "ROLE")
    assert "Kompresör" not in {e["canonical_name"] for e in _elements(svc, "ROLE")}


@pytest.mark.usefixtures("asks_questions")
def test_dismissed_question_stays_closed_for_the_next_analysis_version(service) -> None:
    svc = service
    _create(svc, "QA")
    _upload(svc, "QA", "bbf.txt", BBF, "invention_disclosure")
    _advance(svc, "QA")
    question = svc.list_or_generate_questions(project_key="QA", actor_id=ACTOR)["questions"][0]
    svc.dismiss_question(
        project_key="QA",
        question_key=question["question_key"],
        reason="Kapsam dışında",
        actor_id=ACTOR,
    )
    svc.review_analysis(project_key="QA", review=AnalysisReviewRequest(), actor_id=ACTOR)
    after = {
        q["question_key"]: q["status"]
        for q in svc.list_or_generate_questions(project_key="QA", actor_id=ACTOR)["questions"]
    }
    assert after.get(question["question_key"], "dismissed") == "dismissed"


def test_changed_corporate_definition_needs_a_reason(service) -> None:
    _seed_corporate_memory(service)
    element = _elements(service, "OLD")[0]
    request = {
        "element_id": element["element_id"],
        "canonical_term": element["canonical_name"],
        "definition_text": "Tamamen farklı bir kurumsal tanım.",
    }
    with pytest.raises(ValueError, match="definition_revision_reason"):
        service.promote_to_corporate_memory(
            project_key="OLD", payload=CorporatePromotionRequest(**request), actor_id=ACTOR
        )


@pytest.mark.parametrize(
    ("rules", "stale", "stage"),
    [
        ({"TERMINOLOGY_INCONSISTENCY"}, (), "claim_generation"),
        ({"UNKNOWN_ELEMENT_REFERENCE"}, (), "expert_technical_review"),
        ({"STALE_DOWNSTREAM_OUTPUTS"}, ("term:el-1",), "corporate_retrieval"),
        ({"STALE_DOWNSTREAM_OUTPUTS"}, ("strategy:active",), "protection_strategy_review"),
        ({"METHOD_CLAIM_WITHOUT_STEPS"}, (), "protection_strategy_review"),
    ],
)
def test_validation_failure_goes_to_the_stage_that_can_repair_it(rules, stale, stage) -> None:
    assert claim_repair_target(rules, stale) == stage


@pytest.mark.usefixtures("asks_questions")
def test_expert_decision_routes_work_over_http(isolated_database_settings, tmp_path) -> None:
    with connect_database(isolated_database_settings, autocommit=True) as conn:
        run_migrations(conn, discover_migrations(Path("deploy/migrations")))
    app = create_app(
        settings=isolated_database_settings,
        auth=AuthBoundary(mode="token", api_tokens={"t": ACTOR, "x": "stranger"}),
        storage_root=tmp_path / "p",
    )
    client = TestClient(app, headers={"Authorization": "Bearer t"})
    client.post("/projects", json={"project_key": "H", "title": "Basınç Kontrol Sistemi"})
    source = client.post(
        "/projects/H/sources",
        params={"source_role": "invention_disclosure"},
        files={"file": ("bbf.txt", BBF.encode(), "text/plain")},
    ).json()["source_id"]
    advanced = client.post("/projects/H/workflow/advance", json={"paraphrase_claims": True})
    assert advanced.json()["current_stage"] == "expert_technical_review"

    key = client.get("/projects/H/questions").json()["questions"][0]["question_key"]
    dismiss = f"/projects/H/questions/{key}/dismiss"
    assert client.post(dismiss, json={"reason": "yok"}).status_code == 422
    assert client.post(dismiss, json={"reason": "Kapsam dışında"}).json()["status"] == "dismissed"
    assert client.post(dismiss, json={"reason": "Kapsam dışında"}).status_code == 400

    assert client.get("/projects/H/claims/expressions").json()["modules"] == []
    select = "/projects/H/claims/expressions/select"
    assert client.post(select, json={"option_id": "yok"}).status_code == 404
    assert client.get("/projects/H/metrics").json()["term_consistency"] is None
    assert client.post(
        "/projects/H/corporate-promotions/9/reject", json={"reason": "Yanlış kayıt"}
    ).status_code == 404

    role = f"/projects/H/sources/{source}/role"
    assert client.patch(role, json={"source_role": "uydurma"}).status_code == 422
    stranger = {"Authorization": "Bearer x"}
    denied = client.patch(role, json={"source_role": "expert_statement"}, headers=stranger)
    assert denied.status_code in (403, 404)
    changed = client.patch(role, json={"source_role": "prior_art_reference"})
    assert changed.json()["source_role"] == "prior_art_reference"
