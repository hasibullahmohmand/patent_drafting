"""Targeted regressions for 4 critical bugs + full 24-step V1 integrated E2E test."""

import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from patent_api.auth import AuthBoundary
from patent_api.db.connection import connect_database
from patent_api.db.migrations import discover_migrations, run_migrations
from patent_api.main import create_app

from packages.domain.enums import EvidenceType
from packages.domain.sources import Evidence, SourceReference
from packages.drafting.claims import (
    ClaimDraft,
    ClaimItem,
    ClaimModule,
    ModularClaimAssembler,
    ProtectionStrategy,
    ProtectionTarget,
)
from packages.knowledge.representation import (
    EpistemicStatus,
    ExpertDecisionStatus,
    FreshnessStatus,
    KnowledgeBasis,
    TechnicalKnowledgeSnapshot,
    UniversalElement,
)
from packages.rag.representations import SearchRepresentationService
from packages.validation.claim_validator import DeterministicClaimValidator


def _ev() -> Evidence:
    return Evidence(
        source_reference=SourceReference(source_id="src-1", page_number=1),
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        excerpt="Sensör sıcaklığı ölçer.",
    )


def test_four_critical_eligibility_and_unsupported_claim_text_bugs_fixed():
    """Targeted regression for all 4 independently reproduced V1 bugs."""
    base_kwargs = {
        "element_id": "el-1",
        "canonical_name": "Sensör",
        "technical_function": "sıcaklık ölçer",
        "status": EpistemicStatus.VERIFIED,
        "basis": KnowledgeBasis.CASE_SPECIFIC,
        "expert_decision": ExpertDecisionStatus.APPROVED,
        "freshness": FreshnessStatus.CURRENT,
        "evidence": (_ev(),),
    }

    # Bug 1: STALE element MUST be rejected by assembler and validator
    stale_el = UniversalElement(**{**base_kwargs, "freshness": FreshnessStatus.STALE})
    # Bug 2: COMMON_GENERAL_KNOWLEDGE element MUST be rejected
    cgk_el = UniversalElement(
        **{**base_kwargs, "basis": KnowledgeBasis.COMMON_GENERAL_KNOWLEDGE}
    )
    # Bug 3: REJECTED + VERIFIED element MUST be rejected
    rejected_el = UniversalElement(
        **{**base_kwargs, "expert_decision": ExpertDecisionStatus.REJECTED}
    )

    for bad_el in (stale_el, cgk_el, rejected_el):
        snap = TechnicalKnowledgeSnapshot(
            project_key="PRJ-BUG",
            version_number=1,
            title="Test",
            elements=(bad_el,),
            approved_by="expert-1",
        )
        strat = ProtectionStrategy(
            project_key="PRJ-BUG",
            analysis_version=1,
            targets=(
                ProtectionTarget(
                    target_id="t1",
                    title="Test",
                    element_ids=("el-1",),
                ),
            ),
        ).approve(expert_id="expert-1")
        with pytest.raises(ValueError, match="ineligible element"):
            ModularClaimAssembler().assemble(snapshot=snap, strategy=strat)

        # Also rejected directly by DeterministicClaimValidator
        forced_draft = ClaimDraft(
            project_key="PRJ-BUG",
            analysis_version=1,
            strategy_version=strat.version_number,
            claims=(
                ClaimItem(
                    claim_id="c1",
                    claim_number=1,
                    is_independent=True,
                    modules=(
                        ClaimModule(
                            module_id="m1",
                            text="Sensör (sıcaklık ölçer)",
                            element_ids=("el-1",),
                        ),
                    ),
                    assembled_text=(
                        "1. Test, aşağıdakileri içermesi ile karakterize edilir: "
                        "Sensör (sıcaklık ölçer)."
                    ),
                ),
            ),
        )
        report = DeterministicClaimValidator().validate(
            draft=forced_draft, snapshot=snap, strategy=strat
        )
        assert report.passed is False
        assert any(i.rule_id == "INELIGIBLE_TECHNICAL_ELEMENT" for i in report.issues)

    # Bug 4: Appending unsupported technical feature text to end of valid claim MUST fail!
    good_el = UniversalElement(**base_kwargs)
    good_snap = TechnicalKnowledgeSnapshot(
        project_key="PRJ-BUG",
        version_number=1,
        title="Test",
        elements=(good_el,),
        approved_by="expert-1",
    )
    good_strat = ProtectionStrategy(
        project_key="PRJ-BUG",
        analysis_version=1,
        targets=(ProtectionTarget(target_id="t1", title="Test", element_ids=("el-1",)),),
    ).approve(expert_id="expert-1")
    tampered_draft = ClaimDraft(
        project_key="PRJ-BUG",
        analysis_version=1,
        strategy_version=good_strat.version_number,
        claims=(
            ClaimItem(
                claim_id="c1",
                claim_number=1,
                is_independent=True,
                modules=(
                    ClaimModule(
                        module_id="m1",
                        text="Sensör (sıcaklık ölçer)",
                        element_ids=("el-1",),
                    ),
                ),
                assembled_text=(
                    "1. Test, aşağıdakileri içermesi ile karakterize edilir: "
                    "Sensör (sıcaklık ölçer) ve ayrıca desteksiz lazer modülü."
                ),
            ),
        ),
    )
    tampered_report = DeterministicClaimValidator().validate(
        draft=tampered_draft, snapshot=good_snap, strategy=good_strat
    )
    assert tampered_report.passed is False
    assert any(i.rule_id == "UNSUPPORTED_CLAIM_TEXT" for i in tampered_report.issues)

    # Bug 5: Adding an ungrounded technical feature ("lazer modülü") INSIDE a claim module
    # AND matching assembled_text MUST ALSO be rejected deterministically!
    module_tampered_draft = ClaimDraft(
        project_key="PRJ-BUG",
        analysis_version=1,
        strategy_version=good_strat.version_number,
        claims=(
            ClaimItem(
                claim_id="c1",
                claim_number=1,
                is_independent=True,
                modules=(
                    ClaimModule(
                        module_id="m1",
                        text="Sensör (sıcaklık ölçer) ve lazer modülü",
                        element_ids=("el-1",),
                    ),
                ),
                assembled_text=(
                    "1. Test, aşağıdakileri içermesi ile karakterize edilir: "
                    "Sensör (sıcaklık ölçer) ve lazer modülü."
                ),
            ),
        ),
    )
    mod_report = DeterministicClaimValidator().validate(
        draft=module_tampered_draft, snapshot=good_snap, strategy=good_strat
    )
    assert mod_report.passed is False
    assert any(
        i.rule_id == "UNSUPPORTED_MODULE_TECHNICAL_FEATURE" for i in mod_report.issues
    )


def test_full_24_step_v1_integrated_workflow_with_restart_and_selective_recompute(
    representation_environment,
    isolated_database_settings,
    tmp_path,
):
    """Full integrated V1 acceptance scenario with corporate retrieval, restart, and recompute."""
    source_factory, import_id = representation_environment
    SearchRepresentationService(source_factory).build_import(import_id, persist=True)

    with connect_database(isolated_database_settings, autocommit=True) as conn:
        run_migrations(conn, discover_migrations(Path("deploy/migrations")))

    auth = AuthBoundary(mode="token", api_tokens={"tok-1": "expert-1"})
    headers = {"Authorization": "Bearer tok-1"}

    app = create_app(
        settings=isolated_database_settings,
        auth=auth,
        storage_root=tmp_path / "projects",
    )
    client = TestClient(app)

    # 1. Create project
    r = client.post(
        "/projects",
        json={"project_key": "PRJ-V1-E2E", "title": "Sıcaklık Ölçüm Sistemi"},
        headers=headers,
    )
    assert r.status_code == 200

    # 2–3. Upload synthetic invention disclosure & parse
    disclosure = (
        b"# Bulus Aciklamasi\n\n"
        b"Sistem, Govde (20) uzerinde sicakligi olcen bir Sensor (10) icerir.\n\n"
        b"Sensor (10), olculen sicaklik verisini Islemci (30) birimine iletir."
    )
    up = client.post(
        "/projects/PRJ-V1-E2E/sources",
        files={"file": ("bulus_raporu.md", disclosure, "text/markdown")},
        headers=headers,
    )
    assert up.status_code == 200
    assert up.json()["span_count"] == 2

    # Verify fabricated source/excerpt is rejected on /analysis/approve
    fake_snap = {
        "project_key": "PRJ-V1-E2E",
        "version_number": 1,
        "title": "Fake",
        "elements": [
            {
                "element_id": "el-fake",
                "canonical_name": "Fake",
                "evidence": [
                    {
                        "source_reference": {"source_id": "nonexistent-source"},
                        "evidence_type": "explicit_text",
                        "excerpt": "fabricated text",
                    }
                ],
            }
        ],
    }
    assert (
        client.post(
            "/projects/PRJ-V1-E2E/analysis/approve",
            json=fake_snap,
            headers=headers,
        ).status_code
        == 400
    )

    # 4–6. Run real LLMGateway extraction + reconciliation from persisted SourceSpans
    ext = client.post("/projects/PRJ-V1-E2E/extract", headers=headers)
    assert ext.status_code == 200
    elements = ext.json()["snapshot"]["elements"]
    assert len(elements) >= 2
    sensor_el = next(e for e in elements if "sensor" in e["element_id"])
    body_el = next(e for e in elements if e["element_id"] != sensor_el["element_id"])

    # 7. Expert reviews and approves technical analysis
    rev = client.post(
        "/projects/PRJ-V1-E2E/analysis/review",
        json={},
        headers=headers,
    )
    assert rev.status_code == 200
    assert rev.json()["snapshot"]["approved_by"] == "expert-1"

    # 8–9. Run real corporate BM25 retrieval + suitability on local PostgreSQL corporate corpus
    ret = client.post("/projects/PRJ-V1-E2E/retrieval", headers=headers)
    assert ret.status_code == 200
    assert sensor_el["element_id"] in ret.json()["recomputed_elements"]

    ret_state = client.get("/projects/PRJ-V1-E2E/retrieval", headers=headers).json()
    assert len(ret_state["retrieval_runs"]) >= 2
    assert len(ret_state["terminology_decisions"]) >= 2

    # 10. Expert approves terminology
    t_rev = client.post(
        "/projects/PRJ-V1-E2E/terminology/review",
        json={
            "element_id": sensor_el["element_id"],
            "canonical_term": "Sıcaklık Sensörü",
            "definition_text": "Gövde üzerinde sıcaklığı ölçen sensör birimi.",
            "decision": "approved",
        },
        headers=headers,
    )
    assert t_rev.status_code == 200
    body_rev = client.post(
        "/projects/PRJ-V1-E2E/terminology/review",
        json={
            "element_id": body_el["element_id"],
            "canonical_term": body_el["canonical_name"],
            "definition_text": "Unsurları taşıyan birim.",
            "decision": "approved",
        },
        headers=headers,
    )
    assert body_rev.status_code == 200

    # 11–12. Protection strategy & modular claim assembly (independent + dependent)
    asm = client.post(
        "/projects/PRJ-V1-E2E/strategy/assemble",
        json={
            "targets": [
                {
                    "target_id": "t-1",
                    "title": "Temel sensör yapısı",
                    "priority": "essential",
                    "element_ids": [sensor_el["element_id"]],
                },
                {
                    "target_id": "t-2",
                    "title": "Gövde detayı",
                    "priority": "optional",
                    "element_ids": [body_el["element_id"]],
                },
            ]
        },
        headers=headers,
    )
    assert asm.status_code == 200
    assert asm.json()["validation"]["passed"] is True
    assert len(asm.json()["critic"]["suggestions"]) >= 1
    first_claim = asm.json()["draft"]["claims"][0]
    first_mod = first_claim["modules"][0]

    # 13–14. Edit claim module: ungrounded "lazer modülü" MUST FAIL validation,
    # while grounded phrasing edit MUST PASS!
    bad_edit = client.put(
        f"/projects/PRJ-V1-E2E/claims/{first_claim['claim_id']}/modules",
        json={
            "module_id": first_mod["module_id"],
            "new_text": "Sıcaklık Sensörü (sıcaklık ölçümü yapan birim) ve lazer modülü",
        },
        headers=headers,
    )
    assert bad_edit.status_code == 200
    assert bad_edit.json()["validation"]["passed"] is False
    assert any(
        i["rule_id"] == "UNSUPPORTED_MODULE_TECHNICAL_FEATURE"
        for i in bad_edit.json()["validation"]["issues"]
    )
    # Final approval MUST be blocked while ungrounded module feature is present!
    assert client.post("/projects/PRJ-V1-E2E/claims/approve", headers=headers).status_code == 400

    edited = client.put(
        f"/projects/PRJ-V1-E2E/claims/{first_claim['claim_id']}/modules",
        json={
            "module_id": first_mod["module_id"],
            "new_text": "Sıcaklık Sensörü (sıcaklık ölçümü yapan birim)",
        },
        headers=headers,
    )
    assert edited.status_code == 200
    assert edited.json()["validation"]["passed"] is True

    # 15–16. Final expert approval & authenticated DOCX download
    fin = client.post("/projects/PRJ-V1-E2E/claims/approve", headers=headers)
    assert fin.status_code == 200
    docx1 = client.get("/projects/PRJ-V1-E2E/claims/export", headers=headers)
    assert docx1.status_code == 200
    p1 = tmp_path / "v1.docx"
    p1.write_bytes(docx1.content)
    with zipfile.ZipFile(p1, "r") as zf:
        assert "ONAYLI" in zf.read("word/document.xml").decode("utf-8")

    # 17–18. Restart API app & verify full persistence
    restarted_client = TestClient(
        create_app(
            settings=isolated_database_settings,
            auth=auth,
            storage_root=tmp_path / "projects",
        )
    )
    proj_after_restart = restarted_client.get("/projects/PRJ-V1-E2E", headers=headers)
    assert proj_after_restart.status_code == 200
    assert proj_after_restart.json()["latest_draft_status"] == "approved"

    # 19–21. Return to technical analysis & change sensor function (sıcaklık -> basınç!)
    assert (
        restarted_client.post(
            "/projects/PRJ-V1-E2E/workflow/return",
            json={"stage": "expert_technical_review"},
            headers=headers,
        ).status_code
        == 200
    )
    updated_rev = restarted_client.post(
        "/projects/PRJ-V1-E2E/analysis/review",
        json={"updated_functions": {sensor_el["element_id"]: "basıncı ölçen birim"}},
        headers=headers,
    )
    assert updated_rev.status_code == 200
    stale_nodes = updated_rev.json()["stale_nodes"]
    assert f"query:{sensor_el['element_id']}" in stale_nodes
    assert f"term:{sensor_el['element_id']}" in stale_nodes
    assert "claim_draft:active" in stale_nodes
    # Unrelated element's query MUST NOT be marked stale!
    assert f"query:{body_el['element_id']}" not in stale_nodes

    # 22. Stale old claim draft final export MUST be rejected (400)!
    assert (
        restarted_client.get("/projects/PRJ-V1-E2E/claims/export", headers=headers).status_code
        == 400
    )

    # 23. Selective recompute: ONLY modified sensor element is re-retrieved!
    re_ret = restarted_client.post("/projects/PRJ-V1-E2E/retrieval", headers=headers)
    assert re_ret.status_code == 200
    assert re_ret.json()["recomputed_elements"] == [sensor_el["element_id"]]

    # 24. Re-approve terminology, re-assemble, approve new claim draft, export new DOCX!
    assert (
        restarted_client.post(
            "/projects/PRJ-V1-E2E/terminology/review",
            json={
                "element_id": sensor_el["element_id"],
                "canonical_term": "Basınç Sensörü",
                "definition_text": "Gövde üzerinde basıncı ölçen sensör birimi.",
                "decision": "approved",
            },
            headers=headers,
        ).status_code
        == 200
    )
    asm2 = restarted_client.post(
        "/projects/PRJ-V1-E2E/strategy/assemble",
        json={
            "targets": [
                {
                    "target_id": "t-1",
                    "title": "Basınç sensörü yapısı",
                    "priority": "essential",
                    "element_ids": [sensor_el["element_id"]],
                }
            ]
        },
        headers=headers,
    )
    assert asm2.status_code == 200
    assert "Basınç Sensörü" in asm2.json()["draft"]["claims"][0]["assembled_text"]

    assert (
        restarted_client.post("/projects/PRJ-V1-E2E/claims/approve", headers=headers).status_code
        == 200
    )
    docx2 = restarted_client.get("/projects/PRJ-V1-E2E/claims/export", headers=headers)
    assert docx2.status_code == 200
    p2 = tmp_path / "v2.docx"
    p2.write_bytes(docx2.content)
    with zipfile.ZipFile(p2, "r") as zf:
        xml2 = zf.read("word/document.xml").decode("utf-8")
        assert "ONAYLI" in xml2
        assert "Basınç Sensörü" in xml2


def test_container_missing_env_fallback_and_worker_input_version_fencing(
    isolated_database_settings,
    tmp_path,
    monkeypatch,
):
    """Verify container missing-.env fallback and durable worker input_version fencing."""
    from patent_api.config import load_database_settings
    from patent_api.worker import PostgresJobWorker
    from patent_api.worker_cli import build_default_handlers, build_input_version_checker

    monkeypatch.setenv("POSTGRES_PASSWORD", "env-only-secret")
    env_only = load_database_settings(
        tmp_path / "does_not_exist.env",
        allow_missing_env_file=True,
    )
    assert env_only.password == "env-only-secret"

    with connect_database(isolated_database_settings, autocommit=True) as conn:
        run_migrations(conn, discover_migrations(Path("deploy/migrations")))

    auth = AuthBoundary(mode="token", api_tokens={"tok-w": "expert-w"})
    headers = {"Authorization": "Bearer tok-w"}
    app = create_app(
        settings=isolated_database_settings,
        auth=auth,
        storage_root=tmp_path / "projects",
    )
    client = TestClient(app)
    assert (
        client.post(
            "/projects",
            json={"project_key": "PRJ-WRK", "title": "Worker Fencing Test"},
            headers=headers,
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/projects/PRJ-WRK/sources",
            files={"file": ("doc.md", b"Sensor (10) sicaklik olcer.", "text/markdown")},
            headers=headers,
        ).status_code
        == 200
    )

    # Enqueue extraction job at input_version=1
    enq = client.post(
        "/projects/PRJ-WRK/jobs",
        json={"job_type": "technical_extraction", "idempotency_key": "ext-v1"},
        headers=headers,
    )
    assert enq.status_code == 200
    assert enq.json()["created"] is True

    # Process via real durable worker with real handlers + input_version checker
    worker = PostgresJobWorker(
        isolated_database_settings,
        worker_id="worker-test-1",
        handlers=build_default_handlers(
            isolated_database_settings, storage_root=tmp_path / "projects"
        ),
        version_checker=build_input_version_checker(isolated_database_settings),
    )
    assert worker.process_one() is True
    jobs = client.get("/projects/PRJ-WRK/jobs", headers=headers).json()["jobs"]
    assert jobs[0]["status"] == "completed"

    # Enqueue another extraction job at input_version=1, then upload a second source (v2)
    # so the queued job becomes stale and MUST be rejected by input_version fencing!
    enq_stale = client.post(
        "/projects/PRJ-WRK/jobs",
        json={"job_type": "technical_extraction", "idempotency_key": "ext-stale"},
        headers=headers,
    )
    assert enq_stale.status_code == 200
    assert (
        client.post(
            "/projects/PRJ-WRK/sources",
            files={"file": ("doc2.md", b"Govde (20) sensoru korur.", "text/markdown")},
            headers=headers,
        ).status_code
        == 200
    )
    assert worker.process_one() is True
    jobs_after = client.get("/projects/PRJ-WRK/jobs", headers=headers).json()["jobs"]
    stale_job = next(j for j in jobs_after if j["idempotency_key"] == "ext-stale")
    assert stale_job["status"] == "failed"
    assert "Stale input_version" in (stale_job["error_message"] or "")
