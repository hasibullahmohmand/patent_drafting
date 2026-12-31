"""Acceptance tests for Meeting-Aligned Input Architecture & Integration Closure (Section 13)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from patent_api.db.connection import connect_database
from patent_api.db.migrations import discover_migrations, run_migrations
from patent_api.main import (
    AnalysisReviewRequest,
    CorporatePromotionRequest,
    CreateProjectRequest,
    PersistentWorkspaceService,
    TerminologyReviewRequest,
)
from pydantic import BaseModel

from packages.drafting.claims import ProtectionTarget
from packages.governance.security import DataClassification, GovernanceService
from packages.models.errors import ModelError
from packages.models.llm_gateway import (
    LLMGateway,
    LLMProviderRegistry,
    LLMRequest,
    OpenRouterLLMProvider,
    SharedRequestBudget,
)
from scripts.run_dev_evaluation_suite import generate_synthetic_technical_diagram_png


class _TinyJSON(BaseModel):
    ok: bool


def test_shared_budget_counts_every_outbound_http_request_and_retry_across_providers() -> None:
    """Section 11 & 13: SharedRequestBudget counts EVERY HTTP attempt (including retries)."""
    budget = SharedRequestBudget(max_requests=3, max_cost_usd=0.05)
    call_counter = {"n": 0}

    def _transport_handler(_req: httpx.Request) -> httpx.Response:
        call_counter["n"] += 1
        if call_counter["n"] == 1:
            # First attempt hits 429 -> retry MUST also consume from shared budget!
            return httpx.Response(429, json={"error": "rate_limited"})
        if call_counter["n"] == 2:
            # Missing cost field -> must increment unknown_cost_requests (not verified zero!)
            return httpx.Response(
                200,
                json={
                    "model": "z-ai/glm-5.3:free",
                    "choices": [{"message": {"content": json.dumps({"ok": True})}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "nvidia/nemotron-3.5-super-vl:free",
                "choices": [{"message": {"content": json.dumps({"ok": True})}}],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 10,
                    "total_tokens": 30,
                    "cost": 0.0,
                },
            },
        )

    transport = httpx.MockTransport(_transport_handler)
    gov = GovernanceService()
    reg = LLMProviderRegistry()
    reg.register(
        "gen",
        OpenRouterLLMProvider(
            model_id="z-ai/glm-5.3:free",
            api_key="sk-or-test-key",
            transport=transport,
            shared_budget=budget,
        ),
    )
    reg.register(
        "judge",
        OpenRouterLLMProvider(
            model_id="nvidia/nemotron-3.5-super-vl:free",
            api_key="sk-or-test-key",
            supports_vision=True,
            transport=transport,
            shared_budget=budget,
        ),
    )
    gw = LLMGateway(reg, gov, max_retries=1)
    req = LLMRequest(
        prompt_version="v1",
        system_prompt="Return JSON.",
        user_prompt="Test",
        output_schema_name="TinyJSON",
    )

    # 1st invoke uses 2 HTTP requests (attempt 1=429 + retry attempt 2=200)
    parsed1, _ = gw.invoke_structured(
        provider_key="gen",
        request=req,
        response_model=_TinyJSON,
        actor_id="eval",
        project_key="P1",
        classification=DataClassification.PUBLIC,
    )
    assert parsed1.ok is True
    assert budget.requests_used == 2
    assert budget.unknown_cost_requests == 1

    # 2nd invoke on a DIFFERENT provider ("judge") uses 3rd HTTP request from SAME shared budget
    parsed2, _ = gw.invoke_structured(
        provider_key="judge",
        request=req,
        response_model=_TinyJSON,
        actor_id="eval",
        project_key="P1",
        classification=DataClassification.PUBLIC,
    )
    assert parsed2.ok is True
    assert budget.requests_used == 3

    # 4th HTTP request MUST fail immediately with shared budget exhaustion!
    with pytest.raises(ModelError):
        gw.invoke_structured(
            provider_key="gen",
            request=req,
            response_model=_TinyJSON,
            actor_id="eval",
            project_key="P1",
            classification=DataClassification.PUBLIC,
        )
    assert budget.exhausted is True
    assert budget.requests_used == 3


def test_meeting_aligned_full_workflow_prior_art_restart_freshness_and_promotion(
    isolated_database_settings,
    tmp_path: Path,
) -> None:
    """Sections 3-9 & 13: Full production-path case with all semantic roles, restart & promotion."""
    with connect_database(isolated_database_settings, autocommit=True) as conn:
        run_migrations(conn, discover_migrations(Path("deploy/migrations")))

    svc = PersistentWorkspaceService(
        isolated_database_settings,
        storage_root=tmp_path / "storage",
    )
    actor = "expert-tusas"
    pkey = "PRJ-MEET-01"
    svc.create_project(
        CreateProjectRequest(
            project_key=pkey,
            title="Yakıt Termal Kontrol Sistemi",
            technical_field="havacılık yakıt sistemleri",
        ),
        actor_id=actor,
    )

    # 1. Upload authoritative Research Report (Section 3.2)
    rr_text = (
        "Araştırma Raporu\n\n"
        "Teknik Problem: Yüksek irtifada yakıt sıcaklığı dalgalanmaktadır.\n"
        "Teknik Çözüm: Gövde (10) ile soğutma manifoldu (20) oransal kontrolle bağlanır.\n"
        "Teknik Etki: Yakıt sıcaklığı kararlı tutulur.\n"
        "Önceki Teknikte Mevcut: Sabit kesitli soğutma borusu.\n"
        "Ayırt Edici Özellik: Çift kademeli soğutma manifoldu (20).\n"
        "Korunacak Özellik: Gövde (10) ve soğutma manifoldu (20) bağlantısı.\n"
        "Bağımsız İstem: Gövde (10) ve soğutma manifoldu (20) içeren sistem.\n"
        "Bağımlı İstem: Sıcaklık sensörü (30) içeren tercihli uygulama.\n"
        "Uzman Gerekçesi: D1 belgesi çift kademeli manifoldu açıklamamaktadır.\n"
        "Referans Patent: EP-1234567-A1\n"
    ).encode()
    up_rr = svc.upload_and_parse_source(
        project_key=pkey,
        file_name="research_report.txt",
        content=rr_text,
        actor_id=actor,
        source_role="research_report",
    )
    assert up_rr["source_role"] == "research_report"
    rr_conc = up_rr["research_report_conclusions"]
    assert rr_conc is not None
    assert "yakıt sıcaklığı" in (rr_conc["technical_problem"] or "").lower()
    assert len(rr_conc["distinguishing_features"]) == 1
    assert len(rr_conc["protected_features"]) == 1
    assert len(rr_conc["independent_claim_features"]) == 1

    # 2. Upload Inventor Q&A (Section 3.3)
    qa_text = (
        "Soru: Sıcaklık sensörü (30) hangi aralıkta çalışır?\n"
        "Cevap: Sıcaklık sensörü (30) -55 ile +125 °C aralığında yakıt sıcaklığını ölçer.\n"
    ).encode()
    up_qa = svc.upload_and_parse_source(
        project_key=pkey,
        file_name="inventor_qa.txt",
        content=qa_text,
        actor_id=actor,
        source_role="inventor_qa",
    )
    assert up_qa["source_role"] == "inventor_qa"

    # 3. Upload meaningful 400x260 multi-component technical drawing PNG (Section 3.4 & 11)
    diagram_png = generate_synthetic_technical_diagram_png(400, 260)
    assert len(diagram_png) > 500  # Real rendered schematic, NOT a 1x1 placeholder!
    up_fig = svc.upload_and_parse_source(
        project_key=pkey,
        file_name="schematic_fig1.png",
        content=diagram_png,
        actor_id=actor,
        source_role="technical_drawing",
    )
    assert up_fig["source_role"] == "technical_drawing"

    # 4. Upload distinct Prior-Art Reference containing a prior-art-only feature ("Lazer Modülü")
    pa_text = (
        "Önceki Teknik D1 (EP-1234567-A1): Bu referans patent bir lazer modülü (90) ve "
        "sabit kesitli soğutma borusu (91) içermektedir.\n"
    ).encode()
    up_pa = svc.upload_and_parse_source(
        project_key=pkey,
        file_name="D1_prior_art.txt",
        content=pa_text,
        actor_id=actor,
        source_role="prior_art_reference",
    )
    assert up_pa["source_role"] == "prior_art_reference"

    # Forward-jump bypass via return_workflow_stage MUST be rejected!
    with pytest.raises(ValueError, match="Cannot advance forward"):
        svc.return_workflow_stage(
            project_key=pkey,
            stage="final_expert_review",
            actor_id=actor,
        )

    # 5. Advance real 26-node LangGraph: extracts ONLY invention sources (NEVER prior-art!),
    # runs invention_analysis, visual_analysis, technical_extraction, reconciliation
    cp1 = svc.advance_workflow_via_langgraph(
        project_key=pkey, actor_id=actor, decision_id="dec-meet-1"
    )
    assert cp1["current_stage"] in ("missing_information", "expert_technical_review")

    an_cur = svc.get_analysis(project_key=pkey, actor_id=actor)["analysis"]
    assert an_cur is not None
    # Verify prior-art-only "Lazer Modülü" NEVER leaked into current invention elements!
    el_names = [e["canonical_name"].lower() for e in an_cur["snapshot"]["elements"]]
    assert not any("lazer" in n for n in el_names)

    # Resolve any open high-priority questions
    for _ in range(10):
        q_res = svc.list_or_generate_questions(project_key=pkey, actor_id=actor)
        open_blocking = [
            q
            for q in q_res["questions"]
            if q["status"] == "open" and q["priority"] in ("critical", "high")
        ]
        if not open_blocking:
            break
        svc.answer_question(
            project_key=pkey,
            question_key=open_blocking[0]["question_key"],
            answer_text="Teknik işlev: akışkan sıcaklığını dengeler.",
            actor_id=actor,
        )

    # 6. Approve technical analysis
    rev = svc.review_analysis(
        project_key=pkey, review=AnalysisReviewRequest(), actor_id=actor
    )
    verified_els = rev["snapshot"]["elements"]
    assert len(verified_els) >= 1

    # 7. Test SUPERSEDED terminology approval (approve -> reject must block terminology gate)
    el0 = verified_els[0]
    svc.review_terminology(
        project_key=pkey,
        payload=TerminologyReviewRequest(
            element_id=el0["element_id"],
            canonical_term=el0["canonical_name"],
            definition_text="İlk tanım.",
            decision="approved",
        ),
        actor_id=actor,
    )
    svc.review_terminology(
        project_key=pkey,
        payload=TerminologyReviewRequest(
            element_id=el0["element_id"],
            canonical_term=el0["canonical_name"],
            definition_text="Reddedilen tanım.",
            decision="rejected",
        ),
        actor_id=actor,
    )
    # Promoting rejected terminology to corporate memory MUST fail!
    with pytest.raises(ValueError, match="not currently approved"):
        svc.promote_to_corporate_memory(
            project_key=pkey,
            payload=CorporatePromotionRequest(
                element_id=el0["element_id"],
                canonical_term=el0["canonical_name"],
                definition_text="Reddedilen tanım.",
            ),
            actor_id=actor,
        )

    # Now approve ALL verified elements' terminology
    for el in verified_els:
        svc.review_terminology(
            project_key=pkey,
            payload=TerminologyReviewRequest(
                element_id=el["element_id"],
                canonical_term=el["canonical_name"],
                definition_text=f"{el['canonical_name']} onaylı tanımı.",
                decision="approved",
            ),
            actor_id=actor,
        )

    # 8. Test controlled corporate memory promotion (idempotency + supersession + rejection)
    p1 = svc.promote_to_corporate_memory(
        project_key=pkey,
        payload=CorporatePromotionRequest(
            element_id=el0["element_id"],
            canonical_term=el0["canonical_name"],
            definition_text=f"{el0['canonical_name']} onaylı tanımı.",
            notes="Uzman onaylı kurumsal terim.",
        ),
        actor_id=actor,
    )
    assert p1["created"] is True
    assert p1["promotion"]["version_number"] == 1
    # Idempotent repeat returns created=False
    p1_dup = svc.promote_to_corporate_memory(
        project_key=pkey,
        payload=CorporatePromotionRequest(
            element_id=el0["element_id"],
            canonical_term=el0["canonical_name"],
            definition_text=f"{el0['canonical_name']} onaylı tanımı.",
        ),
        actor_id=actor,
    )
    assert p1_dup["created"] is False
    # Updated definition creates v2 and supersedes v1
    p2 = svc.promote_to_corporate_memory(
        project_key=pkey,
        payload=CorporatePromotionRequest(
            element_id=el0["element_id"],
            canonical_term=el0["canonical_name"],
            definition_text=f"{el0['canonical_name']} güncellenmiş kurumsal tanımı.",
            definition_revision_reason="Kurumsal tanım genelleştirildi",
        ),
        actor_id=actor,
    )
    assert p2["created"] is True
    assert p2["promotion"]["version_number"] == 2
    # Reject v2 cleanly
    rej = svc.reject_corporate_promotion(
        project_key=pkey,
        promotion_id=p2["promotion"]["id"],
        actor_id=actor,
        notes="Kurumsal standart revizyonu gerekli.",
    )
    assert rej["decision_status"] == "rejected"

    # 9. Test REAL prior_art_analysis execution via _h_prior_art + strategy_alternatives durable
    # persistence across full application RESTART!
    # Manually run prior_art_analysis_for_source & advance from prior_art_analysis -> pauses at
    # protection_strategy_review with persisted strategy_alternatives!
    pa_report = svc.run_prior_art_analysis_for_source(
        project_key=pkey,
        source_key=up_pa["source_id"],
        actor_id=actor,
    )
    assert pa_report["reference_doc_label"] == "D1_prior_art.txt"
    cp_strat = svc.advance_workflow_via_langgraph(
        project_key=pkey, actor_id=actor, decision_id="dec-meet-2"
    )
    assert cp_strat["current_stage"] == "protection_strategy_review"
    assert cp_strat["state_payload"]["node_execution_modes"]["protection_strategy"] == "executed"

    # Simulate FULL application restart (brand-new PersistentWorkspaceService against same DB!)
    svc_restarted = PersistentWorkspaceService(
        isolated_database_settings,
        storage_root=tmp_path / "storage",
    )
    persisted_arts = svc_restarted.list_agent_artifacts(project_key=pkey, actor_id=actor)
    art_types = {a["artifact_type"] for a in persisted_arts}
    assert "research_report_conclusions" in art_types
    assert "invention_analysis" in art_types
    assert "reconciliation" in art_types
    assert "strategy_alternatives" in art_types

    # 10. Complete strategy approval, claim assembly, specification generation, final approval, DOCX
    svc_restarted.approve_strategy_and_assemble(
        project_key=pkey,
        targets=(
            ProtectionTarget(
                target_id="t-ind-1",
                title="Yakıt Termal Kontrol Sistemi",
                claim_category="system",
                is_independent_target=True,
                element_ids=tuple(el["element_id"] for el in verified_els),
            ),
        ),
        actor_id=actor,
    )
    cp_fin = svc_restarted.advance_workflow_via_langgraph(
        project_key=pkey, actor_id=actor, decision_id="dec-meet-3"
    )
    assert cp_fin["current_stage"] == "final_expert_review"
    svc_restarted.approve_final_draft(project_key=pkey, actor_id=actor)
    svc_restarted.generate_specification(project_key=pkey, actor_id=actor)
    svc_restarted.approve_specification(project_key=pkey, actor_id=actor)
    docx_out = svc_restarted.export_full_patent_docx(project_key=pkey, actor_id=actor)
    assert docx_out.is_file() and docx_out.stat().st_size > 1000

    # 11. Test source freshness: uploading a NEW version of research_report.txt invalidates
    # analysis provenance so _h_extract RECOMPUTES instead of reusing stale analysis!
    old_an_ver = svc_restarted.get_analysis(project_key=pkey, actor_id=actor)["analysis"][
        "version_number"
    ]
    svc_restarted.upload_and_parse_source(
        project_key=pkey,
        file_name="research_report.txt",
        content=rr_text + b"\nEk unsur: Basinc regule valfi (40) basinci sinirlar.\n",
        actor_id=actor,
        source_role="research_report",
    )
    cp_recomp = svc_restarted.advance_workflow_via_langgraph(
        project_key=pkey, actor_id=actor, decision_id="dec-meet-4"
    )
    assert cp_recomp["state_payload"]["node_execution_modes"]["technical_extraction"] == "executed"
    new_an_ver = svc_restarted.get_analysis(project_key=pkey, actor_id=actor)["analysis"][
        "version_number"
    ]
    assert new_an_ver > old_an_ver
