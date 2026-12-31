"""Full Architecture Completion Tests covering Packages 2, 3, 4, 6, 7, 8, 9, 11, 12, 15."""

import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from patent_api.auth import AuthBoundary
from patent_api.db.connection import connect_database
from patent_api.db.migrations import discover_migrations, run_migrations
from patent_api.main import create_app

from packages.documents.parsing import DocumentParserService, ProjectSourceRegistry
from packages.domain.enums import EvidenceType
from packages.domain.sources import Evidence, SourceReference
from packages.drafting.claims import (
    ClaimDraft,
    ClaimItem,
    ClaimModule,
    ProtectionStrategy,
    ProtectionTarget,
)
from packages.evaluation.experiment_runner import (
    evaluate_extraction_and_evidence,
    evaluate_unsupported_feature_and_recompute,
    evaluate_visual_localization,
    export_expert_evaluation_form_template,
)
from packages.knowledge.representation import (
    EpistemicStatus,
    ExpertDecisionStatus,
    FreshnessStatus,
    KnowledgeBasis,
    QualifiedProposition,
    TechnicalKnowledgeSnapshot,
    UniversalElement,
)
from packages.models.llm_gateway import resolve_configured_llm_provider_key
from packages.validation.claim_validator import DeterministicClaimValidator


def test_numeric_precision_and_negated_fact_validation_regressions():
    """Paket 9: Ungrounded numerics/units, precision qualifiers, and negated facts MUST fail."""
    ev = Evidence(
        source_reference=SourceReference(source_id="src-1", page_number=1),
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        excerpt="Sensör ortam sıcaklığını ölçer.",
    )
    el = UniversalElement(
        element_id="el-1",
        canonical_name="Sensör",
        reference_numbers=("10",),
        technical_function="sıcaklığı ölçer",
        status=EpistemicStatus.VERIFIED,
        basis=KnowledgeBasis.CASE_SPECIFIC,
        expert_decision=ExpertDecisionStatus.APPROVED,
        freshness=FreshnessStatus.CURRENT,
        evidence=(ev,),
    )
    neg_prop = QualifiedProposition(
        proposition_id="p-neg",
        subject_element_id="el-1",
        predicate="içerir",
        object_value="kablosuz anten",
        status=EpistemicStatus.NEGATED,
        evidence=(ev,),
    )
    snap = TechnicalKnowledgeSnapshot(
        project_key="PRJ-VAL9",
        version_number=1,
        title="Ölçüm Sistemi",
        elements=(el,),
        propositions=(neg_prop,),
        approved_by="expert-1",
    )
    strat = ProtectionStrategy(
        project_key="PRJ-VAL9",
        analysis_version=1,
        targets=(ProtectionTarget(target_id="t1", title="Sensör", element_ids=("el-1",)),),
    ).approve(expert_id="expert-1")

    def _draft_with(text: str) -> ClaimDraft:
        return ClaimDraft(
            project_key="PRJ-VAL9",
            analysis_version=1,
            strategy_version=strat.version_number,
            claims=(
                ClaimItem(
                    claim_id="c1",
                    claim_number=1,
                    is_independent=True,
                    modules=(ClaimModule(module_id="m1", text=text, element_ids=("el-1",)),),
                    assembled_text=(
                        f"1. Ölçüm Sistemi, aşağıdakileri içermesi ile karakterize edilir: {text}."
                    ),
                ),
            ),
        )

    validator = DeterministicClaimValidator()

    # 1. Ungrounded numeric value + unit (150 °C) MUST fail
    r_num = validator.validate(
        draft=_draft_with("Sensör (10) 150 °C sıcaklığı ölçer"),
        snapshot=snap,
        strategy=strat,
    )
    assert r_num.passed is False
    assert any(i.rule_id == "UNSUPPORTED_NUMERIC_VALUE_OR_UNIT" for i in r_num.issues)

    # 2. Ungrounded precision qualifier ("hassas" / "yüksek hassasiyet") MUST fail
    r_prec = validator.validate(
        draft=_draft_with("Sensör yüksek hassasiyet ile sıcaklığı ölçer"),
        snapshot=snap,
        strategy=strat,
    )
    assert r_prec.passed is False
    assert any(i.rule_id == "UNSUPPORTED_MODULE_TECHNICAL_FEATURE" for i in r_prec.issues)

    # 3. Negated proposition claimed positively ("kablosuz anten") MUST fail
    r_neg = validator.validate(
        draft=_draft_with("Sensör kablosuz anten ile sıcaklığı ölçer"),
        snapshot=snap,
        strategy=strat,
    )
    assert r_neg.passed is False
    assert any(i.rule_id == "NEGATED_FACT_MISUSE" for i in r_neg.issues)


def test_cad_parsing_and_evaluation_harness(tmp_path, monkeypatch):
    """Paket 2 CAD handling + Paket 12 provider resolution + Paket 15 evaluation harness."""
    reg = ProjectSourceRegistry(tmp_path / "cad_store")
    parser = DocumentParserService()

    stl_src, _ = reg.register_bytes(
        project_key="PRJ-CAD",
        file_name="housing.stl",
        content=b"solid housing_body\nfacet normal 0 0 1\nendfacet\nendsolid\n",
    )
    parsed_stl = parser.parse(stl_src)
    assert parsed_stl.status == "cad_parsed_metadata"
    assert len(parsed_stl.spans) == 1

    step_src, _ = reg.register_bytes(
        project_key="PRJ-CAD",
        file_name="assembly.step",
        content=b"ISO-10303-21;\nHEADER;\nENDSEC;\n",
    )
    parsed_step = parser.parse(step_src)
    assert parsed_step.status == "cad_conversion_required"

    monkeypatch.setenv("PATENT_LLM_PROVIDER", "local_openai")
    assert resolve_configured_llm_provider_key() == "local_openai"
    monkeypatch.delenv("PATENT_LLM_PROVIDER", raising=False)

    ext_eval = evaluate_extraction_and_evidence(
        predicted_elements={"el-1", "el-2"},
        gold_elements=None,
        evidence_links_valid=2,
        evidence_links_total=2,
    )
    assert ext_eval.evaluation_mode == "operational_measured"
    assert ext_eval.metrics["extraction_f1"] is None

    vis_eval = evaluate_visual_localization(
        matched_ref_numbers=2, total_visual_observations=3, uncertain_count=1
    )
    assert vis_eval.metrics["uncertain_localization_rate"] == 0.3333

    rec_eval = evaluate_unsupported_feature_and_recompute(
        total_claim_modules=4,
        rejected_ungrounded_modules=1,
        recomputed_nodes=2,
        total_dependency_nodes=10,
        spec_consistent=True,
    )
    assert rec_eval.metrics["work_avoided_ratio"] == 0.8
    assert "retrieval_judgments" in export_expert_evaluation_form_template()


@pytest.mark.usefixtures("asks_questions")
def test_full_architecture_api_lifecycle_with_visual_qa_prior_art_and_12_section_spec(
    isolated_database_settings,
    tmp_path,
):
    """End-to-end PostgreSQL test for Migration 013 + Visual + Q&A + Prior Art + 12-Section Spec."""
    with connect_database(isolated_database_settings, autocommit=True) as conn:
        run_migrations(conn, discover_migrations(Path("deploy/migrations")))

    auth = AuthBoundary(mode="token", api_tokens={"tok-full": "expert-full"})
    headers = {"Authorization": "Bearer tok-full"}
    app = create_app(
        settings=isolated_database_settings,
        auth=auth,
        storage_root=tmp_path / "projects",
    )
    client = TestClient(app)

    rt = client.get("/system/runtime")
    assert rt.status_code == 200
    assert rt.json()["llm_provider_key"] == "mock"

    assert (
        client.post(
            "/projects",
            json={
                "project_key": "PRJ-FULL",
                "title": "Akıllı Sıcaklık Ölçüm Sistemi",
                "technical_field": "Endüstriyel Ölçüm Sistemleri",
            },
            headers=headers,
        ).status_code
        == 200
    )

    up = client.post(
        "/projects/PRJ-FULL/sources",
        files={
            "file": (
                "bulus.md",
                b"Sistem Govde (20) uzerinde sicakligi olcen Sensor (10) icerir.",
                "text/markdown",
            )
        },
        headers=headers,
    )
    assert up.status_code == 200
    src_id = up.json()["source_id"]

    # Calling visual analysis on a Markdown text file MUST be rejected (400)!
    assert client.post("/projects/PRJ-FULL/extract", headers=headers).status_code == 200
    assert (
        client.post(
            "/projects/PRJ-FULL/visual-analyses",
            json={"source_id": src_id, "figure_number": "1"},
            headers=headers,
        ).status_code
        == 400
    )

    # Upload a real minimal PNG image and run visual analysis on it
    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00"
        b"\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    up_img = client.post(
        "/projects/PRJ-FULL/sources",
        files={"file": ("fig1.png", png_bytes, "image/png")},
        headers=headers,
    )
    assert up_img.status_code == 200
    img_src_id = up_img.json()["source_id"]

    vis = client.post(
        "/projects/PRJ-FULL/visual-analyses",
        json={
            "source_id": img_src_id,
            "figure_number": "1",
            "caption_or_hints": "Şekil 1 belirsiz yardımcı eleman kontrolü",
        },
        headers=headers,
    )
    assert vis.status_code == 200
    assert vis.json()["source_sha256"] == up_img.json()["sha256"]
    assert any(
        f["kind"] == "uncertain_localization" for f in vis.json()["cross_modal_findings"]
    )

    # Missing-Info Q&A loop
    qs = client.get("/projects/PRJ-FULL/questions", headers=headers)
    assert qs.status_code == 200
    assert len(qs.json()["questions"]) >= 1
    first_q = qs.json()["questions"][0]["question_key"]
    ans = client.post(
        f"/projects/PRJ-FULL/questions/{first_q}/answer",
        json={"answer_text": "Sürekli dijital örnekleme ile çalışır."},
        headers=headers,
    )
    assert ans.status_code == 200

    # Approve technical analysis
    assert (
        client.post("/projects/PRJ-FULL/analysis/review", json={}, headers=headers).status_code
        == 200
    )

    # Prior-Art comparison & approval (strictly separate from corporate RAG)
    pa = client.post(
        "/projects/PRJ-FULL/prior-art",
        json={
            "reference_doc_label": "D1-EP999999",
            "reference_text": "Mevcut teknikte mekanik kadranlı termometre kullanılmaktadır.",
        },
        headers=headers,
    )
    assert pa.status_code == 200
    pa_id = pa.json()["id"]
    assert (
        client.post(f"/projects/PRJ-FULL/prior-art/{pa_id}/approve", headers=headers).status_code
        == 200
    )

    # Terminology approval is an input condition of claim assembly
    analysis = client.get("/projects/PRJ-FULL/analysis", headers=headers).json()["analysis"]
    for el in analysis["snapshot"]["elements"]:
        term = client.post(
            "/projects/PRJ-FULL/terminology/review",
            json={
                "element_id": el["element_id"],
                "canonical_term": el["canonical_name"],
                "definition_text": el["technical_function"] or el["canonical_name"],
                "decision": "approved",
            },
            headers=headers,
        )
        assert term.status_code == 200, term.text

    # Strategy alternatives + Claim assembly
    alts = client.get("/projects/PRJ-FULL/strategy/alternatives", headers=headers)
    assert alts.status_code == 200
    assert len(alts.json()["alternatives"]) == 3
    chosen_targets = alts.json()["alternatives"][0]["targets"]
    assert (
        client.post(
            "/projects/PRJ-FULL/strategy/assemble",
            json={"targets": chosen_targets},
            headers=headers,
        ).status_code
        == 200
    )
    approve_resp = client.post("/projects/PRJ-FULL/claims/approve", headers=headers)
    assert approve_resp.status_code == 200, approve_resp.text

    # Generate 12-section full patent specification + abstract, edit, approve & export DOCX
    spec_res = client.post(
        "/projects/PRJ-FULL/specification",
        json={"jurisdiction": "TR-SMK"},
        headers=headers,
    )
    assert spec_res.status_code == 200
    assert len(spec_res.json()["specification"]["sections"]) == 12
    assert spec_res.json()["validation"]["passed"] is True

    assert (
        client.put(
            "/projects/PRJ-FULL/specification/sections",
            json={
                "section_key": "technical_field",
                "content": "Mevcut buluş endüstriyel sıcaklık ölçüm sensörleri ile ilgilidir.",
            },
            headers=headers,
        ).status_code
        == 200
    )
    assert (
        client.post("/projects/PRJ-FULL/specification/approve", headers=headers).status_code == 200
    )
    docx_resp = client.get("/projects/PRJ-FULL/specification/export", headers=headers)
    assert docx_resp.status_code == 200
    out_docx = tmp_path / "full_patent.docx"
    out_docx.write_bytes(docx_resp.content)
    with zipfile.ZipFile(out_docx, "r") as zf:
        xml = zf.read("word/document.xml").decode("utf-8")
        assert "TAM PATENT TASLAĞI (ONAYLI" in xml
        assert "ÖZET" in xml or "Ozet" in xml or "ÖZET".lower() in xml.lower()

    # Modify sensor function -> verify specification becomes stale & final spec export is blocked!
    rev2 = client.post(
        "/projects/PRJ-FULL/analysis/review",
        json={"updated_functions": {"el-sensor-10": "basıncı ölçen sensör"}},
        headers=headers,
    )
    assert rev2.status_code == 200
    assert client.get("/projects/PRJ-FULL/specification/export", headers=headers).status_code == 400
    events = client.get("/projects/PRJ-FULL/recompute-events", headers=headers).json()
    assert len(events["recompute_events"]) >= 1
