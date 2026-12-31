"""Acceptance tests for Qwen3-Embedding-0.6B, Grounding, Semantic Report & Promotion Reuse."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import pytest
from patent_api.db.connection import connect_database
from patent_api.db.migrations import discover_migrations, run_migrations
from patent_api.embedding_cli import resolve_embedding_model_id
from patent_api.main import (
    AnalysisReviewRequest,
    CorporatePromotionRequest,
    CreateProjectRequest,
    PersistentWorkspaceService,
    TerminologyReviewRequest,
)

from packages.agents.extraction import TechnicalExtractionAgent
from packages.documents.parsing import (
    SourceSpan,
)
from packages.documents.research_report import extract_report
from packages.governance.security import (
    DataClassification,
    GovernanceService,
    SecurityPolicyError,
)
from packages.models.artifacts import (
    QWEN3_REVISION,
    validate_approved_qwen3_artifact,
    validate_qwen3_artifact,
)
from packages.models.errors import ModelError
from packages.models.llm_gateway import LLMGateway, LLMProviderRegistry, MockLLMProvider
from packages.models.providers.qwen3_embedding import (
    Qwen3EmbeddingProvider,
    create_qwen3_config,
)


def _span(sid: str, text: str, page: int) -> SourceSpan:
    return SourceSpan(
        span_id=sid,
        source_id="src-rr-1",
        source_version=1,
        page_number=page,
        text=text,
        excerpt_sha256=hashlib.sha256(text.encode()).hexdigest(),
        original_location=f"pdf:p{page}:para1",
    )


def test_qwen3_artifact_validation_and_config_identity(tmp_path: Path) -> None:
    """Section 2.1 & 2.2: Missing/tampered artifact fails closed; config changes change FP."""
    with pytest.raises(ModelError):
        validate_qwen3_artifact(tmp_path / "nonexistent")

    bad_dir = tmp_path / "bad_qwen"
    bad_dir.mkdir()
    (bad_dir / "manifest.json").write_text('{"model_id":"wrong"}', encoding="utf-8")
    with pytest.raises(ModelError):
        validate_approved_qwen3_artifact(bad_dir)

    cfg1 = create_qwen3_config(device="cuda", precision="float16", max_tokens=1280)
    cfg2 = create_qwen3_config(device="cuda", precision="float16", max_tokens=1024)
    cfg3 = create_qwen3_config(
        device="cuda", precision="float16", max_tokens=1280, query_prefix="Instruct: Alt\nQuery: "
    )
    assert cfg1.fingerprint != cfg2.fingerprint
    assert cfg1.fingerprint != cfg3.fingerprint
    assert cfg1.pooling == "last_token"
    assert cfg1.dimension == 1024

    assert resolve_embedding_model_id("qwen3-embedding-0.6b") == "Qwen/Qwen3-Embedding-0.6B"
    assert resolve_embedding_model_id("bge-m3") == "BAAI/bge-m3"
    with pytest.raises(ValueError, match="Unsupported embedding model"):
        resolve_embedding_model_id("unknown-model-xyz")


@pytest.mark.skipif(
    os.getenv("RUN_EMBEDDING_TESTS") != "1",
    reason="Real GPU Qwen3-Embedding-0.6B test requires RUN_EMBEDDING_TESTS=1",
)
def test_qwen3_real_gpu_pooling_consistency_and_purpose_distinction() -> None:
    """Section 2.2: Real offline CUDA Qwen3-Embedding-0.6B verification."""
    art_path = (
        Path("storage/models/qwen3-embedding-0.6b") / QWEN3_REVISION / "runtime"
    )
    cfg = create_qwen3_config(device="cuda", precision="float16", max_tokens=1280)
    prov = Qwen3EmbeddingProvider(cfg, art_path, max_batch_size=8)

    q_vec = prov.embed_queries(("sıcaklık sensörü yakıt sıcaklığını ölçer",))[0]
    docs = prov.embed_documents(
        (
            "Termal algılayıcı, akış hattındaki yakıt sıcaklığını tespit eder.",
            "Uçak iniş takımı hidrolik fren diski.",
        )
    )
    single_d0 = prov.embed_documents(
        ("Termal algılayıcı, akış hattındaki yakıt sıcaklığını tespit eder.",)
    )[0]

    assert len(q_vec) == 1024
    assert math.isclose(math.hypot(*q_vec), 1.0, abs_tol=1e-3)
    assert math.isclose(math.hypot(*docs[0]), 1.0, abs_tol=1e-3)
    assert max(abs(a - b) for a, b in zip(docs[0], single_d0, strict=True)) < 1e-2

    sim_rel = sum(a * b for a, b in zip(q_vec, docs[0], strict=True))
    sim_unrel = sum(a * b for a, b in zip(q_vec, docs[1], strict=True))
    assert sim_rel > sim_unrel + 0.15

    # Query instruction prefix makes query token count strictly larger than document token count
    doc_tok = prov.count_tokens(("yakıt pompası",), purpose="document")[0]
    qry_tok = prov.count_tokens(("yakıt pompası",), purpose="query")[0]
    assert qry_tok > doc_tok

    # Token limit overflow MUST fail explicitly (no silent truncation!)
    short_prov = Qwen3EmbeddingProvider(
        create_qwen3_config(device="cuda", precision="float16", max_tokens=8),
        art_path,
        max_batch_size=4,
    )
    with pytest.raises(ModelError, match="token limit exceeded"):
        short_prov.embed_documents((" ".join(["sensör"] * 30),))


def test_true_per_statement_evidence_grounding_never_falls_back_to_first_span() -> None:
    """Section 4.1: Problem on span 2, effect on span 7, step on span 9 -> exact span IDs!"""
    sp1 = _span("sp-1", "Giriş: Bu belge genel proje kapsamını özetler.", page=1)
    sp2 = _span("sp-2", "Yüksek irtifada yakıt sıcaklığı kritik biçimde dalgalanır.", page=2)
    sp7 = _span("sp-7", "Çift kademeli manifold sayesinde yakıt sıcaklığı kararlı kalır.", page=7)
    sp9 = _span("sp-9", "Sensör ölçümü alındıktan sonra oransal valf açıklığı ayarlanır.", page=9)

    gov = GovernanceService()
    reg = LLMProviderRegistry()
    mock = MockLLMProvider()
    mock.register_response(
        "ExtractionOutput",
        {
            "technical_problem": "Yüksek irtifada yakıt sıcaklığı dalgalanır.",
            "technical_problem_span_ids": ["sp-2"],
            "technical_effect": "Yakıt sıcaklığı kararlı kalır.",
            "technical_effect_span_ids": ["sp-7"],
            "operating_principle": "Hiçbir belgede geçmeyen uydurma kuantum prensibi.",
            "operating_principle_span_ids": [],
            "process_step_items": [
                {"text": "Oransal valf açıklığı ayarlanır.", "span_ids": ["sp-9"]}
            ],
            "elements": [
                {
                    "element_id": "el-valf",
                    "canonical_name": "Oransal Valf",
                    "span_ids": ["sp-9"],
                }
            ],
            "relations": [],
        },
    )
    reg.register("mock", mock)
    ext = TechnicalExtractionAgent(LLMGateway(reg, gov), "mock")
    res, env = ext.extract_with_envelope(
        project_key="PRJ-GND",
        actor_id="expert",
        classification=DataClassification.PUBLIC,
        spans=(sp1, sp2, sp7, sp9),
    )
    assert env.status == "completed"

    by_kind = {s.kind: s for s in res.grounded_statements}
    assert by_kind["technical_problem"].evidence[0].source_reference.page_number == 2
    assert by_kind["technical_effect"].evidence[0].source_reference.page_number == 7
    assert by_kind["process_step"].evidence[0].source_reference.page_number == 9
    # NEVER assign sp-1 to any grounded statement!
    for stmt in res.grounded_statements:
        assert stmt.evidence[0].source_reference.page_number != 1
    # Unsupported operating_principle MUST be unresolved, NOT bound to sp-1!
    assert "operating_principle" not in by_kind
    assert any(k == "operating_principle" for k, _ in res.unresolved_statements)

    # A fabricated span_id supports nothing: the statement is never presented as grounded.
    mock.register_response(
        "ExtractionOutput",
        {
            "technical_problem": "Problem",
            "technical_problem_span_ids": ["sp-999-fabricated"],
            "elements": [],
            "relations": [],
        },
    )
    res, _env = ext.extract_with_envelope(
        project_key="PRJ-GND",
        actor_id="expert",
        classification=DataClassification.PUBLIC,
        spans=(sp1, sp2),
    )
    assert res.grounded_statements == ()
    assert ("technical_problem", "Problem") in res.unresolved_statements


def test_research_report_semantic_llm_extraction_and_unknown_span_rejection() -> None:
    """Section 4.2: Semantic Research Report extraction works on free-form prose & checks spans."""
    sp1 = _span("rr-sp-1", "D1 belgesi klasik sabit borulu soğutucuyu anlatmaktadır.", page=1)
    sp2 = _span(
        "rr-sp-2",
        "Buluşumuzdaki çift kademeli manifold bağımsız istemde korunmalı.",
        page=2,
    )

    gov = GovernanceService()
    reg = LLMProviderRegistry()
    mock = MockLLMProvider()
    mock.register_response(
        "ResearchReportItemsOutput",
        {
            "items": [
                {
                    "kind": "prior_art_disclosed_feature",
                    "text": "Sabit borulu soğutucu (D1)",
                    "span_ids": ["rr-sp-1"],
                },
                {
                    "kind": "independent_claim_feature",
                    "text": "Çift kademeli manifold",
                    "span_ids": ["rr-sp-2"],
                },
            ]
        },
    )
    reg.register("mock", mock)
    gw = LLMGateway(reg, gov)

    def _extract():
        return extract_report(
            (sp1, sp2),
            source_id="src-rr-1",
            source_version=1,
            gateway=gw,
            provider_key="mock",
            actor_id="expert",
            project_key="PRJ-RR",
            classification=DataClassification.PUBLIC,
        )

    result = _extract()
    payload = result.to_payload()
    assert result.extraction_mode == "semantic"
    assert payload["independent_claim_features"] == ["Çift kademeli manifold"]
    # Every conclusion keeps its own evidence, not one shared list.
    assert {i.kind: i.span_ids for i in result.items} == {
        "prior_art_disclosed_feature": ("rr-sp-1",),
        "independent_claim_feature": ("rr-sp-2",),
    }

    # Unknown span_id in semantic output MUST be rejected!
    mock.register_response(
        "ResearchReportItemsOutput",
        {
            "items": [
                {"kind": "distinguishing_feature", "text": "X", "span_ids": ["rr-sp-999"]}
            ]
        },
    )
    with pytest.raises(ValueError, match="unknown span_ids"):
        _extract()


def test_corporate_memory_promotion_reusable_across_projects_and_removed_on_rejection(
    isolated_database_settings,
    tmp_path: Path,
) -> None:
    """Section 4.3: Project A promotes approved term -> Project B retrieves it -> reject removes."""
    with connect_database(isolated_database_settings, autocommit=True) as conn:
        run_migrations(conn, discover_migrations(Path("deploy/migrations")))

    svc = PersistentWorkspaceService(
        isolated_database_settings,
        storage_root=tmp_path / "storage",
    )
    actor = "expert-corp"

    # Project A: upload, extract, approve analysis, approve terminology, promote to corporate memory
    svc.create_project(
        CreateProjectRequest(
            project_key="PRJ-A-PROMO",
            title="Kriyojenik Soğutma",
            data_classification=DataClassification.RESTRICTED,
        ),
        actor_id=actor,
    )
    svc.upload_and_parse_source(
        project_key="PRJ-A-PROMO",
        file_name="bbf_a.txt",
        content=(
            "Kriyojenik Eşanjör (10) sıvı hidrojen akışını kontrollü biçimde soğutur."
        ).encode(),
        actor_id=actor,
        source_role="invention_disclosure",
    )
    svc.run_extraction(project_key="PRJ-A-PROMO", actor_id=actor)
    rev_a = svc.review_analysis(
        project_key="PRJ-A-PROMO", review=AnalysisReviewRequest(), actor_id=actor
    )
    el_a = rev_a["snapshot"]["elements"][0]
    svc.review_terminology(
        project_key="PRJ-A-PROMO",
        payload=TerminologyReviewRequest(
            element_id=el_a["element_id"],
            canonical_term=el_a["canonical_name"],
            definition_text="Sıvı hidrojen akışını kontrollü biçimde soğutan kriyojenik eşanjör.",
            decision="approved",
        ),
        actor_id=actor,
    )

    def_txt = "Sıvı hidrojen akışını kontrollü biçimde soğutan kriyojenik eşanjör."
    # Silent downgrade from RESTRICTED -> PUBLIC MUST fail closed!
    with pytest.raises(SecurityPolicyError, match="downgrade"):
        svc.promote_to_corporate_memory(
            project_key="PRJ-A-PROMO",
            payload=CorporatePromotionRequest(
                element_id=el_a["element_id"],
                canonical_term=el_a["canonical_name"],
                definition_text=def_txt,
                data_classification=DataClassification.PUBLIC,
            ),
            actor_id=actor,
        )

    # Mismatched canonical_term MUST fail!
    with pytest.raises(ValueError, match="match the expert-approved terminology"):
        svc.promote_to_corporate_memory(
            project_key="PRJ-A-PROMO",
            payload=CorporatePromotionRequest(
                element_id=el_a["element_id"],
                canonical_term="Alakasız Başka Terim",
                definition_text="Test tanımı.",
                data_classification=DataClassification.INTERNAL,
            ),
            actor_id=actor,
        )

    promo_res = svc.promote_to_corporate_memory(
        project_key="PRJ-A-PROMO",
        payload=CorporatePromotionRequest(
            element_id=el_a["element_id"],
            canonical_term=el_a["canonical_name"],
            definition_text="Sıvı hidrojen akışını kontrollü biçimde soğutan kriyojenik eşanjör.",
            data_classification=DataClassification.INTERNAL,
            notes="Kurumsal sözlüğe eklendi.",
        ),
        actor_id=actor,
    )
    promo_id = promo_res["promotion"]["id"]

    # Project B: completely separate project queries corporate RAG and FINDS Project A's promotion!
    svc.create_project(
        CreateProjectRequest(project_key="PRJ-B-REUSE", title="Yeni Hidrojen Sistemi"),
        actor_id=actor,
    )
    svc.upload_and_parse_source(
        project_key="PRJ-B-REUSE",
        file_name="bbf_b.txt",
        content=(
            "Kriyojenik Eşanjör (10) sıvı hidrojen akışını soğutmak için kullanılır."
        ).encode(),
        actor_id=actor,
        source_role="invention_disclosure",
    )
    svc.run_extraction(project_key="PRJ-B-REUSE", actor_id=actor)
    svc.review_analysis(
        project_key="PRJ-B-REUSE", review=AnalysisReviewRequest(), actor_id=actor
    )
    ret_b = svc.run_corporate_retrieval(
        project_key="PRJ-B-REUSE", actor_id=actor, representation_type="B"
    )
    assert len(ret_b["runs"]) >= 1
    cands_b = ret_b["runs"][0]["results"]
    assert any(
        "corporate_memory_promotion:v1:" in str(c.get("source_file_name", ""))
        for c in cands_b
    )

    # Reject promotion in Project A -> Project C MUST NOT see rejected promotion!
    svc.reject_corporate_promotion(
        project_key="PRJ-A-PROMO", promotion_id=promo_id, actor_id=actor, notes="Revize edilecek."
    )
    svc.create_project(
        CreateProjectRequest(project_key="PRJ-C-AFTER-REJ", title="Red Sonrası Test"),
        actor_id=actor,
    )
    svc.upload_and_parse_source(
        project_key="PRJ-C-AFTER-REJ",
        file_name="bbf_c.txt",
        content=("Kriyojenik Eşanjör (10) sıvı hidrojen akışını soğutur.").encode(),
        actor_id=actor,
        source_role="invention_disclosure",
    )
    svc.run_extraction(project_key="PRJ-C-AFTER-REJ", actor_id=actor)
    svc.review_analysis(
        project_key="PRJ-C-AFTER-REJ", review=AnalysisReviewRequest(), actor_id=actor
    )
    with pytest.raises(ValueError, match="not available"):
        svc.run_corporate_retrieval(
            project_key="PRJ-C-AFTER-REJ", actor_id=actor, representation_type="B"
        )
