"""Acceptance tests for Multi-Agent Integration & Multimodal Closure (Section 7)."""

from __future__ import annotations

import hashlib
import inspect
import struct
import zlib
from pathlib import Path

import httpx
import pytest
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    NumberObject,
)

from packages.agents import (
    ClaimGenerationAgent,
    TechnicalExtractionAgent,
)
from packages.agents import research_agents as research_agents_mod
from packages.agents.extraction import integrate_visual_analyses_into_knowledge
from packages.documents.parsing import (
    DocumentParserService,
    ProjectSourceRegistry,
    SourceSpan,
    VisualDrawingAnalysis,
    VisualElementObservation,
    VisualRelationObservation,
)
from packages.domain.enums import EvidenceType, RelationType, SourceType
from packages.domain.sources import Evidence, SourceReference
from packages.drafting.claims import ProtectionStrategy, ProtectionTarget
from packages.evaluation.evaluators import LLMJudgeService
from packages.governance.security import (
    DataClassification,
    GovernanceService,
    SecurityPolicyError,
)
from packages.graphs.workflow import (
    _gate_is_satisfied,
    _make_named_node,
    build_patent_drafting_graph,
)
from packages.knowledge.representation import (
    EpistemicStatus,
    ExpertDecisionStatus,
    FreshnessStatus,
    KnowledgeBasis,
    TechnicalKnowledgeSnapshot,
    UniversalElement,
)
from packages.models.llm_gateway import (
    LLMGateway,
    LLMProviderRegistry,
    MockLLMProvider,
    OpenRouterLLMProvider,
)
from tests.integration.docx_files import write_docx


def _make_valid_1x1_png() -> bytes:
    """Create a real, minimal valid 1x1 RGB PNG binary."""
    sig = b"\x89PNG\r\n\x1a\n"

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    idat = _chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00"))
    iend = _chunk(b"IEND", b"")
    return sig + ihdr + idat + iend


def _make_synthetic_docx_with_image(path: Path, png_bytes: bytes) -> None:
    write_docx(
        path,
        [
            "Buluş bir gövde (10) ve soğutma manifoldu (20) içerir.",
            png_bytes,
            "Şekil 1: Gövde (10) ile manifold (20) bağlantısı.",
        ],
    )


def _make_synthetic_vector_pdf(path: Path) -> None:
    writer = PdfWriter()
    page = writer.add_blank_page(width=400, height=400)
    stream = DecodedStreamObject()
    stream.set_data(b"0 0 m\n100 0 l\n100 100 l\n0 100 l\nS\n")
    page[NameObject("/Contents")] = writer._add_object(stream)
    with path.open("wb") as fh:
        writer.write(fh)


def _make_synthetic_raster_pdf(path: Path) -> None:
    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=200)
    img_stream = DecodedStreamObject()
    img_stream.set_data(b"\xff\x00\x00")
    img_stream[NameObject("/Type")] = NameObject("/XObject")
    img_stream[NameObject("/Subtype")] = NameObject("/Image")
    img_stream[NameObject("/Width")] = NumberObject(1)
    img_stream[NameObject("/Height")] = NumberObject(1)
    img_stream[NameObject("/ColorSpace")] = NameObject("/DeviceRGB")
    img_stream[NameObject("/BitsPerComponent")] = NumberObject(8)
    img_ref = writer._add_object(img_stream)
    res = DictionaryObject(
        {NameObject("/XObject"): DictionaryObject({NameObject("/Im0"): img_ref})}
    )
    page[NameObject("/Resources")] = res
    content = DecodedStreamObject()
    content.set_data(b"q\n100 0 0 100 10 10 cm\n/Im0 Do\nQ\n")
    page[NameObject("/Contents")] = writer._add_object(content)
    with path.open("wb") as fh:
        writer.write(fh)


# ---------------------------------------------------------------------------
# Defect 1: Missing handler MUST fail explicitly (never completed/executed)
# ---------------------------------------------------------------------------


def test_missing_node_handler_fails_explicitly_and_forged_gate_rejected() -> None:
    node_fn = _make_named_node("element_definition", None)
    out = node_fn({"project_key": "PRJ-T", "current_stage": "element_definition"})
    assert out["stage_statuses"]["element_definition"] == "failed"
    assert out["node_execution_modes"]["element_definition"] == "failed"
    assert "No operational handler registered" in (out.get("terminal_error") or "")

    # Compiled graph without handlers must also fail at source_registration (never complete!)
    strict_graph = build_patent_drafting_graph()
    res = strict_graph.invoke(
        {"project_key": "PRJ-T", "current_stage": "source_registration"},
        config={"configurable": {"thread_id": "PRJ-T"}},
    )
    assert res["stage_statuses"]["source_registration"] == "failed"
    assert "completed" not in res.get("completed_stages", [])

    # Forged approved_by string with verified_approvals=False MUST NOT satisfy gate
    forged_state = {
        "analysis_approved_by": "forged-actor",
        "verified_approvals": {"expert_technical_review": False},
    }
    assert _gate_is_satisfied(forged_state, "expert_technical_review") is False  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Defect 2: Multimodal DOCX embedded image, PDF raster/vector & visual-only relation
# ---------------------------------------------------------------------------


def test_multimodal_docx_pdf_embedded_drawings_and_visual_only_relation(tmp_path: Path) -> None:
    png_bytes = _make_valid_1x1_png()
    reg = ProjectSourceRegistry(tmp_path / "storage")
    parser = DocumentParserService()

    # 1. Real DOCX with embedded PNG
    docx_file = tmp_path / "invention.docx"
    _make_synthetic_docx_with_image(docx_file, png_bytes)
    docx_src, _ = reg.register_bytes(
        project_key="PRJ-MM",
        file_name="invention.docx",
        content=docx_file.read_bytes(),
        source_type=SourceType.DOCUMENT,
    )
    parsed_docx = parser.parse(docx_src)
    assert parsed_docx.status == "parsed"
    assert len(parsed_docx.spans) == 2
    assert len(parsed_docx.extracted_visuals) == 1
    vis_docx = parsed_docx.extracted_visuals[0]
    assert vis_docx.extraction_kind == "docx_embedded"
    assert vis_docx.page_number is None  # DOCX must NEVER fabricate physical page numbers
    assert Path(vis_docx.storage_ref).is_file()
    assert "Şekil 1" in vis_docx.caption

    # 2. Real PDF with embedded raster image
    pdf_raster = tmp_path / "raster.pdf"
    _make_synthetic_raster_pdf(pdf_raster)
    pdf_r_src, _ = reg.register_bytes(
        project_key="PRJ-MM",
        file_name="raster.pdf",
        content=pdf_raster.read_bytes(),
        source_type=SourceType.DOCUMENT,
    )
    parsed_pdf_r = parser.parse(pdf_r_src)
    assert len(parsed_pdf_r.extracted_visuals) == 1
    assert parsed_pdf_r.extracted_visuals[0].extraction_kind == "pdf_raster"
    assert parsed_pdf_r.extracted_visuals[0].page_number == 1

    # 3. Real PDF with vector drawing operators (must NOT be silently ignored)
    pdf_vec = tmp_path / "vector.pdf"
    _make_synthetic_vector_pdf(pdf_vec)
    pdf_v_src, _ = reg.register_bytes(
        project_key="PRJ-MM",
        file_name="vector.pdf",
        content=pdf_vec.read_bytes(),
        source_type=SourceType.DOCUMENT,
    )
    parsed_pdf_v = parser.parse(pdf_v_src)
    assert parsed_pdf_v.vector_drawing_pages == (1,)

    # 4. Visual-only relation enters TechnicalKnowledgeSnapshot with VISUAL_OBSERVATION evidence
    ev_txt = parsed_docx.spans[0].to_evidence()
    text_els = (
        UniversalElement(
            element_id="el-10",
            canonical_name="Gövde",
            reference_numbers=("10",),
            evidence=(ev_txt,),
        ),
        UniversalElement(
            element_id="el-20",
            canonical_name="Soğutma Manifoldu",
            reference_numbers=("20",),
            evidence=(ev_txt,),
        ),
    )
    va = VisualDrawingAnalysis(
        source_id=vis_docx.asset_id,
        source_sha256=vis_docx.image_sha256,
        source_version=1,
        figure_number="1",
        observations=(
            VisualElementObservation(
                observation_id="o1", figure_number="1", label="Gövde", reference_number="10"
            ),
            VisualElementObservation(
                observation_id="o2",
                figure_number="1",
                label="Soğutma Manifoldu",
                reference_number="20",
            ),
        ),
        relations=(
            VisualRelationObservation(
                relation_id="vr1",
                figure_number="1",
                subject_label="10",
                target_label="20",
                relation_type=RelationType.CONNECTION,
                description="flanş bağlantısı ile bağlıdır",
            ),
        ),
        cross_modal_findings=(),
    )
    merged_els, merged_props = integrate_visual_analyses_into_knowledge(
        elements=text_els, propositions=(), visual_analyses=(va,)
    )
    assert len(merged_els) == 2
    assert len(merged_props) == 1
    assert merged_props[0].status == EpistemicStatus.EXTRACTED_UNVERIFIED
    assert merged_props[0].evidence[0].evidence_type == EvidenceType.VISUAL_OBSERVATION
    assert merged_props[0].subject_element_id == "el-10"
    assert merged_props[0].target_element_id == "el-20"


# ---------------------------------------------------------------------------
# Defect 6: Prod/Eval separation, Cross-chunk ID collision, Claim alt validation, Judge default
# ---------------------------------------------------------------------------


def test_prod_eval_separation_cross_chunk_merge_claim_alt_validation_and_judge_fail_closed() -> (
    None
):
    # 1. Production research_agents.py MUST NOT import packages.evaluation
    src_text = inspect.getsource(research_agents_mod)
    assert "packages.evaluation" not in src_text

    # 2. Cross-chunk merging preserves distinct elements even when both chunks reuse "el-1"!
    gov = GovernanceService()
    reg = LLMProviderRegistry()
    chunk_calls = {"i": 0}

    class _TwoChunkMock(MockLLMProvider):
        def generate_json(self, request, *, timeout_seconds: float):
            idx = chunk_calls["i"]
            chunk_calls["i"] += 1
            if idx == 0:
                payload = {
                    "elements": [
                        {
                            "element_id": "el-1",
                            "canonical_name": "Gövde",
                            "reference_number": "10",
                            "span_ids": ["sp-1"],
                        }
                    ],
                    "relations": [],
                }
            else:
                payload = {
                    "elements": [
                        {
                            "element_id": "el-1",  # Reused ID for a DIFFERENT element!
                            "canonical_name": "Oransal Valf",
                            "reference_number": "40",
                            "span_ids": ["sp-2"],
                        }
                    ],
                    "relations": [],
                }
            self.register_response("ExtractionOutput", payload)
            return super().generate_json(request, timeout_seconds=timeout_seconds)

    reg.register("two_chunk", _TwoChunkMock())
    gw = LLMGateway(reg, gov)
    sp1 = SourceSpan(
        span_id="sp-1",
        source_id="src-1",
        source_version=1,
        text="Gövde (10) " + ("a" * 40),
        excerpt_sha256=hashlib.sha256(b"sp1").hexdigest(),
        original_location="v1|sp-1",
    )
    sp2 = SourceSpan(
        span_id="sp-2",
        source_id="src-1",
        source_version=1,
        text="Oransal valf (40) " + ("b" * 40),
        excerpt_sha256=hashlib.sha256(b"sp2").hexdigest(),
        original_location="v1|sp-2",
    )
    ext = TechnicalExtractionAgent(gw, "two_chunk", max_chars_per_segment=60)
    res, env = ext.extract_with_envelope(
        project_key="PRJ-CHUNK",
        actor_id="expert",
        classification=DataClassification.PUBLIC,
        spans=(sp1, sp2),
    )
    assert env.status == "completed"
    assert len(res.elements) == 2
    assert {e.canonical_name for e in res.elements} == {"Gövde", "Oransal Valf"}

    # 3. ClaimGenerationAgent keeps the approved wording when the model invents a number
    mock_clm = MockLLMProvider()
    mock_clm.register_response(
        "ClaimGenerationLLMOutput",
        {
            "claims": [{"claim_id": "C1", "text": "9999 bar basınçta açan en az bir valf [E01]"}]
        },
    )
    reg2 = LLMProviderRegistry()
    reg2.register("clm_llm", mock_clm)
    gw2 = LLMGateway(reg2, gov)
    ev = Evidence(
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        source_reference=SourceReference(source_id="s1", original_location="v1|s1"),
        excerpt="Valf (10) 40 bar basınçta açar.",
    )
    snap = TechnicalKnowledgeSnapshot(
        project_key="PRJ-CLM",
        title="Valf",
        version_number=1,
        approved_by="expert-1",
        elements=(
            UniversalElement(
                element_id="el-1",
                canonical_name="Valf",
                reference_numbers=("10",),
                technical_function="40 bar basınçta açar",
                status=EpistemicStatus.VERIFIED,
                basis=KnowledgeBasis.CASE_SPECIFIC,
                expert_decision=ExpertDecisionStatus.APPROVED,
                freshness=FreshnessStatus.CURRENT,
                evidence=(ev,),
            ),
        ),
        propositions=(),
    )
    strat = ProtectionStrategy(
        project_key="PRJ-CLM",
        analysis_version=1,
        targets=(
            ProtectionTarget(
                target_id="t1",
                title="Valf Sistemi",
                claim_category="system",
                is_independent_target=True,
                element_ids=("el-1",),
            ),
        ),
        status="approved",
        approved_by="expert-1",
    )
    clm_agent = ClaimGenerationAgent(gw2, "clm_llm")
    clm_draft, clm_env = clm_agent.generate(
        snapshot=snap,
        strategy=strat,
        actor_id="expert-1",
        classification=DataClassification.PUBLIC,
    )
    assert any("9999" in f for f in clm_env.validation_findings)
    assert "9999" not in clm_draft.claims[0].assembled_text

    # 4. Judge defaults to UNKNOWN classification (fail-closed on external provider!)
    reg3 = LLMProviderRegistry()
    reg3.register(
        "or_judge",
        OpenRouterLLMProvider(
            model_id="nvidia/nemotron-3.5-super-vl:free",
            api_key="sk-or-dummy",
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={})),
        ),
    )
    judge = LLMJudgeService(gateway=LLMGateway(reg3, gov), judge_provider_key="or_judge")
    with pytest.raises(SecurityPolicyError):
        judge.evaluate(
            case_id="C1",
            trace_id="t1",
            span_id="s1",
            workflow_node="technical_extraction",
            criterion="groundedness",
            source_evidence="secret",
            expected_reference={},
            actual_output={},
            # classification omitted -> defaults to UNKNOWN -> MUST block external judge!
        )


# ---------------------------------------------------------------------------
# Defect 3 & 4: OpenRouter live-mode BLOCKED without key & controlled HTTP dispatch
# ---------------------------------------------------------------------------


def test_openrouter_live_mode_blocks_without_key_and_dispatches_http(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json

    from scripts.run_dev_evaluation_suite import run_dev_evaluation_suite

    # 1. Without OPENROUTER_API_KEY, live mode MUST return BLOCKED (never silent mock fallback)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(
        "scripts.run_dev_evaluation_suite._load_local_dotenv_safely", lambda _p: False
    )
    res = run_dev_evaluation_suite(
        mode="live",
        output_dir=tmp_path / "exp",
    )
    assert res["summary"]["status"] == "BLOCKED_EXTERNAL"
    assert res["summary"]["execution_mode"] == "live"
    assert "OPENROUTER_API_KEY" in res["summary"]["reason"]

    # 2. With controlled httpx.MockTransport, OpenRouterLLMProvider dispatches real HTTP payload
    captured_requests: list[dict] = []

    def _mock_or_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append({"url": str(request.url), "body": body})
        return httpx.Response(
            200,
            json={
                "id": "gen-test-1",
                "model": "nvidia/nemotron-3.5-super-vl:free",
                "provider": "Nvidia-Free",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "elements": [
                                        {
                                            "element_id": "el-1",
                                            "canonical_name": "Gövde",
                                            "reference_number": "10",
                                            "span_ids": ["sp-1"],
                                        }
                                    ],
                                    "relations": [],
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165},
            },
        )

    gov = GovernanceService()
    reg = LLMProviderRegistry()
    reg.register(
        "or_live_test",
        OpenRouterLLMProvider(
            model_id="nvidia/nemotron-3.5-super-vl:free",
            api_key="sk-or-test-key",
            transport=httpx.MockTransport(_mock_or_handler),
        ),
    )
    gw = LLMGateway(reg, gov)
    sp = SourceSpan(
        span_id="sp-1",
        source_id="src-1",
        source_version=1,
        text="Gövde (10) yüksek mukavemetli yapıya sahiptir.",
        excerpt_sha256=hashlib.sha256(b"sp1").hexdigest(),
        original_location="v1|sp-1",
    )
    ext = TechnicalExtractionAgent(gw, "or_live_test")
    out, env = ext.extract_with_envelope(
        project_key="PRJ-OR",
        actor_id="expert",
        classification=DataClassification.PUBLIC,
        spans=(sp,),
    )
    assert env.status == "completed"
    assert len(out.elements) == 1
    assert len(captured_requests) == 1
    assert captured_requests[0]["url"].endswith("/chat/completions")
    assert captured_requests[0]["body"]["model"] == "nvidia/nemotron-3.5-super-vl:free"

