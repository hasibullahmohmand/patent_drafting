"""Acceptance & integration tests for the 13-agent, 26-node LangGraph architecture (Section 18)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import httpx
import pytest
from openpyxl import load_workbook
from pydantic import BaseModel

from packages.agents import (
    AgentRoleConfig,
    ClaimGenerationAgent,
    CriticAgent,
    ElementDefinitionAgent,
    ElementSuggestionAgent,
    InventionAnalysisAgent,
    ParaphraseAgent,
    PriorArtAnalysisAgent,
    ProtectionStrategyAgent,
    ReconciliationAndMissingInfoAgent,
    ResearcherAgent,
    SpecificationAgent,
    TechnicalExtractionAgent,
    VisualAnalysisAgent,
)
from packages.documents.parsing import (
    ProjectSourceRegistry,
    SourceSpan,
    VisualAnalysisService,
)
from packages.domain.enums import RetrievalMethod, SourceType
from packages.drafting.claims import ProtectionStrategy
from packages.evaluation.excel_report import generate_experiment_excel_report
from packages.governance.security import (
    DataClassification,
    GovernanceService,
    SecurityPolicyError,
)
from packages.graphs.workflow import (
    MULTI_AGENT_NODES,
    DependencyTracker,
    DraftingGraphState,
    build_patent_drafting_graph,
    export_compiled_graph_mermaid,
    get_compiled_graph_topology,
    migrate_legacy_checkpoint_stage,
)
from packages.knowledge.representation import (
    EpistemicStatus,
    ExpertDecisionStatus,
    TechnicalKnowledgeSnapshot,
)
from packages.models.llm_gateway import (
    LLMGateway,
    LLMProviderRegistry,
    LLMRequest,
    MockLLMProvider,
    OpenRouterLLMProvider,
)
from packages.rag.suitability import CandidateDefinitionContext
from packages.validation.claim_validator import ClaimCriticService


class _SimpleOut(BaseModel):
    ok: bool


def _make_span(span_id: str, text: str, source_id: str = "src-1") -> SourceSpan:
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return SourceSpan(
        span_id=span_id,
        source_id=source_id,
        source_version=1,
        text=text,
        excerpt_sha256=sha,
        page_number=1,
        original_location=f"v1|{span_id}",
    )


# ---------------------------------------------------------------------------
# 18.A: All 13 Agent Roles, Contracts, Grounding, Paraphrase Drift, Visual Blocked
# ---------------------------------------------------------------------------


def test_all_13_agents_contracts_grounding_and_paraphrase_invariants(tmp_path: Path) -> None:
    gov = GovernanceService()
    reg = LLMProviderRegistry()
    mock = MockLLMProvider(supports_vision=False)
    mock.register_response(
        "InventionAnalysisLLMOutput",
        {
            "invention_title": "Termal Valf Sistemi",
            "technical_field": "havacılık",
            "technical_problem": {"text": "Basınç dalgalanması", "span_ids": ["sp-1"]},
            "main_components": ["Sıcaklık Sensörü", "Oransal Valf"],
        },
    )
    mock.register_response(
        "ExtractionOutput",
        {
            "elements": [
                {
                    "element_id": "el-sensor",
                    "canonical_name": "Sıcaklık Sensörü",
                    "category": "sensor",
                    "reference_number": "10",
                    "technical_function": "yakıt sıcaklığını ölçer",
                    "span_ids": ["sp-1"],
                },
                {
                    "element_id": "el-valve",
                    "canonical_name": "Oransal Valf",
                    "category": "valve",
                    "reference_number": "20",
                    "technical_function": "akışı kademesiz ayarlar",
                    "span_ids": ["sp-2"],
                },
            ],
            "relations": [],
        },
    )
    mock.register_response(
        "GeneralDefinitionsOutput",
        {
            "definitions": [
                {
                    "element": "E01",
                    "sufficient": True,
                    "general_definition": "bulunduğu ortamın sıcaklığını ölçen",
                    "used_definition_ids": [101],
                }
            ]
        },
    )
    mock.register_response(
        "CaseDefinitionsOutput",
        {
            "definitions": [
                {
                    "element": "E01",
                    "sufficient": True,
                    "case_definition": "yakıt sıcaklığını ölçen",
                    "quotes": ["yakıt sıcaklığını ölçer"],
                }
            ]
        },
    )
    mock.register_response(
        "DefinitionSynthesesOutput",
        {
            "definitions": [
                {
                    "element": "E01",
                    "definition": "Yakıtın sıcaklığını ölçen bir sıcaklık sensörü [E01]",
                }
            ]
        },
    )
    mock.register_response(
        "ParaphraseLLMOutput",
        {
            "proposed_text": "Valf zorunludur ve 999 bar basınçta açmaz.",
            "detected_changes": ["changed modality, number, negation"],
        },
    )
    mock.register_response("CriticOutput", {"suggestions": []})
    reg.register("mock", mock)
    gw = LLMGateway(reg, gov)

    sp1 = _make_span("sp-1", "Sıcaklık sensörü (10) yakıt sıcaklığını ölçer.")
    sp2 = _make_span("sp-2", "Oransal valf (20) akışı kademesiz ayarlar.")

    # 6.1 InventionAnalysisAgent
    inv_agent = InventionAnalysisAgent(gw, "mock")
    inv_art, inv_env = inv_agent.analyze(
        project_key="PRJ-MA",
        title="Termal Valf",
        technical_field="havacılık",
        spans=(sp1, sp2),
        actor_id="expert-1",
        classification=DataClassification.PUBLIC,
    )
    assert inv_env.agent_id == "invention_analysis_agent"
    assert inv_env.status == "completed"
    assert inv_art.is_verified is False

    # 6.2 VisualAnalysisAgent: not_applicable when empty, blocked when vision unsupported
    vis_agent = VisualAnalysisAgent(VisualAnalysisService(gw, "mock"))
    vis_empty, vis_env_empty = vis_agent.analyze_all_figures(
        project_key="PRJ-MA",
        visual_sources=(),
        actor_id="expert-1",
        classification=DataClassification.PUBLIC,
    )
    assert vis_empty == ()
    assert vis_env_empty.status == "not_applicable"

    reg_img, _ = ProjectSourceRegistry(tmp_path).register_bytes(
        project_key="PRJ-MA",
        file_name="fig1.png",
        content=b"\x89PNG\r\n\x1a\n" + b"\x00" * 32,
        source_type=SourceType.TECHNICAL_DRAWING,
    )
    _, vis_env_blocked = vis_agent.analyze_all_figures(
        project_key="PRJ-MA",
        visual_sources=((reg_img, "1"),),
        actor_id="expert-1",
        classification=DataClassification.PUBLIC,
    )
    assert vis_env_blocked.status == "blocked"

    # 6.3 TechnicalExtractionAgent
    ext_agent = TechnicalExtractionAgent(gw, "mock", max_chars_per_segment=200)
    ext_res, ext_env = ext_agent.extract_with_envelope(
        project_key="PRJ-MA",
        actor_id="expert-1",
        classification=DataClassification.PUBLIC,
        spans=(sp1, sp2),
    )
    assert ext_env.status == "completed"
    assert len(ext_res.elements) == 2

    # 6.4 ReconciliationAndMissingInfoAgent
    snap = TechnicalKnowledgeSnapshot(
        project_key="PRJ-MA",
        title="Termal Valf",
        version_number=1,
        approved_by="expert-1",
        elements=tuple(
            e.model_copy(
                update={
                    "status": EpistemicStatus.VERIFIED,
                    "expert_decision": ExpertDecisionStatus.APPROVED,
                }
            )
            for e in ext_res.elements
        ),
        propositions=(),
    )
    rec_agent = ReconciliationAndMissingInfoAgent(gateway=None)
    _, qs, _, rec_env = rec_agent.run(
        snapshot=snap, actor_id="expert-1", classification=DataClassification.PUBLIC
    )
    assert rec_env.agent_id == "reconciliation_missing_info_agent"
    assert len(qs) >= 1

    # 6.5 ResearcherAgent, 6.6 ElementSuggestionAgent, 6.7 ElementDefinitionAgent
    res_agent = ResearcherAgent()
    cands = (
        CandidateDefinitionContext(
            representation_id=1,
            definition_id=101,
            source_file_name="synth.xlsx",
            element_name="sıcaklık algılayıcısı",
            definition_text="Sıcaklığı ölçen eleman.",
            retrieval_rank=1,
            retrieval_method=RetrievalMethod.BM25,
        ),
    )
    r_res, r_env = res_agent.research_element(
        element=snap.elements[0],
        snapshot=snap,
        raw_candidates=cands,
        actor_id="expert-1",
        classification=DataClassification.PUBLIC,
    )
    assert r_env.status == "completed"
    assert all(c.is_current_invention_fact is False for c in r_res.candidates)

    sug_agent = ElementSuggestionAgent()
    sugs, _ = sug_agent.suggest(
        element=snap.elements[0], research_result=r_res, snapshot=snap, actor_id="expert-1"
    )
    assert len(sugs) == 1
    assert sugs[0].auto_approved is False

    def_agent = ElementDefinitionAgent(gw, "mock")
    layered_def, def_env = def_agent.propose(
        element=snap.elements[0],
        snapshot=snap,
        research_result=r_res,
        actor_id="expert-1",
        classification=DataClassification.PUBLIC,
    )
    assert def_env.status == "completed"
    assert layered_def.general_concept_basis == "corporate_definitions"
    assert layered_def.general.definition_ids == (101,)
    assert layered_def.proposed_definition.endswith("ölçen bir sıcaklık sensörü (10)")
    assert layered_def.corporate_example_ids == (101,)

    # 6.8 PriorArtAnalysisAgent + 6.9 ProtectionStrategyAgent (unapproved PA cannot transfer!)
    pa_agent = PriorArtAnalysisAgent()
    pa_rep, pa_env = pa_agent.analyze(
        snapshot=snap,
        reference_doc_label="EP-SYNTH-99",
        reference_text="Sadece mekanik valf bulunur; sıcaklık sensörü yoktur.",
        actor_id="expert-1",
        classification=DataClassification.PUBLIC,
    )
    assert pa_env.status == "completed"
    assert pa_rep is not None
    strat_agent = ProtectionStrategyAgent()
    alts, strat_env = strat_agent.propose_alternatives(
        snapshot=snap,
        prior_art_reports=(pa_rep,),  # unapproved -> safely ignored instead of crashing/importing
        actor_id="expert-1",
        classification=DataClassification.PUBLIC,
    )
    assert strat_env.status == "completed"
    assert len(alts) >= 2

    # 6.10 ClaimGenerationAgent, 6.11 ParaphraseAgent (catches drift!), 6.12 Spec, 6.13 Critic
    strat = ProtectionStrategy(
        project_key="PRJ-MA",
        analysis_version=1,
        targets=alts[0].targets,
        status="approved",
        approved_by="expert-1",
    )
    clm_agent = ClaimGenerationAgent(gateway=None)
    draft, clm_env = clm_agent.generate(
        snapshot=snap, strategy=strat, actor_id="expert-1", classification=DataClassification.PUBLIC
    )
    assert clm_env.status == "completed"

    para_agent = ParaphraseAgent(
        gw,
        "mock",
        role_config=AgentRoleConfig(agent_id="paraphrase_agent", provider_key="mock", mode="llm"),
    )
    p_res, p_env = para_agent.paraphrase(
        project_key="PRJ-MA",
        artifact_kind="claim_module",
        artifact_id="m-1",
        original_text="Valf tercihen 40 bar basınçta açar.",
        required_terms=("valf",),
        actor_id="expert-1",
        classification=DataClassification.PUBLIC,
    )
    assert p_res.passed_invariant_check is False
    assert p_env.status == "waiting_for_expert"
    assert any("NUMERIC_DRIFT" in w for w in p_res.drift_warnings)
    assert any("NEGATION_POLARITY_DRIFT" in w for w in p_res.drift_warnings)
    assert any("MODALITY_DRIFT" in w for w in p_res.drift_warnings)

    spec_agent = SpecificationAgent(gateway=None)
    spec_draft, spec_env = spec_agent.draft(
        snapshot=snap,
        claim_draft=draft,
        actor_id="expert-1",
        classification=DataClassification.PUBLIC,
    )
    assert spec_env.status == "completed"
    assert len(spec_draft.sections) == 12

    critic_agent = CriticAgent(ClaimCriticService(gw, "mock"))
    findings, crit_env = critic_agent.review_claims(
        draft=draft, snapshot=snap, actor_id="expert-1", classification=DataClassification.PUBLIC
    )
    assert crit_env.status == "completed"
    assert all(f.can_override_deterministic_validator is False for f in findings)


# ---------------------------------------------------------------------------
# 18.B & 18.E: Real 26-Node LangGraph Topology, Conditional Paraphrase, Targeted Repair,
#              Legacy Migration, Duplicate Decision, Selective Recompute, Governance
# ---------------------------------------------------------------------------


def test_real_26_node_langgraph_topology_routing_repair_and_resume() -> None:
    graph = build_patent_drafting_graph()
    topo = get_compiled_graph_topology(graph)
    assert topo["node_count"] == len(MULTI_AGENT_NODES) == 26
    assert "advance_stage" not in topo["nodes"]
    assert "invention_analysis" in topo["nodes"]
    assert "claim_paraphrase" in topo["nodes"]
    assert "specification_paraphrase" in topo["nodes"]
    assert "final_consistency_review" in topo["nodes"]

    mermaid = export_compiled_graph_mermaid(graph)
    assert "graph TD" in mermaid or "flowchart" in mermaid
    assert "technical_extraction" in mermaid
    assert "claim_critic" in mermaid

    # Legacy checkpoint migration
    assert migrate_legacy_checkpoint_stage("missing_info_resolution") == "missing_information"
    assert (
        migrate_legacy_checkpoint_stage("validation_and_critic") == "deterministic_claim_validation"
    )

    # Conditional paraphrase + targeted repair loop bounded termination
    executed: list[str] = []

    def _track(name: str):
        def _fn(st: DraftingGraphState) -> DraftingGraphState:
            executed.append(name)
            return st

        return _fn

    def _failing_val(st: DraftingGraphState) -> DraftingGraphState:
        executed.append("deterministic_claim_validation")
        return {**st, "needs_repair": True, "repair_target": "claim_assembly"}

    repair_graph = build_patent_drafting_graph(
        stage_handlers={
            "claim_assembly": _track("claim_assembly"),
            "claim_paraphrase": _track("claim_paraphrase"),
            "deterministic_claim_validation": _failing_val,
        }
    )
    res = repair_graph.invoke(
        {
            "project_key": "PRJ-REPAIR",
            "current_stage": "claim_assembly",
            "paraphrase_claims_requested": True,
            "max_repair_attempts": 2,
        },
        config={"configurable": {"thread_id": "PRJ-REPAIR"}},
    )
    assert "claim_paraphrase" in executed
    assert executed.count("claim_assembly") == 3  # initial + 2 bounded repairs
    assert res.get("terminal_error") is not None
    assert "bounded repair loop limit" in res["terminal_error"]

    # Duplicate expert decision rejected on resume
    with pytest.raises(ValueError, match="Duplicate expert decision"):
        graph.invoke(
            {
                "project_key": "PRJ-DUP",
                "current_stage": "expert_technical_review",
                "processed_decision_ids": ["dec-100"],
                "incoming_decision_id": "dec-100",
            },
            config={"configurable": {"thread_id": "PRJ-DUP"}},
        )


def test_selective_recompute_two_independent_branches_and_restricted_openrouter_block(
    tmp_path: Path,
) -> None:
    # Two independent branches: temperature sensor vs housing
    tracker = DependencyTracker()
    tracker.register(node_key="element:el-temp", node_type="element")
    tracker.register(node_key="element:el-housing", node_type="element")
    for rep in ("A", "B", "C"):
        tracker.register(
            node_key=f"query:{rep}:el-temp",
            node_type="query",
            upstream_keys=("element:el-temp",),
        )
        tracker.register(
            node_key=f"query:{rep}:el-housing",
            node_type="query",
            upstream_keys=("element:el-housing",),
        )
    tracker.register(
        node_key="def:el-temp", node_type="definition", upstream_keys=("query:B:el-temp",)
    )
    tracker.register(
        node_key="def:el-housing", node_type="definition", upstream_keys=("query:B:el-housing",)
    )

    affected = tracker.mark_updated("element:el-temp")
    assert set(affected) == {
        "query:A:el-temp",
        "query:B:el-temp",
        "query:C:el-temp",
        "def:el-temp",
    }
    # Unaffected branch stays fresh!
    assert tracker.get("query:A:el-housing").stale is False
    assert tracker.get("query:B:el-housing").stale is False
    assert tracker.get("def:el-housing").stale is False

    # Scenario 7: External OpenRouter request with RESTRICTED data blocked BEFORE HTTP call!
    http_called = {"count": 0}

    def _forbid_http(_req: httpx.Request) -> httpx.Response:
        http_called["count"] += 1
        return httpx.Response(200, json={})

    provider = OpenRouterLLMProvider(
        model_id="z-ai/glm-5.3:free",
        api_key="sk-or-test-key",
        transport=httpx.MockTransport(_forbid_http),
    )
    gov = GovernanceService()
    reg = LLMProviderRegistry()
    reg.register("openrouter", provider)
    gw = LLMGateway(reg, gov)
    with pytest.raises(SecurityPolicyError):
        gw.invoke_structured(
            provider_key="openrouter",
            request=LLMRequest(
                prompt_version="v1",
                system_prompt="sys",
                user_prompt="Confidential corporate retrieval excerpt",
                output_schema_name="SimpleOut",
            ),
            response_model=_SimpleOut,
            actor_id="eval-runner",
            project_key="PRJ-CONF",
            classification=DataClassification.RESTRICTED,
            explicit_external_authorization=True,
        )
    assert http_called["count"] == 0

    # Formula injection neutralization in Excel report
    xlsx = tmp_path / "formula_safe.xlsx"
    generate_experiment_excel_report(
        output_path=xlsx,
        experiment_summary={"formula_payload": '=HYPERLINK("http://evil.example")'},
        traces=[],
        spans=[],
        node_metrics=[],
        error_analysis=[],
        judge_results=[],
        retrieval_results=[],
        ablation_results=[],
        model_comparison=[],
        before_after=[],
    )
    wb = load_workbook(xlsx)
    val = wb["Experiment Summary"].cell(row=2, column=2).value
    assert str(val).startswith("'=")
