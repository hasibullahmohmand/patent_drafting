"""Comprehensive unit & workflow integration tests for Phase 5 Claim Generation."""

from __future__ import annotations

import unittest
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from packages.agents.claims import (
    ClaimGenerationConfig,
    apply_claim_review_decision,
    export_final_istemler,
)
from packages.domain.claims import (
    ClaimDraftingLLMOutput,
    ClaimFeature,
    ClaimFeatureAnalysisLLMOutput,
    ClaimFeatureAnalysisResult,
    ClaimGenerationInput,
    ClaimInputPriorArtContext,
    ClaimInputTanim,
    ClaimPlan,
    ClaimPlanLLMOutput,
    ClaimReviewDecision,
    ClaimSemanticValidationLLMOutput,
    ClaimValidationIssue,
    DraftedClaim,
    DraftedClaimLLMItem,
    PlannedClaim,
    assemble_claim_generation_input,
    build_claim_dependency_graph,
    get_claim_descendants,
    parse_turkish_claim_dependencies,
    render_istemler_text,
    validate_claim_set_deterministic,
)
from packages.domain.tanim import UnsurReferenceMapping
from packages.domain.unsur import (
    ExtractedElement,
    InventionAnalysisResult,
    SourceDocument,
    SourceEvidence,
)
from packages.graphs.claim_generation_workflow import build_claim_generation_graph


def _make_sample_input(*, with_refs: bool = True) -> ClaimGenerationInput:
    doc = SourceDocument(
        document_id="DOC-BBF",
        document_type="bbf",
        title="Örnek Buluş Bildirim Formu",
        text="Kelepçe düzeneği gövde üzerinde iletim hattını tutan birinci tutucu ve ikinci tutucu içerir. Yataklama elemanı esnek malzemeden veya metal malzemeden olabilir.",
    )
    elems = [
        ExtractedElement(
            element_id="E01",
            canonical_name="Kelepçe düzeneği",
            element_type="system",
            evidence=[SourceEvidence(document_id="DOC-BBF", document_type="bbf", source_location="p1", quote="Kelepçe düzeneği")],
        ),
        ExtractedElement(
            element_id="E02",
            canonical_name="Birinci tutucu",
            element_type="component",
            parent_element_id="E01",
            evidence=[SourceEvidence(document_id="DOC-BBF", document_type="bbf", source_location="p1", quote="birinci tutucu")],
        ),
        ExtractedElement(
            element_id="E03",
            canonical_name="İkinci tutucu",
            element_type="component",
            parent_element_id="E01",
            evidence=[SourceEvidence(document_id="DOC-BBF", document_type="bbf", source_location="p1", quote="ikinci tutucu")],
        ),
        ExtractedElement(
            element_id="E04",
            canonical_name="Yataklama elemanı",
            element_type="component",
            parent_element_id="E01",
            evidence=[SourceEvidence(document_id="DOC-BBF", document_type="bbf", source_location="p1", quote="Yataklama elemanı")],
        ),
    ]
    refs = (
        [
            UnsurReferenceMapping(element_id="E01", canonical_name="Kelepçe düzeneği", reference_number="1", status="approved"),
            UnsurReferenceMapping(element_id="E02", canonical_name="Birinci tutucu", reference_number="2", status="approved"),
            UnsurReferenceMapping(element_id="E03", canonical_name="İkinci tutucu", reference_number="3", status="approved"),
            UnsurReferenceMapping(element_id="E04", canonical_name="Yataklama elemanı", reference_number="4", status="approved"),
        ]
        if with_refs
        else []
    )
    analysis = InventionAnalysisResult(
        invention_summary="Bir kelepçe düzeneği.",
        technical_problem="Titreşim ve erişim zorluğu.",
        technical_solution="Karşılıklı tutucular arasında yataklama elemanı.",
    )
    tanims = [
        ClaimInputTanim(
            tanim_id="T01",
            element_id="E01",
            element_name="Kelepçe düzeneği",
            reference_number="1" if with_refs else None,
            definition_text="Birinci tutucu ve ikinci tutucu içeren kelepçe düzeneği.",
            is_human_approved=True,
            validation_status="valid",
            evidence_ids=["EV-E01-01"],
        ),
        ClaimInputTanim(
            tanim_id="T04",
            element_id="E04",
            element_name="Yataklama elemanı",
            reference_number="4" if with_refs else None,
            definition_text="Esnek malzemeden veya metal malzemeden üretilen yataklama elemanı.",
            is_human_approved=True,
            validation_status="valid",
            evidence_ids=["EV-E04-01"],
        ),
    ]
    from packages.domain.claims import ClaimEvidenceItem

    return ClaimGenerationInput(
        invention_id="TEST-001",
        invention_scope_id="sess-test",
        invention_title="Bir kelepçe düzeneği",
        main_subject="Kelepçe düzeneği",
        technical_field="Mekanik sabitleme sistemleri",
        invention_analysis=analysis,
        approved_elements=elems,
        reference_mappings=refs,
        tanims=tanims,
        prior_art_context=ClaimInputPriorArtContext(prior_art_summary="Standart tek parça kelepçeler."),
        source_evidence=[
            ClaimEvidenceItem(evidence_id="EV-E01-01", document_id="DOC-BBF", document_type="bbf", source_location="p1", excerpt="Kelepçe düzeneği"),
            ClaimEvidenceItem(evidence_id="EV-E04-01", document_id="DOC-BBF", document_type="bbf", source_location="p1", excerpt="Yataklama elemanı"),
        ],
        source_documents_summary=[{"document_id": "DOC-BBF", "document_type": "bbf", "title": "BBF"}],
    )


def _make_sample_features() -> ClaimFeatureAnalysisResult:
    return ClaimFeatureAnalysisResult(
        run_id="cfa-1",
        invention_id="TEST-001",
        main_invention_subject_tr="kelepçe düzeneği",
        features=[
            ClaimFeature(
                feature_id="F01",
                element_ids=["E01", "E02", "E03"],
                tanim_ids=["T01"],
                feature_text_tr="birinci tutucu ve ikinci tutucu içeren yapı",
                classification="essential_feature",
                evidence_ids=["EV-E01-01"],
                essentiality_assessment="high",
            ),
            ClaimFeature(
                feature_id="F02",
                element_ids=["E04"],
                tanim_ids=["T04"],
                feature_text_tr="tutucular arasında yer alan yataklama elemanı",
                classification="supported_distinguishing_feature",
                evidence_ids=["EV-E04-01"],
                essentiality_assessment="high",
            ),
            ClaimFeature(
                feature_id="F03",
                element_ids=["E04"],
                tanim_ids=["T04"],
                feature_text_tr="esnek malzemeden üretilen yataklama elemanı",
                classification="alternative_embodiment",
                evidence_ids=["EV-E04-01"],
                alternative_group_id="ALT-MAT",
                incompatible_feature_ids=["F04"],
            ),
            ClaimFeature(
                feature_id="F04",
                element_ids=["E04"],
                tanim_ids=["T04"],
                feature_text_tr="metal malzemeden üretilen yataklama elemanı",
                classification="alternative_embodiment",
                evidence_ids=["EV-E04-01"],
                alternative_group_id="ALT-MAT",
                incompatible_feature_ids=["F03"],
            ),
        ],
    )


class TestClaimDependencyGraph(unittest.TestCase):
    def test_valid_dag_with_sibling_alternatives_and_stable_numbering(self) -> None:
        fa = _make_sample_features()
        plan = ClaimPlan(
            run_id="cp-1",
            invention_id="TEST-001",
            planned_claims=[
                PlannedClaim(
                    temp_claim_id="C01",
                    claim_type="independent",
                    claim_subject="kelepçe düzeneği",
                    element_ids=["E01", "E02", "E03", "E04"],
                    selected_feature_ids=["F01", "F02"],
                    evidence_ids=["EV-E01-01"],
                    technical_justification="Essential combination.",
                ),
                PlannedClaim(
                    temp_claim_id="C02",
                    claim_type="dependent",
                    claim_subject="esnek yataklama",
                    element_ids=["E04"],
                    selected_feature_ids=["F03"],
                    required_inherited_feature_ids=["F02"],
                    parent_claim_ids=["C01"],
                    dependency_mode="single",
                    alternative_embodiment_group="ALT-MAT",
                    evidence_ids=["EV-E04-01"],
                    technical_justification="Alternative embodiment 1.",
                ),
                PlannedClaim(
                    temp_claim_id="C03",
                    claim_type="dependent",
                    claim_subject="metal yataklama",
                    element_ids=["E04"],
                    selected_feature_ids=["F04"],
                    required_inherited_feature_ids=["F02"],
                    parent_claim_ids=["C01"],
                    dependency_mode="single",
                    alternative_embodiment_group="ALT-MAT",
                    evidence_ids=["EV-E04-01"],
                    technical_justification="Alternative embodiment 2 (sibling, not child of C02).",
                ),
            ],
        )
        g = build_claim_dependency_graph(plan, fa)
        self.assertTrue(g.is_valid, f"Expected valid graph, got errors: {g.errors}")
        self.assertEqual(g.id_to_number, {"C01": 1, "C02": 2, "C03": 3})
        self.assertEqual(g.alternative_groups, {"ALT-MAT": [2, 3]})
        self.assertIn("flowchart TD", g.mermaid_diagram)
        self.assertIn("digraph ClaimDependencies", g.graphviz_dot)
        self.assertEqual(get_claim_descendants(g, 1), [2, 3])

    def test_detects_cycle_self_ref_missing_parent_and_contradictory_alternatives(self) -> None:
        fa = _make_sample_features()

        # Cycle
        cyc_plan = ClaimPlan(
            run_id="cp-cyc",
            invention_id="TEST-001",
            planned_claims=[
                PlannedClaim(temp_claim_id="C01", claim_type="independent", claim_subject="s", technical_justification="j"),
                PlannedClaim(temp_claim_id="C02", claim_type="dependent", claim_subject="a", parent_claim_ids=["C03"], technical_justification="j"),
                PlannedClaim(temp_claim_id="C03", claim_type="dependent", claim_subject="b", parent_claim_ids=["C02"], technical_justification="j"),
            ],
        )
        g_cyc = build_claim_dependency_graph(cyc_plan, fa)
        self.assertFalse(g_cyc.is_valid)
        self.assertTrue(any(e.code == "circular_dependency" for e in g_cyc.errors))

        # Self-reference & missing parent
        bad_plan = ClaimPlan(
            run_id="cp-bad",
            invention_id="TEST-001",
            planned_claims=[
                PlannedClaim(temp_claim_id="C01", claim_type="independent", claim_subject="s", technical_justification="j"),
                PlannedClaim(temp_claim_id="C02", claim_type="dependent", claim_subject="self", parent_claim_ids=["C02"], technical_justification="j"),
                PlannedClaim(temp_claim_id="C03", claim_type="dependent", claim_subject="miss", parent_claim_ids=["C99"], technical_justification="j"),
            ],
        )
        g_bad = build_claim_dependency_graph(bad_plan, fa)
        self.assertFalse(g_bad.is_valid)
        codes = {e.code for e in g_bad.errors}
        self.assertIn("self_reference", codes)
        self.assertIn("missing_parent", codes)

        # Contradictory alternative embodiment chain
        alt_plan = ClaimPlan(
            run_id="cp-alt",
            invention_id="TEST-001",
            planned_claims=[
                PlannedClaim(temp_claim_id="C01", claim_type="independent", claim_subject="s", selected_feature_ids=["F01", "F02"], technical_justification="j"),
                PlannedClaim(temp_claim_id="C02", claim_type="dependent", claim_subject="alt1", selected_feature_ids=["F03"], parent_claim_ids=["C01"], alternative_embodiment_group="ALT-MAT", technical_justification="j"),
                PlannedClaim(temp_claim_id="C03", claim_type="dependent", claim_subject="alt2", selected_feature_ids=["F04"], parent_claim_ids=["C02"], alternative_embodiment_group="ALT-MAT", technical_justification="j"),
            ],
        )
        g_alt = build_claim_dependency_graph(alt_plan, fa)
        self.assertFalse(g_alt.is_valid)
        alt_codes = {e.code for e in g_alt.errors}
        self.assertIn("incompatible_inherited_feature", alt_codes)
        self.assertIn("contradictory_alternative_chain", alt_codes)

    def test_alternative_or_parent_path_requires_feature_on_every_path(self) -> None:
        fa = _make_sample_features()
        # C04 requires F03, depends on C02 OR C03, but C03 does NOT have F03!
        plan = ClaimPlan(
            run_id="cp-or",
            invention_id="TEST-001",
            planned_claims=[
                PlannedClaim(temp_claim_id="C01", claim_type="independent", claim_subject="s", selected_feature_ids=["F01", "F02"], technical_justification="j"),
                PlannedClaim(temp_claim_id="C02", claim_type="dependent", claim_subject="a1", selected_feature_ids=["F03"], parent_claim_ids=["C01"], alternative_embodiment_group="ALT-MAT", technical_justification="j"),
                PlannedClaim(temp_claim_id="C03", claim_type="dependent", claim_subject="a2", selected_feature_ids=["F04"], parent_claim_ids=["C01"], alternative_embodiment_group="ALT-MAT", technical_justification="j"),
                PlannedClaim(temp_claim_id="C04", claim_type="dependent", claim_subject="child", selected_feature_ids=[], required_inherited_feature_ids=["F03"], parent_claim_ids=["C02", "C03"], dependency_mode="alternative_or", technical_justification="j"),
            ],
        )
        g = build_claim_dependency_graph(plan, fa)
        self.assertFalse(g.is_valid)
        self.assertTrue(any(e.code == "missing_inherited_feature" for e in g.errors))


class TestDeterministicValidationAndParsing(unittest.TestCase):
    def test_parse_turkish_dependencies(self) -> None:
        self.assertEqual(parse_turkish_claim_dependencies("istem 1'deki gibi bir sistem (1).", 2)[:2], ([1], "single"))
        self.assertEqual(parse_turkish_claim_dependencies("istem 1 veya istem 2'deki gibi bir sistem (1).", 3)[:2], ([1, 2], "alternative_or"))
        self.assertEqual(parse_turkish_claim_dependencies("istem 2 ila istem 4'teki gibi bir sistem (1).", 5)[:2], ([2, 3, 4], "range"))
        self.assertEqual(parse_turkish_claim_dependencies("yukarıdaki istemlerden herhangi birindeki gibi bir sistem (1).", 4)[:2], ([1, 2, 3], "any_preceding"))
        self.assertEqual(parse_turkish_claim_dependencies("İstem 1’e uygun bir katadioptrik lens sistemi (S) olup özelliği;", 2)[:2], ([1], "single"))

    def test_rejects_invented_refs_mismatched_text_deps_and_duplicates(self) -> None:
        inp = _make_sample_input(with_refs=False)
        fa = _make_sample_features()
        plan = ClaimPlan(
            run_id="cp-v",
            invention_id="TEST-001",
            planned_claims=[
                PlannedClaim(temp_claim_id="C01", claim_type="independent", claim_subject="s", element_ids=["E01"], selected_feature_ids=["F01"], evidence_ids=["EV-E01-01"], technical_justification="j"),
                PlannedClaim(temp_claim_id="C02", claim_type="dependent", claim_subject="d", element_ids=["E04"], selected_feature_ids=["F03"], parent_claim_ids=["C01"], dependency_mode="single", evidence_ids=["EV-E04-01"], technical_justification="j"),
            ],
        )
        g = build_claim_dependency_graph(plan, fa)
        bad_claims = [
            DraftedClaim(
                temp_claim_id="C01",
                claim_number=1,
                claim_type="independent",
                element_ids=["E01"],
                feature_ids=["F01"],
                evidence_ids=["EV-E01-01"],
                claim_text="Birinci tutucu içeren bir kelepçe düzeneği (99) ile karakterize edilen.",
            ),
            DraftedClaim(
                temp_claim_id="C02",
                claim_number=2,
                claim_type="dependent",
                depends_on=[1],
                dependency_mode="single",
                element_ids=["E04"],
                feature_ids=["F03"],
                evidence_ids=["INVALID-EV"],
                claim_text="Esnek yataklama elemanı ile karakterize edilen istem 5'teki gibi bir kelepçe düzeneği.",
            ),
        ]
        res = validate_claim_set_deterministic(bad_claims, g, inp, "WRONG TEXT", feature_analysis=fa)
        self.assertFalse(res.is_valid)
        self.assertTrue(res.blocks_export)
        names = {e.check_name for e in res.errors}
        self.assertIn("no_invented_reference_numbers", names)
        self.assertIn("text_dependency_consistency", names)
        self.assertIn("valid_evidence_ids", names)
        self.assertIn("istemler_text_consistency", names)


class _MockClaimLLM:
    """Scripted StructuredChatModel for Phase 5 LangGraph workflow tests."""

    def __init__(self, *, trigger_draft_repair: bool = False) -> None:
        self.trigger_draft_repair = trigger_draft_repair
        self.draft_calls = 0
        self.call_records: list[Any] = []

    def with_structured_output(self, schema: type[Any]) -> Any:
        owner = self
        sname = schema.__name__

        class _Run:
            def invoke(self, _messages: Any) -> Any:
                from packages.models.llms.base import LLMCallRecord

                owner.call_records.append(
                    LLMCallRecord(
                        requested_model="mock-llm",
                        returned_model="mock-llm",
                        schema_name=sname,
                        reasoning_effort="medium",
                        input_tokens=100,
                        output_tokens=50,
                        cached_input_tokens=0,
                        reasoning_tokens=10,
                        latency_seconds=0.1,
                        retry_count=0,
                        validation_failures=0,
                        estimated_cost_usd=0.0,
                        pricing_tier="mock",
                    )
                )
                if sname == "ClaimFeatureAnalysisLLMOutput":
                    return ClaimFeatureAnalysisLLMOutput(
                        main_invention_subject_tr="kelepçe düzeneği",
                        features=_make_sample_features().features,
                    )
                if sname == "ClaimPlanLLMOutput":
                    return ClaimPlanLLMOutput(
                        planned_claims=[
                            PlannedClaim(
                                temp_claim_id="C01",
                                claim_type="independent",
                                claim_subject="kelepçe düzeneği",
                                element_ids=["E01", "E02", "E03", "E04"],
                                selected_feature_ids=["F01", "F02"],
                                evidence_ids=["EV-E01-01", "EV-E04-01"],
                                technical_justification="Essential combination.",
                            ),
                            PlannedClaim(
                                temp_claim_id="C02",
                                claim_type="dependent",
                                claim_subject="esnek yataklama",
                                element_ids=["E04"],
                                selected_feature_ids=["F03"],
                                required_inherited_feature_ids=["F02"],
                                parent_claim_ids=["C01"],
                                dependency_mode="single",
                                alternative_embodiment_group="ALT-MAT",
                                evidence_ids=["EV-E04-01"],
                                technical_justification="Flexible material embodiment.",
                            ),
                            PlannedClaim(
                                temp_claim_id="C03",
                                claim_type="dependent",
                                claim_subject="metal yataklama",
                                element_ids=["E04"],
                                selected_feature_ids=["F04"],
                                required_inherited_feature_ids=["F02"],
                                parent_claim_ids=["C01"],
                                dependency_mode="single",
                                alternative_embodiment_group="ALT-MAT",
                                evidence_ids=["EV-E04-01"],
                                technical_justification="Metal material embodiment.",
                            ),
                        ]
                    )
                if sname == "ClaimDraftingLLMOutput":
                    owner.draft_calls += 1
                    c2_text = (
                        "Esnek malzemeden üretilen yataklama elemanı (4) ile karakterize edilen bir kelepçe düzeneği (1)."
                        if (owner.trigger_draft_repair and owner.draft_calls == 1)
                        else "Esnek malzemeden üretilen yataklama elemanı (4) ile karakterize edilen istem 1'deki gibi bir kelepçe düzeneği (1)."
                    )
                    return ClaimDraftingLLMOutput(
                        claims=[
                            DraftedClaimLLMItem(
                                temp_claim_id="C01",
                                claim_number=1,
                                claim_type="independent",
                                element_ids=["E01", "E02", "E03", "E04"],
                                feature_ids=["F01", "F02"],
                                evidence_ids=["EV-E01-01", "EV-E04-01"],
                                claim_text="Birinci tutucu (2) ve ikinci tutucu (3) içeren, aralarında yer alan yataklama elemanı (4) ile karakterize edilen bir kelepçe düzeneği (1).",
                            ),
                            DraftedClaimLLMItem(
                                temp_claim_id="C02",
                                claim_number=2,
                                claim_type="dependent",
                                depends_on_numbers=[1],
                                dependency_mode="single",
                                element_ids=["E04"],
                                feature_ids=["F03"],
                                evidence_ids=["EV-E04-01"],
                                claim_text=c2_text,
                            ),
                            DraftedClaimLLMItem(
                                temp_claim_id="C03",
                                claim_number=3,
                                claim_type="dependent",
                                depends_on_numbers=[1],
                                dependency_mode="single",
                                element_ids=["E04"],
                                feature_ids=["F04"],
                                evidence_ids=["EV-E04-01"],
                                claim_text="Metal malzemeden üretilen yataklama elemanı (4) ile karakterize edilen istem 1'deki gibi bir kelepçe düzeneği (1).",
                            ),
                        ]
                    )
                if sname == "ClaimSemanticValidationLLMOutput":
                    return ClaimSemanticValidationLLMOutput(semantic_passed=True)
                raise ValueError(f"Unexpected schema {sname}")

        return _Run()


class TestClaimGenerationWorkflow(unittest.TestCase):
    def test_end_to_end_workflow_with_bounded_repair_and_no_auto_approval(self) -> None:
        inp = _make_sample_input(with_refs=True)
        llm = _MockClaimLLM(trigger_draft_repair=True)
        cfg = ClaimGenerationConfig(provider="mock", model="mock-llm", max_draft_revisions=2)
        graph = build_claim_generation_graph(llm, config=cfg, enable_review_interrupt=False)

        final_state = graph.invoke(
            {"claim_input": inp.model_dump()},
            config={"configurable": {"thread_id": "t-repair"}},
        )
        self.assertEqual(llm.draft_calls, 2)
        self.assertEqual(final_state["lifecycle_status"], "validated_draft")
        res = final_state["generation_result"]
        self.assertEqual(res["review_status"], "validated_draft")  # NEVER auto expert_approved
        self.assertEqual(res["validation_status"], "valid")
        self.assertIn("İSTEMLER", res["istemler_text"])

    def test_hitl_interrupt_edit_cascade_and_approve_all(self) -> None:
        inp = _make_sample_input(with_refs=True)
        llm = _MockClaimLLM(trigger_draft_repair=False)
        cfg = ClaimGenerationConfig(provider="mock", model="mock-llm")
        saver = InMemorySaver()
        graph = build_claim_generation_graph(llm, config=cfg, checkpointer=saver, enable_review_interrupt=True)
        t_cfg = {"configurable": {"thread_id": "t-hitl"}}

        # Initial run interrupts at human_claim_review
        graph.invoke({"claim_input": inp.model_dump()}, config=t_cfg)

        # Edit claim 1 -> cascades review_status='pending' to descendants 2 & 3
        edit_dec = ClaimReviewDecision(
            review_id="r1",
            action="edit",
            claim_number=1,
            edited_claim_text="Birinci tutucu (2) ve ikinci tutucu (3) içeren, aralarında yataklama elemanı (4) ile karakterize edilen bir kelepçe düzeneği (1).",
        )
        state_after_edit = graph.invoke(Command(resume=edit_dec.model_dump()), config=t_cfg)
        claims_after_edit = state_after_edit["generation_result"]["claims"]
        self.assertEqual(claims_after_edit[0]["review_status"], "edited")
        self.assertEqual(claims_after_edit[1]["review_status"], "pending")
        self.assertEqual(claims_after_edit[2]["review_status"], "pending")

        # Approve all -> expert_approved
        app_dec = ClaimReviewDecision(review_id="r2", action="approve_all", reviewer_role="domain_expert")
        final_state = graph.invoke(Command(resume=app_dec.model_dump()), config=t_cfg)
        self.assertEqual(final_state["lifecycle_status"], "expert_approved")

        from packages.domain.claims import ClaimGenerationResult

        exports = export_final_istemler(ClaimGenerationResult.model_validate(final_state["generation_result"]))
        self.assertIn("İSTEMLER", exports["txt"])
        self.assertIn("```mermaid", exports["md"])
        self.assertIn("expert_approved", exports["json"])


if __name__ == "__main__":
    unittest.main()
