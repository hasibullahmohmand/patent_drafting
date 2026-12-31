"""Workbench integration & headless import tests for Phase 5 Claim Generation."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from typing import Any

from apps.developer_workbench.services.architecture_catalog import resolve_catalog_with_disk_check
from apps.developer_workbench.services.claim_generation_service import (
    apply_session_claim_review,
    build_claim_input_from_session,
    load_read_only_ground_truth_claims_for_comparison,
    recover_claim_generation_artifacts,
    run_claim_generation_for_session,
)
from apps.developer_workbench.state.session_state import WORKFLOW_STAGES, WorkbenchSession
from packages.agents.claims import ClaimGenerationConfig
from packages.domain.claims import (
    ClaimDraftingLLMOutput,
    ClaimFeature,
    ClaimFeatureAnalysisLLMOutput,
    ClaimPlanLLMOutput,
    ClaimSemanticValidationLLMOutput,
    DraftedClaimLLMItem,
    PlannedClaim,
)


class _FakeWbClaimLLM:
    def with_structured_output(self, schema: type[Any]) -> Any:
        sname = schema.__name__

        class _Run:
            def invoke(self, _msgs: Any) -> Any:
                if sname == "ClaimFeatureAnalysisLLMOutput":
                    return ClaimFeatureAnalysisLLMOutput(
                        main_invention_subject_tr="sistem",
                        features=[
                            ClaimFeature(
                                feature_id="F01",
                                element_ids=["E01"],
                                tanim_ids=[],
                                feature_text_tr="pompa içeren yapı",
                                classification="essential_feature",
                                evidence_ids=["EV-E01-01"],
                            )
                        ],
                    )
                if sname == "ClaimPlanLLMOutput":
                    return ClaimPlanLLMOutput(
                        planned_claims=[
                            PlannedClaim(
                                temp_claim_id="C01",
                                claim_type="independent",
                                claim_subject="sistem",
                                element_ids=["E01"],
                                selected_feature_ids=["F01"],
                                evidence_ids=["EV-E01-01"],
                                technical_justification="Essential.",
                            )
                        ]
                    )
                if sname == "ClaimDraftingLLMOutput":
                    return ClaimDraftingLLMOutput(
                        claims=[
                            DraftedClaimLLMItem(
                                temp_claim_id="C01",
                                claim_number=1,
                                claim_type="independent",
                                element_ids=["E01"],
                                feature_ids=["F01"],
                                evidence_ids=["EV-E01-01"],
                                claim_text="Pompa (1) içeren, pompa (1) ile karakterize edilen bir sistem.",
                            )
                        ]
                    )
                if sname == "ClaimSemanticValidationLLMOutput":
                    return ClaimSemanticValidationLLMOutput(semantic_passed=True)
                raise ValueError(sname)

        return _Run()


class TestPhase5WorkbenchIntegration(unittest.TestCase):
    def _build_session(self) -> WorkbenchSession:
        s = WorkbenchSession(
            session_id="sess-p5-test",
            entry_mode="completed_case",
            source_patent_code="P0257",
            invention_title="Bir akışkan tahliye sistemi",
            intake_bundle={
                "source_documents": [
                    {"document_id": "DOC-1", "document_type": "bbf", "text": "Pompa içeren akışkan tahliye sistemi."}
                ]
            },
            invention_analysis={
                "invention_summary": "Akışkan tahliye sistemi.",
                "technical_problem": "Durgun yağ birikimi.",
                "technical_solution": "Pompa ve flanş düzeni.",
            },
            approved_elements=[
                {
                    "element_id": "E01",
                    "canonical_name": "Pompa",
                    "element_type": "component",
                    "evidence": [
                        {"document_id": "DOC-1", "document_type": "bbf", "source_location": "p1", "quote": "Pompa"}
                    ],
                }
            ],
            unsur_reference_mappings_by_id={
                "E01": {
                    "element_id": "E01",
                    "canonical_name": "Pompa",
                    "reference_number": "1",
                    "status": "approved",
                }
            },
            approved_tanims_by_id={
                "E01": {
                    "invention_scope_id": "sess-p5-test",
                    "target_element_id": "E01",
                    "target_element_name": "Pompa",
                    "tanim_run_id": "tr1",
                    "review_decision_id": "rd1",
                    "original_general_definition_text": "g",
                    "original_case_specific_adaptation_text": "c",
                    "original_synthesized_tanim_with_ids": "t",
                    "original_generated_tanim": "Akışkanı tahliye eden pompa (1).",
                    "final_approved_tanim": "Akışkanı tahliye eden pompa (1).",
                    "was_human_edited": False,
                    "needs_renewed_review": False,
                }
            },
        )
        return s

    def test_stage13_implemented_and_architecture_catalog_valid(self) -> None:
        s13 = next(s for s in WORKFLOW_STAGES if s["id"] == 13)
        self.assertTrue(s13["implemented"])
        cat = resolve_catalog_with_disk_check()
        by_id = {str(n["node_id"]): n for n in cat}
        for nid in ("domain_claims", "prompt_claims", "agent_claims", "graph_claims", "eval_claims_gt", "eval_claims"):
            self.assertIn(nid, by_id)
            self.assertTrue(by_id[nid]["exists"], f"Missing file for {nid}: {by_id[nid]['repo_path']}")
            self.assertEqual(by_id[nid]["status"], "implemented")

    def test_phase45_handoff_persistence_staleness_and_gt_guard(self) -> None:
        s = self._build_session()
        # GT comparison MUST return None before generation
        self.assertIsNone(load_read_only_ground_truth_claims_for_comparison(s))

        inp = build_claim_input_from_session(s)
        self.assertEqual(len(inp.tanims), 1)
        self.assertTrue(inp.tanims[0].is_human_approved)

        with tempfile.TemporaryDirectory() as tmp:
            res = run_claim_generation_for_session(
                s,
                config=ClaimGenerationConfig(provider="mock", model="mock"),
                llm=_FakeWbClaimLLM(),
                state_dir=tmp,
            )
            self.assertEqual(res.review_status, "validated_draft")
            self.assertEqual(s.stage_statuses()[13], "done")

            # Now GT comparison unlocks (post-generation, read-only)
            gt = load_read_only_ground_truth_claims_for_comparison(s)
            self.assertIsNotNone(gt)
            self.assertEqual(gt["extracted_claim_count"], 15)

            # Recovery into fresh session works
            s2 = WorkbenchSession(session_id=s.session_id)
            recover_claim_generation_artifacts(s2, state_dir=tmp)
            self.assertIsNotNone(s2.claim_generation_result)

            # Review approval works
            updated = apply_session_claim_review(s, action="approve_all", reviewer_role="domain_expert", state_dir=tmp)
            self.assertEqual(updated.review_status, "expert_approved")

            # Upstream change marks Stage 13 stale WITHOUT deleting Phase 4.5 outputs
            s.approved_tanims_by_id["E01"]["final_approved_tanim"] = "Güncellenmiş pompa tanımı (1)."
            self.assertTrue(s.mark_stale_flags().get(13))
            self.assertEqual(s.stage_statuses()[13], "stale")

    def test_headless_imports(self) -> None:
        import apps.developer_workbench.app  # noqa: F401
        import apps.developer_workbench.pages.claim_generation_view  # noqa: F401
        import apps.developer_workbench.services.claim_generation_service  # noqa: F401

    def test_handoff_handles_real_unsur_relationship_and_case_evidence_ref(self) -> None:
        from packages.domain.tanim import (
            CaseEvidenceRef,
            CaseSpecificAdaptationOutput,
            UnsurRelationship,
        )

        s = self._build_session()
        s.case_specific_adaptations_by_id["E01"] = CaseSpecificAdaptationOutput(
            branch_run_id="csa-real-1",
            invention_scope_id=s.session_id,
            target_element_id="E01",
            target_element_name="Pompa",
            execution_status="completed",
            evidence_sufficiency="sufficient",
            case_specific_adaptation_phrase="Akışkanı tahliye eden pompa",
            relationships=[
                UnsurRelationship(
                    relationship_id="R1",
                    target_element_id="E01",
                    related_element_ids=[],
                    relationship_type="connected_to",
                    turkish_description="Ana mahfaza üzerinde konumlanır.",
                    source_evidence_ref_ids=["CREF-1"],
                    evidence_modality="text",
                    support_status="textually_supported",
                )
            ],
            source_evidence_refs=[
                CaseEvidenceRef(
                    ref_id="CREF-1",
                    evidence_modality="text",
                    document_id="DOC-1",
                    source_location="p1",
                    quote="Pompa içeren akışkan tahliye sistemi.",
                )
            ],
        ).model_dump()

        inp = build_claim_input_from_session(s)
        self.assertEqual(len(inp.tanims), 1)
        self.assertEqual(inp.tanims[0].relationships, ["connected_to: Ana mahfaza üzerinde konumlanır."])
        self.assertTrue(any(ev.evidence_id == "CSA-E01-01" and ev.document_type == "bbf" for ev in inp.source_evidence))


if __name__ == "__main__":
    unittest.main()
