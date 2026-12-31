"""Tests for Phase 5.7 Ground Truth extraction, alignment, metrics, and anti-leakage."""

from __future__ import annotations

import unittest

from packages.domain.claims import (
    ClaimDependencyGraph,
    ClaimGenerationInput,
    ClaimGenerationResult,
    ClaimInputPriorArtContext,
    DraftedClaim,
    build_claim_dependency_graph,
    ClaimPlan,
    PlannedClaim,
    ClaimFeatureAnalysisResult,
    render_istemler_text,
)
from packages.domain.unsur import ExtractedElement, InventionAnalysisResult, SourceEvidence
from packages.evaluation.claim_evaluation import (
    align_generated_and_ground_truth_claims,
    audit_claim_generation_leakage,
    evaluate_claim_set,
)
from packages.evaluation.claim_ground_truth import (
    GroundTruthClaim,
    PatentGroundTruthClaims,
    extract_all_dev_ground_truth_claims,
    normalize_claim_text_for_eval,
    verify_dev_ground_truth_counts,
)


class TestGroundTruthExtraction(unittest.TestCase):
    def test_extracts_all_5_dev_patents_exact_counts(self) -> None:
        extracted, warnings = extract_all_dev_ground_truth_claims()
        self.assertEqual(warnings, [])
        report = verify_dev_ground_truth_counts(extracted)
        self.assertTrue(report["all_passed"], f"Ground truth verification failed: {report}")
        self.assertEqual(report["total_extracted"], 59)
        self.assertEqual(report["total_independent"], 5)
        self.assertEqual(report["total_dependent"], 54)

        # Ensure P0271 style anomaly & P0485 ref inconsistency are flagged without mutating raw text
        p0271 = extracted["P0271"]
        self.assertEqual(p0271.primary_style, "olup_ozelligi")
        self.assertTrue(any(a.anomaly_type == "style_variant" for a in p0271.anomalies))
        p0485 = extracted["P0485"]
        self.assertTrue(any(a.anomaly_type == "reference_inconsistency" for a in p0485.anomalies))
        # No ÖZET bleed into last claim
        for code, gt in extracted.items():
            last_text = gt.claims[-1].raw_text
            self.assertNotIn("ÖZET", last_text.upper(), f"ÖZET leaked into {code}")


class TestClaimAlignmentAndLeakage(unittest.TestCase):
    def test_alignment_handles_renumbering_and_prevents_duplicates(self) -> None:
        gen = [
            DraftedClaim(temp_claim_id="C1", claim_number=1, claim_type="independent", claim_text="Birinci tutucu ve ikinci tutucu içeren kelepçe düzeneği ile karakterize edilen bir kelepçe düzeneği."),
            DraftedClaim(temp_claim_id="C2", claim_number=2, claim_type="dependent", depends_on=[1], dependency_mode="single", claim_text="Esnek malzemeden üretilen yataklama elemanı ile karakterize edilen istem 1'deki gibi bir kelepçe düzeneği."),
            DraftedClaim(temp_claim_id="C3", claim_number=3, claim_type="dependent", depends_on=[1], dependency_mode="single", claim_text="Hidrolik olarak çalışan iletim hattı ile karakterize edilen istem 1'deki gibi bir kelepçe düzeneği."),
        ]
        gt = [
            GroundTruthClaim(claim_number=1, claim_type="independent", raw_text="Birinci tutucu ve ikinci tutucu içeren bir kelepçe düzeneği ile karakterize edilen bir kelepçe düzeneği.", normalized_text=normalize_claim_text_for_eval("Birinci tutucu ve ikinci tutucu içeren bir kelepçe düzeneği ile karakterize edilen bir kelepçe düzeneği.")),
            GroundTruthClaim(claim_number=2, claim_type="dependent", depends_on_numbers=[1], dependency_mode="single", raw_text="Hidrolik çalışan iletim hattı ile karakterize edilen istem 1'deki gibi bir kelepçe düzeneği.", normalized_text=normalize_claim_text_for_eval("Hidrolik çalışan iletim hattı ile karakterize edilen istem 1'deki gibi bir kelepçe düzeneği.")),
            GroundTruthClaim(claim_number=3, claim_type="dependent", depends_on_numbers=[1], dependency_mode="single", raw_text="Esnek malzemeden yapılan yataklama elemanı ile karakterize edilen istem 1'deki gibi bir kelepçe düzeneği.", normalized_text=normalize_claim_text_for_eval("Esnek malzemeden yapılan yataklama elemanı ile karakterize edilen istem 1'deki gibi bir kelepçe düzeneği.")),
        ]
        al = align_generated_and_ground_truth_claims(gen, gt)
        pairs = {(p.generated_claim_number, p.ground_truth_claim_number) for p in al.matched_pairs}
        # Swapped dependent numbering aligned cleanly 1-to-1!
        self.assertEqual(pairs, {(1, 1), (2, 3), (3, 2)})
        self.assertEqual(al.unmatched_generated, [])
        self.assertEqual(al.unmatched_ground_truth, [])

        # Evaluate full metrics
        fa = ClaimFeatureAnalysisResult(run_id="r", invention_id="P999", main_invention_subject_tr="kelepçe düzeneği")
        plan = ClaimPlan(
            run_id="p",
            invention_id="P999",
            planned_claims=[
                PlannedClaim(temp_claim_id="C1", claim_type="independent", claim_subject="s", technical_justification="j"),
                PlannedClaim(temp_claim_id="C2", claim_type="dependent", claim_subject="d1", parent_claim_ids=["C1"], technical_justification="j"),
                PlannedClaim(temp_claim_id="C3", claim_type="dependent", claim_subject="d2", parent_claim_ids=["C1"], technical_justification="j"),
            ],
        )
        g = build_claim_dependency_graph(plan, fa)
        gen_res = ClaimGenerationResult(
            invention_id="P999",
            invention_scope_id="s",
            claims=gen,
            dependency_graph=g,
            istemler_text=render_istemler_text(gen),
        )
        gt_doc = PatentGroundTruthClaims(
            patent_id="P999",
            source_pdf_path="dummy.pdf",
            pdf_sha256="abc",
            page_range=(1, 1),
            extracted_claim_count=3,
            independent_count=1,
            dependent_count=2,
            claims=gt,
        )
        ev = evaluate_claim_set(gen_res, gt_doc)
        self.assertEqual(ev.structure.dependency_agreement_after_alignment_pct, 100.0)
        self.assertGreater(ev.technical_content.technical_feature_f1, 0.7)

    def test_leakage_audit_blocks_target_patent_and_gt_before_gen(self) -> None:
        inp = ClaimGenerationInput(
            invention_id="P0257",
            invention_scope_id="s",
            invention_title="Akışkan tahliye sistemi",
            main_subject="Akışkan tahliye sistemi",
            technical_field="Havacılık",
            invention_analysis=InventionAnalysisResult(
                invention_summary="s", technical_problem="p", technical_solution="sol"
            ),
            approved_elements=[
                ExtractedElement(
                    element_id="E01",
                    canonical_name="Pompa",
                    element_type="component",
                    evidence=[SourceEvidence(document_id="DOC-1", document_type="bbf", source_location="p1", quote="pompa")],
                )
            ],
            tanims=[],
            prior_art_context=ClaimInputPriorArtContext(
                retrieved_reference_patents=[{"patent_id": 42, "patent_code": "P0257", "title": "Self"}],
                excluded_patent_ids=[42],
            ),
        )
        audit = audit_claim_generation_leakage(
            inp,
            target_patent_id="P0257",
            ground_truth_loaded_before_generation=True,
        )
        self.assertFalse(audit.passed)
        self.assertGreaterEqual(len(audit.violations), 2)


if __name__ == "__main__":
    unittest.main()
