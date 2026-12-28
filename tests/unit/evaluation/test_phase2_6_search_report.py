"""Unit tests for Phase 2.6 opt-in Araştırma Raporu loading and PII stripping."""

from __future__ import annotations

from pathlib import Path
import unittest

from packages.evaluation.unsur_cases import (
    assert_allowed_model_input_path,
    extract_search_report_text,
    load_patent_evaluation_case,
)


class TestPhase26SearchReportInput(unittest.TestCase):
    def test_search_report_markers_blocked_by_default_and_allowed_opt_in(self) -> None:
        search_paths = (
            "data/evaluation/#P0257/Araştırma Raporu.docx",
            "data/evaluation/P0262/P0262_Test_Raporu.docx",
            "data/evaluation/P0262/P0262_Enes_araştırma.docx",
        )
        for path in search_paths:
            with self.assertRaises(ValueError):
                assert_allowed_model_input_path(path)
            assert_allowed_model_input_path(path, allow_search_reports=True)

        still_forbidden = (
            "data/evaluation/#P0257/application_as_filed.pdf",
            "data/evaluation/#P0485/P0485_Bir_Kelepce_Duzenegi_Tarifname.docx",
            "data/evaluation/#P0485/P0485-Pekiller_1.docx",
            "data/evaluation/P0209/P0209_search_results_patent-embeddings.xlsx",
            "data/evaluation/prepared/expert_references.json",
        )
        for path in still_forbidden:
            with self.assertRaises(ValueError):
                assert_allowed_model_input_path(path, allow_search_reports=True)

    def test_extract_search_report_strips_cover_pii_table(self) -> None:
        report_path = Path("data/evaluation/#P0257 - Transmisyondaki durgun yağ/Araştırma Raporu.docx")
        if not report_path.is_file():
            self.skipTest("Local evaluation folder not available.")
        text = extract_search_report_text(report_path)
        self.assertIn("YÖNETİCİ ÖZETİ", text)
        self.assertIn("Buluşta yer alan unsurlar", text)
        self.assertIn("ANAHTAR KELİMELER", text)
        self.assertNotIn("KASIM PEKER", text)
        self.assertNotIn("Özcan Somuncu", text)

    def test_load_all_five_cases_with_search_report_document_counts(self) -> None:
        eval_root = Path("data/evaluation")
        if not eval_root.is_dir():
            self.skipTest("Local evaluation folder not available.")
        expected_counts = {
            "P0257": 3,
            "P0485": 3,
            "P0271": 3,
            "P0209": 3,
            "P0262": 5,
        }
        for pid, expected_docs in expected_counts.items():
            case = load_patent_evaluation_case(
                pid,
                eval_root=eval_root,
                include_images=True,
                include_search_report=True,
            )
            self.assertEqual(len(case.source_documents), expected_docs, msg=f"Unexpected doc count for {pid}")
            self.assertTrue(
                any(d.document_type == "search_report" for d in case.source_documents),
                msg=f"Missing search_report document for {pid}",
            )

    def test_f2_score_and_phase_2_6_summary_invariants(self) -> None:
        import json
        from packages.evaluation.semantic_review import _f2, _compute_gt_a_metrics_for_patent

        self.assertEqual(_f2(0.0, 0.0), 0.0)
        self.assertAlmostEqual(_f2(0.6, 0.8), (5 * 0.6 * 0.8) / (4 * 0.6 + 0.8), places=6)

        gt_a = _compute_gt_a_metrics_for_patent(
            "P0271",
            None,
            [],
            [],
            {},
        )
        self.assertFalse(gt_a["available"])

        summary_path = Path("evaluations/unsur_extraction/phase_2_6/semantic_review/semantic_evaluation_summary.json")
        if not summary_path.is_file():
            self.skipTest("Local Phase 2.6.1 semantic summary not available.")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(summary["human_review_status"], "pending")
        self.assertIsNone(summary["human_confirmed_metrics"])
        self.assertEqual(summary["ground_truth_b_tarifname"]["development"]["total_expert_elements"], 41)
        self.assertEqual(summary["ground_truth_b_tarifname"]["heldout"]["total_expert_elements"], 45)
        self.assertEqual(summary["ground_truth_b_tarifname"]["combined_all_5_non_heldout"]["total_ai_elements"], 91)

