"""Unit tests for Phase 2.2.1 semantic adjudication integrity and report generation."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

from packages.evaluation.semantic_review import (
    _evaluate_patent,
    _validate_patent_adjudication,
    run_semantic_review,
)


class TestSemanticReviewValidation(unittest.TestCase):
    def test_enforces_one_to_one_and_forbids_tp_on_partial_or_excluded(self) -> None:
        expert = [
            {"reference_number": "1", "name": "A"},
            {"reference_number": "2", "name": "B"},
        ]
        ai = [
            {"element_id": "E01", "canonical_name": "A"},
        ]
        dup_tp = {
            "expert_rows": [
                {
                    "expert_ref": "1",
                    "expert_unsur": "A",
                    "ai_element_id": "E01",
                    "ai_unsur": "A",
                    "match_category": "EXACT_MATCH",
                    "strict_semantic_tp": True,
                    "source_availability": "explicitly_in_source_text",
                    "confidence": "HIGH",
                    "source_evidence": "q",
                    "explanation": "e",
                },
                {
                    "expert_ref": "2",
                    "expert_unsur": "B",
                    "ai_element_id": "E01",
                    "ai_unsur": "A",
                    "match_category": "SEMANTIC_EQUIVALENT",
                    "strict_semantic_tp": True,
                    "source_availability": "explicitly_in_source_text",
                    "confidence": "HIGH",
                    "source_evidence": "q",
                    "explanation": "e",
                },
            ],
            "additional_ai_elements": [],
        }
        with self.assertRaises(ValueError):
            _validate_patent_adjudication("P-T", expert, ai, dup_tp, expected_exact_tp=1)

        bad_partial_tp = {
            "expert_rows": [
                {
                    "expert_ref": "1",
                    "expert_unsur": "A",
                    "ai_element_id": "E01",
                    "ai_unsur": "A",
                    "match_category": "PARTIAL_MATCH",
                    "strict_semantic_tp": True,
                    "source_availability": "explicitly_in_source_text",
                    "confidence": "HIGH",
                    "source_evidence": "q",
                    "explanation": "e",
                },
                {
                    "expert_ref": "2",
                    "expert_unsur": "B",
                    "ai_element_id": None,
                    "ai_unsur": None,
                    "match_category": "EXCLUDED_BY_AI",
                    "strict_semantic_tp": False,
                    "source_availability": "explicitly_in_source_text",
                    "confidence": "HIGH",
                    "source_evidence": "q",
                    "explanation": "e",
                },
            ],
            "additional_ai_elements": [],
        }
        with self.assertRaises(ValueError):
            _validate_patent_adjudication("P-T", expert, ai, bad_partial_tp, expected_exact_tp=0)

    def test_metrics_a_through_e_and_pending_human_confirmation(self) -> None:
        expert = [
            {"reference_number": "1", "name": "Sistem"},
            {"reference_number": "2", "name": "Ayna"},
            {"reference_number": "3", "name": "Flanş"},
        ]
        ai = [
            {"element_id": "E01", "canonical_name": "Düzenek"},
            {"element_id": "E02", "canonical_name": "Ek parça"},
        ]
        adj = {
            "expert_rows": [
                {
                    "expert_ref": "1",
                    "expert_unsur": "Sistem",
                    "ai_element_id": "E01",
                    "ai_unsur": "Düzenek",
                    "match_category": "SEMANTIC_EQUIVALENT",
                    "strict_semantic_tp": True,
                    "source_availability": "explicitly_in_source_text",
                    "confidence": "HIGH",
                    "source_evidence": "q",
                    "explanation": "e",
                    "human_review_status": "pending",
                },
                {
                    "expert_ref": "2",
                    "expert_unsur": "Ayna",
                    "ai_element_id": None,
                    "ai_unsur": None,
                    "match_category": "EXCLUDED_BY_AI",
                    "strict_semantic_tp": False,
                    "source_availability": "inferable_from_text",
                    "confidence": "HIGH",
                    "source_evidence": "q",
                    "explanation": "e",
                    "human_review_status": "pending",
                },
                {
                    "expert_ref": "3",
                    "expert_unsur": "Flanş",
                    "ai_element_id": None,
                    "ai_unsur": None,
                    "match_category": "MISSING_FROM_AI",
                    "strict_semantic_tp": False,
                    "source_availability": "image_only",
                    "confidence": "HIGH",
                    "source_evidence": "q",
                    "explanation": "e",
                    "human_review_status": "pending",
                },
            ],
            "additional_ai_elements": [
                {
                    "ai_element_id": "E02",
                    "ai_unsur": "Ek parça",
                    "match_category": "ADDITIONAL_SUPPORTED_ELEMENT",
                    "source_evidence": "q",
                    "explanation": "e",
                    "confidence": "HIGH",
                }
            ],
        }
        res = _evaluate_patent(
            "P-T",
            expert,
            ai,
            adj,
            {"exact_metrics": {"tp": 0}, "evidence_summary": {"verified_quotes": 2, "total_evidence_items": 2, "quote_verification_rate": 1.0}},
        )
        self.assertEqual(res["metric_b_provisional_strict_semantic"]["tp"], 1)
        self.assertAlmostEqual(res["metric_b_provisional_strict_semantic"]["precision"], 0.5, places=4)
        self.assertAlmostEqual(res["metric_b_provisional_strict_semantic"]["recall"], 1 / 3, places=4)
        self.assertAlmostEqual(res["metric_d_source_availability"]["text_available_recall"], 0.5, places=4)
        self.assertEqual(res["metric_e_source_support"]["additional_supported_ai_elements"], 1)
        self.assertIsNone(res["metric_b_human_confirmed_semantic"])
        self.assertEqual(res["human_review_status"], "pending")

    def test_local_baseline_adjudication_generates_complete_artifacts(self) -> None:
        baseline_dir = Path("evaluations/unsur_extraction/phase_2_2/baseline_v1")
        adj_path = Path("data/evaluation/prepared/semantic_adjudication_v1.json")
        if not (baseline_dir / "summary.json").is_file() or not adj_path.is_file():
            self.skipTest("Local baseline or adjudication file not present.")

        with tempfile.TemporaryDirectory() as tmp:
            out = run_semantic_review(
                baseline_dir=baseline_dir,
                adjudication_path=adj_path,
                output_dir=Path(tmp),
            )
            summary = json.loads((out / "semantic_evaluation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["aggregate"]["total_expert_elements"], 41)
            self.assertEqual(summary["aggregate"]["total_ai_elements"], 35)
            self.assertEqual(summary["human_review_status"], "pending")
            self.assertIsNone(summary["human_confirmed_metrics"])
            self.assertTrue((out / "semantic_evaluation_report.md").is_file())
            self.assertTrue((out / "expert_naming_analysis.md").is_file())
            for pid in ("P0257", "P0485", "P0271"):
                self.assertTrue((out / pid / "detailed_comparison.json").is_file())

            csv_bytes = (out / "semantic_review.csv").read_bytes()
            self.assertTrue(csv_bytes.startswith(b"\xef\xbb\xbf"))
            rows = list(csv.reader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
            # header + 41 expert + 11 additional AI rows = 53
            self.assertEqual(len(rows), 53)


if __name__ == "__main__":
    unittest.main()
