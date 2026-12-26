"""Focused unit tests for Phase 2.5 held-out dataset, runner, and comparison utilities."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from packages.evaluation.semantic_review import (
    generate_development_vs_heldout_comparison,
    run_semantic_review,
)
from packages.evaluation.unsur_cases import (
    DEVELOPMENT_PATENT_IDS,
    HELDOUT_PATENT_IDS,
    assert_allowed_model_input_path,
    load_dataset_manifest,
    load_patent_evaluation_case,
)
from packages.evaluation.unsur_runner import (
    EXPECTED_PROMPT_V1_SHA256,
    EXPECTED_PROMPT_V2_SHA256,
    compute_prompt_sha256,
    write_evaluation_artifacts,
)


class HeldoutDatasetAndLeakageTests(unittest.TestCase):
    def test_development_and_heldout_ids_are_disjoint(self) -> None:
        self.assertEqual(set(DEVELOPMENT_PATENT_IDS) & set(HELDOUT_PATENT_IDS), set())

    def test_manifest_loader_rejects_development_overlap_and_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad_manifest.json"
            bad.write_text(
                json.dumps(
                    {
                        "development_patents": list(DEVELOPMENT_PATENT_IDS),
                        "heldout_patents": ["P0209", "P0257"],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_dataset_manifest(bad)

            dup = Path(tmp) / "dup_manifest.json"
            dup.write_text(json.dumps({"heldout_patents": ["P0209", "P0209"]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dataset_manifest(dup)

            good = Path(tmp) / "good_manifest.json"
            good.write_text(
                json.dumps({"heldout_patents": [{"patent_id": "P0209"}, {"patent_id": "P0262"}]}),
                encoding="utf-8",
            )
            loaded = load_dataset_manifest(good)
            self.assertEqual(len(loaded["heldout_patents"]), 2)

    def test_anti_leakage_blocks_unsurlu_and_enes_search_docs(self) -> None:
        for bad_path in (
            "data/evaluation/P0262/Others/Unsurlu Görseller/1.png",
            "data/evaluation/P0262/P0262_Enes_araştırma.docx",
            "data/evaluation/P0209/application_as_filed.pdf",
            "data/evaluation/P0209/Pekiller/Güncel Versiyon/Pekiller-Güncel.pptx",
        ):
            with self.assertRaises(ValueError):
                assert_allowed_model_input_path(bad_path)

    def test_local_heldout_cases_load_cleanly_without_annotated_images(self) -> None:
        p209 = load_patent_evaluation_case("P0209", include_images=True)
        self.assertEqual(len(p209.expert_reference.elements), 21)
        self.assertEqual(len(p209.image_inventory), 2)
        self.assertEqual([d.document_id for d in p209.source_documents], ["P0209-BBF", "P0209-QA"])
        # Ensure callout-annotated image4.png was NOT included.
        for item in p209.image_inventory:
            self.assertNotIn("image4", item["local_path"].lower())
            self.assertTrue(Path(item["local_path"]).is_file())

        p262 = load_patent_evaluation_case("P0262", include_images=True)
        self.assertEqual(len(p262.expert_reference.elements), 24)
        self.assertEqual(len(p262.image_inventory), 10)
        self.assertEqual(
            [d.document_id for d in p262.source_documents],
            ["P0262-BBF", "P0262-NOTES", "P0262-QA"],
        )
        for item in p262.image_inventory:
            self.assertNotIn("unsurlu", item["source_filename"].lower())
            self.assertTrue(Path(item["local_path"]).is_file())

    def test_frozen_prompt_hashes_intact(self) -> None:
        self.assertEqual(compute_prompt_sha256("v1"), EXPECTED_PROMPT_V1_SHA256)
        self.assertEqual(compute_prompt_sha256("v2"), EXPECTED_PROMPT_V2_SHA256)


class RunnerMetadataAndComparisonTests(unittest.TestCase):
    def test_write_artifacts_records_active_prompt_version_and_failed_patents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = write_evaluation_artifacts(
                tmp,
                "heldout_test",
                [],
                requested_model="gpt-6.1-terra",
                reasoning_effort="medium",
                prompt_version="v2",
                multimodal=True,
                evaluation_type="heldout_independent_evaluation",
                failed_patents=[
                    {"patent_id": "P0209", "error_type": "RuntimeError", "error_message": "boom"}
                ],
            )
            meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertIn("Prompt v2", meta["multimodal_formatting_note"])
            self.assertNotIn("Prompt v1", meta["multimodal_formatting_note"])
            self.assertEqual(meta["evaluation_type"], "heldout_independent_evaluation")
            self.assertEqual(len(meta["failed_patents"]), 1)
            self.assertEqual(meta["failed_patents"][0]["patent_id"], "P0209")

            report = (run_dir / "evaluation_report.md").read_text(encoding="utf-8")
            self.assertIn("held-out evaluation", report)
            self.assertIn("**Failed Patents:** `1`", report)

    def test_generate_development_vs_heldout_comparison_with_combined_availability(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev_dir = root / "dev"
            held_dir = root / "held"
            for d, pid, tp_exact, avail2, ai_items, sem2_cat, sem2_tp, add_rows in (
                (
                    dev_dir,
                    "P0257",
                    1,
                    "explicitly_in_source_text",
                    [("E01", "Gövde"), ("E02", "Flanş")],
                    "ABSTRACTION_DIFFERENCE",
                    True,
                    [],
                ),
                (
                    held_dir,
                    "P0209",
                    0,
                    "combined_text_and_visual",
                    [("E01", "Gövde şekli"), ("E02", "Ekstra")],
                    "MISSING_FROM_AI",
                    False,
                    [
                        {
                            "ai_element_id": "E02",
                            "ai_unsur": "Ekstra",
                            "match_category": "ADDITIONAL_SUPPORTED_ELEMENT",
                            "confidence": "MEDIUM",
                            "source_evidence": "fig",
                            "explanation": "Supported.",
                            "human_review_status": "pending",
                        }
                    ],
                ),
            ):
                pdir = d / pid
                pdir.mkdir(parents=True)
                (pdir / "expert_elements.json").write_text(
                    json.dumps(
                        {
                            "patent_id": pid,
                            "elements": [
                                {"reference_number": "1", "name": "Gövde"},
                                {"reference_number": "2", "name": "Flanş"},
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                (pdir / "ai_elements.json").write_text(
                    json.dumps(
                        {"elements": [{"element_id": e, "canonical_name": n} for e, n in ai_items]},
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                (d / "summary.json").write_text(
                    json.dumps(
                        {
                            "per_patent": [
                                {
                                    "patent_id": pid,
                                    "exact_metrics": {"tp": tp_exact},
                                    "evidence_summary": {
                                        "total_evidence_items": 2,
                                        "verified_quotes": 2,
                                        "verified_visual_refs": 1,
                                        "invalid_document_refs": 0,
                                        "invalid_image_refs": 0,
                                        "potentially_unsupported_elements": 0,
                                        "quote_verification_rate": 1.0,
                                        "hierarchy_valid": True,
                                    },
                                }
                            ],
                            "usage_totals": {
                                "total_api_calls": 2,
                                "total_images": 2,
                                "input_tokens": 1000,
                                "cached_input_tokens": 0,
                                "output_tokens": 200,
                                "reasoning_tokens": 20,
                                "total_latency_seconds": 10.0,
                                "estimated_cost_usd": 0.002,
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                (d / "run_metadata.json").write_text(
                    json.dumps({"call_records": [{"retry_count": 0, "validation_failures": 0}]}),
                    encoding="utf-8",
                )
                adj = {
                    "adjudication_id": d.name,
                    "adjudication_note": "synthetic",
                    "patents": {
                        pid: {
                            "expert_rows": [
                                {
                                    "expert_ref": "1",
                                    "expert_unsur": "Gövde",
                                    "ai_element_id": "E01",
                                    "ai_unsur": ai_items[0][1],
                                    "match_category": "EXACT_MATCH" if tp_exact else "ABSTRACTION_DIFFERENCE",
                                    "strict_semantic_tp": True,
                                    "source_availability": "explicitly_in_source_text",
                                    "confidence": "HIGH",
                                    "source_evidence": "txt",
                                    "explanation": "Matched.",
                                    "human_review_status": "pending",
                                },
                                {
                                    "expert_ref": "2",
                                    "expert_unsur": "Flanş",
                                    "ai_element_id": "E02" if sem2_tp else None,
                                    "ai_unsur": ai_items[1][1] if sem2_tp else None,
                                    "match_category": sem2_cat,
                                    "strict_semantic_tp": sem2_tp,
                                    "source_availability": avail2,
                                    "confidence": "HIGH",
                                    "source_evidence": "img",
                                    "explanation": "Row 2.",
                                    "human_review_status": "pending",
                                },
                            ],
                            "additional_ai_elements": add_rows,
                        }
                    },
                }
                adj_path = root / f"adj_{d.name}.json"
                adj_path.write_text(json.dumps(adj, ensure_ascii=False), encoding="utf-8")
                if d == dev_dir:
                    run_semantic_review(baseline_dir=d, adjudication_path=adj_path, output_dir=d)

            md_path, csv_path = generate_development_vs_heldout_comparison(
                dev_dir=dev_dir,
                heldout_dir=held_dir,
                heldout_adjudication_path=root / "adj_held.json",
            )
            md = md_path.read_text(encoding="utf-8")
            self.assertIn("Source-Availability Recall Breakdown", md)
            self.assertIn("Held-out Semantic F1 Range:", md)
            self.assertIn("combined", md)

            raw = csv_path.read_bytes()
            self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))
            with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(len(rows), 4)  # header + 2 expert + 1 additional


if __name__ == "__main__":
    unittest.main()
