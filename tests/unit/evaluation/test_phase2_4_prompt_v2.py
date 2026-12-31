"""Focused unit tests for Phase 2.4 Prompt v2 and three-experiment comparison."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import tempfile
import unittest

from langgraph.checkpoint.memory import InMemorySaver

from packages.domain.unsur import (
    ExtractedElement,
    InventionAnalysisResult,
    SourceDocument,
    SourceEvidence,
    SourceImage,
    UnsurExtractionResult,
)
from packages.evaluation.semantic_review import (
    generate_three_experiment_comparison,
    verify_input_parity,
)
from packages.evaluation.unsur_cases import ExpertElement, ExpertReference, PatentEvaluationCase
from packages.evaluation.unsur_runner import (
    EXPECTED_PROMPT_V1_SHA256,
    compute_prompt_sha256,
    evaluate_patent_case,
)
from packages.graphs.unsur_workflow import build_unsur_workflow
from packages.prompts.unsur_extraction import (
    DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION,
    build_unsur_extraction_messages,
    load_unsur_extraction_prompt,
)

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None


class _FakeStructuredRunnable:
    def __init__(self, llm: "_FakeStructuredLLM", schema) -> None:
        self._llm = llm
        self._schema = schema

    def invoke(self, messages):
        if self._schema is InventionAnalysisResult:
            return self._llm._analysis
        if self._schema is UnsurExtractionResult:
            self._llm.seen_system_prompts.append(str(messages[0].content))
            return self._llm._extraction
        raise AssertionError(f"Unexpected schema: {self._schema}")


class _FakeStructuredLLM:
    def __init__(self, analysis: InventionAnalysisResult, extraction: UnsurExtractionResult) -> None:
        self._analysis = analysis
        self._extraction = extraction
        self.seen_system_prompts: list[str] = []

    def with_structured_output(self, schema):
        return _FakeStructuredRunnable(self, schema)


def _write_tiny_png(path: Path) -> None:
    if Image is not None:
        Image.new("RGB", (8, 8), color=(0, 128, 255)).save(path, format="PNG")
    else:
        path.write_bytes(
            bytes.fromhex(
                "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
                "0000000c4944415408d763f8cfc000000301010018dd8db00000000049454e44ae426082"
            )
        )


class PromptV2Tests(unittest.TestCase):
    def test_v1_preserved_and_v2_registered_independently(self) -> None:
        self.assertEqual(DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION, "v1")
        v1 = load_unsur_extraction_prompt("v1")
        v2 = load_unsur_extraction_prompt("v2")

        self.assertEqual(compute_prompt_sha256("v1"), EXPECTED_PROMPT_V1_SHA256)
        self.assertEqual(v2.version, "v2")
        self.assertTrue(len(v2.system_prompt) > 500)
        self.assertNotEqual(v1.system_prompt, v2.system_prompt)
        with self.assertRaises(KeyError):
            load_unsur_extraction_prompt("v999")

    def test_v2_contains_no_development_patent_identifiers_or_answers(self) -> None:
        v2_text = load_unsur_extraction_prompt("v2").system_prompt
        forbidden_tokens = [
            "P0257",
            "P0485",
            "P0271",
            "P0209",
            "P0262",
            "Chip detektör",
            "Talaş detektörü",
            "Yağlama pompası",
            "Görüntü grubu",
            "US5940222",
            "A129",
        ]
        for token in forbidden_tokens:
            self.assertNotIn(token.lower(), v2_text.lower(), f"Overfitting token found: {token}")
        # Ensure no patent-specific numeric reference tags like (11), (105), (801).
        self.assertIsNone(re.search(r"\(\d{2,3}\)", v2_text))
        # Ensure H2 standalone reference is absent.
        self.assertIsNone(re.search(r"\bH2\b", v2_text))

    def test_v2_messages_support_text_only_and_multimodal(self) -> None:
        v2_prompt = load_unsur_extraction_prompt("v2").system_prompt
        plain_doc = SourceDocument(
            document_id="DOC-1",
            document_type="bbf",
            text="Sistem bir gövde ve kanal içerir.",
        )
        text_msgs = build_unsur_extraction_messages([plain_doc], version="v2")
        self.assertEqual(text_msgs[0].content, v2_prompt)
        self.assertIsInstance(text_msgs[1].content, str)

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "fig1.png"
            _write_tiny_png(img_path)
            mm_doc = SourceDocument(
                document_id="DOC-1",
                document_type="bbf",
                text="Sistem bir gövde ve kanal içerir.",
                images=[
                    SourceImage(
                        image_id="DOC-IMG-01",
                        document_id="DOC-1",
                        source_location="Şekil 1",
                        figure_label="Kesit",
                        mime_type="image/png",
                        local_path=str(img_path),
                    )
                ],
            )
            mm_msgs = build_unsur_extraction_messages([mm_doc], version="v2")
            self.assertEqual(mm_msgs[0].content, v2_prompt)
            self.assertIsInstance(mm_msgs[1].content, list)
            image_blocks = [b for b in mm_msgs[1].content if b.get("type") == "image_url"]
            self.assertEqual(len(image_blocks), 1)

    def test_workflow_and_evaluate_patent_case_use_v2_and_pause_at_hitl(self) -> None:
        analysis = InventionAnalysisResult(
            invention_summary="Özet",
            technical_problem="Problem",
            technical_solution="Çözüm",
        )
        extraction = UnsurExtractionResult(
            elements=[
                ExtractedElement(
                    element_id="E01",
                    canonical_name="Gövde",
                    element_type="component",
                    evidence=[
                        SourceEvidence(
                            document_id="DOC-1",
                            document_type="bbf",
                            source_location="BBF",
                            quote="bir gövde",
                        )
                    ],
                )
            ]
        )
        fake_llm = _FakeStructuredLLM(analysis, extraction)
        case = PatentEvaluationCase(
            patent_id="P0257",
            source_documents=[
                SourceDocument(
                    document_id="DOC-1",
                    document_type="bbf",
                    text="Sistem bir gövde içerir.",
                )
            ],
            expert_reference=ExpertReference(
                patent_id="P0257",
                title=None,
                elements=[ExpertElement(reference_number="1", name="Gövde")],
            ),
        )
        outcome = evaluate_patent_case(case, fake_llm, prompt_version="v2")
        self.assertEqual(outcome.prompt_version, "v2")
        self.assertEqual(outcome.prompt_sha256, compute_prompt_sha256("v2"))
        self.assertEqual(len(fake_llm.seen_system_prompts), 1)
        self.assertEqual(
            fake_llm.seen_system_prompts[0],
            load_unsur_extraction_prompt("v2").system_prompt,
        )
        self.assertEqual(outcome.comparison.exact_metrics.tp, 1)

        # Direct graph check confirms JSON-serializable state & interrupt.
        graph = build_unsur_workflow(fake_llm, prompt_version="v2", checkpointer=InMemorySaver())
        paused = graph.invoke(
            {
                "project_id": "P0257",
                "source_documents": [d.model_dump() for d in case.source_documents],
            },
            config={"configurable": {"thread_id": "t-v2-unit"}},
        )
        self.assertIn("__interrupt__", paused)
        json.dumps(paused["suggested_elements"], ensure_ascii=False)


class ThreeExperimentComparisonTests(unittest.TestCase):
    def _write_run_fixture(
        self,
        run_dir: Path,
        *,
        patent_id: str,
        ai_items: list[tuple[str, str]],
        exact_tp: int,
        images: int,
        in_tok: int,
        out_tok: int,
        cost: float,
        latency: float,
        retry_count: int = 0,
        validation_failures: int = 0,
        sem_rows: list[dict],
        additional_rows: list[dict],
        adjudication_path: Path,
        semantic_out_dir: Path,
    ) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        pdir = run_dir / patent_id
        pdir.mkdir(parents=True, exist_ok=True)

        expert_elements = [
            {"reference_number": "1", "name": "Gövde"},
            {"reference_number": "2", "name": "Flanş"},
        ]
        (pdir / "expert_elements.json").write_text(
            json.dumps({"patent_id": patent_id, "elements": expert_elements}, ensure_ascii=False),
            encoding="utf-8",
        )
        (pdir / "ai_elements.json").write_text(
            json.dumps(
                {
                    "elements": [
                        {"element_id": eid, "canonical_name": name, "evidence": []}
                        for eid, name in ai_items
                    ]
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (run_dir / "summary.json").write_text(
            json.dumps(
                {
                    "per_patent": [
                        {
                            "patent_id": patent_id,
                            "exact_metrics": {"tp": exact_tp},
                            "evidence_summary": {
                                "total_evidence_items": len(ai_items),
                                "verified_quotes": len(ai_items),
                                "verified_visual_refs": images,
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
                        "total_images": images,
                        "input_tokens": in_tok,
                        "cached_input_tokens": 0,
                        "output_tokens": out_tok,
                        "reasoning_tokens": 10,
                        "total_latency_seconds": latency,
                        "estimated_cost_usd": cost,
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (run_dir / "run_metadata.json").write_text(
            json.dumps(
                {
                    "call_records": [
                        {
                            "retry_count": retry_count,
                            "validation_failures": validation_failures,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        adjudication_path.write_text(
            json.dumps(
                {
                    "adjudication_id": run_dir.name,
                    "adjudication_note": "synthetic test",
                    "patents": {
                        patent_id: {
                            "expert_rows": sem_rows,
                            "additional_ai_elements": additional_rows,
                        }
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        semantic_out_dir.mkdir(parents=True, exist_ok=True)

    def test_generate_three_experiment_comparison_and_csv(self) -> None:
        from packages.evaluation.semantic_review import run_semantic_review

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a_base = root / "a_base"
            a_sem = root / "a_sem"
            b_dir = root / "b_mm1"
            c_dir = root / "c_mm2"

            self._write_run_fixture(
                a_base,
                patent_id="P0257",
                ai_items=[("E01", "Gövde")],
                exact_tp=1,
                images=0,
                in_tok=100,
                out_tok=50,
                cost=0.01,
                latency=5.0,
                sem_rows=[
                    {
                        "expert_ref": "1",
                        "expert_unsur": "Gövde",
                        "ai_element_id": "E01",
                        "ai_unsur": "Gövde",
                        "match_category": "EXACT_MATCH",
                        "strict_semantic_tp": True,
                        "source_availability": "explicitly_in_source_text",
                        "confidence": "HIGH",
                        "source_evidence": "q1",
                        "explanation": "Exact.",
                        "human_review_status": "pending",
                    },
                    {
                        "expert_ref": "2",
                        "expert_unsur": "Flanş",
                        "ai_element_id": None,
                        "ai_unsur": None,
                        "match_category": "MISSING_FROM_AI",
                        "strict_semantic_tp": False,
                        "source_availability": "image_only",
                        "confidence": "HIGH",
                        "source_evidence": "fig",
                        "explanation": "Image only.",
                        "human_review_status": "pending",
                    },
                ],
                additional_rows=[],
                adjudication_path=root / "adj_a.json",
                semantic_out_dir=a_sem,
            )
            run_semantic_review(
                baseline_dir=a_base, adjudication_path=root / "adj_a.json", output_dir=a_sem
            )

            self._write_run_fixture(
                b_dir,
                patent_id="P0257",
                ai_items=[("E01", "Gövde"), ("E02", "Bağlantı flanşı")],
                exact_tp=1,
                images=1,
                in_tok=200,
                out_tok=60,
                cost=0.02,
                latency=6.0,
                sem_rows=[
                    {
                        "expert_ref": "1",
                        "expert_unsur": "Gövde",
                        "ai_element_id": "E01",
                        "ai_unsur": "Gövde",
                        "match_category": "EXACT_MATCH",
                        "strict_semantic_tp": True,
                        "source_availability": "explicitly_in_source_text",
                        "confidence": "HIGH",
                        "source_evidence": "q1",
                        "explanation": "Exact.",
                        "human_review_status": "pending",
                    },
                    {
                        "expert_ref": "2",
                        "expert_unsur": "Flanş",
                        "ai_element_id": "E02",
                        "ai_unsur": "Bağlantı flanşı",
                        "match_category": "ABSTRACTION_DIFFERENCE",
                        "strict_semantic_tp": True,
                        "source_availability": "image_only",
                        "confidence": "HIGH",
                        "source_evidence": "img",
                        "explanation": "Same part.",
                        "human_review_status": "pending",
                    },
                ],
                additional_rows=[],
                adjudication_path=root / "adj_b.json",
                semantic_out_dir=b_dir,
            )
            run_semantic_review(
                baseline_dir=b_dir, adjudication_path=root / "adj_b.json", output_dir=b_dir
            )

            self._write_run_fixture(
                c_dir,
                patent_id="P0257",
                ai_items=[("E01", "Gövde"), ("E02", "Flanş"), ("E03", "Yardımcı pim")],
                exact_tp=2,
                images=1,
                in_tok=220,
                out_tok=70,
                cost=0.025,
                latency=7.0,
                sem_rows=[
                    {
                        "expert_ref": "1",
                        "expert_unsur": "Gövde",
                        "ai_element_id": "E01",
                        "ai_unsur": "Gövde",
                        "match_category": "EXACT_MATCH",
                        "strict_semantic_tp": True,
                        "source_availability": "explicitly_in_source_text",
                        "confidence": "HIGH",
                        "source_evidence": "q1",
                        "explanation": "Exact.",
                        "human_review_status": "pending",
                    },
                    {
                        "expert_ref": "2",
                        "expert_unsur": "Flanş",
                        "ai_element_id": "E02",
                        "ai_unsur": "Flanş",
                        "match_category": "EXACT_MATCH",
                        "strict_semantic_tp": True,
                        "source_availability": "image_only",
                        "confidence": "HIGH",
                        "source_evidence": "img",
                        "explanation": "Now exact.",
                        "human_review_status": "pending",
                    },
                ],
                additional_rows=[
                    {
                        "ai_element_id": "E03",
                        "ai_unsur": "Yardımcı pim",
                        "match_category": "ADDITIONAL_SUPPORTED_ELEMENT",
                        "confidence": "MEDIUM",
                        "source_evidence": "img",
                        "explanation": "Visible support pin.",
                        "human_review_status": "pending",
                    }
                ],
                adjudication_path=root / "adj_c.json",
                semantic_out_dir=c_dir,
            )

            md_path, csv_path = generate_three_experiment_comparison(
                text_semantic_dir=a_sem,
                text_baseline_dir=a_base,
                mm_v1_dir=b_dir,
                mm_v2_dir=c_dir,
                mm_v2_adjudication_path=root / "adj_c.json",
            )
            md = md_path.read_text(encoding="utf-8")
            self.assertIn("NAMING_IMPROVED", md)
            self.assertIn("Text + Visual-Available Recall", md)
            self.assertIn("| Exact F1 | 0.6667 | 0.5000 | 0.8000 |", md)

            raw_bytes = csv_path.read_bytes()
            self.assertTrue(raw_bytes.startswith(b"\xef\xbb\xbf"))
            with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(len(rows), 4)  # header + 2 expert + 1 additional

    def test_verify_input_parity_detects_matching_and_mismatched_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mm1 = root / "mm1"
            mm2 = root / "mm2"
            mm1.mkdir()
            mm2.mkdir()
            inv = {
                "per_patent_counts": {"P0257": 1},
                "images": [{"patent_id": "P0257", "image_id": "I1", "sha256": "abc"}],
            }
            (mm1 / "image_inventory.json").write_text(json.dumps(inv), encoding="utf-8")
            (mm2 / "image_inventory.json").write_text(json.dumps(inv), encoding="utf-8")
            parity = verify_input_parity(mm_v1_dir=mm1, mm_v2_dir=mm2)
            self.assertTrue(parity["prompt_v1_intact"])
            self.assertTrue(parity["images_identical"])

            inv_bad = {
                "per_patent_counts": {"P0257": 1},
                "images": [{"patent_id": "P0257", "image_id": "I1", "sha256": "xyz"}],
            }
            (mm2 / "image_inventory.json").write_text(json.dumps(inv_bad), encoding="utf-8")
            parity_bad = verify_input_parity(mm_v1_dir=mm1, mm_v2_dir=mm2)
            self.assertFalse(parity_bad["images_identical"])


if __name__ == "__main__":
    unittest.main()
