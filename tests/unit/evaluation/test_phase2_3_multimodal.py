"""Unit tests for Phase 2.3 multimodal input, visual evidence, and safety guards."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any, Sequence, TypeVar
import unittest

from langchain_core.messages import BaseMessage
from openai.lib._pydantic import to_strict_json_schema
from pydantic import BaseModel, ValidationError

from packages.agents.invention_analysis import build_invention_analysis_messages
from packages.domain.unsur import (
    ExtractedElement,
    InventionAnalysisResult,
    SourceDocument,
    SourceEvidence,
    SourceImage,
    UnsurExtractionResult,
)
from packages.evaluation.unsur_cases import (
    SUPPORTED_PATENT_IDS,
    assert_allowed_model_input_path,
    load_patent_evaluation_case,
)
from packages.evaluation.unsur_comparison import validate_source_evidence
from packages.evaluation.unsur_runner import EXPECTED_PROMPT_V1_SHA256, compute_prompt_sha256
from packages.graphs.unsur_workflow import build_unsur_workflow
from packages.prompts.unsur_extraction import build_unsur_extraction_messages

TModel = TypeVar("TModel", bound=BaseModel)

# Minimal 1x1 transparent PNG bytes.
_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15c\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


class _RecordingRunnable:
    def __init__(self, owner: _RecordingMockLLM, schema: type[BaseModel]) -> None:
        self._owner = owner
        self._schema = schema

    def invoke(self, messages: Sequence[BaseMessage]) -> Any:
        self._owner.calls.append((self._schema, list(messages)))
        return self._owner.responses[self._schema]


class _RecordingMockLLM:
    def __init__(self, responses: dict[type[BaseModel], BaseModel]) -> None:
        self.responses = responses
        self.calls: list[tuple[type[BaseModel], list[BaseMessage]]] = []

    def with_structured_output(self, schema: type[TModel]) -> _RecordingRunnable:
        return _RecordingRunnable(self, schema)  # type: ignore[return-value]


class TestMultimodalSchemasAndMessages(unittest.TestCase):
    def test_source_image_and_document_validation(self) -> None:
        img = SourceImage(
            image_id="IMG-1",
            document_id="DOC-1",
            source_location="BBF p.3",
            figure_label="Şekil 1",
            mime_type="image/png",
            local_path="dummy/img1.png",
            width=100,
            height=80,
        )
        doc = SourceDocument(
            document_id="DOC-1",
            document_type="bbf",
            text="Teknik açıklama.",
            images=[img],
        )
        self.assertEqual(len(doc.images), 1)

        with self.assertRaises(ValidationError):
            SourceDocument(
                document_id="DOC-1",
                document_type="bbf",
                text="Metin",
                images=[
                    SourceImage(
                        image_id="IMG-BAD",
                        document_id="DOC-OTHER",
                        source_location="p.1",
                        mime_type="image/png",
                        local_path="x.png",
                    )
                ],
            )

        with self.assertRaises(ValidationError):
            SourceDocument(
                document_id="DOC-1",
                document_type="bbf",
                text="Metin",
                images=[img, img],
            )

    def test_source_evidence_modalities_and_strict_json_schema(self) -> None:
        text_ev = SourceEvidence(
            document_id="DOC-1",
            document_type="bbf",
            source_location="Paragraf 1",
            quote="Flanş bulunur.",
        )
        self.assertEqual(text_ev.evidence_modality, "text")

        vis_ev = SourceEvidence(
            document_id="DOC-1",
            document_type="bbf",
            source_location="Şekil 1",
            evidence_modality="visual",
            image_id="IMG-1",
            visual_observation="Üst kelepçe üzerinde flanş görünüyor.",
        )
        self.assertIsNone(vis_ev.quote)

        comb_ev = SourceEvidence(
            document_id="DOC-1",
            document_type="bbf",
            source_location="Şekil 1 / Bölüm C",
            evidence_modality="combined",
            quote="Flanş bulunur.",
            image_id="IMG-1",
            visual_observation="Bağlantı delikli flanş görünüyor.",
        )
        self.assertEqual(comb_ev.image_id, "IMG-1")

        # Missing required fields per modality must fail validation.
        with self.assertRaises(ValidationError):
            SourceEvidence(
                document_id="DOC-1",
                document_type="bbf",
                source_location="Şekil 1",
                evidence_modality="visual",
                image_id="IMG-1",
            )
        with self.assertRaises(ValidationError):
            SourceEvidence(
                document_id="DOC-1",
                document_type="bbf",
                source_location="Şekil 1",
                evidence_modality="combined",
                image_id="IMG-1",
                visual_observation="Gözlem",
            )

        for schema_cls in (InventionAnalysisResult, UnsurExtractionResult):
            strict = to_strict_json_schema(schema_cls)
            self.assertNotIn("minLength", json.dumps(strict))
            self.assertTrue(strict.get("additionalProperties") is False)

    def test_multimodal_messages_and_json_serializable_graph_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "fig1.png"
            p2 = Path(tmp) / "fig2.png"
            p1.write_bytes(_TINY_PNG)
            p2.write_bytes(_TINY_PNG)

            docs = [
                SourceDocument(
                    document_id="DOC-1",
                    document_type="bbf",
                    text="Bir kelepçe düzeneği içerir.",
                    images=[
                        SourceImage(
                            image_id="IMG-1",
                            document_id="DOC-1",
                            source_location="BBF p.3",
                            figure_label="Şekil 1",
                            mime_type="image/png",
                            local_path=str(p1),
                        ),
                        SourceImage(
                            image_id="IMG-2",
                            document_id="DOC-1",
                            source_location="BBF p.4",
                            figure_label="Şekil 2",
                            mime_type="image/png",
                            local_path=str(p2),
                        ),
                    ],
                )
            ]

            # Text-only keeps plain string HumanMessage.
            text_only_doc = docs[0].model_copy(update={"images": []})
            plain_msgs = build_unsur_extraction_messages([text_only_doc])
            self.assertIsInstance(plain_msgs[1].content, str)

            # Both invention_analysis and suggest_elements get ordered images with detail='high'.
            analysis_msgs = build_invention_analysis_messages(docs)
            self.assertIsInstance(analysis_msgs[1].content, list)
            img_blocks = [
                b for b in analysis_msgs[1].content if isinstance(b, dict) and b.get("type") == "image_url"
            ]
            self.assertEqual(len(img_blocks), 2)
            self.assertEqual(img_blocks[0]["image_url"]["detail"], "high")
            self.assertTrue(img_blocks[0]["image_url"]["url"].startswith("data:image/png;base64,"))

            extract_msgs = build_unsur_extraction_messages(docs)
            self.assertIsInstance(extract_msgs[1].content, list)
            self.assertIn("evidence_modality", extract_msgs[1].content[0]["text"])

            llm = _RecordingMockLLM(
                {
                    InventionAnalysisResult: InventionAnalysisResult(
                        invention_summary="Özet",
                        technical_problem="Sorun",
                        technical_solution="Çözüm",
                    ),
                    UnsurExtractionResult: UnsurExtractionResult(
                        elements=[
                            ExtractedElement(
                                element_id="E01",
                                canonical_name="Flanş",
                                element_type="structural_feature",
                                evidence=[
                                    SourceEvidence(
                                        document_id="DOC-1",
                                        document_type="bbf",
                                        source_location="Şekil 1",
                                        evidence_modality="visual",
                                        image_id="IMG-1",
                                        visual_observation="Uçta flanş çıkıntısı görünüyor.",
                                    )
                                ],
                            )
                        ]
                    ),
                }
            )
            graph = build_unsur_workflow(llm)
            paused = graph.invoke(
                {
                    "project_id": "P-MM",
                    "source_documents": [d.model_dump() for d in docs],
                },
                config={"configurable": {"thread_id": "t-mm"}},
            )
            self.assertIn("__interrupt__", paused)
            # Checkpointed state must be JSON-serializable and must NOT embed base64 blobs.
            state_json = json.dumps(
                {k: v for k, v in paused.items() if k != "__interrupt__"},
                ensure_ascii=False,
            )
            self.assertNotIn("data:image/png;base64", state_json)
            self.assertEqual(len(llm.calls), 2)


class TestVisualEvidenceAndLeakage(unittest.TestCase):
    def test_visual_evidence_validation_and_invalid_refs(self) -> None:
        docs = [
            SourceDocument(
                document_id="DOC-1",
                document_type="bbf",
                text="Sistem bir pompa içerir.",
                images=[
                    SourceImage(
                        image_id="IMG-1",
                        document_id="DOC-1",
                        source_location="Şekil 1",
                        mime_type="image/png",
                        local_path="x.png",
                    )
                ],
            ),
            SourceDocument(
                document_id="DOC-2",
                document_type="inventor_notes",
                text="Notlar.",
            ),
        ]
        extraction = UnsurExtractionResult(
            elements=[
                ExtractedElement(
                    element_id="E01",
                    canonical_name="Flanş",
                    element_type="structural_feature",
                    evidence=[
                        SourceEvidence(
                            document_id="DOC-1",
                            document_type="bbf",
                            source_location="Şekil 1",
                            evidence_modality="visual",
                            image_id="IMG-1",
                            visual_observation="Flanş kesitte görünüyor.",
                        )
                    ],
                ),
                ExtractedElement(
                    element_id="E02",
                    canonical_name="Pompa",
                    element_type="component",
                    evidence=[
                        SourceEvidence(
                            document_id="DOC-1",
                            document_type="bbf",
                            source_location="Şekil 1",
                            evidence_modality="combined",
                            quote="Sistem bir pompa içerir.",
                            image_id="IMG-1",
                            visual_observation="Pompa gövdesi görünüyor.",
                        )
                    ],
                ),
                ExtractedElement(
                    element_id="E03",
                    canonical_name="Bilinmeyen Parça",
                    element_type="component",
                    evidence=[
                        SourceEvidence(
                            document_id="DOC-2",
                            document_type="inventor_notes",
                            source_location="Şekil 9",
                            evidence_modality="visual",
                            image_id="IMG-1",  # exists in DOC-1, NOT DOC-2
                            visual_observation="Başka belgenin görseli.",
                        )
                    ],
                ),
            ]
        )
        summary = validate_source_evidence(extraction, docs)
        by_id = {r.element_id: r for r in summary.per_element}
        self.assertEqual(by_id["E01"].evidence_status, "VERIFIED_VISUAL_REF_REVIEW_SUPPORT")
        self.assertEqual(by_id["E02"].evidence_status, "VERIFIED_QUOTE")
        self.assertEqual(by_id["E03"].evidence_status, "INVALID_IMAGE_REF")
        self.assertEqual(summary.visual_evidence_items, 2)
        self.assertEqual(summary.combined_evidence_items, 1)
        self.assertEqual(summary.verified_visual_refs, 2)
        self.assertEqual(summary.invalid_image_refs, 1)
        self.assertAlmostEqual(summary.quote_verification_rate, 1.0, places=4)

    def test_prompt_v1_unchanged_and_blocks_final_drawings(self) -> None:
        self.assertEqual(compute_prompt_sha256("v1"), EXPECTED_PROMPT_V1_SHA256)
        for bad in (
            "data/evaluation/#P0485/Patent_Images.pptx",
            "data/evaluation/#P0485/P0485-Pekiller_1.docx",
            "data/evaluation/#P0257/Bir Akìƒkan Tahliye Sistemi Pekiller.docx",
            "data/evaluation/#P0257/application_as_filed.pdf",
        ):
            with self.assertRaises(ValueError):
                assert_allowed_model_input_path(bad)

    def test_local_multimodal_cases_prepare_verified_pre_drafting_images(self) -> None:
        eval_root = Path("data/evaluation")
        if not (eval_root / "prepared" / "expert_references.json").is_file():
            self.skipTest("Local evaluation dataset not present.")

        expected_img_counts = {"P0257": 9, "P0485": 8, "P0271": 4}
        for pid in SUPPORTED_PATENT_IDS:
            case = load_patent_evaluation_case(pid, eval_root=eval_root, include_images=True)
            total_imgs = sum(len(doc.images) for doc in case.source_documents)
            self.assertEqual(total_imgs, expected_img_counts[pid])
            self.assertEqual(len(case.image_inventory), expected_img_counts[pid])
            for doc in case.source_documents:
                for img in doc.images:
                    self.assertTrue(Path(img.local_path).is_file())


if __name__ == "__main__":
    unittest.main()
