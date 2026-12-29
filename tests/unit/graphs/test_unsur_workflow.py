"""Unit tests for the Phase 2.1 LangGraph Unsur extraction foundation."""

from __future__ import annotations

import os
from typing import Any, Sequence, TypeVar
import unittest
from unittest import mock

from langchain_core.messages import BaseMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel, ValidationError

from packages.domain.unsur import (
    ElementReviewDecision,
    ExcludedConcept,
    ExtractedElement,
    InventionAnalysisResult,
    SourceDocument,
    SourceEvidence,
    UnsurExtractionResult,
)
from packages.graphs.unsur_workflow import (
    INVENTION_ANALYSIS_AGENT_NAME,
    UNSUR_SUGGESTIONS_AGENT_NAME,
    build_unsur_workflow,
)
from packages.models.llms.base import create_chat_model, load_llm_config
from packages.prompts.unsur_extraction import (
    DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION,
    build_unsur_extraction_messages,
    load_unsur_extraction_prompt,
)

TModel = TypeVar("TModel", bound=BaseModel)


class MockStructuredRunnable:
    """Minimal test double matching LangChain's structured runnable interface."""

    def __init__(
        self,
        owner: MockStructuredChatModel,
        schema: type[BaseModel],
    ) -> None:
        self._owner = owner
        self._schema = schema

    def invoke(self, messages: Sequence[BaseMessage]) -> Any:
        self._owner.calls.append((self._schema, list(messages)))
        queue = self._owner.responses[self._schema]
        if len(queue) == 1:
            return queue[0]
        return queue.pop(0)


class MockStructuredChatModel:
    """Test-only mock structured LLM recording calls for assertions."""

    def __init__(self, responses: dict[type[BaseModel], list[BaseModel]]) -> None:
        self.responses = {key: list(val) for key, val in responses.items()}
        self.calls: list[tuple[type[BaseModel], list[BaseMessage]]] = []

    def with_structured_output(self, schema: type[TModel]) -> MockStructuredRunnable:
        return MockStructuredRunnable(self, schema)  # type: ignore[return-value]


def _make_evidence(
    *,
    document_id: str = "DOC-BBF-1",
    document_type: str = "bbf",
    source_location: str = "Bölüm 2 / Paragraf 1",
    quote: str = "Kanat içi ısıtıcı paneli.",
) -> SourceEvidence:
    return SourceEvidence(
        document_id=document_id,
        document_type=document_type,
        source_location=source_location,
        quote=quote,
    )


def _sample_documents() -> list[dict[str, Any]]:
    return [
        {
            "document_id": "DOC-BBF-1",
            "document_type": "bbf",
            "title": "Buluş Bildirim Formu",
            "text": "  Unsur 1: Isıtma düzeni.\n  İkinci   ısıtıcı panel kanat içine yerleşir.  ",
            "metadata": {"source": "mock"},
        },
        {
            "document_id": "DOC-TECH-1",
            "document_type": "technical_report",
            "title": "Teknik Not",
            "text": "  Önceki teknikte dış sargı kullanılır. Alternatif olarak dirençli tel yer alır. ",
        },
    ]


def _sample_analysis() -> InventionAnalysisResult:
    return InventionAnalysisResult(
        invention_summary="Kanat yüzeyinde buzlanmayı önleyen ısıtma sistemi.",
        technical_problem="Dış sargıların aerodinamik kayıp oluşturması.",
        technical_solution="Gömülü ısıtıcı panel ve kontrol ünitesi kullanılması.",
        prior_art_summary="Önceki teknikte harici ısıtıcı sargı bulunmaktadır.",
        bbf_group_headings_detected=["Unsur 1"],
    )


def _sample_extraction_v1() -> UnsurExtractionResult:
    return UnsurExtractionResult(
        elements=[
            ExtractedElement(
                element_id="E01",
                canonical_name="Isıtma Sistemi",
                element_type="system",
                evidence=[_make_evidence(quote="Isıtma düzeni.")],
            ),
            ExtractedElement(
                element_id="E02",
                canonical_name="İkinci Isıtıcı Panel",
                element_type="component",
                parent_element_id="E01",
                merged_terms=["ısıtıcı levha"],
                alternatives=["dirençli tel"],
                technical_role="Yüzeyi ısıtır.",
                evidence=[
                    _make_evidence(
                        document_id="DOC-TECH-1",
                        document_type="technical_report",
                        source_location="Paragraf 1",
                        quote="Alternatif olarak dirençli tel yer alır.",
                    )
                ],
            ),
        ],
        excluded_concepts=[
            ExcludedConcept(
                term="dış sargı",
                reason="Yalnızca önceki teknikte yer alıyor.",
                evidence=_make_evidence(
                    document_id="DOC-TECH-1",
                    document_type="technical_report",
                    source_location="Paragraf 1",
                    quote="Önceki teknikte dış sargı kullanılır.",
                ),
            )
        ],
    )


def _sample_extraction_v2() -> UnsurExtractionResult:
    return UnsurExtractionResult(
        elements=[
            ExtractedElement(
                element_id="E01",
                canonical_name="Isıtma Sistemi",
                element_type="system",
                evidence=[_make_evidence(quote="Isıtma düzeni.")],
            ),
            ExtractedElement(
                element_id="E02",
                canonical_name="Isıtıcı Panel",
                element_type="component",
                parent_element_id="E01",
                evidence=[_make_evidence(quote="Kanat içi ısıtıcı paneli.")],
            ),
            ExtractedElement(
                element_id="E03",
                canonical_name="Montaj Kanalı",
                element_type="structural_feature",
                parent_element_id="E02",
                evidence=[_make_evidence(quote="kanat içine yerleşir.")],
            ),
        ],
    )


class TestUnsurSchemas(unittest.TestCase):
    def test_turkish_normalization_and_optional_excluded_concepts(self) -> None:
        elem = ExtractedElement(
            element_id="E01",
            canonical_name="  İkinci   ISITICI  Panel ",
            element_type="component",
            evidence=[_make_evidence()],
        )
        self.assertEqual(elem.canonical_name, "İkinci ISITICI Panel")
        self.assertEqual(elem.canonical_name_norm, "ikinci ısıtıcı panel")

        result = UnsurExtractionResult(elements=[elem])
        self.assertEqual(result.excluded_concepts, [])

        with_excluded = UnsurExtractionResult(
            elements=[elem],
            excluded_concepts=[ExcludedConcept(term="hafiflik", reason="Özellik")],
        )
        self.assertEqual(len(with_excluded.excluded_concepts), 1)

    def test_rejects_invalid_element_type_and_incomplete_evidence(self) -> None:
        with self.assertRaises(ValidationError):
            ExtractedElement(
                element_id="E01",
                canonical_name="Panel",
                element_type="core_component",  # type: ignore[arg-type]
                evidence=[_make_evidence()],
            )

        with self.assertRaises(ValidationError):
            SourceEvidence(
                document_id="DOC-1",
                document_type="bbf",
                source_location="   ",
                quote="örnek",
            )

    def test_rejects_duplicate_ids_missing_parents_and_cycles(self) -> None:
        with self.assertRaises(ValidationError):
            UnsurExtractionResult(
                elements=[
                    ExtractedElement(
                        element_id="E01",
                        canonical_name="A",
                        element_type="component",
                        evidence=[_make_evidence()],
                    ),
                    ExtractedElement(
                        element_id="E01",
                        canonical_name="B",
                        element_type="component",
                        evidence=[_make_evidence()],
                    ),
                ]
            )

        with self.assertRaises(ValidationError):
            UnsurExtractionResult(
                elements=[
                    ExtractedElement(
                        element_id="E01",
                        canonical_name="A",
                        element_type="component",
                        parent_element_id="E99",
                        evidence=[_make_evidence()],
                    )
                ]
            )

        with self.assertRaises(ValidationError):
            UnsurExtractionResult(
                elements=[
                    ExtractedElement(
                        element_id="E01",
                        canonical_name="A",
                        element_type="component",
                        parent_element_id="E02",
                        evidence=[_make_evidence()],
                    ),
                    ExtractedElement(
                        element_id="E02",
                        canonical_name="B",
                        element_type="component",
                        parent_element_id="E01",
                        evidence=[_make_evidence()],
                    ),
                ]
            )

    def test_review_decision_normalizes_blank_feedback(self) -> None:
        decision = ElementReviewDecision(action="approve", feedback="   ")
        self.assertIsNone(decision.feedback)


class TestPromptsAndLLMBoundary(unittest.TestCase):
    def test_loads_versioned_turkish_prompt_with_core_principles(self) -> None:
        spec = load_unsur_extraction_prompt(DEFAULT_UNSUR_EXTRACTION_PROMPT_VERSION)
        self.assertEqual(spec.version, "v1")
        for keyword in (
            "Unsur 1",
            "structural_feature",
            "component_group",
            "excluded_concepts",
            "parent_element_id",
            "merged_terms",
            "alternatives",
            "document_id",
            "document_type",
            "source_location",
            "quote",
            "prior art",
        ):
            self.assertIn(keyword, spec.system_prompt)

        with self.assertRaises(KeyError):
            load_unsur_extraction_prompt("v99")

    def test_build_messages_includes_multiple_docs_analysis_and_feedback(self) -> None:
        docs = [SourceDocument.model_validate(item) for item in _sample_documents()]
        messages = build_unsur_extraction_messages(
            docs,
            invention_analysis=_sample_analysis(),
            review_feedback="Montaj kanalını ayrı bir yapısal özellik olarak ekle.",
        )
        self.assertEqual(len(messages), 2)
        human_text = str(messages[1].content)
        self.assertIn("DOC-BBF-1", human_text)
        self.assertIn("DOC-TECH-1", human_text)
        self.assertIn("Buluş Analizi Özeti", human_text)
        self.assertIn("Montaj kanalını ayrı bir yapısal özellik olarak ekle.", human_text)

    def test_llm_config_and_deferred_factory_stub(self) -> None:
        env = {
            "LLM_PROVIDER": "ollama",
            "LLM_MODEL": "placeholder-model",
            "LLM_BASE_URL": "http://127.0.0.1:11434",
            "LLM_TEMPERATURE": "0.1",
            "LLM_MAX_TOKENS": "2048",
            "LLM_TIMEOUT_SECONDS": "60",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            cfg = load_llm_config(env_file="__missing__.env")
        self.assertEqual(cfg.provider, "ollama")
        self.assertEqual(cfg.model, "placeholder-model")
        self.assertEqual(cfg.temperature, 0.1)
        self.assertEqual(cfg.max_tokens, 2048)
        self.assertEqual(cfg.timeout_seconds, 60.0)

        with self.assertRaises(NotImplementedError):
            create_chat_model(cfg)


class TestUnsurWorkflowGraph(unittest.TestCase):
    def test_graph_topology_matches_spec(self) -> None:
        llm = MockStructuredChatModel(
            {
                InventionAnalysisResult: [_sample_analysis()],
                UnsurExtractionResult: [_sample_extraction_v1()],
            }
        )
        graph = build_unsur_workflow(llm, checkpointer=InMemorySaver())
        drawable = graph.get_graph()
        for node in (
            "document_intake",
            "invention_analysis",
            "suggest_elements",
            "review_elements",
        ):
            self.assertIn(node, drawable.nodes)

        edge_pairs = {(edge.source, edge.target) for edge in drawable.edges}
        self.assertIn(("__start__", "document_intake"), edge_pairs)
        self.assertIn(("document_intake", "invention_analysis"), edge_pairs)
        self.assertIn(("invention_analysis", "suggest_elements"), edge_pairs)
        self.assertIn(("suggest_elements", "review_elements"), edge_pairs)
        self.assertIn(("review_elements", "suggest_elements"), edge_pairs)
        self.assertIn(("review_elements", "__end__"), edge_pairs)

    def test_document_intake_validation_and_normalization(self) -> None:
        llm = MockStructuredChatModel(
            {
                InventionAnalysisResult: [_sample_analysis()],
                UnsurExtractionResult: [_sample_extraction_v1()],
            }
        )
        graph = build_unsur_workflow(llm)

        with self.assertRaises(ValueError):
            graph.invoke(
                {"project_id": "P-EMPTY", "source_documents": []},
                config={"configurable": {"thread_id": "t-empty"}},
            )

        with self.assertRaises(ValueError):
            graph.invoke(
                {
                    "project_id": "P-DUP",
                    "source_documents": [
                        _sample_documents()[0],
                        _sample_documents()[0],
                    ],
                },
                config={"configurable": {"thread_id": "t-dup"}},
            )

    def test_approve_flow_and_inline_override(self) -> None:
        llm = MockStructuredChatModel(
            {
                InventionAnalysisResult: [_sample_analysis()],
                UnsurExtractionResult: [_sample_extraction_v1()],
            }
        )
        graph = build_unsur_workflow(llm)
        config = {"configurable": {"thread_id": "t-approve"}}

        paused = graph.invoke(
            {"project_id": "P-TEST-1", "source_documents": _sample_documents()},
            config=config,
        )
        self.assertIn("__interrupt__", paused)
        self.assertEqual(paused["revision_count"], 1)
        self.assertEqual(paused["prompt_version"], "v1")
        self.assertEqual(
            paused["normalized_documents"][0]["text"],
            "Unsur 1: Isıtma düzeni. İkinci ısıtıcı panel kanat içine yerleşir.",
        )
        payload = paused["__interrupt__"][0].value
        self.assertEqual(payload["allowed_actions"], ["approve", "revise", "cancel"])
        self.assertEqual(len(payload["suggested_elements"]["elements"]), 2)

        final_state = graph.invoke(Command(resume={"action": "approve"}), config=config)
        self.assertNotIn("__interrupt__", final_state)
        self.assertEqual(final_state["review_status"], "approved")
        self.assertEqual(len(final_state["approved_elements"]), 2)

        # Inline override on approval replaces approved_elements cleanly.
        config_override = {"configurable": {"thread_id": "t-approve-override"}}
        graph.invoke(
            {"project_id": "P-TEST-1B", "source_documents": _sample_documents()},
            config=config_override,
        )
        override_elem = ExtractedElement(
            element_id="E01",
            canonical_name="Isıtma Sistemi (Düzenlenmiş)",
            element_type="system",
            evidence=[_make_evidence(quote="Isıtma düzeni.")],
        ).model_dump()
        resumed_override = graph.invoke(
            Command(
                resume={
                    "action": "approve",
                    "feedback": "Ad güncellendi.",
                    "approved_elements": [override_elem],
                }
            ),
            config=config_override,
        )
        self.assertEqual(resumed_override["review_status"], "approved")
        self.assertEqual(len(resumed_override["approved_elements"]), 1)
        self.assertEqual(
            resumed_override["approved_elements"][0]["canonical_name"],
            "Isıtma Sistemi (Düzenlenmiş)",
        )

    def test_revise_loops_only_suggest_elements_then_approves(self) -> None:
        llm = MockStructuredChatModel(
            {
                InventionAnalysisResult: [_sample_analysis()],
                UnsurExtractionResult: [
                    _sample_extraction_v1(),
                    _sample_extraction_v2(),
                ],
            }
        )
        graph = build_unsur_workflow(llm)
        config = {"configurable": {"thread_id": "t-revise"}}

        paused_1 = graph.invoke(
            {"project_id": "P-TEST-2", "source_documents": _sample_documents()},
            config=config,
        )
        self.assertEqual(paused_1["revision_count"], 1)
        self.assertEqual(len(llm.calls), 2)

        feedback_text = "Montaj kanalını ayrı structural_feature unsuru olarak ekle."
        paused_2 = graph.invoke(
            Command(resume={"action": "revise", "feedback": feedback_text}),
            config=config,
        )
        self.assertIn("__interrupt__", paused_2)
        self.assertEqual(paused_2["revision_count"], 2)
        self.assertEqual(len(paused_2["suggested_elements"]["elements"]), 3)

        # Only suggest_elements re-ran; invention_analysis ran exactly once.
        analysis_calls = [c for c in llm.calls if c[0] is InventionAnalysisResult]
        suggest_calls = [c for c in llm.calls if c[0] is UnsurExtractionResult]
        self.assertEqual(len(analysis_calls), 1)
        self.assertEqual(len(suggest_calls), 2)
        self.assertIn(feedback_text, str(suggest_calls[1][1][1].content))

        final_state = graph.invoke(Command(resume={"action": "approve"}), config=config)
        self.assertEqual(final_state["review_status"], "approved")
        self.assertEqual(len(final_state["approved_elements"]), 3)

    def test_cancel_flow_ends_cleanly(self) -> None:
        llm = MockStructuredChatModel(
            {
                InventionAnalysisResult: [_sample_analysis()],
                UnsurExtractionResult: [_sample_extraction_v1()],
            }
        )
        graph = build_unsur_workflow(llm)
        config = {"configurable": {"thread_id": "t-cancel"}}

        paused = graph.invoke(
            {"project_id": "P-TEST-3", "source_documents": _sample_documents()},
            config=config,
        )
        self.assertIn("__interrupt__", paused)

        final_state = graph.invoke(
            Command(resume={"action": "cancel", "feedback": "Belgeler eksik."}),
            config=config,
        )
        self.assertNotIn("__interrupt__", final_state)
        self.assertEqual(final_state["review_status"], "cancelled")
        self.assertEqual(final_state["review_feedback"], "Belgeler eksik.")
        self.assertEqual(final_state["approved_elements"], [])

    def test_on_agent_event_emits_lifecycle_sequence_and_revise_only(self) -> None:
        llm = MockStructuredChatModel(
            {
                InventionAnalysisResult: [_sample_analysis()],
                UnsurExtractionResult: [
                    _sample_extraction_v1(),
                    _sample_extraction_v2(),
                ],
            }
        )
        events: list[dict[str, Any]] = []
        graph = build_unsur_workflow(llm, on_agent_event=events.append)
        config = {"configurable": {"thread_id": "t-agent-events"}}

        graph.invoke(
            {"project_id": "P-EV-1", "source_documents": _sample_documents()},
            config=config,
        )
        self.assertEqual(
            [(e["status"], e["agent_name"]) for e in events],
            [
                ("started", INVENTION_ANALYSIS_AGENT_NAME),
                ("completed", INVENTION_ANALYSIS_AGENT_NAME),
                ("started", UNSUR_SUGGESTIONS_AGENT_NAME),
                ("completed", UNSUR_SUGGESTIONS_AGENT_NAME),
            ],
        )
        for ev in events:
            if ev["status"] == "completed":
                self.assertIn("latency_seconds", ev)

        events.clear()
        graph.invoke(
            Command(resume={"action": "revise", "feedback": "Revize et."}),
            config=config,
        )
        self.assertEqual(
            [(e["status"], e["agent_name"]) for e in events],
            [
                ("started", UNSUR_SUGGESTIONS_AGENT_NAME),
                ("completed", UNSUR_SUGGESTIONS_AGENT_NAME),
            ],
        )

    def test_on_agent_event_emits_failed_on_exception(self) -> None:
        class _FailingLLM:
            def with_structured_output(self, schema):
                class _FailRunnable:
                    def invoke(self, messages):
                        raise RuntimeError("boom")

                return _FailRunnable()

        events: list[dict[str, Any]] = []
        graph = build_unsur_workflow(_FailingLLM(), on_agent_event=events.append)
        with self.assertRaises(RuntimeError):
            graph.invoke(
                {"project_id": "P-FAIL", "source_documents": _sample_documents()},
                config={"configurable": {"thread_id": "t-fail"}},
            )
        self.assertEqual(
            [(e["status"], e["agent_name"]) for e in events],
            [
                ("started", INVENTION_ANALYSIS_AGENT_NAME),
                ("failed", INVENTION_ANALYSIS_AGENT_NAME),
            ],
        )
        self.assertIn("RuntimeError: boom", events[-1]["error"])


if __name__ == "__main__":
    unittest.main()
