"""Automated regression and integration tests for Phase 4.1 Knowledge Aggregation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Sequence

from langchain_core.messages import BaseMessage
from langgraph.checkpoint.memory import InMemorySaver
from openai.lib._pydantic import to_strict_json_schema

from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.knowledge_aggregation_service import (
    add_knowledge_review_annotation,
    run_knowledge_aggregation_stage,
)
from apps.developer_workbench.services.session_store import (
    load_knowledge_review_annotations,
    load_session_knowledge_packets,
)
from apps.developer_workbench.services.trace_recorder import ExecutionTraceRecorder
from apps.developer_workbench.state.session_state import WORKFLOW_STAGES, WorkbenchSession
from packages.agents.knowledge_aggregation import (
    KnowledgeAggregationConfig,
    StructuredOutputIncompatibleError,
    check_structured_output_compatibility,
    run_knowledge_aggregation,
)
from packages.domain.knowledge import (
    KNOWLEDGE_PACKET_SCHEMA_VERSION,
    DefinitionWritingPattern,
    ElementKnowledgeLLMOutput,
    FunctionalPattern,
    HistoricalKnowledgeItem,
    InventionFact,
    KnowledgeApplicabilityAssessment,
    KnowledgeSourceRef,
    KnowledgeUncertainty,
    NonTransferableDetail,
    StructuralPattern,
    TechnicalTerminologyItem,
    build_aggregated_knowledge_bundle,
    validate_knowledge_packet_output,
)
from packages.domain.retrieval import (
    SelectedHistoricalDefinitionRecord,
    assemble_knowledge_aggregation_input,
)
from packages.domain.unsur import (
    ExtractedElement,
    InventionAnalysisResult,
    SourceDocument,
    SourceEvidence,
    SourceImage,
)
from packages.evaluation.knowledge_aggregation_benchmark import (
    KnowledgeAggregationExperimentConfig,
    compute_ka_engineering_metrics,
    run_knowledge_aggregation_experiment,
    select_historical_definitions_for_policy,
)
from packages.graphs.knowledge_aggregation_workflow import build_knowledge_aggregation_graph
from packages.models.llms.base import LLMCallRecord
from packages.prompts.knowledge_aggregation import (
    ContextBudgetExceededError,
    compute_knowledge_prompt_sha256,
    load_knowledge_aggregation_prompt,
    prepare_knowledge_aggregation_context,
)


def _p0485_session() -> WorkbenchSession:
    sess = WorkbenchSession(
        session_id="sess-p0485-ka",
        entry_mode="completed_case",
        source_patent_code="P0485",
        invention_title="Kelepçe tutucu düzenek",
        retrieval_input_provenance="ai_approved_hitl",
    )
    sess.leakage_resolution = {
        "source_patent_code": "P0485",
        "excluded_db_patent_ids": [201],
        "validation_status": "VERIFIED",
    }
    sess.intake_bundle = {
        "source_documents": [
            SourceDocument(
                document_id="P0485-BBF",
                document_type="bbf",
                title="BBF",
                text=(
                    "Kelepçe tutucu düzenek birden fazla hidrolik boruyu tek kelepçe ile tutar. "
                    "Üst kelepçe tutucu ve alt kelepçe tutucu birbirine bağlanır."
                ),
                images=[
                    SourceImage(
                        image_id="IMG-1",
                        document_id="P0485-BBF",
                        source_location="Şekil 3",
                        mime_type="image/png",
                        local_path="data/synthetic_img_1.png",
                    )
                ],
            ).model_dump()
        ]
    }
    sess.invention_analysis = InventionAnalysisResult(
        invention_summary="Birden fazla hidrolik boruyu tutan kelepçe düzeneği.",
        technical_problem="Titreşim altında hidrolik boru sabitleme zorluğu.",
        technical_solution="Üst ve alt kelepçe tutucu ikincil parçalarıyla sabitleme.",
        bbf_group_headings_detected=["C. Buluşun Açıklaması"],
    ).model_dump()
    sess.approved_elements = [
        ExtractedElement(
            element_id="E01",
            canonical_name="Kelepçe tutucu düzenek",
            element_type="system",
            parent_element_id=None,
            technical_role="Hidrolik boruları tek düzenekte tutar.",
            evidence=[
                SourceEvidence(
                    document_id="P0485-BBF",
                    document_type="bbf",
                    source_location="C",
                    quote="Kelepçe tutucu düzenek birden fazla hidrolik boruyu tek kelepçe ile tutar.",
                )
            ],
        ).model_dump(),
        ExtractedElement(
            element_id="E02",
            canonical_name="Üst kelepçe tutucu",
            element_type="component",
            parent_element_id="E01",
            technical_role="Üst kavrama parçası.",
            evidence=[
                SourceEvidence(
                    document_id="P0485-BBF",
                    document_type="bbf",
                    source_location="D",
                    evidence_modality="combined",
                    quote="Üst kelepçe tutucu ve alt kelepçe tutucu birbirine bağlanır.",
                    image_id="IMG-1",
                    visual_observation="Üst kelepçe parçası borunun üst kısmını kavrar.",
                )
            ],
        ).model_dump(),
        ExtractedElement(
            element_id="E03",
            canonical_name="Alt kelepçe tutucu",
            element_type="component",
            parent_element_id="E01",
            technical_role="Alt kavrama parçası.",
            evidence=[
                SourceEvidence(
                    document_id="P0485-BBF",
                    document_type="bbf",
                    source_location="D",
                    quote="Üst kelepçe tutucu ve alt kelepçe tutucu birbirine bağlanır.",
                )
            ],
        ).model_dump(),
    ]
    # Synthetic historical selections strictly isolated per target Unsur!
    sess.set_target_selections(
        "E01",
        [
            SelectedHistoricalDefinitionRecord(
                invention_scope_id=sess.session_id,
                target_element_id="E01",
                target_element_name="Kelepçe tutucu düzenek",
                historical_definition_id=1001,
                historical_element_id=101,
                historical_element_name="mekanik kelepçe",
                historical_patent_id=10,
                historical_patent_code="P0010",
                historical_patent_title="Montaj sistemi",
                definition_text="Boru etrafını saran mekanik kelepçe düzeneği.",
                historical_patent_all_elements=["boru", "kelepçe"],
                retrieval_run_id="eret-1",
                selection_method="manual",
            ).model_dump(),
            SelectedHistoricalDefinitionRecord(
                invention_scope_id=sess.session_id,
                target_element_id="E01",
                target_element_name="Kelepçe tutucu düzenek",
                historical_definition_id=1002,
                historical_element_id=102,
                historical_element_name="tutucu aparat",
                historical_patent_id=20,
                historical_patent_code="P0020",
                historical_patent_title="Sabitleme aparatı",
                definition_text="Elemanları titreşime karşı sabitleyen tutucu aparat.",
                historical_patent_all_elements=["gövde", "tutucu aparat"],
                retrieval_run_id="eret-1",
                selection_method="manual",
            ).model_dump(),
        ],
    )
    sess.set_target_selections(
        "E02",
        [
            SelectedHistoricalDefinitionRecord(
                invention_scope_id=sess.session_id,
                target_element_id="E02",
                target_element_name="Üst kelepçe tutucu",
                historical_definition_id=2001,
                historical_element_id=201,
                historical_element_name="üst kapak tutucu",
                historical_patent_id=30,
                historical_patent_code="P0030",
                definition_text="Üst kısımda yer alan titanyum alaşımlı 5 mm kalınlığında tutucu.",
                historical_patent_all_elements=["üst kapak", "cıvata"],
                retrieval_run_id="eret-2",
                selection_method="manual",
            ).model_dump()
        ],
    )
    sess.set_target_selections(
        "E03",
        [
            SelectedHistoricalDefinitionRecord(
                invention_scope_id=sess.session_id,
                target_element_id="E03",
                target_element_name="Alt kelepçe tutucu",
                historical_definition_id=3001,
                historical_element_id=301,
                historical_element_name="alt destek tutucu",
                historical_patent_id=40,
                historical_patent_code="P0040",
                definition_text="Alt bölgede konumlanan destek tutucu.",
                historical_patent_all_elements=["alt destek", "flanş"],
                retrieval_run_id="eret-3",
                selection_method="manual",
            ).model_dump()
        ],
    )
    return sess


def _valid_output_for(tid: str, tname: str, def_id: int, quote: str, *, image_id: str | None = None, multi_def_id: int | None = None) -> ElementKnowledgeLLMOutput:
    refs = [
        KnowledgeSourceRef(
            ref_id="REF-DOC-1",
            kind="invention_document",
            document_id="P0485-BBF",
            source_location="C",
            quote=quote,
        ),
        KnowledgeSourceRef(
            ref_id="REF-HIST-1",
            kind="historical_definition",
            historical_definition_id=def_id,
            historical_patent_code="P0010",
        ),
    ]
    sup_defs = [def_id]
    if image_id:
        refs.append(
            KnowledgeSourceRef(
                ref_id="REF-IMG-1",
                kind="invention_visual",
                document_id="P0485-BBF",
                image_id=image_id,
                visual_observation="Üst kelepçe borunun üst kısmını kavrar.",
            )
        )
    if multi_def_id is not None:
        sup_defs.append(multi_def_id)
        refs.append(
            KnowledgeSourceRef(
                ref_id="REF-HIST-2",
                kind="historical_definition",
                historical_definition_id=multi_def_id,
                historical_patent_code="P0020",
            )
        )

    return ElementKnowledgeLLMOutput(
        target_element_id=tid,
        target_element_name=tname,
        source_references=refs,
        invention_facts=[
            InventionFact(
                fact_id="F1",
                statement=f"{tname} buluş belgelerinde tanımlanmıştır.",
                evidence_ref_ids=["REF-DOC-1"] + (["REF-IMG-1"] if image_id else []),
                model_assessment="high",
            )
        ],
        historical_technical_knowledge=[
            HistoricalKnowledgeItem(
                item_id="HK1",
                statement="Tutucu elemanlar mekanik sabitleme işlevi sağlayabilir.",
                epistemic_status="multi_example_historical_pattern" if len(sup_defs) >= 2 else "isolated_historical_observation",
                supporting_definition_ids=sup_defs,
                evidence_ref_ids=["REF-HIST-1"] + (["REF-HIST-2"] if multi_def_id else []),
            )
        ],
        technical_terminology=[
            TechnicalTerminologyItem(
                preferred_term=tname,
                alternative_terms=["tutucu eleman"],
                term_category="component_noun",
                evidence_ref_ids=["REF-DOC-1"],
            )
        ],
        functional_patterns=[
            FunctionalPattern(
                pattern_id="FP1",
                function_description="Mekanik sabitleme.",
                confirmation_status="confirmed_in_new_invention",
                evidence_ref_ids=["REF-DOC-1"],
            )
        ],
        structural_patterns=[
            StructuralPattern(
                pattern_id="SP1",
                structural_description="Komşu parça ile arayüz.",
                pattern_type="mechanical_interface",
                confirmation_status="historically_observed_possible",
                evidence_ref_ids=["REF-HIST-1"],
            )
        ],
        definition_writing_patterns=[
            DefinitionWritingPattern(
                pattern_id="WP1",
                pattern_aspect="functional_framing",
                observation="Önce işlev, sonra unsur adı belirtiliyor.",
                supporting_definition_ids=[def_id],
            )
        ],
        applicability_assessments=[
            KnowledgeApplicabilityAssessment(
                historical_item_id="HK1",
                applicability_status="potentially_applicable_unconfirmed",
                rationale="Mekanik sabitleme kavramı benzer ancak detaylar teyit edilmelidir.",
                evidence_ref_ids=["REF-HIST-1"],
            )
        ],
        non_transferable_details=[
            NonTransferableDetail(
                detail_id="NT1",
                detail_description="Spesifik malzeme ve kalınlık değerleri.",
                detail_type="material",
                reason_not_transferable="Yeni buluş belgelerinde belirtilmemiştir.",
                historical_definition_ids=[def_id],
            )
        ],
        uncertainties=[
            KnowledgeUncertainty(
                uncertainty_id="U1",
                description="Malzeme bilgisi kaynak belgelerde yer almıyor.",
                uncertainty_type="missing_evidence",
                needs_human_confirmation=True,
                related_ref_ids=["REF-HIST-1"],
            )
        ],
    )


class _QueuedMockLLM:
    def __init__(self, responses: list[Any], *, supports_structured_output: bool = True) -> None:
        self._responses = list(responses)
        self.supports_structured_output = supports_structured_output
        self.calls: list[list[BaseMessage]] = []
        self.call_records: list[LLMCallRecord] = []

    def with_structured_output(self, schema: type[Any]):
        del schema
        owner = self

        class _Run:
            def invoke(self, messages: Sequence[BaseMessage]):
                owner.calls.append(list(messages))
                owner.call_records.append(
                    LLMCallRecord(
                        requested_model="mock-ka-model",
                        returned_model="mock-ka-model",
                        schema_name="ElementKnowledgeLLMOutput",
                        reasoning_effort=None,
                        input_tokens=500,
                        output_tokens=200,
                        cached_input_tokens=0,
                        reasoning_tokens=0,
                        latency_seconds=0.1,
                        retry_count=0,
                        validation_failures=0,
                        estimated_cost_usd=0.0,
                        pricing_tier="free",
                    )
                )
                nxt = owner._responses.pop(0)
                if isinstance(nxt, Exception):
                    raise nxt
                return nxt

        return _Run()


class TestPhase41KnowledgeAggregation(unittest.TestCase):
    def test_strict_json_schema_compilation(self) -> None:
        schema = to_strict_json_schema(ElementKnowledgeLLMOutput)
        self.assertEqual(schema["type"], "object")
        self.assertIn("invention_facts", schema["properties"])
        self.assertIn("non_transferable_details", schema["properties"])

    def test_p0485_isolation_independent_execution_bundle_and_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sess = _p0485_session()
            cache = WorkbenchCacheStore(tmp)
            mock_llm = _QueuedMockLLM(
                [
                    _valid_output_for("E01", "Kelepçe tutucu düzenek", 1001, "Kelepçe tutucu düzenek birden fazla hidrolik boruyu tek kelepçe ile tutar.", multi_def_id=1002),
                    _valid_output_for("E02", "Üst kelepçe tutucu", 2001, "Üst kelepçe tutucu ve alt kelepçe tutucu birbirine bağlanır.", image_id="IMG-1"),
                    _valid_output_for("E03", "Alt kelepçe tutucu", 3001, "Üst kelepçe tutucu ve alt kelepçe tutucu birbirine bağlanır."),
                ]
            )
            cfg = KnowledgeAggregationConfig(provider="openrouter", model="mock-ka-model")
            res = run_knowledge_aggregation_stage(
                sess,
                target_ids=["E01", "E02", "E03"],
                config=cfg,
                cache=cache,
                recorder=ExecutionTraceRecorder(),
                llm=mock_llm,
                runs_dir=Path(tmp) / "runs",
                state_dir=Path(tmp) / "state",
            )
            self.assertEqual(res["summary_counts"], {"total": 3, "completed": 3, "failed": 0, "cache_hits": 0})
            # Verify E01 historical def 1001 was NOT leaked into E02 prompt!
            self.assertIn("1001", str(mock_llm.calls[0][1].content))
            self.assertNotIn("1001", str(mock_llm.calls[1][1].content))
            self.assertIn("2001", str(mock_llm.calls[1][1].content))
            self.assertIn("3001", str(mock_llm.calls[2][1].content))

            sess.merge_knowledge_packets(res["packets_by_id"])
            bundle = build_aggregated_knowledge_bundle(sess.session_id, sess.knowledge_packets_by_id)
            self.assertEqual(bundle.ready_target_ids, ["E01", "E02", "E03"])
            self.assertEqual(bundle.packets_by_target_id["E02"].validation_report.cited_image_ids, ["IMG-1"])

            # Recovery from disk without inference
            recovered = load_session_knowledge_packets(sess.session_id, state_dir=Path(tmp) / "state")
            self.assertEqual(sorted(recovered.keys()), ["E01", "E02", "E03"])

            # Change ONLY E02 selection -> E01 and E03 stay cache HIT, only E02 is stale!
            sess.set_target_selections("E02", [
                SelectedHistoricalDefinitionRecord(
                    invention_scope_id=sess.session_id,
                    target_element_id="E02",
                    target_element_name="Üst kelepçe tutucu",
                    historical_definition_id=2099,
                    historical_element_id=209,
                    historical_element_name="yeni üst tutucu",
                    historical_patent_id=31,
                    historical_patent_code="P0031",
                    definition_text="Yeni üst tutucu tanımı.",
                    selection_method="manual",
                ).model_dump()
            ])
            ka_st = sess.compute_per_element_ka_status()
            self.assertFalse(ka_st["E01"]["is_stale"])
            self.assertTrue(ka_st["E02"]["is_stale"])
            self.assertFalse(ka_st["E03"]["is_stale"])

            # Re-running E01, E02, E03 uses cache for E01 & E03 and ONLY calls LLM for E02!
            mock_llm2 = _QueuedMockLLM([_valid_output_for("E02", "Üst kelepçe tutucu", 2099, "Üst kelepçe tutucu ve alt kelepçe tutucu birbirine bağlanır.")])
            res2 = run_knowledge_aggregation_stage(
                sess,
                target_ids=["E01", "E02", "E03"],
                config=cfg,
                cache=cache,
                recorder=ExecutionTraceRecorder(),
                llm=mock_llm2,
                runs_dir=Path(tmp) / "runs",
                state_dir=Path(tmp) / "state",
            )
            self.assertEqual(res2["summary_counts"]["cache_hits"], 2)
            self.assertEqual(len(mock_llm2.calls), 1)
            old_e2_id = sess.knowledge_packets_by_id["E02"]["packet_run_id"]
            sess.merge_knowledge_packets(res2["packets_by_id"])
            # Old E02 packet preserved in history!
            self.assertEqual(sess.knowledge_packet_history_by_id["E02"][0]["packet_run_id"], old_e2_id)

    def test_deterministic_validator_rejects_bad_refs_quotes_eval_ids_and_hist_facts(self) -> None:
        sess = _p0485_session()
        ka_in = assemble_knowledge_aggregation_input(
            invention_scope_id=sess.session_id,
            target_element_id="E01",
            invention_analysis=sess.invention_analysis,
            source_documents=sess.intake_bundle["source_documents"],
            all_approved_elements=sess.approved_elements,
            selected_historical_definitions=sess.selected_historical_definitions_by_id["E01"],
            excluded_patent_ids=[201],
        )
        bad = ElementKnowledgeLLMOutput(
            target_element_id="E99",  # mismatch!
            target_element_name="Wrong",
            source_references=[
                KnowledgeSourceRef(ref_id="R1", kind="historical_definition", historical_definition_id=9999),  # not selected!
                KnowledgeSourceRef(ref_id="R2", kind="invention_document", document_id="EXPERT-REF", quote="x"),  # forbidden!
                KnowledgeSourceRef(ref_id="R3", kind="invention_document", document_id="P0485-BBF", quote="bu alıntı belgede yok"),  # bad quote!
                KnowledgeSourceRef(ref_id="R4", kind="invention_visual", document_id="P0485-BBF", image_id="IMG-NOPE"),  # bad image!
            ],
            invention_facts=[
                InventionFact(fact_id="F1", statement="Geçmişe dayalı sahte olgu", evidence_ref_ids=["R1"]),  # hist-only!
            ],
        )
        _, report = validate_knowledge_packet_output(bad, ka_in)
        self.assertFalse(report.is_valid)
        joined = " | ".join(report.errors)
        self.assertIn("Target ID mismatch", joined)
        self.assertIn("9999", joined)
        self.assertIn("EXPERT-REF", joined)
        self.assertIn("not found in document", joined)
        self.assertIn("IMG-NOPE", joined)
        self.assertIn("ONLY historical definitions", joined)

    def test_bounded_retry_repair_and_incompatible_model_guard(self) -> None:
        sess = _p0485_session()
        ka_in = assemble_knowledge_aggregation_input(
            invention_scope_id=sess.session_id,
            target_element_id="E01",
            invention_analysis=sess.invention_analysis,
            source_documents=sess.intake_bundle["source_documents"],
            all_approved_elements=sess.approved_elements,
            selected_historical_definitions=sess.selected_historical_definitions_by_id["E01"],
            excluded_patent_ids=[201],
        )
        bad_first = ElementKnowledgeLLMOutput(
            target_element_id="E01",
            target_element_name="Kelepçe tutucu düzenek",
            source_references=[KnowledgeSourceRef(ref_id="R1", kind="historical_definition", historical_definition_id=9999)],
        )
        good_second = _valid_output_for("E01", "Kelepçe tutucu düzenek", 1001, "Kelepçe tutucu düzenek birden fazla hidrolik boruyu tek kelepçe ile tutar.")
        mock_llm = _QueuedMockLLM([bad_first, good_second])
        pkt = run_knowledge_aggregation(ka_in, mock_llm, config=KnowledgeAggregationConfig(provider="mock", model="m1", max_structured_repair_retries=2))
        self.assertTrue(pkt.validation_report.is_valid)
        self.assertEqual(pkt.execution_metadata["attempts"], 2)
        self.assertEqual(pkt.readiness_state, "human_review_pending")

        # Incompatible model raises clearly without silent fallback
        incompat = _QueuedMockLLM([], supports_structured_output=False)
        with self.assertRaises(StructuredOutputIncompatibleError):
            check_structured_output_compatibility(incompat, provider="openrouter", model="no-schema-model")

    def test_missing_history_control_and_context_budget(self) -> None:
        sess = _p0485_session()
        ka_no_hist = assemble_knowledge_aggregation_input(
            invention_scope_id=sess.session_id,
            target_element_id="E03",
            invention_analysis=sess.invention_analysis,
            source_documents=sess.intake_bundle["source_documents"],
            all_approved_elements=sess.approved_elements,
            selected_historical_definitions=[],
            excluded_patent_ids=[201],
        )
        # Blocked by default when no historical defs
        with self.assertRaises(ValueError):
            run_knowledge_aggregation(ka_no_hist, _QueuedMockLLM([]), config=KnowledgeAggregationConfig(provider="mock", model="m"))

        # Allowed when invention_only_control explicitly enabled
        out_inv = ElementKnowledgeLLMOutput(
            target_element_id="E03",
            target_element_name="Alt kelepçe tutucu",
            source_references=[KnowledgeSourceRef(ref_id="R1", kind="invention_document", document_id="P0485-BBF", quote="Üst kelepçe tutucu ve alt kelepçe tutucu birbirine bağlanır.")],
            invention_facts=[InventionFact(fact_id="F1", statement="Alt kelepçe tutucu vardır.", evidence_ref_ids=["R1"])],
        )
        pkt = run_knowledge_aggregation(
            ka_no_hist,
            _QueuedMockLLM([out_inv]),
            config=KnowledgeAggregationConfig(provider="mock", model="m", allow_invention_only_control=True),
        )
        self.assertEqual(pkt.aggregation_strategy, "invention_only_control")
        self.assertTrue(pkt.validation_report.is_valid)

        # Max historical ref omission tracking
        ka_e1 = assemble_knowledge_aggregation_input(
            invention_scope_id=sess.session_id,
            target_element_id="E01",
            invention_analysis=sess.invention_analysis,
            source_documents=sess.intake_bundle["source_documents"],
            all_approved_elements=sess.approved_elements,
            selected_historical_definitions=sess.selected_historical_definitions_by_id["E01"],
            excluded_patent_ids=[201],
        )
        prep = prepare_knowledge_aggregation_context(ka_e1, max_historical_references=1, max_input_tokens=24000)
        self.assertEqual(len(prep.included_definitions), 1)
        self.assertEqual(len(prep.omitted_definitions), 1)
        self.assertEqual(prep.omitted_definitions[0]["historical_definition_id"], 1002)

        # Budget exceeded on mandatory evidence raises explicitly (never silently truncates!)
        with self.assertRaises(ContextBudgetExceededError):
            prepare_knowledge_aggregation_context(ka_e1, max_input_tokens=50)

    def test_partial_failure_resume_prompt_invalidation_and_human_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sess = _p0485_session()
            cache = WorkbenchCacheStore(tmp)
            mock_llm = _QueuedMockLLM(
                [
                    _valid_output_for("E01", "Kelepçe tutucu düzenek", 1001, "Kelepçe tutucu düzenek birden fazla hidrolik boruyu tek kelepçe ile tutar."),
                    RuntimeError("boom E02"),
                    RuntimeError("boom E02 retry 1"),
                    RuntimeError("boom E02 retry 2"),
                    _valid_output_for("E03", "Alt kelepçe tutucu", 3001, "Üst kelepçe tutucu ve alt kelepçe tutucu birbirine bağlanır."),
                ]
            )
            cfg_v1 = KnowledgeAggregationConfig(provider="mock", model="m1", prompt_version="v1")
            res = run_knowledge_aggregation_stage(
                sess,
                target_ids=["E01", "E02", "E03"],
                config=cfg_v1,
                cache=cache,
                recorder=ExecutionTraceRecorder(),
                llm=mock_llm,
                runs_dir=Path(tmp) / "runs",
                state_dir=Path(tmp) / "state",
            )
            self.assertEqual(res["summary_counts"]["completed"], 2)
            self.assertEqual(res["summary_counts"]["failed"], 1)
            self.assertEqual(res["packets_by_id"]["E02"]["readiness_state"], "execution_failed")
            sess.merge_knowledge_packets(res["packets_by_id"])

            # Separate human review annotation preserves original packet untouched
            pkt_before = dict(sess.knowledge_packets_by_id["E01"])
            ann = add_knowledge_review_annotation(
                sess,
                target_element_id="E01",
                packet_run_id=pkt_before["packet_run_id"],
                decision="approved",
                issue_flags=[],
                notes="Terminoloji uygun.",
                reviewer_role="domain_expert",
                state_dir=Path(tmp) / "state",
            )
            self.assertEqual(sess.compute_per_element_ka_status()["E01"]["readiness_state"], "human_reviewed")
            self.assertEqual(sess.knowledge_packets_by_id["E01"]["readiness_state"], "human_review_pending")
            self.assertEqual(len(load_knowledge_review_annotations(sess.session_id, state_dir=Path(tmp) / "state")["E01"]), 1)
            self.assertEqual(ann["reviewer_role"], "domain_expert")

            # Custom prompt version does NOT overwrite frozen v1 and produces distinct SHA
            sha_v1 = compute_knowledge_prompt_sha256("v1")
            sha_custom = compute_knowledge_prompt_sha256("exp_v2", custom_prompts={"exp_v2": "Deneysel sistem promptu."})
            self.assertNotEqual(sha_v1, sha_custom)
            self.assertIn("Bilgi Toplama", load_knowledge_aggregation_prompt("v1").system_prompt)
            with self.assertRaises(ValueError):
                KnowledgeAggregationConfig(prompt_version="v1", custom_prompt_text="overwrite attempt").resolved_custom_prompts()

    def test_langgraph_subgraph_and_experiment_lab(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sess = _p0485_session()
            ka_in = assemble_knowledge_aggregation_input(
                invention_scope_id=sess.session_id,
                target_element_id="E01",
                invention_analysis=sess.invention_analysis,
                source_documents=sess.intake_bundle["source_documents"],
                all_approved_elements=sess.approved_elements,
                selected_historical_definitions=sess.selected_historical_definitions_by_id["E01"],
                excluded_patent_ids=[201],
            )
            events: list[dict[str, Any]] = []
            graph = build_knowledge_aggregation_graph(
                _QueuedMockLLM([_valid_output_for("E01", "Kelepçe tutucu düzenek", 1001, "Kelepçe tutucu düzenek birden fazla hidrolik boruyu tek kelepçe ile tutar.")]),
                config=KnowledgeAggregationConfig(provider="mock", model="m1"),
                checkpointer=InMemorySaver(),
                on_agent_event=events.append,
            )
            state_out = graph.invoke(
                {"ka_input": ka_in.model_dump()},
                config={"configurable": {"thread_id": "t-ka-1"}},
            )
            self.assertTrue(state_out["is_valid"])
            self.assertEqual([e["status"] for e in events], ["started", "completed"])

            # Experiment Lab runner requires explicit authorized_remote=True
            exp_cfg = KnowledgeAggregationExperimentConfig(
                run_name="exp_p0485_test",
                case_id="P0485",
                target_element_ids=("E01",),
                provider="mock",
                model="m1",
                reference_policy="manual_selected",
            )
            with self.assertRaises(PermissionError):
                run_knowledge_aggregation_experiment(
                    exp_cfg,
                    invention_scope_id=sess.session_id,
                    invention_analysis=sess.invention_analysis,
                    source_documents=sess.intake_bundle["source_documents"],
                    all_approved_elements=sess.approved_elements,
                    retrieval_records_by_id={},
                    manual_selections_by_id=sess.selected_historical_definitions_by_id,
                    excluded_patent_ids=[201],
                    llm=_QueuedMockLLM([]),
                    authorized_remote=False,
                    experiments_root=tmp,
                )

            summary = run_knowledge_aggregation_experiment(
                exp_cfg,
                invention_scope_id=sess.session_id,
                invention_analysis=sess.invention_analysis,
                source_documents=sess.intake_bundle["source_documents"],
                all_approved_elements=sess.approved_elements,
                retrieval_records_by_id={},
                manual_selections_by_id=sess.selected_historical_definitions_by_id,
                excluded_patent_ids=[201],
                llm=_QueuedMockLLM([_valid_output_for("E01", "Kelepçe tutucu düzenek", 1001, "Kelepçe tutucu düzenek birden fazla hidrolik boruyu tek kelepçe ile tutar.")]),
                authorized_remote=True,
                experiments_root=tmp,
            )
            em = summary["engineering_metrics"]
            self.assertEqual(em["execution_success_rate"], 1.0)
            self.assertEqual(em["schema_validation_rate"], 1.0)
            self.assertEqual(em["valid_evidence_ref_rate"], 1.0)
            self.assertEqual(em["verbatim_quote_verification_rate"], 1.0)
            self.assertIn("NOT technical correctness", em["disclaimer"])
            self.assertNotIn("precision", em)
            self.assertNotIn("recall", em)
            self.assertNotIn("f1", em)

            # Verify Stages 10, 11, and 13 enabled while 12 stays planned/disabled
            stage_map = {s["id"]: s["implemented"] for s in WORKFLOW_STAGES}
            self.assertTrue(stage_map[10])
            self.assertTrue(stage_map[11])
            self.assertFalse(stage_map[12])
            self.assertTrue(stage_map[13])

            # Policy derivation for top_3
            derived = select_historical_definitions_for_policy(
                "E01",
                "Kelepçe tutucu düzenek",
                invention_scope_id=sess.session_id,
                policy="top_3",
                retrieval_record={
                    "retrieval_run_id": "eret-1",
                    "final_ranking": [
                        {
                            "final_rank": 1,
                            "historical_element_id": 101,
                            "historical_element_name": "kelepçe",
                            "historical_patent_id": 10,
                            "historical_patent_code": "P0010",
                            "definitions": [
                                {"definition_id": 1, "definition": "d1"},
                                {"definition_id": 2, "definition": "d2"},
                                {"definition_id": 3, "definition": "d3"},
                                {"definition_id": 4, "definition": "d4"},
                            ],
                        }
                    ],
                },
            )
            self.assertEqual([d.historical_definition_id for d in derived], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
