"""Tests for execution tracing, prompt inspection, HITL preservation & session staleness."""

from __future__ import annotations

import tempfile
import unittest

from apps.developer_workbench.components.agent_notifications import format_agent_notification
from apps.developer_workbench.components.expert_comparison_panel import (
    build_side_by_side_comparison_data,
    collect_approved_elements_from_rows,
)
from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.extraction_service import (
    apply_hitl_approval,
    run_invention_analysis_stage,
    run_unsur_extraction_stage,
)
from apps.developer_workbench.services.trace_recorder import ExecutionTraceRecorder, sanitize_mapping
from apps.developer_workbench.state.session_state import WORKFLOW_STAGES, WorkbenchSession, hash_signature
from packages.graphs.unsur_workflow import (
    INVENTION_ANALYSIS_AGENT_NAME,
    UNSUR_SUGGESTIONS_AGENT_NAME,
)
from packages.domain.unsur import (
    ExtractedElement,
    InventionAnalysisResult,
    SourceDocument,
    SourceEvidence,
    UnsurExtractionResult,
)


class _FakeLLM:
    def __init__(self) -> None:
        self.calls = 0
        self.call_records = []

    def with_structured_output(self, schema):
        parent = self

        class _R:
            def invoke(self, messages):
                parent.calls += 1
                if schema is InventionAnalysisResult:
                    return InventionAnalysisResult(
                        invention_summary="Özet",
                        technical_problem="Problem",
                        technical_solution="Çözüm",
                    )
                return UnsurExtractionResult(
                    elements=[
                        ExtractedElement(
                            element_id="E1",
                            canonical_name="Flanş",
                            element_type="component",
                            evidence=[
                                SourceEvidence(
                                    document_id="D1",
                                    document_type="bbf",
                                    source_location="p1",
                                    evidence_modality="text",
                                    quote="flanş içerir",
                                )
                            ],
                        )
                    ]
                )

        return _R()


class TestTracingAndExtraction(unittest.TestCase):
    def test_sanitize_mapping_redacts_secrets(self) -> None:
        cleaned = sanitize_mapping({"model": "gpt-6.1-terra", "api_key": "sk-123", "nested": {"password": "pw"}})
        self.assertEqual(cleaned["api_key"], "[REDACTED]")
        self.assertEqual(cleaned["nested"]["password"], "[REDACTED]")
        self.assertEqual(cleaned["model"], "gpt-6.1-terra")

    def test_tracing_wrapper_captures_prompt_and_caches_second_run(self) -> None:
        doc = SourceDocument(document_id="D1", document_type="bbf", text="Sistem bir flanş içerir.")
        llm = _FakeLLM()
        rec = ExecutionTraceRecorder()
        with tempfile.TemporaryDirectory() as tmp:
            cache = WorkbenchCacheStore(tmp)
            out1 = run_unsur_extraction_stage(
                [doc],
                cache=cache,
                recorder=rec,
                llm=llm,
                model="mock-llm",
                prompt_version="v2",
                use_full_langgraph=True,
            )
            self.assertEqual(llm.calls, 2)  # analysis + extraction
            self.assertTrue(any(e.prompt_messages for e in rec.events))
            self.assertTrue(any(e.langgraph_node == "suggest_elements" for e in rec.events))
            self.assertTrue(any(e.file_path and e.line_number for e in rec.events))

            # Second identical run hits cache with 0 new LLM calls
            out2 = run_unsur_extraction_stage(
                [doc],
                cache=cache,
                recorder=rec,
                llm=llm,
                model="mock-llm",
                prompt_version="v2",
                use_full_langgraph=True,
            )
            self.assertEqual(llm.calls, 2)
            self.assertTrue(out2["metadata"]["cache_hit"])
            self.assertEqual(len(out1["extraction"]["elements"]), 1)

    def test_hitl_preserves_original_ai_and_detects_staleness(self) -> None:
        orig = [
            {
                "element_id": "E1",
                "canonical_name": "Flanş",
                "element_type": "component",
                "evidence": [{"document_id": "D1", "document_type": "bbf", "source_location": "p1", "evidence_modality": "text", "quote": "flanş"}],
            }
        ]
        edited = [{**orig[0], "canonical_name": "Bağlantı flanşı"}]
        res = apply_hitl_approval(action="approve", original_elements=orig, edited_elements=edited, feedback="Renamed")
        self.assertEqual(res["review_status"], "approved")
        self.assertEqual(res["approved_names"], ["Bağlantı flanşı"])
        self.assertEqual(orig[0]["canonical_name"], "Flanş")  # untouched!

        sess = WorkbenchSession()
        sess.approved_elements = edited
        sess.patent_retrieval_result = {"final_ranking": [{"patent_id": 10}]}
        sess.patent_retrieval_signature = hash_signature(["Bağlantı flanşı"])
        self.assertFalse(sess.mark_stale_flags().get(6, False))
        sess.approved_elements = [{**orig[0], "canonical_name": "Yeni ad"}]
        self.assertTrue(sess.mark_stale_flags().get(6, False))

    def test_agent_events_emitted_on_execution_and_skipped_on_cache_hit(self) -> None:
        doc = SourceDocument(document_id="D1", document_type="bbf", text="Sistem bir flanş içerir.")
        llm = _FakeLLM()
        rec = ExecutionTraceRecorder()
        events: list[dict] = []

        with tempfile.TemporaryDirectory() as tmp:
            cache = WorkbenchCacheStore(tmp)

            # Stage 2 direct invocation
            run_invention_analysis_stage(
                [doc],
                cache=cache,
                recorder=rec,
                llm=llm,
                model="mock-llm",
                on_agent_event=events.append,
            )
            self.assertEqual(
                [(e["status"], e["agent_name"]) for e in events],
                [
                    ("started", INVENTION_ANALYSIS_AGENT_NAME),
                    ("completed", INVENTION_ANALYSIS_AGENT_NAME),
                ],
            )
            events.clear()

            # Stage 2 cache hit emits no agent events
            run_invention_analysis_stage(
                [doc],
                cache=cache,
                recorder=rec,
                llm=llm,
                model="mock-llm",
                on_agent_event=events.append,
            )
            self.assertEqual(events, [])

            # Stage 3 direct (non-graph) invocation
            run_unsur_extraction_stage(
                [doc],
                cache=cache,
                recorder=rec,
                llm=llm,
                model="mock-llm",
                use_full_langgraph=False,
                on_agent_event=events.append,
            )
            self.assertEqual(
                [(e["status"], e["agent_name"]) for e in events],
                [
                    ("started", UNSUR_SUGGESTIONS_AGENT_NAME),
                    ("completed", UNSUR_SUGGESTIONS_AGENT_NAME),
                ],
            )
            events.clear()

            # Stage 3 full LangGraph invocation
            run_unsur_extraction_stage(
                [doc],
                cache=cache,
                recorder=rec,
                llm=llm,
                model="mock-llm",
                use_full_langgraph=True,
                on_agent_event=events.append,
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
            events.clear()

            # Stage 3 full LangGraph cache hit emits no agent events
            run_unsur_extraction_stage(
                [doc],
                cache=cache,
                recorder=rec,
                llm=llm,
                model="mock-llm",
                use_full_langgraph=True,
                on_agent_event=events.append,
            )
            self.assertEqual(events, [])

    def test_format_agent_notification_messages(self) -> None:
        self.assertEqual(
            format_agent_notification({"status": "started", "agent_name": "Invention Analysis Agent"}),
            ("Agent started: Invention Analysis Agent", "🤖"),
        )
        self.assertEqual(
            format_agent_notification({"status": "completed", "agent_name": "Unsur Suggestions Agent"}),
            ("Agent completed: Unsur Suggestions Agent", "✅"),
        )
        self.assertEqual(
            format_agent_notification({"status": "failed", "agent_name": "Unsur Suggestions Agent"}),
            ("Agent failed: Unsur Suggestions Agent", "❌"),
        )

    def test_build_side_by_side_comparison_data_maps_all_statuses(self) -> None:
        ai_elements = [
            {"element_id": "E1", "canonical_name": "Flanş", "element_type": "component"},
            {"element_id": "E2", "canonical_name": "Ana muhafaza", "element_type": "component"},
            {"element_id": "E3", "canonical_name": "Ek vida", "element_type": "component"},
        ]
        expert_reference = {
            "elements": [
                {"reference_number": "1", "name": "Flanş"},
                {"reference_number": "2", "name": "Ana mahfaza"},
                {"reference_number": "3", "name": "Conta"},
            ]
        }
        comparison = {
            "rows": [
                {
                    "expert_ref_number": "1",
                    "expert_name": "Flanş",
                    "ai_element_id": "E1",
                    "ai_name": "Flanş",
                    "match_status": "EXACT_MATCH",
                    "evidence_status": "VERIFIED_QUOTE",
                    "notes": "",
                },
                {
                    "expert_ref_number": "2",
                    "expert_name": "Ana mahfaza",
                    "ai_element_id": "E2",
                    "ai_name": "Ana muhafaza",
                    "match_status": "SEMANTIC_MATCH_CANDIDATE",
                    "evidence_status": "VERIFIED_QUOTE",
                    "notes": "spelling variant",
                },
                {
                    "expert_ref_number": "3",
                    "expert_name": "Conta",
                    "ai_element_id": None,
                    "ai_name": None,
                    "match_status": "MISSING_FROM_AI",
                    "evidence_status": "MISSING_EVIDENCE",
                    "notes": "",
                },
                {
                    "expert_ref_number": None,
                    "expert_name": None,
                    "ai_element_id": "E3",
                    "ai_name": "Ek vida",
                    "match_status": "ADDITIONAL_AI_ELEMENT",
                    "evidence_status": "VERIFIED_QUOTE",
                    "notes": "",
                },
            ]
        }

        data = build_side_by_side_comparison_data(
            ai_elements,
            comparison,
            expert_reference=expert_reference,
        )
        self.assertEqual(len(data["ai_rows"]), 3)
        self.assertEqual(len(data["expert_rows"]), 3)
        self.assertEqual(len(data["aligned_rows"]), 4)
        self.assertEqual(
            data["counts"],
            {"exact": 1, "semantic_or_granularity": 1, "missing": 1, "additional": 1},
        )
        self.assertEqual(
            [r["RawStatus"] for r in data["aligned_rows"]],
            [
                "EXACT_MATCH",
                "SEMANTIC_MATCH_CANDIDATE",
                "MISSING_FROM_AI",
                "ADDITIONAL_AI_ELEMENT",
            ],
        )
        ai_by_id = {r["ID"]: r for r in data["ai_rows"]}
        self.assertEqual(ai_by_id["E1"]["Status"], "✅ Exact")
        self.assertEqual(ai_by_id["E1"]["Matched Expert"], "Flanş")
        self.assertEqual(ai_by_id["E2"]["Status"], "🟡 Semantic Cand.")
        self.assertEqual(ai_by_id["E3"]["Status"], "➕ Additional")

        exp_by_ref = {r["Ref"]: r for r in data["expert_rows"]}
        self.assertEqual(exp_by_ref["1"]["Status"], "✅ Exact")
        self.assertEqual(exp_by_ref["2"]["Status"], "🟡 Semantic Cand.")
        self.assertEqual(exp_by_ref["3"]["Status"], "❌ Missing")
        self.assertTrue(ai_by_id["E1"]["Approve"])
        self.assertTrue(ai_by_id["E3"]["Approve"])
        aligned_by_status = {r["RawStatus"]: r for r in data["aligned_rows"]}
        self.assertTrue(aligned_by_status["EXACT_MATCH"]["Approve"])
        self.assertFalse(aligned_by_status["MISSING_FROM_AI"]["Approve"])

        # Respect explicit selected_element_ids
        data_sel = build_side_by_side_comparison_data(
            ai_elements,
            comparison,
            expert_reference=expert_reference,
            selected_element_ids={"E2"},
        )
        sel_ai_by_id = {r["ID"]: r for r in data_sel["ai_rows"]}
        self.assertFalse(sel_ai_by_id["E1"]["Approve"])
        self.assertTrue(sel_ai_by_id["E2"]["Approve"])
        self.assertFalse(sel_ai_by_id["E3"]["Approve"])

    def test_stages_4_and_5_removed_from_workflow(self) -> None:
        keys = [s["key"] for s in WORKFLOW_STAGES]
        self.assertNotIn("expert_comparison", keys)
        self.assertNotIn("hitl_review", keys)
        self.assertIn("unsur_extraction", keys)

    def test_collect_approved_elements_from_all_table_modes(self) -> None:
        ev = [{"document_id": "D1", "document_type": "bbf", "source_location": "p1", "evidence_modality": "text", "quote": "q"}]
        orig = [
            {"element_id": "E1", "canonical_name": "Flanş", "element_type": "component", "parent_element_id": None, "technical_role": "r1", "evidence": ev},
            {"element_id": "E2", "canonical_name": "Conta", "element_type": "component", "parent_element_id": "E1", "technical_role": "r2", "evidence": ev},
        ]

        # Standard mode: uncheck E1 -> parent_element_id on E2 cleaned up
        std_out = collect_approved_elements_from_rows(
            mode="standard",
            edited_rows=[
                {"Approve": False, "Order": 1, "element_id": "E1", "canonical_name": "Flanş", "element_type": "component", "parent_element_id": "", "technical_role": "r1"},
                {"Approve": True, "Order": 2, "element_id": "E2", "canonical_name": "Sızdırmazlık Contası", "element_type": "component", "parent_element_id": "E1", "technical_role": "r2"},
            ],
            original_elements=orig,
        )
        self.assertEqual([e["canonical_name"] for e in std_out], ["Sızdırmazlık Contası"])
        self.assertIsNone(std_out[0]["parent_element_id"])
        self.assertEqual(std_out[0]["evidence"], ev)
        self.assertEqual(apply_hitl_approval(action="approve", original_elements=orig, edited_elements=std_out)["review_status"], "approved")

        # Side-by-side mode
        sbs_out = collect_approved_elements_from_rows(
            mode="side_by_side",
            edited_rows=[
                {"Approve": True, "ID": "E1", "AI Extracted Unsur": "Flanş", "Type": "component"},
                {"Approve": False, "ID": "E2", "AI Extracted Unsur": "Conta", "Type": "component"},
            ],
            original_elements=orig,
        )
        self.assertEqual([e["element_id"] for e in sbs_out], ["E1"])

        # Aligned diff (unfiltered) with checked MISSING_FROM_AI row
        al_out = collect_approved_elements_from_rows(
            mode="aligned_diff",
            edited_rows=[
                {"Approve": True, "AI ID": "E1", "AI Extracted Unsur": "Flanş", "Exp Ref": "1", "Expert Ground Truth": "Flanş"},
                {"Approve": True, "AI ID": "—", "AI Extracted Unsur": "—", "Exp Ref": "9", "Expert Ground Truth": "Mil"},
            ],
            original_elements=orig,
            status_filter="All",
        )
        self.assertEqual([e["canonical_name"] for e in al_out], ["Flanş", "Mil"])
        self.assertEqual(al_out[1]["element_id"], "EXP-9")

        # Aligned diff (filtered): keeps hidden E2, unchecks visible E1
        al_filt = collect_approved_elements_from_rows(
            mode="aligned_diff",
            edited_rows=[
                {"Approve": False, "AI ID": "E1", "AI Extracted Unsur": "Flanş", "Exp Ref": "1", "Expert Ground Truth": "Flanş"},
            ],
            original_elements=orig,
            previously_approved=orig,
            status_filter="Exact Match",
        )
        self.assertEqual([e["element_id"] for e in al_filt], ["E2"])


if __name__ == "__main__":
    unittest.main()
