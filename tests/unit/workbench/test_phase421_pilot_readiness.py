"""Phase 4.2.1 Knowledge Aggregation pilot readiness, rubric & offline replay tests."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from typing import Any

from openai.lib._pydantic import to_strict_json_schema

from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.knowledge_aggregation_service import (
    KNOWLEDGE_CACHE_STAGE,
    build_ka_cache_payload,
    run_knowledge_aggregation_stage,
)
from apps.developer_workbench.services.session_store import (
    load_session_knowledge_packets,
    save_target_knowledge_packet,
)
from apps.developer_workbench.services.trace_recorder import ExecutionTraceRecorder
from apps.developer_workbench.state.session_state import WorkbenchSession
from packages.agents.knowledge_aggregation import KnowledgeAggregationConfig
from packages.domain.knowledge import (
    DefinitionWritingPattern,
    ElementKnowledgeLLMOutput,
    ElementKnowledgePacket,
    FunctionalPattern,
    HistoricalKnowledgeItem,
    InventionFact,
    KnowledgeApplicabilityAssessment,
    KnowledgeSourceRef,
    KnowledgeUncertainty,
    NonTransferableDetail,
    StructuralPattern,
    TechnicalTerminologyItem,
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
)
from packages.evaluation.knowledge_review_rubric import (
    CATEGORY_NAMES,
    CSV_COLUMNS,
    RUBRIC_DIMENSIONS,
    RUBRIC_SCHEMA_VERSION,
    build_blank_rubric_template,
    build_packet_review_sheet,
    export_review_sheet_csv,
    export_review_sheet_json,
    load_review_sheet_json,
    render_review_sheet_csv_text,
    summarize_human_review_sheet,
)
from packages.prompts.knowledge_aggregation import compute_knowledge_prompt_sha256

EXPECTED_PROMPT_V1_SHA256 = "08590cc94055870d09379d9eecc43b9a58554894fb0258dce129e485b5e8cfbe"


class _SentinelLLM:
    """Raises AssertionError if invoked — guarantees 0 LLM calls during offline replay."""

    def invoke_structured(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("LLM MUST NOT be called during offline replay or blocked-input tests!")


def _make_synthetic_session() -> WorkbenchSession:
    sess = WorkbenchSession(
        session_id="sess-p0485-p421",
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
                    "Kelepçe tutucu düzenek birden fazla hidrolik boruyu tutar. "
                    "Üst kelepçe tutucu ve alt kelepçe tutucu kenetlenir."
                ),
            ).model_dump()
        ]
    }
    sess.invention_analysis = InventionAnalysisResult(
        invention_summary="Birden fazla hidrolik boruyu tutan düzenek.",
        technical_problem="Dar alanda boru sabitleme zorluğu.",
        technical_solution="Üst ve alt kelepçe tutuculu kompakt sistem.",
        bbf_group_headings_detected=["Unsur 1"],
    ).model_dump()
    sess.approved_elements = [
        ExtractedElement(
            element_id="E01",
            canonical_name="Kelepçe tutucu düzenek",
            element_type="system",
            parent_element_id=None,
            technical_role="Birden fazla boruyu tutar.",
            evidence=[
                SourceEvidence(
                    document_id="P0485-BBF",
                    document_type="bbf",
                    source_location="C",
                    quote="Kelepçe tutucu düzenek birden fazla hidrolik boruyu tutar.",
                )
            ],
        ).model_dump(),
        ExtractedElement(
            element_id="E02",
            canonical_name="Üst kelepçe tutucu",
            element_type="component",
            parent_element_id="E01",
            technical_role="Üst tutma parçası.",
            evidence=[
                SourceEvidence(
                    document_id="P0485-BBF",
                    document_type="bbf",
                    source_location="D",
                    quote="Üst kelepçe tutucu ve alt kelepçe tutucu kenetlenir.",
                )
            ],
        ).model_dump(),
        ExtractedElement(
            element_id="E03",
            canonical_name="Alt kelepçe tutucu",
            element_type="component",
            parent_element_id="E01",
            technical_role="Alt tutma parçası.",
            evidence=[
                SourceEvidence(
                    document_id="P0485-BBF",
                    document_type="bbf",
                    source_location="D",
                    quote="Üst kelepçe tutucu ve alt kelepçe tutucu kenetlenir.",
                )
            ],
        ).model_dump(),
    ]
    return sess


def _attach_isolated_selections(sess: WorkbenchSession) -> None:
    specs = [
        ("E01", "Kelepçe tutucu düzenek", 9101, 501, "kelepçe düzeneği", 11, "P0011", "Boru tutma kelepçe düzeneği."),
        ("E02", "Üst kelepçe tutucu", 9202, 502, "üst tutucu", 22, "P0022", "Üst tarafta yer alan 4 mm çelik tutucu."),
        ("E03", "Alt kelepçe tutucu", 9303, 503, "alt tutucu", 33, "P0033", "Alt tarafta konumlanan kanca tırnaklı tutucu."),
    ]
    for tid, tname, hdid, heid, hname, hpid, hpcode, text in specs:
        sess.set_target_selections(
            tid,
            [
                SelectedHistoricalDefinitionRecord(
                    invention_scope_id=sess.session_id,
                    target_element_id=tid,
                    target_element_name=tname,
                    historical_definition_id=hdid,
                    historical_element_id=heid,
                    historical_element_name=hname,
                    historical_patent_id=hpid,
                    historical_patent_code=hpcode,
                    definition_text=text,
                    historical_patent_all_elements=["boru", hname],
                    retrieval_run_id=f"eret-{tid}",
                    selection_method="manual",
                ).model_dump()
            ],
        )


def _make_valid_packet_for_target(
    sess: WorkbenchSession,
    tid: str,
    tname: str,
    hdid: int,
    hpcode: str,
    hquote: str,
) -> ElementKnowledgePacket:
    ka_input = assemble_knowledge_aggregation_input(
        invention_scope_id=sess.session_id,
        target_element_id=tid,
        invention_analysis=sess.invention_analysis or {},
        source_documents=(sess.intake_bundle or {})["source_documents"],
        all_approved_elements=sess.approved_elements,
        selected_historical_definitions=sess.selected_historical_definitions_by_id[tid],
        excluded_patent_ids=[201],
        source_patent_code="P0485",
    )
    inv_quote = (
        "Kelepçe tutucu düzenek birden fazla hidrolik boruyu tutar."
        if tid == "E01"
        else "Üst kelepçe tutucu ve alt kelepçe tutucu kenetlenir."
    )
    llm_out = ElementKnowledgeLLMOutput(
        target_element_id=tid,
        target_element_name=tname,
        source_references=[
            KnowledgeSourceRef(
                ref_id="REF-INV-1",
                kind="invention_document",
                document_id="P0485-BBF",
                source_location="BBF",
                quote=inv_quote,
            ),
            KnowledgeSourceRef(
                ref_id="REF-HIST-1",
                kind="historical_definition",
                historical_definition_id=hdid,
                historical_patent_code=hpcode,
                quote=hquote,
            ),
        ],
        invention_facts=[
            InventionFact(
                fact_id="FACT-1",
                statement=f"{tname} buluş belgelerinde yer almaktadır.",
                evidence_ref_ids=["REF-INV-1"],
                model_assessment="high",
            )
        ],
        historical_technical_knowledge=[
            HistoricalKnowledgeItem(
                item_id="HK-1",
                statement=f"{hpcode} içinde ilgili tutucu tanımı bulunmaktadır.",
                epistemic_status="isolated_historical_observation",
                supporting_definition_ids=[hdid],
                evidence_ref_ids=["REF-HIST-1"],
            )
        ],
        technical_terminology=[
            TechnicalTerminologyItem(
                preferred_term=tname.lower(),
                alternative_terms=["tutucu"],
                term_category="component_noun",
                note="Türkçe patent terminolojisi örneği.",
                evidence_ref_ids=["REF-INV-1"],
            )
        ],
        functional_patterns=[
            FunctionalPattern(
                pattern_id="FP-1",
                function_description="Boru tutma işlevi.",
                confirmation_status="confirmed_in_new_invention",
                evidence_ref_ids=["REF-INV-1"],
            )
        ],
        structural_patterns=[
            StructuralPattern(
                pattern_id="SP-1",
                structural_description="Diğer parçayla kenetlenme ilişkisi.",
                pattern_type="connection",
                confirmation_status="historically_observed_possible",
                evidence_ref_ids=["REF-HIST-1"],
            )
        ],
        definition_writing_patterns=[
            DefinitionWritingPattern(
                pattern_id="WP-1",
                pattern_aspect="functional_framing",
                observation="Önce işlev sonra konum belirtme kalıbı.",
                supporting_definition_ids=[hdid],
            )
        ],
        applicability_assessments=[
            KnowledgeApplicabilityAssessment(
                historical_item_id="HK-1",
                applicability_status="potentially_applicable_unconfirmed",
                rationale="Ek doğrulama gerekir.",
                evidence_ref_ids=["REF-HIST-1"],
                model_assessment="medium",
            )
        ],
        non_transferable_details=[
            NonTransferableDetail(
                detail_id="NT-1",
                detail_description="Spesifik malzeme veya ölçü.",
                detail_type="dimension",
                reason_not_transferable="Buluş belgelerinde doğrulanmamıştır.",
                historical_definition_ids=[hdid],
            )
        ],
        uncertainties=[
            KnowledgeUncertainty(
                uncertainty_id="UNC-1",
                description="İmalat malzemesi belirtilmemiştir.",
                uncertainty_type="missing_evidence",
                needs_human_confirmation=True,
                related_ref_ids=["REF-INV-1"],
            )
        ],
    )
    cleaned_out, report = validate_knowledge_packet_output(llm_out, ka_input)
    return ElementKnowledgePacket(
        packet_run_id=f"ka-replay-{tid}",
        invention_scope_id=sess.session_id,
        target_element_id=tid,
        target_element_name=tname,
        execution_status="completed",
        readiness_state="generated_and_validated" if report.is_valid else "validation_failed",
        validation_report=report,
        execution_metadata={"provider": "openrouter", "model": "synthetic-replay", "prompt_version": "v1"},
        **cleaned_out.model_dump(exclude={"target_element_id", "target_element_name"}),
    )


class TestPhase421PilotReadiness(unittest.TestCase):
    def test_prompt_v1_frozen_hash_and_strict_schema(self) -> None:
        self.assertEqual(compute_knowledge_prompt_sha256("v1"), EXPECTED_PROMPT_V1_SHA256)
        schema = to_strict_json_schema(ElementKnowledgeLLMOutput)
        expected_props = {
            "target_element_id",
            "target_element_name",
            "source_references",
            "invention_facts",
            "historical_technical_knowledge",
            "technical_terminology",
            "functional_patterns",
            "structural_patterns",
            "definition_writing_patterns",
            "applicability_assessments",
            "non_transferable_details",
            "uncertainties",
        }
        self.assertEqual(set(schema.get("properties", {}).keys()), expected_props)

    def test_real_p0485_phase2_artifacts_block_cleanly_without_selections(self) -> None:
        base = Path("evaluations/unsur_extraction/phase_2_6/dev_multimodal_v2_search_report/P0485")
        if not (base / "ai_elements.json").is_file():
            self.skipTest("Local gitignored Phase 2.6 P0485 artifact not present.")

        els = json.loads((base / "ai_elements.json").read_text(encoding="utf-8"))["elements"]
        ana = json.loads((base / "invention_analysis.json").read_text(encoding="utf-8"))
        ids = [e["element_id"] for e in els]
        self.assertIn("E01", ids)
        self.assertIn("E02", ids)
        self.assertIn("E03", ids)

        sess = WorkbenchSession(
            session_id="sess-p0485-blocked",
            entry_mode="completed_case",
            source_patent_code="P0485",
            intake_bundle={
                "source_documents": [
                    {
                        "document_id": "P0485-BBF",
                        "document_type": "bbf",
                        "title": "BBF",
                        "text": "Placeholder non-confidential test text for blocking check.",
                    }
                ]
            },
            invention_analysis=ana,
            approved_elements=els,
            leakage_resolution={"excluded_db_patent_ids": [201]},
        )
        with tempfile.TemporaryDirectory() as td:
            res = run_knowledge_aggregation_stage(
                sess,
                target_ids=["E01", "E02", "E03"],
                config=KnowledgeAggregationConfig(provider="openrouter", model="synthetic", prompt_version="v1"),
                cache=WorkbenchCacheStore(root_dir=Path(td) / "cache"),
                recorder=ExecutionTraceRecorder(),
                llm=_SentinelLLM(),
                runs_dir=Path(td) / "runs",
                state_dir=Path(td) / "state",
            )
        self.assertEqual(res["summary_counts"]["completed"], 0)
        self.assertEqual(res["summary_counts"]["failed"], 3)
        for tid in ("E01", "E02", "E03"):
            pkt = res["packets_by_id"][tid]
            self.assertEqual(pkt["readiness_state"], "missing_input")
            self.assertIn("Stage 9", pkt["error_message"])

    def test_offline_replay_three_targets_zero_llm_calls_and_isolation(self) -> None:
        sess = _make_synthetic_session()
        _attach_isolated_selections(sess)
        cfg = KnowledgeAggregationConfig(provider="openrouter", model="synthetic-replay", prompt_version="v1")
        prompt_sha = compute_knowledge_prompt_sha256("v1")

        targets = [
            ("E01", "Kelepçe tutucu düzenek", 9101, "P0011", "Boru tutma kelepçe düzeneği."),
            ("E02", "Üst kelepçe tutucu", 9202, "P0022", "Üst tarafta yer alan 4 mm çelik tutucu."),
            ("E03", "Alt kelepçe tutucu", 9303, "P0033", "Alt tarafta konumlanan kanca tırnaklı tutucu."),
        ]

        with tempfile.TemporaryDirectory() as td:
            cache = WorkbenchCacheStore(root_dir=Path(td) / "cache")
            state_dir = Path(td) / "state"
            for tid, tname, hdid, hpcode, hquote in targets:
                pkt = _make_valid_packet_for_target(sess, tid, tname, hdid, hpcode, hquote)
                self.assertTrue(pkt.validation_report and pkt.validation_report.is_valid)
                ka_input = assemble_knowledge_aggregation_input(
                    invention_scope_id=sess.session_id,
                    target_element_id=tid,
                    invention_analysis=sess.invention_analysis or {},
                    source_documents=(sess.intake_bundle or {})["source_documents"],
                    all_approved_elements=sess.approved_elements,
                    selected_historical_definitions=sess.selected_historical_definitions_by_id[tid],
                    excluded_patent_ids=[201],
                    source_patent_code="P0485",
                )
                payload = build_ka_cache_payload(ka_input, cfg, prompt_sha256=prompt_sha)
                cache.save_stage(KNOWLEDGE_CACHE_STAGE, payload, pkt.model_dump())
                save_target_knowledge_packet(sess.session_id, tid, pkt.model_dump(), state_dir=state_dir)

            # Replay via orchestrator with sentinel LLM (must never be invoked!)
            out = run_knowledge_aggregation_stage(
                sess,
                target_ids=["E01", "E02", "E03"],
                config=cfg,
                cache=cache,
                recorder=ExecutionTraceRecorder(),
                llm=_SentinelLLM(),
                runs_dir=Path(td) / "runs",
                state_dir=state_dir,
            )
            self.assertEqual(out["summary_counts"]["completed"], 3)
            self.assertEqual(out["summary_counts"]["cache_hits"], 3)
            self.assertEqual(out["summary_counts"]["failed"], 0)

            disk_pkts = load_session_knowledge_packets(sess.session_id, state_dir=state_dir)
            self.assertEqual(set(disk_pkts.keys()), {"E01", "E02", "E03"})

            # Assert strict historical definition isolation across all 3 targets
            expected_hdefs = {"E01": {9101}, "E02": {9202}, "E03": {9303}}
            for tid, exp_set in expected_hdefs.items():
                got_hdefs = {
                    int(r["historical_definition_id"])
                    for r in out["packets_by_id"][tid]["source_references"]
                    if r["kind"] == "historical_definition"
                }
                self.assertEqual(got_hdefs, exp_set)

    def test_semantic_review_rubric_all_categories_and_roundtrip_exports(self) -> None:
        self.assertEqual(RUBRIC_SCHEMA_VERSION, "ka_semantic_review_rubric_v1")
        self.assertEqual(len(RUBRIC_DIMENSIONS), 8)
        self.assertEqual(len(CATEGORY_NAMES), 9)

        sess = _make_synthetic_session()
        _attach_isolated_selections(sess)
        pkt = _make_valid_packet_for_target(
            sess, "E02", "Üst kelepçe tutucu", 9202, "P0022", "Üst tarafta yer alan 4 mm çelik tutucu."
        )
        sheet = build_packet_review_sheet(pkt, case_id="P0485")
        self.assertEqual({r.category for r in sheet.rows}, set(CATEGORY_NAMES))
        self.assertTrue(all(r.human_decision == "pending" for r in sheet.rows))
        self.assertTrue(all(r.reviewer_role == "pending" for r in sheet.rows))

        summary = summarize_human_review_sheet(sheet)
        self.assertEqual(summary["reviewed_items"], 0)
        self.assertEqual(summary["pending_items"], len(sheet.rows))
        for forbidden in ("precision", "recall", "f1", "f1_score"):
            self.assertNotIn(forbidden, summary)

        # In-memory CSV text has UTF-8 BOM & Turkish characters preserved
        csv_text = render_review_sheet_csv_text(sheet)
        self.assertTrue(csv_text.startswith("\ufeff"))
        parsed_rows = list(csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff"))))
        self.assertEqual(len(parsed_rows), len(sheet.rows))
        self.assertEqual(tuple(parsed_rows[0].keys()), CSV_COLUMNS)
        self.assertIn("Üst kelepçe tutucu", parsed_rows[0]["target_element_name"])

        with tempfile.TemporaryDirectory() as td:
            csv_path = export_review_sheet_csv(sheet, Path(td) / "review.csv")
            json_path = export_review_sheet_json(sheet, Path(td) / "review.json")
            self.assertTrue(csv_path.read_bytes().startswith(b"\xef\xbb\xbf"))
            reloaded = load_review_sheet_json(json_path)
            self.assertEqual(len(reloaded.rows), len(sheet.rows))
            self.assertEqual(reloaded.target_element_id, "E02")

        # Blank template contains zero fabricated rows
        blank = build_blank_rubric_template()
        self.assertEqual(blank.rows, [])

    def test_workbench_view_stage10_facts_and_rubric_export_wiring(self) -> None:
        import apps.developer_workbench.pages.knowledge_aggregation_view as kav

        src = Path(kav.__file__).read_text(encoding="utf-8")
        self.assertIn("Stage 10 — Knowledge Aggregation", src)
        self.assertIn("invention_facts", src)
        self.assertIn("Export Review Rubric (CSV)", src)
        self.assertIn("Export Review Rubric (JSON)", src)


if __name__ == "__main__":
    unittest.main()
