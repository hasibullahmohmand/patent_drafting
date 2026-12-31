"""Automated tests for Phase 4.3 Two-Branch Tanım Generation MVP (covering all 30 test areas)."""

from __future__ import annotations

import base64
import hashlib
import tempfile
import unittest
from pathlib import Path
from typing import Any, Sequence

from langchain_core.messages import BaseMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from openai.lib._pydantic import to_strict_json_schema

from apps.developer_workbench.services.architecture_catalog import resolve_catalog_with_disk_check
from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.session_store import (
    load_reference_mappings,
    load_saved_session,
    load_session_case_specific_adaptations,
    load_session_generated_tanims,
    load_session_historical_general_defs,
    load_tanim_reviews_and_approvals,
    save_session,
)
from apps.developer_workbench.services.tanim_generation_service import (
    apply_reference_mapping_updates,
    apply_tanim_human_review,
    run_case_specific_adaptation_for_target,
    run_final_tanim_synthesis_for_target,
    run_historical_general_definition_for_target,
    run_missing_tanim_stages_for_target,
)
from apps.developer_workbench.services.trace_recorder import ExecutionTraceRecorder
from apps.developer_workbench.state.session_state import WORKFLOW_STAGES, WorkbenchSession
from packages.agents.element_definitions import (
    CaseSpecificAdaptationConfig,
    MultimodalUnsupportedError,
    TanimGenerationConfig,
    rerender_tanim_with_updated_references,
    run_case_specific_adaptation,
    run_tanim_generation,
)
from packages.agents.knowledge_aggregation import (
    HistoricalGeneralDefinitionConfig,
    run_historical_general_definition,
)
from packages.domain.knowledge import DefinitionWritingPattern, NonTransferableDetail
from packages.domain.retrieval import SelectedHistoricalDefinitionRecord
from packages.domain.tanim import (
    HISTORICAL_ONLY_STRATEGY,
    CaseCharacteristicItem,
    CaseConflictOrUncertainty,
    CaseEvidenceRef,
    CaseSpecificAdaptationLLMOutput,
    DetectedDrawingLabel,
    HistoricalDefinitionRef,
    HistoricalGeneralDefinitionLLMOutput,
    HistoricalGeneralPattern,
    HistoricalTermEntry,
    TanimGenerationInput,
    TanimGenerationLLMOutput,
    TanimReviewDecision,
    UnsurReferenceMapping,
    UnsurRelationship,
    assemble_case_specific_adaptation_input,
    assemble_historical_general_definition_input,
    audit_branch_message_isolation,
    build_initial_reference_mappings,
    extract_historical_reference_numbers,
    render_tanim_with_references,
    validate_case_specific_adaptation_output,
    validate_generated_tanim_record,
    validate_historical_general_definition_output,
    validate_human_edited_tanim,
)
from packages.domain.unsur import (
    ExtractedElement,
    InventionAnalysisResult,
    SourceDocument,
    SourceEvidence,
    SourceImage,
)
from packages.evaluation.tanim_generation_benchmark import (
    TanimExperimentConfig,
    compare_saved_tanim_runs,
    compute_tanim_engineering_metrics,
    discover_tanim_experiment_runs,
    run_tanim_generation_experiment,
)
from packages.graphs.tanim_generation_workflow import build_tanim_generation_graph
from packages.models.llms.base import LLMCallRecord
from packages.prompts import list_all_registered_prompts
from packages.prompts.case_specific_adaptation import build_case_specific_adaptation_messages
from packages.prompts.historical_general_definition import (
    build_historical_general_definition_messages,
    prepare_historical_general_definition_context,
)

# Valid 1x1 PNG bytes for real multimodal image tests
_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
_BBF_UNIQUE_MARKER = "BBF_OZEL_GIZLI_CUMLE_HIDROLIK_BAGLANTI_9876"
_HIST_UNIQUE_MARKER = "HIST_GECMIS_ORNEK_TANIM_KODU_5432"
_EXPECTED_KA_V1_SHA256 = "08590cc94055870d09379d9eecc43b9a58554894fb0258dce129e485b5e8cfbe"


class _FakeStructuredLLM:
    """Mock StructuredChatModel capturing every resolved message sequence for isolation audits."""

    def __init__(
        self,
        responses_by_schema: dict[str, list[Any]],
        *,
        supports_multimodal: bool = True,
        supports_structured_output: bool = True,
        provider: str = "mock",
        model: str = "mock-llm",
    ) -> None:
        self._responses = {k: list(v) for k, v in responses_by_schema.items()}
        self.supports_multimodal = supports_multimodal
        self.supports_structured_output = supports_structured_output
        self.captured_calls: list[tuple[str, list[BaseMessage]]] = []
        self.call_records: list[LLMCallRecord] = []
        self.config = type("Cfg", (), {"provider": provider, "model": model})()

    def with_structured_output(self, schema: type[Any]) -> Any:
        owner = self
        sname = schema.__name__

        class _Run:
            def invoke(self, messages: Sequence[BaseMessage]) -> Any:
                owner.captured_calls.append((sname, list(messages)))
                queue = owner._responses.get(sname) or []
                if not queue:
                    raise RuntimeError(f"No mocked response configured for {sname}.")
                item = queue.pop(0) if len(queue) > 1 else queue[0]
                if isinstance(item, Exception):
                    raise item
                owner.call_records.append(
                    LLMCallRecord(
                        requested_model=owner.config.model,
                        returned_model=owner.config.model,
                        schema_name=sname,
                        reasoning_effort=None,
                        input_tokens=120,
                        output_tokens=60,
                        cached_input_tokens=0,
                        reasoning_tokens=0,
                        latency_seconds=0.05,
                        retry_count=0,
                        validation_failures=0,
                        estimated_cost_usd=0.0,
                        pricing_tier="mock",
                    )
                )
                return item

        return _Run()


def _make_shaft_session(img_path: Path, *, session_id: str = "sess-shaft-43") -> WorkbenchSession:
    """Synthetic fixture mirroring the original project methodology example (Gövde, Durdurucu, Şaft)."""
    sess = WorkbenchSession(
        session_id=session_id,
        entry_mode="completed_case",
        source_patent_code="P0485",
        invention_title="Mekanik şaft düzeneği",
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
                document_id="DOC-BBF-1",
                document_type="bbf",
                title="BBF",
                text=(
                    f"Gövde ile durdurucu arasında yer alan bir şaft bulunmaktadır. "
                    f"Şaft gövde tarafından desteklenir ve durdurucu ile temas eder. "
                    f"{_BBF_UNIQUE_MARKER}"
                ),
                metadata={"file_name": "BBF_shaft.docx"},
                images=[
                    SourceImage(
                        image_id="IMG-BBF-01",
                        document_id="DOC-BBF-1",
                        source_location="Şekil 1",
                        figure_label="Şekil 1",
                        mime_type="image/png",
                        local_path=str(img_path),
                        width=1,
                        height=1,
                    )
                ],
            ).model_dump(),
            SourceDocument(
                document_id="DOC-SR-1",
                document_type="search_report",
                title="Araştırma Raporu",
                text="Önceki teknikte farklı bir flanşlı mil gösterilmiştir.",
                metadata={"file_name": "Arastirma_Raporu.docx"},
            ).model_dump(),
        ]
    }
    sess.invention_analysis = InventionAnalysisResult(
        invention_summary="Gövde ile durdurucu arasında konumlandırılmış bir şaft içeren düzenek.",
        technical_problem="Şaft eksenel hareketinin sınırlandırılması.",
        technical_solution="Gövde ve durdurucu arasında silindirik şaft düzenlemesi.",
    ).model_dump()
    sess.approved_elements = [
        ExtractedElement(
            element_id="E02",
            canonical_name="Gövde",
            element_type="component",
            technical_role="Taşıyıcı ana parça.",
            evidence=[
                SourceEvidence(
                    document_id="DOC-BBF-1",
                    document_type="bbf",
                    source_location="Sayfa 1",
                    quote="Gövde ile durdurucu arasında yer alan bir şaft bulunmaktadır.",
                )
            ],
        ).model_dump(),
        ExtractedElement(
            element_id="E03",
            canonical_name="Durdurucu",
            element_type="component",
            technical_role="Hareketi sınırlayan parça.",
            evidence=[
                SourceEvidence(
                    document_id="DOC-BBF-1",
                    document_type="bbf",
                    source_location="Sayfa 1",
                    quote="Şaft gövde tarafından desteklenir ve durdurucu ile temas eder.",
                )
            ],
        ).model_dump(),
        ExtractedElement(
            element_id="E04",
            canonical_name="Şaft",
            element_type="component",
            technical_role="Eksenel olarak uzanan döner eleman.",
            evidence=[
                SourceEvidence(
                    document_id="DOC-BBF-1",
                    document_type="bbf",
                    source_location="Sayfa 1",
                    evidence_modality="combined",
                    quote="Gövde ile durdurucu arasında yer alan bir şaft bulunmaktadır.",
                    image_id="IMG-BBF-01",
                    visual_observation="Şaft iki parça arasında silindirik formda görünmektedir.",
                )
            ],
        ).model_dump(),
    ]
    sess.set_target_selections(
        "E04",
        [
            SelectedHistoricalDefinitionRecord(
                invention_scope_id=sess.session_id,
                target_element_id="E04",
                target_element_name="Şaft",
                historical_definition_id=501,
                historical_element_id=51,
                historical_element_name="şaft",
                historical_patent_id=12,
                historical_patent_code="P0012",
                historical_patent_title="Döner mekanizma",
                definition_text=f"Boylu boyunca silindirik formda uzanan (19) tahrik şaftı. {_HIST_UNIQUE_MARKER}",
                historical_patent_all_elements=["gövde", "şaft"],
                selection_method="manual",
            ).model_dump(),
            SelectedHistoricalDefinitionRecord(
                invention_scope_id=sess.session_id,
                target_element_id="E04",
                target_element_name="Şaft",
                historical_definition_id=502,
                historical_element_id=52,
                historical_element_name="mil",
                historical_patent_id=18,
                historical_patent_code="P0018",
                historical_patent_title="Destek sistemi",
                definition_text="Eksenel yönde silindirik formda uzanan taşıyıcı mil [27].",
                historical_patent_all_elements=["yatak", "mil"],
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
                target_element_name="Gövde",
                historical_definition_id=601,
                historical_element_id=61,
                historical_element_name="gövde",
                historical_patent_id=22,
                historical_patent_code="P0022",
                definition_text="Alt bileşenleri bünyesinde taşıyan dış gövde.",
                selection_method="manual",
            ).model_dump(),
        ],
    )
    return sess


def _valid_hg_output(tid: str = "E04", tname: str = "Şaft", def_ids: tuple[int, ...] = (501, 502)) -> HistoricalGeneralDefinitionLLMOutput:
    return HistoricalGeneralDefinitionLLMOutput(
        target_element_id=tid,
        target_element_name=tname,
        evidence_sufficiency="sufficient",
        general_technical_identity="Dönme veya taşıma amacıyla eksenel olarak uzanan eleman.",
        general_functions=[
            HistoricalGeneralPattern(
                pattern_id="GF-1",
                description="Bileşenler arasında tork veya yük aktarmak.",
                epistemic_status="isolated_historical_observation",
                support_level="possible_implementation",
                supporting_definition_ids=[def_ids[0]],
            )
        ],
        general_structural_patterns=[
            HistoricalGeneralPattern(
                pattern_id="GS-1",
                description="Silindirik formda eksenel uzanma.",
                epistemic_status="multi_example_historical_pattern" if len(def_ids) >= 2 else "isolated_historical_observation",
                support_level="defining_characteristic",
                supporting_definition_ids=list(def_ids),
            )
        ],
        technical_terminology=[
            HistoricalTermEntry(
                preferred_term="şaft",
                alternative_terms=["mil"],
                note="Tarihsel kayıtlarda eş anlamlı kullanım.",
                supporting_definition_ids=list(def_ids),
            )
        ],
        patent_writing_patterns=[
            DefinitionWritingPattern(
                pattern_id="WP-1",
                pattern_aspect="structural_framing",
                observation="Silindirik form ve uzanma yönü sıfat-fiil öbeği ile verilir.",
                supporting_definition_ids=list(def_ids),
            )
        ],
        candidate_general_definition_phrase="boylu boyunca silindirik formda uzanan",
        historically_supported_alternatives=["tahrik mili"],
        applicability_conditions_and_limitations=["Sadece silindirik kesitli gerçekleşimler için uygundur."],
        non_generalizable_historical_details=[
            NonTransferableDetail(
                detail_id="NT-1",
                detail_description="Tarihsel patentteki tahrik bağlantısı",
                detail_type="specific_mechanism",
                reason_not_transferable="Yeni buluşta tahrik kaynağı doğrulanmamıştır.",
                historical_definition_ids=[def_ids[0]],
            )
        ],
        historical_source_refs=[
            HistoricalDefinitionRef(
                ref_id=f"HREF-{i}",
                historical_definition_id=did,
                historical_patent_code=f"P00{i+10}",
                historical_element_name=tname.lower(),
            )
            for i, did in enumerate(def_ids, start=1)
        ],
        uncertainties=[],
    )


def _valid_csa_output(
    tid: str = "E04",
    tname: str = "Şaft",
    *,
    include_conflict: bool = False,
    unapproved_mention: bool = False,
) -> CaseSpecificAdaptationLLMOutput:
    issues: list[CaseConflictOrUncertainty] = []
    if include_conflict:
        issues.append(
            CaseConflictOrUncertainty(
                issue_id="ISS-1",
                issue_type="text_visual_conflict",
                description="Metin doğrudan temas derken çizimde küçük bir boşluk algılanmaktadır.",
                related_ref_ids=["CREF-1", "CREF-2"],
                needs_human_confirmation=True,
            )
        )
    return CaseSpecificAdaptationLLMOutput(
        target_element_id=tid,
        target_element_name=tname,
        evidence_sufficiency="sufficient",
        case_specific_adaptation_phrase="Gövde [E02] ile durdurucu [E03] arasında yer alan",
        characteristics=[
            CaseCharacteristicItem(
                characteristic_id="CH-1",
                category="relative_positioning",
                statement="Gövde ile durdurucu arasında konumlanır.",
                evidence_ref_ids=["CREF-1", "CREF-2"],
                support_status="supported_by_both",
                observation_kind="direct_observation",
            ),
            CaseCharacteristicItem(
                characteristic_id="CH-2",
                category="shape_and_form",
                statement="Görselde silindirik dış forma sahiptir.",
                evidence_ref_ids=["CREF-2"],
                support_status="visually_supported",
                observation_kind="direct_observation",
            ),
        ],
        relationships=[
            UnsurRelationship(
                relationship_id="REL-1",
                target_element_id=tid,
                related_element_ids=["E02", "E03"],
                related_element_names=["Gövde", "Durdurucu"],
                relationship_type="positioned_between",
                turkish_description="Gövde ile durdurucu arasında yer alır.",
                source_evidence_ref_ids=["CREF-1", "CREF-2"],
                evidence_modality="combined",
                support_status="supported_by_both",
                unapproved_related_component_mentions=["Rulman"] if unapproved_mention else [],
            )
        ],
        source_evidence_refs=[
            CaseEvidenceRef(
                ref_id="CREF-1",
                evidence_modality="text",
                document_id="DOC-BBF-1",
                document_filename="BBF_shaft.docx",
                source_location="Sayfa 1",
                quote="Gövde ile durdurucu arasında yer alan bir şaft bulunmaktadır.",
            ),
            CaseEvidenceRef(
                ref_id="CREF-2",
                evidence_modality="visual",
                document_id="DOC-BBF-1",
                document_filename="BBF_shaft.docx",
                source_location="Şekil 1",
                image_id="IMG-BBF-01",
                visual_observation="Şaft iki parça arasında silindirik formda görünmektedir.",
                visible_label_or_region="Orta bölge",
            ),
        ],
        detected_drawing_labels=[
            DetectedDrawingLabel(element_id="E04", label_text="4", image_id="IMG-BBF-01", note="Bilgi amaçlı; onaylı değil.")
        ],
        limitations_and_uncertainties=issues,
    )


def _valid_synthesis_output(
    tid: str = "E04",
    tname: str = "Şaft",
    template: str = "Gövde [E02] ile durdurucu [E03] arasında yer alan, boylu boyunca silindirik formda uzanan bir şaft [E04].",
) -> TanimGenerationLLMOutput:
    return TanimGenerationLLMOutput(
        target_element_id=tid,
        target_element_name=tname,
        generation_status="generated",
        synthesized_tanim_with_element_ids=template,
        used_general_definition_points=["boylu boyunca silindirik formda uzanan"],
        omitted_or_qualified_general_points=["tahrik işlevi doğrulanmadığı için çıkarıldı"],
        used_case_specific_points=["Gövde [E02] ile durdurucu [E03] arasında yer alan"],
        used_relationship_ids=["REL-1"],
        referenced_element_ids=["E02", "E03", "E04"],
        synthesis_notes=["İki dal uyumlu biçimde birleştirildi."],
        uncertainties=[],
    )


class Phase43TanimGenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.img_path = self.tmp_dir / "fig1.png"
        self.img_path.write_bytes(_PNG_1X1)
        self.session = _make_shaft_session(self.img_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_strict_json_schemas_and_frozen_ka_prompt_unchanged(self) -> None:
        for schema in (
            HistoricalGeneralDefinitionLLMOutput,
            CaseSpecificAdaptationLLMOutput,
            TanimGenerationLLMOutput,
        ):
            strict = to_strict_json_schema(schema)
            self.assertEqual(strict["type"], "object")
            self.assertTrue(strict.get("additionalProperties") is False)
        ka_prompt_path = Path("packages/prompts/knowledge_aggregation_v1.md")
        actual_sha = hashlib.sha256(ka_prompt_path.read_text(encoding="utf-8").strip().encode("utf-8")).hexdigest()
        self.assertEqual(actual_sha, _EXPECTED_KA_V1_SHA256)

    def test_02_branch_a_isolation_no_bbf_text_or_images_in_messages(self) -> None:
        hg_in = assemble_historical_general_definition_input(
            invention_scope_id=self.session.session_id,
            target_element_id="E04",
            all_approved_elements=self.session.approved_elements,
            selected_historical_definitions=self.session.selected_historical_definitions_by_id["E04"],
            excluded_patent_ids=[201],
            invention_title=self.session.invention_title,
        )
        llm = _FakeStructuredLLM({"HistoricalGeneralDefinitionLLMOutput": [_valid_hg_output()]})
        out = run_historical_general_definition(
            hg_in,
            llm,
            config=HistoricalGeneralDefinitionConfig(provider="mock", model="mock-llm"),
            forbidden_bbf_snippets=[_BBF_UNIQUE_MARKER],
        )
        self.assertEqual(out.strategy, HISTORICAL_ONLY_STRATEGY)
        self.assertEqual(out.execution_status, "completed")
        self.assertTrue(out.validation_report and out.validation_report.is_valid)
        _, msgs = llm.captured_calls[0]
        ok, errs = audit_branch_message_isolation(
            msgs,
            branch="historical_general_definition",
            forbidden_text_snippets=[_BBF_UNIQUE_MARKER, "Gövde ile durdurucu arasında yer alan bir şaft"],
        )
        self.assertTrue(ok, errs)
        for m in msgs:
            self.assertIsInstance(m.content, str)

    def test_03_branch_b_isolation_no_historical_tanim_and_search_report_toggle(self) -> None:
        # Default excludes search_report
        csa_in_no_sr = assemble_case_specific_adaptation_input(
            invention_scope_id=self.session.session_id,
            target_element_id="E04",
            invention_analysis=self.session.invention_analysis,
            source_documents=self.session.intake_bundle["source_documents"],
            all_approved_elements=self.session.approved_elements,
            include_search_report=False,
        )
        self.assertEqual([d.document_id for d in csa_in_no_sr.source_documents], ["DOC-BBF-1"])

        # Explicit opt-in includes search_report with prior-art boundary warning
        csa_in_sr = assemble_case_specific_adaptation_input(
            invention_scope_id=self.session.session_id,
            target_element_id="E04",
            invention_analysis=self.session.invention_analysis,
            source_documents=self.session.intake_bundle["source_documents"],
            all_approved_elements=self.session.approved_elements,
            include_search_report=True,
        )
        self.assertIn("DOC-SR-1", [d.document_id for d in csa_in_sr.source_documents])

        llm = _FakeStructuredLLM({"CaseSpecificAdaptationLLMOutput": [_valid_csa_output()]})
        out = run_case_specific_adaptation(
            csa_in_sr,
            llm,
            config=CaseSpecificAdaptationConfig(provider="mock", model="mock-llm"),
            forbidden_historical_snippets=[_HIST_UNIQUE_MARKER],
        )
        self.assertEqual(out.execution_status, "completed")
        self.assertEqual(out.actual_modality_executed, "multimodal_text_and_image")
        self.assertEqual(out.images_sent_to_llm, ["IMG-BBF-01"])
        _, msgs = llm.captured_calls[0]
        ok, errs = audit_branch_message_isolation(
            msgs,
            branch="case_specific_adaptation",
            forbidden_text_snippets=[_HIST_UNIQUE_MARKER],
        )
        self.assertTrue(ok, errs)
        self.assertIn("Önceki teknik", str(msgs[1].content))

    def test_04_text_only_and_image_only_and_unsupported_multimodal_provider(self) -> None:
        # Text-only mode sends zero images and labels itself honestly
        csa_text = assemble_case_specific_adaptation_input(
            invention_scope_id=self.session.session_id,
            target_element_id="E04",
            invention_analysis=self.session.invention_analysis,
            source_documents=self.session.intake_bundle["source_documents"],
            all_approved_elements=self.session.approved_elements,
            extraction_modality_mode="text_only",
        )
        llm_text = _FakeStructuredLLM({"CaseSpecificAdaptationLLMOutput": [_valid_csa_output()]})
        out_t = run_case_specific_adaptation(csa_text, llm_text, config=CaseSpecificAdaptationConfig(provider="mock", model="m"))
        self.assertEqual(out_t.actual_modality_executed, "text_only")
        self.assertEqual(out_t.images_sent_to_llm, [])
        self.assertIn("NOT performed", out_t.multimodal_limitation_note or "")

        # Image-only mode omits document prose and sends image blocks
        csa_img = assemble_case_specific_adaptation_input(
            invention_scope_id=self.session.session_id,
            target_element_id="E04",
            invention_analysis=self.session.invention_analysis,
            source_documents=self.session.intake_bundle["source_documents"],
            all_approved_elements=self.session.approved_elements,
            extraction_modality_mode="image_only",
        )
        msgs_img, sent_ids, act_mod = build_case_specific_adaptation_messages(csa_img)
        self.assertEqual(act_mod, "image_only")
        self.assertEqual(sent_ids, ["IMG-BBF-01"])
        self.assertIsInstance(msgs_img[1].content, list)
        self.assertNotIn(_BBF_UNIQUE_MARKER, str(msgs_img[1].content[0]["text"]))

        # Unsupported multimodal provider raises MultimodalUnsupportedError explicitly
        csa_mm = assemble_case_specific_adaptation_input(
            invention_scope_id=self.session.session_id,
            target_element_id="E04",
            invention_analysis=self.session.invention_analysis,
            source_documents=self.session.intake_bundle["source_documents"],
            all_approved_elements=self.session.approved_elements,
            extraction_modality_mode="combined_text_and_image",
        )
        llm_no_mm = _FakeStructuredLLM({"CaseSpecificAdaptationLLMOutput": [_valid_csa_output()]}, supports_multimodal=False)
        with self.assertRaises(MultimodalUnsupportedError):
            run_case_specific_adaptation(csa_mm, llm_no_mm, config=CaseSpecificAdaptationConfig(provider="mock", model="text-only"))

    def test_05_conflicts_unapproved_mentions_and_bad_related_ids(self) -> None:
        csa_in = assemble_case_specific_adaptation_input(
            invention_scope_id=self.session.session_id,
            target_element_id="E04",
            invention_analysis=self.session.invention_analysis,
            source_documents=self.session.intake_bundle["source_documents"],
            all_approved_elements=self.session.approved_elements,
        )
        out_warn = _valid_csa_output(include_conflict=True, unapproved_mention=True)
        _, rep = validate_case_specific_adaptation_output(out_warn, csa_in)
        self.assertTrue(rep.is_valid)
        self.assertTrue(any("conflict" in w.lower() for w in rep.warnings))
        self.assertTrue(any("Rulman" in w for w in rep.warnings))

        bad = _valid_csa_output()
        bad.relationships[0].related_element_ids = ["E02", "E99"]
        _, bad_rep = validate_case_specific_adaptation_output(bad, csa_in)
        self.assertFalse(bad_rep.is_valid)
        self.assertIn("E99", bad_rep.unapproved_reference_element_ids)

    def test_06_reference_mapping_never_guesses_and_deterministic_rendering(self) -> None:
        # Never infer E04 -> "4"
        init_maps = build_initial_reference_mappings(self.session.approved_elements)
        self.assertTrue(all(m.reference_number is None and m.status == "unresolved" for m in init_maps))

        tmpl = "Gövde [E02] ile durdurucu [E03] arasında yer alan, boylu boyunca silindirik formda uzanan bir şaft [E04]."
        # Unresolved stays [E02] / [E03] / [E04]
        unres = render_tanim_with_references(tmpl, self.session.approved_elements, init_maps)
        self.assertTrue(unres.has_unresolved_references)
        self.assertEqual(unres.unresolved_element_ids, ["E02", "E03", "E04"])
        self.assertEqual(unres.rendered_text, tmpl)

        # Approved mappings render deterministically
        approved_maps = [
            UnsurReferenceMapping(element_id="E02", canonical_name="Gövde", reference_number="2", status="approved"),
            UnsurReferenceMapping(element_id="E03", canonical_name="Durdurucu", reference_number="3", status="approved"),
            UnsurReferenceMapping(element_id="E04", canonical_name="Şaft", reference_number="4", status="approved"),
        ]
        res = render_tanim_with_references(tmpl, self.session.approved_elements, approved_maps)
        self.assertFalse(res.has_unresolved_references)
        self.assertEqual(
            res.rendered_text,
            "Gövde [2] ile durdurucu [3] arasında yer alan, boylu boyunca silindirik formda uzanan bir şaft [4].",
        )

        # Unapproved element ID flagged
        bad_res = render_tanim_with_references("Gövde [E02] ve yabancı [E88].", self.session.approved_elements, approved_maps)
        self.assertEqual(bad_res.unapproved_element_ids, ["E88"])

    def test_07_historical_reference_number_copying_rejected(self) -> None:
        hist_nums = extract_historical_reference_numbers(self.session.selected_historical_definitions_by_id["E04"])
        self.assertEqual(hist_nums, {"19", "27"})

        hg_in = assemble_historical_general_definition_input(
            invention_scope_id=self.session.session_id,
            target_element_id="E04",
            all_approved_elements=self.session.approved_elements,
            selected_historical_definitions=self.session.selected_historical_definitions_by_id["E04"],
        )
        csa_in = assemble_case_specific_adaptation_input(
            invention_scope_id=self.session.session_id,
            target_element_id="E04",
            invention_analysis=self.session.invention_analysis,
            source_documents=self.session.intake_bundle["source_documents"],
            all_approved_elements=self.session.approved_elements,
        )
        llm = _FakeStructuredLLM(
            {
                "HistoricalGeneralDefinitionLLMOutput": [_valid_hg_output()],
                "CaseSpecificAdaptationLLMOutput": [_valid_csa_output()],
                "TanimGenerationLLMOutput": [
                    _valid_synthesis_output(template="Gövde (19) ile şaft [E04].")
                ],
            }
        )
        gd = run_historical_general_definition(hg_in, llm, config=HistoricalGeneralDefinitionConfig(provider="mock", model="m"))
        csa = run_case_specific_adaptation(csa_in, llm, config=CaseSpecificAdaptationConfig(provider="mock", model="m"))
        t_in = TanimGenerationInput(
            invention_scope_id=self.session.session_id,
            target_element_id="E04",
            target_element_name="Şaft",
            general_definition=gd,
            case_specific_adaptation=csa,
            all_approved_elements=csa_in.all_approved_elements,
            reference_mappings=csa_in.reference_mappings,
        )
        rec = run_tanim_generation(
            t_in,
            llm,
            config=TanimGenerationConfig(provider="mock", model="m", max_structured_repair_retries=0),
            historical_reference_numbers=hist_nums,
        )
        self.assertFalse(rec.validation_report.is_valid)
        self.assertIn("19", rec.validation_report.suspected_historical_ref_numbers)

    def test_08_insufficient_evidence_handled_without_fabricating(self) -> None:
        # Target E03 has zero selected historical definitions -> zero LLM calls!
        hg_in = assemble_historical_general_definition_input(
            invention_scope_id=self.session.session_id,
            target_element_id="E03",
            all_approved_elements=self.session.approved_elements,
            selected_historical_definitions=[],
        )
        llm = _FakeStructuredLLM({})
        gd = run_historical_general_definition(hg_in, llm, config=HistoricalGeneralDefinitionConfig(provider="mock", model="m"))
        self.assertEqual(gd.execution_status, "insufficient_evidence")
        self.assertEqual(gd.evidence_sufficiency, "insufficient")
        self.assertEqual(len(llm.captured_calls), 0)

        # image_only with no images -> insufficient_evidence without LLM call
        doc_no_img = SourceDocument(
            document_id="DOC-TXT",
            document_type="bbf",
            text="Gövde ile durdurucu arasında yer alan bir şaft bulunmaktadır.",
        )
        csa_in = assemble_case_specific_adaptation_input(
            invention_scope_id=self.session.session_id,
            target_element_id="E03",
            invention_analysis=self.session.invention_analysis,
            source_documents=[doc_no_img],
            all_approved_elements=self.session.approved_elements,
            extraction_modality_mode="image_only",
        )
        csa = run_case_specific_adaptation(csa_in, llm, config=CaseSpecificAdaptationConfig(provider="mock", model="m"))
        self.assertEqual(csa.execution_status, "insufficient_evidence")
        self.assertEqual(len(llm.captured_calls), 0)

    def test_09_independent_caching_invalidation_and_zero_llm_rerender(self) -> None:
        cache = WorkbenchCacheStore(self.tmp_dir / "cache")
        state_dir = self.tmp_dir / "state_store"
        recorder = ExecutionTraceRecorder()
        h_cfg = HistoricalGeneralDefinitionConfig(provider="mock", model="mock-llm")
        c_cfg = CaseSpecificAdaptationConfig(provider="mock", model="mock-llm")
        s_cfg = TanimGenerationConfig(provider="mock", model="mock-llm")
        llm = _FakeStructuredLLM(
            {
                "HistoricalGeneralDefinitionLLMOutput": [_valid_hg_output()],
                "CaseSpecificAdaptationLLMOutput": [_valid_csa_output()],
                "TanimGenerationLLMOutput": [_valid_synthesis_output()],
            }
        )

        # First full run -> 3 LLM calls
        run_missing_tanim_stages_for_target(
            self.session,
            "E04",
            historical_config=h_cfg,
            case_specific_config=c_cfg,
            synthesis_config=s_cfg,
            cache=cache,
            recorder=recorder,
            historical_llm=llm,
            case_specific_llm=llm,
            synthesis_llm=llm,
            state_dir=state_dir,
        )
        self.assertEqual(len(llm.captured_calls), 3)

        # Changing reference mappings re-renders deterministically with ZERO LLM calls!
        res = apply_reference_mapping_updates(
            self.session,
            [
                {"element_id": "E02", "canonical_name": "Gövde", "reference_number": "2", "status": "approved"},
                {"element_id": "E03", "canonical_name": "Durdurucu", "reference_number": "3", "status": "approved"},
                {"element_id": "E04", "canonical_name": "Şaft", "reference_number": "4", "status": "approved"},
            ],
            state_dir=state_dir,
        )
        self.assertEqual(res["rerendered_target_ids"], ["E04"])
        self.assertEqual(len(llm.captured_calls), 3)
        self.assertEqual(
            self.session.generated_tanims_by_id["E04"]["generated_tanim"],
            "Gövde [2] ile durdurucu [3] arasında yer alan, boylu boyunca silindirik formda uzanan bir şaft [4].",
        )

        # Approve, then change ref mapping -> approval flagged for renewed review (never silently altered!)
        apply_tanim_human_review(self.session, target_element_id="E04", action="approve", state_dir=state_dir)
        res2 = apply_reference_mapping_updates(
            self.session,
            [
                {"element_id": "E02", "canonical_name": "Gövde", "reference_number": "20", "status": "human_corrected"},
                {"element_id": "E03", "canonical_name": "Durdurucu", "reference_number": "3", "status": "approved"},
                {"element_id": "E04", "canonical_name": "Şaft", "reference_number": "4", "status": "approved"},
            ],
            state_dir=state_dir,
        )
        self.assertIn("E04", res2["approved_flagged_for_renewed_review"])
        self.assertTrue(self.session.approved_tanims_by_id["E04"]["needs_renewed_review"])
        self.assertEqual(
            self.session.generated_tanims_by_id["E04"]["generated_tanim"],
            "Gövde [20] ile durdurucu [3] arasında yer alan, boylu boyunca silindirik formda uzanan bir şaft [4].",
        )

        # Changing historical selection invalidates Branch A ONLY (Branch B stays valid & cached!)
        self.session.set_target_selections(
            "E04",
            self.session.selected_historical_definitions_by_id["E04"][:1],
        )
        st_map = self.session.compute_per_element_tanim_status()["E04"]
        self.assertEqual(st_map["general_def_status"], "stale")
        self.assertEqual(st_map["case_specific_status"], "completed")

        # Re-running Branch B hits cache (still 3 LLM calls total)
        csa_replay = run_case_specific_adaptation_for_target(
            self.session,
            "E04",
            config=c_cfg,
            cache=cache,
            recorder=recorder,
            llm=llm,
            state_dir=state_dir,
        )
        self.assertTrue(csa_replay["cache_hit"])
        self.assertEqual(len(llm.captured_calls), 3)

    def test_10_partial_failure_resume_and_langgraph_interrupt_workflow(self) -> None:
        hg_in = assemble_historical_general_definition_input(
            invention_scope_id=self.session.session_id,
            target_element_id="E04",
            all_approved_elements=self.session.approved_elements,
            selected_historical_definitions=self.session.selected_historical_definitions_by_id["E04"],
        )
        csa_in = assemble_case_specific_adaptation_input(
            invention_scope_id=self.session.session_id,
            target_element_id="E04",
            invention_analysis=self.session.invention_analysis,
            source_documents=self.session.intake_bundle["source_documents"],
            all_approved_elements=self.session.approved_elements,
            reference_mappings=[
                UnsurReferenceMapping(element_id="E02", canonical_name="Gövde", reference_number="2", status="approved"),
                UnsurReferenceMapping(element_id="E03", canonical_name="Durdurucu", reference_number="3", status="approved"),
                UnsurReferenceMapping(element_id="E04", canonical_name="Şaft", reference_number="4", status="approved"),
            ],
        )

        # Partial failure: Branch A succeeds, Branch B fails -> stops before synthesis preserving Branch A!
        llm_fail = _FakeStructuredLLM(
            {
                "HistoricalGeneralDefinitionLLMOutput": [_valid_hg_output()],
                "CaseSpecificAdaptationLLMOutput": [RuntimeError("Transient outage")],
            }
        )
        g_fail = build_tanim_generation_graph(
            llm_fail,
            historical_config=HistoricalGeneralDefinitionConfig(provider="mock", model="m"),
            case_specific_config=CaseSpecificAdaptationConfig(provider="mock", model="m", max_structured_repair_retries=0),
            checkpointer=InMemorySaver(),
        )
        res_fail = g_fail.invoke(
            {"historical_input": hg_in.model_dump(), "case_specific_input": csa_in.model_dump()},
            config={"configurable": {"thread_id": "t-partial"}},
        )
        self.assertFalse(res_fail["branches_ready"])
        self.assertEqual(res_fail["general_definition"]["execution_status"], "completed")
        self.assertEqual(res_fail["case_specific_adaptation"]["execution_status"], "failed")
        self.assertNotIn("generated_tanim_record", res_fail)

        # Resume reusing Branch A without re-calling Branch A LLM -> interrupt -> edit_and_approve!
        llm_ok = _FakeStructuredLLM(
            {
                "HistoricalGeneralDefinitionLLMOutput": [_valid_hg_output()],
                "CaseSpecificAdaptationLLMOutput": [_valid_csa_output()],
                "TanimGenerationLLMOutput": [_valid_synthesis_output()],
            }
        )
        g_ok = build_tanim_generation_graph(
            llm_ok,
            historical_config=HistoricalGeneralDefinitionConfig(provider="mock", model="m"),
            case_specific_config=CaseSpecificAdaptationConfig(provider="mock", model="m"),
            synthesis_config=TanimGenerationConfig(provider="mock", model="m"),
            checkpointer=InMemorySaver(),
        )
        cfg = {"configurable": {"thread_id": "t-resume"}}
        paused = g_ok.invoke(
            {
                "historical_input": hg_in.model_dump(),
                "case_specific_input": csa_in.model_dump(),
                "general_definition": res_fail["general_definition"],
            },
            config=cfg,
        )
        self.assertIn("__interrupt__", paused)
        # Branch A was reused! Only Branch B + synthesis called (2 calls, not 3).
        called_schemas = [s for s, _ in llm_ok.captured_calls]
        self.assertEqual(called_schemas, ["CaseSpecificAdaptationLLMOutput", "TanimGenerationLLMOutput"])

        # Revise loops back to synthesize_tanim ONLY (reuses Branch A & B!)
        paused2 = g_ok.invoke(
            Command(
                resume=TanimReviewDecision(
                    review_id="tr-1",
                    invention_scope_id=self.session.session_id,
                    target_element_id="E04",
                    tanim_run_id=paused["generated_tanim_record"]["tanim_run_id"],
                    action="revise",
                    feedback="Daha öz yaz.",
                ).model_dump()
            ),
            config=cfg,
        )
        self.assertIn("__interrupt__", paused2)
        self.assertEqual([s for s, _ in llm_ok.captured_calls], ["CaseSpecificAdaptationLLMOutput", "TanimGenerationLLMOutput", "TanimGenerationLLMOutput"])

        # Edit and approve preserves original generated Tanım separately from human edit
        edited = "Gövde [2] ile durdurucu [3] arasında konumlanan silindirik şaft [4]."
        final = g_ok.invoke(
            Command(
                resume=TanimReviewDecision(
                    review_id="tr-2",
                    invention_scope_id=self.session.session_id,
                    target_element_id="E04",
                    tanim_run_id=paused2["generated_tanim_record"]["tanim_run_id"],
                    action="edit_and_approve",
                    edited_tanim_text=edited,
                ).model_dump()
            ),
            config=cfg,
        )
        self.assertEqual(final["human_review_status"], "approved_edited")
        app = final["approved_tanim_record"]
        self.assertTrue(app["was_human_edited"])
        self.assertEqual(app["final_approved_tanim"], edited)
        self.assertNotEqual(app["original_generated_tanim"], edited)

    def test_11_human_edit_revalidation_session_persistence_workbench_and_anti_leakage(self) -> None:
        # Anti-leakage: excluded patent ID blocked in Branch A
        with self.assertRaises(ValueError):
            bad_sel = dict(self.session.selected_historical_definitions_by_id["E04"][0])
            bad_sel["historical_patent_id"] = 201
            assemble_historical_general_definition_input(
                invention_scope_id=self.session.session_id,
                target_element_id="E04",
                all_approved_elements=self.session.approved_elements,
                selected_historical_definitions=[bad_sel],
                excluded_patent_ids=[201],
            )
        # Anti-leakage: evaluation-only document blocked in Branch B
        with self.assertRaises(ValueError):
            eval_doc = SourceDocument(document_id="EVAL-1", document_type="expert_reference", text="gizli uzman metni")
            assemble_case_specific_adaptation_input(
                invention_scope_id=self.session.session_id,
                target_element_id="E04",
                invention_analysis=self.session.invention_analysis,
                source_documents=[eval_doc],
                all_approved_elements=self.session.approved_elements,
            )

        # Human edit validation flags unapproved IDs and metadata noise
        rep = validate_human_edited_tanim(
            "Gövde [E99] ile bağlantılı REF-1 şaft.",
            self.session.approved_elements,
            build_initial_reference_mappings(self.session.approved_elements),
        )
        self.assertFalse(rep.is_valid)
        self.assertIn("E99", rep.unapproved_reference_element_ids)
        self.assertTrue(any("ref_id_leak" in w for w in rep.warnings))

        # Independent target E02 + session persistence & reload
        cache = WorkbenchCacheStore(self.tmp_dir / "cache2")
        state_dir = self.tmp_dir / "state2"
        sessions_dir = self.tmp_dir / "sessions"
        recorder = ExecutionTraceRecorder()
        llm = _FakeStructuredLLM(
            {
                "HistoricalGeneralDefinitionLLMOutput": [_valid_hg_output("E02", "Gövde", (601,))],
                "CaseSpecificAdaptationLLMOutput": [_valid_csa_output("E02", "Gövde")],
                "TanimGenerationLLMOutput": [_valid_synthesis_output("E02", "Gövde", "Şaftı [E04] taşıyan gövde [E02].")],
            }
        )
        run_missing_tanim_stages_for_target(
            self.session,
            "E02",
            historical_config=HistoricalGeneralDefinitionConfig(provider="mock", model="m"),
            case_specific_config=CaseSpecificAdaptationConfig(provider="mock", model="m"),
            synthesis_config=TanimGenerationConfig(provider="mock", model="m"),
            cache=cache,
            recorder=recorder,
            historical_llm=llm,
            case_specific_llm=llm,
            synthesis_llm=llm,
            state_dir=state_dir,
        )
        save_session(self.session, sessions_dir=sessions_dir)
        reloaded = load_saved_session(self.session.session_id, sessions_dir=sessions_dir)
        self.assertIn("E02", reloaded.generated_tanims_by_id)
        self.assertIn("E02", load_session_historical_general_defs(self.session.session_id, state_dir=state_dir))
        self.assertIn("E02", load_session_case_specific_adaptations(self.session.session_id, state_dir=state_dir))
        self.assertIn("E02", load_session_generated_tanims(self.session.session_id, state_dir=state_dir))

        # Workbench Stages 11 and 13 enabled, 12 planned; Prompt Studio lists new prompts; catalog verifies files
        stage_map = {s["id"]: s["implemented"] for s in WORKFLOW_STAGES}
        self.assertTrue(stage_map[11])
        self.assertFalse(stage_map[12])
        self.assertTrue(stage_map[13])
        prompt_names = {p["name"] for p in list_all_registered_prompts()}
        self.assertTrue({"historical_general_definition", "case_specific_adaptation", "tanim_generation"} <= prompt_names)
        catalog = {n["node_id"]: n for n in resolve_catalog_with_disk_check()}
        self.assertEqual(catalog["agent_defs"]["status"], "implemented")
        self.assertTrue(catalog["agent_defs"]["exists"])

    def test_12_experiment_lab_auth_gate_metrics_and_comparison(self) -> None:
        exp_root = self.tmp_dir / "exps"
        cfg = TanimExperimentConfig(
            run_name="exp_shaft_a",
            case_id="P0485",
            target_element_ids=("E04",),
            provider="mock",
            model="mock-llm",
            case_specific_modality="combined_text_and_image",
        )
        llm = _FakeStructuredLLM(
            {
                "HistoricalGeneralDefinitionLLMOutput": [_valid_hg_output()],
                "CaseSpecificAdaptationLLMOutput": [_valid_csa_output()],
                "TanimGenerationLLMOutput": [_valid_synthesis_output()],
            }
        )
        ref_maps = [
            {"element_id": "E02", "canonical_name": "Gövde", "reference_number": "2", "status": "approved"},
            {"element_id": "E03", "canonical_name": "Durdurucu", "reference_number": "3", "status": "approved"},
            {"element_id": "E04", "canonical_name": "Şaft", "reference_number": "4", "status": "approved"},
        ]
        # Must refuse without explicit authorization
        with self.assertRaises(PermissionError):
            run_tanim_generation_experiment(
                cfg,
                invention_scope_id=self.session.session_id,
                invention_analysis=self.session.invention_analysis,
                source_documents=self.session.intake_bundle["source_documents"],
                all_approved_elements=self.session.approved_elements,
                reference_mappings=ref_maps,
                selected_historical_definitions_by_id=self.session.selected_historical_definitions_by_id,
                excluded_patent_ids=[201],
                llm=llm,
                authorized_remote=False,
                experiments_root=exp_root,
            )

        s1 = run_tanim_generation_experiment(
            cfg,
            invention_scope_id=self.session.session_id,
            invention_analysis=self.session.invention_analysis,
            source_documents=self.session.intake_bundle["source_documents"],
            all_approved_elements=self.session.approved_elements,
            reference_mappings=ref_maps,
            selected_historical_definitions_by_id=self.session.selected_historical_definitions_by_id,
            excluded_patent_ids=[201],
            llm=llm,
            authorized_remote=True,
            experiments_root=exp_root,
        )
        em = s1["engineering_metrics"]
        self.assertEqual(em["execution_success_rate"], 1.0)
        self.assertEqual(em["structured_output_validation_rate"], 1.0)
        self.assertEqual(em["valid_reference_rate"], 1.0)
        self.assertNotIn("precision", em)
        self.assertNotIn("recall", em)
        self.assertNotIn("f1", em)

        cfg2 = TanimExperimentConfig(
            run_name="exp_shaft_b",
            case_id="P0485",
            target_element_ids=("E04",),
            provider="mock",
            model="mock-llm",
            case_specific_modality="text_only",
        )
        s2 = run_tanim_generation_experiment(
            cfg2,
            invention_scope_id=self.session.session_id,
            invention_analysis=self.session.invention_analysis,
            source_documents=self.session.intake_bundle["source_documents"],
            all_approved_elements=self.session.approved_elements,
            reference_mappings=ref_maps,
            selected_historical_definitions_by_id=self.session.selected_historical_definitions_by_id,
            excluded_patent_ids=[201],
            llm=llm,
            authorized_remote=True,
            experiments_root=exp_root,
        )
        runs = discover_tanim_experiment_runs(exp_root)
        self.assertEqual(len(runs), 2)
        cmp_out = compare_saved_tanim_runs(s1["manifest"]["run_dir"], s2["manifest"]["run_dir"])
        self.assertEqual(cmp_out["run_a"]["config"]["case_specific_modality"], "combined_text_and_image")
        self.assertEqual(cmp_out["run_b"]["config"]["case_specific_modality"], "text_only")


if __name__ == "__main__":
    unittest.main()
