"""Comprehensive Phase 4.5 unit tests — Automated On-Demand Per-Unsur Tanım Workflow (30 checks + frozen hashes).

All retrieval services and LLM calls are mocked — zero live API calls, zero PostgreSQL
queries, zero Colab calls. Never modifies Phase 4.4 P0257 artifacts.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest
from typing import Any

from langgraph.types import Command

from apps.developer_workbench.services.automated_tanim_service import (
    build_target_progress_rows,
    default_mvp_element_params,
    default_mvp_patent_params,
    estimate_automated_workflow_workload,
    export_approved_tanims_for_istem_generation,
    recover_automated_session_artifacts,
    resume_automated_tanim_workflow,
    revise_single_target_tanim,
    run_automated_tanim_workflow,
)
from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.session_store import (
    load_automated_workflow_checkpoint,
    save_target_generated_tanim,
    save_target_retrieval_record,
    save_target_selections,
)
from apps.developer_workbench.services.tanim_generation_service import (
    apply_reference_mapping_updates,
    apply_tanim_human_review,
)
from apps.developer_workbench.services.trace_recorder import ExecutionTraceRecorder
from apps.developer_workbench.state.session_state import WorkbenchSession, hash_signature
from packages.agents.element_definitions import (
    CaseSpecificAdaptationConfig,
    TanimGenerationConfig,
)
from packages.agents.knowledge_aggregation import HistoricalGeneralDefinitionConfig
from packages.domain.retrieval import SelectedHistoricalDefinitionRecord
from packages.domain.tanim import (
    CaseCharacteristicItem,
    CaseEvidenceRef,
    CaseSpecificAdaptationLLMOutput,
    HistoricalDefinitionRef,
    HistoricalGeneralDefinitionLLMOutput,
    HistoricalGeneralPattern,
    HistoricalTermEntry,
    TanimGenerationLLMOutput,
    UnsurRelationship,
)
from packages.domain.unsur import (
    ExtractedElement,
    InventionAnalysisResult,
    SourceDocument,
    SourceEvidence,
)
from packages.graphs.automated_tanim_workflow import (
    AutomatedTanimPolicyConfig,
    HISTORICAL_SELECTION_POLICY_VERSION,
    build_automated_tanim_orchestration_graph,
    select_historical_definitions_by_policy,
    select_patent_scope_by_policy,
)
from packages.models.llms.base import LLMCallRecord

FROZEN_PROMPT_HASHES = {
    "packages/prompts/unsur_extraction_v1.md": "7a79fa4e427b755ced21992394fc1d65ea24dbff594e2318766caa27609ef530",
    "packages/prompts/unsur_extraction_v2.md": "eff0c76836131ac8ec15c77d220ba4529ad641a175a8e2167a954f30ad3876f2",
    "packages/prompts/knowledge_aggregation_v1.md": "371adcc344ede741e0f2548657b998f76f746cf0c2539625e180944b57629ee8",
    "packages/prompts/historical_general_definition_v1.md": "36d073c5ef63cf3160e3a67e1d8f268c15ce1503f8ed3fe2caef26df1eef9f79",
    "packages/prompts/case_specific_adaptation_v1.md": "8cd5ad98c6fd5321e6a2642cacda16c0d23cbf1fa5eb9eb349a799fb68f9fcfe",
    "packages/prompts/tanim_generation_v1.md": "76ca69b91ef1451934e3f4a332ab0e5b7776d4579536f573073af5a16c851901",
    "packages/prompts/unsur_semantic_evaluation_v1.md": "d4b08e0454105d6aefa9cc89ab880ed28279baacbd173be99a31695627c0a3b6",
}


class _DynamicFakeLLM:
    """Mock StructuredChatModel returning target-matched Branch A / B / C outputs."""

    def __init__(
        self,
        *,
        fail_for_target: dict[str, str] | None = None,
        provider: str = "mock",
        model: str = "mock-llm",
    ) -> None:
        self.fail_for_target = dict(fail_for_target or {})
        self.supports_multimodal = True
        self.supports_structured_output = True
        self.config = type("Cfg", (), {"provider": provider, "model": model})()
        self.calls: list[tuple[str, str, list[Any]]] = []  # (schema_name, user_text, messages)
        self.call_records: list[LLMCallRecord] = []

    def with_structured_output(self, schema: type[Any]) -> Any:
        owner = self
        sname = schema.__name__

        class _Run:
            def invoke(self, messages: Any) -> Any:
                raw_txt = " ".join(
                    m.content if isinstance(m.content, str) else str(m.content)
                    for m in messages
                )
                # Inspect the human message only (never system prompt examples!)
                human_content = messages[-1].content if messages else ""
                human_txt = human_content if isinstance(human_content, str) else str(human_content)
                import re as _re

                m_tid = (
                    _re.search(r'"target_element_id"\s*:\s*"(E\d+)"', human_txt)
                    or _re.search(r'\*\*target_element_id\*\*:\s*`?(E\d+)`?', human_txt)
                    or _re.search(r'target_element_id:\s*`?(E\d+)`?', human_txt)
                    or _re.search(r'-\s*Hedef ID:\s*`?(E\d+)`?', human_txt)
                    or _re.search(r'"element_id"\s*:\s*"(E\d+)"', human_txt)
                    or _re.search(r'\b(E16|E10|E09|E08)\b', human_txt)
                )
                tid = m_tid.group(1) if m_tid else "E08"
                owner.calls.append((sname, human_txt, list(messages)))
                if f"{tid}:{sname}" in owner.fail_for_target:
                    raise RuntimeError(owner.fail_for_target[f"{tid}:{sname}"])
                owner.call_records.append(
                    LLMCallRecord(
                        requested_model=owner.config.model,
                        returned_model=owner.config.model,
                        schema_name=sname,
                        reasoning_effort=None,
                        input_tokens=80,
                        output_tokens=40,
                        cached_input_tokens=0,
                        reasoning_tokens=0,
                        latency_seconds=0.02,
                        retry_count=0,
                        validation_failures=0,
                        estimated_cost_usd=0.0,
                        pricing_tier="mock",
                    )
                )
                name_map = {"E08": "Dişli", "E09": "Pompa", "E10": "Hazne", "E16": "Dişli"}
                tname = name_map.get(tid, tid)
                if sname == "HistoricalGeneralDefinitionLLMOutput":
                    # Find definition IDs present in prompt
                    import re

                    dids = [int(x) for x in _re.findall(r'(?:historical_)?definition_id["\']?\s*[:=]\s*(\d+)', human_txt)]
                    if not dids:
                        dids = [int(x) for x in _re.findall(r'def_id[=:\s]+(\d+)', human_txt)]
                    if not dids:
                        dids = [4055]
                    return HistoricalGeneralDefinitionLLMOutput(
                        target_element_id=tid,
                        target_element_name=tname,
                        evidence_sufficiency="sufficient" if len(dids) >= 2 else "partial",
                        general_technical_identity=f"{tname} genel teknik kimliği.",
                        general_functions=[
                            HistoricalGeneralPattern(
                                pattern_id="GF-1",
                                description=f"{tname} genel işlevi.",
                                epistemic_status="isolated_historical_observation",
                                support_level="possible_implementation",
                                supporting_definition_ids=[dids[0]],
                            )
                        ],
                        general_structural_patterns=[],
                        technical_terminology=[
                            HistoricalTermEntry(
                                preferred_term=tname.lower(),
                                supporting_definition_ids=[dids[0]],
                            )
                        ],
                        patent_writing_patterns=[],
                        candidate_general_definition_phrase=f"dönme/akış sağlayan genel {tname.lower()}",
                        historically_supported_alternatives=[],
                        applicability_conditions_and_limitations=[],
                        non_generalizable_historical_details=[],
                        historical_source_refs=[
                            HistoricalDefinitionRef(
                                ref_id=f"HREF-{i}",
                                historical_definition_id=did,
                                historical_patent_code="P0420",
                                historical_element_name=tname.lower(),
                            )
                            for i, did in enumerate(dids[:3], start=1)
                        ],
                        uncertainties=[],
                    )
                if sname == "CaseSpecificAdaptationLLMOutput":
                    return CaseSpecificAdaptationLLMOutput(
                        target_element_id=tid,
                        target_element_name=tname,
                        evidence_sufficiency="partial",
                        case_specific_adaptation_phrase=f"BBF içinde konumlanan {tname.lower()}",
                        characteristics=[
                            CaseCharacteristicItem(
                                characteristic_id="CH-1",
                                category="relative_positioning",
                                statement=f"{tname} buluş düzeneği içinde yer alır.",
                                evidence_ref_ids=["CREF-1"],
                                support_status="textually_supported",
                                observation_kind="direct_observation",
                            )
                        ],
                        relationships=[
                            UnsurRelationship(
                                relationship_id="REL-1",
                                target_element_id=tid,
                                related_element_ids=["E09" if tid == "E08" else "E08"],
                                related_element_names=["Pompa" if tid == "E08" else "Dişli"],
                                relationship_type="interacts_with",
                                turkish_description=f"{tname} diğer unsurla etkileşir.",
                                source_evidence_ref_ids=["CREF-1"],
                                evidence_modality="text",
                                support_status="textually_supported",
                            )
                        ],
                        source_evidence_refs=[
                            CaseEvidenceRef(
                                ref_id="CREF-1",
                                document_id="DOC-BBF-P0257",
                                source_location="p.1",
                                evidence_modality="text",
                                quote="Dişli ile pompa yağ tahliye haznesi içinde etkileşir.",
                            )
                        ],
                        detected_drawing_labels=[],
                        limitations_and_uncertainties=[],
                    )
                if sname == "TanimGenerationLLMOutput":
                    other = "E09" if tid == "E08" else "E08"
                    other_lbl = "Pompa" if tid == "E08" else "Dişli"
                    return TanimGenerationLLMOutput(
                        target_element_id=tid,
                        target_element_name=tname,
                        generation_status="generated",
                        synthesized_tanim_with_element_ids=(
                            f"{other_lbl} [{other}] ile etkileşen, buluş içinde konumlanan {tname.lower()} [{tid}]."
                        ),
                        used_general_definition_points=["GF-1"],
                        omitted_or_qualified_general_points=[],
                        used_case_specific_points=["CH-1"],
                        used_relationship_ids=["REL-1"],
                        synthesis_notes=[],
                        uncertainties=[],
                    )
                raise ValueError(f"Unexpected schema {sname}")

        return _Run()


class _FakeRetrievalService:
    """Mock WorkbenchRetrievalService counting patent & element calls and enforcing exclusions."""

    def __init__(
        self,
        *,
        patent_ranking: list[dict[str, Any]] | None = None,
        elem_candidates_by_target: dict[str, list[dict[str, Any]]] | None = None,
        fail_element_ids: set[str] | None = None,
        patent_cache_hit: bool = False,
        elem_cache_hit: bool = False,
    ) -> None:
        self.patent_calls: list[dict[str, Any]] = []
        self.element_calls: list[dict[str, Any]] = []
        self.fail_element_ids = set(fail_element_ids or ())
        self.patent_cache_hit = patent_cache_hit
        self.elem_cache_hit = elem_cache_hit
        self._patent_ranking = patent_ranking or [
            {"patent_id": 101, "patent_code": "P0420", "title": "Dişli mekanizması", "final_rank": 1},
            {"patent_id": 102, "patent_code": "P0102", "title": "Pompa düzeneği", "final_rank": 2},
            {"patent_id": 103, "patent_code": "P0103", "title": "Hazne sistemi", "final_rank": 3},
        ]
        self._elem_candidates_by_target = elem_candidates_by_target or {
            "E08": [
                {
                    "final_rank": 1,
                    "historical_element_id": 9001,
                    "historical_element_name": "kremayer dişli",
                    "historical_patent_id": 101,
                    "historical_patent_code": "P0420",
                    "definitions": [
                        {"definition_id": 4055, "definition": "Kremayer dişli birinci tanım."},
                        {"definition_id": 4061, "definition": "Kremayer dişli ikinci tanım."},
                        {"definition_id": 4062, "definition": "Kremayer dişli üçüncü tanım."},
                    ],
                },
                {
                    "final_rank": 2,
                    "historical_element_id": 9002,
                    "historical_element_name": "tahrik dişlisi",
                    "historical_patent_id": 102,
                    "historical_patent_code": "P0102",
                    "definitions": [
                        {"definition_id": 5001, "definition": "Tahrik dişlisi tork aktarır."},
                    ],
                },
                {
                    "final_rank": 3,
                    "historical_element_id": 9003,
                    "historical_element_name": "ayna dişli",
                    "historical_patent_id": 103,
                    "historical_patent_code": "P0103",
                    "definitions": [
                        {"definition_id": 6001, "definition": "Ayna dişli eksen değişimi sağlar."},
                    ],
                },
            ],
            "E09": [
                {
                    "final_rank": 1,
                    "historical_element_id": 9101,
                    "historical_element_name": "yağlama pompası",
                    "historical_patent_id": 102,
                    "historical_patent_code": "P0102",
                    "definitions": [
                        {"definition_id": 7001, "definition": "Basınçlı akışkan pompalayan pompa."},
                    ],
                }
            ],
            "E10": [
                {
                    "final_rank": 1,
                    "historical_element_id": 9201,
                    "historical_element_name": "yağ haznesi",
                    "historical_patent_id": 103,
                    "historical_patent_code": "P0103",
                    "definitions": [
                        {"definition_id": 8001, "definition": "Akışkan depolayan kapalı hazne."},
                    ],
                }
            ],
            "E16": [
                {
                    "final_rank": 1,
                    "historical_element_id": 9301,
                    "historical_element_name": "yan dişli",
                    "historical_patent_id": 101,
                    "historical_patent_code": "P0420",
                    "definitions": [
                        {"definition_id": 9001, "definition": "İkinci farklı dişli elemanı."},
                    ],
                }
            ],
        }

    def estimate_patent_remote_calls(self, approved_names, title, params, resolution):
        return {
            "stage_cache_status": "HIT" if self.patent_cache_hit else "MISS",
            "estimated_embedding_calls": 0 if self.patent_cache_hit else (1 if params.retrieval_strategy != "bm25" else 0),
            "estimated_bge_pairs_max": params.rerank_depth if params.enable_reranker else 0,
        }

    def run_patent_retrieval(self, approved_names, *, title, params, resolution, recorder, instance_fingerprint=None):
        self.patent_calls.append({"names": list(approved_names), "strategy": params.retrieval_strategy})
        excl = set(resolution.excluded_db_patent_ids)
        filtered = [r for r in self._patent_ranking if int(r["patent_id"]) not in excl]
        return {
            "scope": "patent",
            "params": params.to_dict(),
            "excluded_patent_ids": sorted(excl),
            "final_ranking": filtered,
            "cache_hit": self.patent_cache_hit,
        }

    def run_element_retrieval(
        self,
        targets,
        *,
        all_invention_elements,
        params,
        resolution,
        stage6_ranking,
        stage7_selected_ids,
        recorder,
        invention_scope_id,
        force_recompute=False,
        instance_fingerprint=None,
        on_target_complete=None,
    ):
        excl = set(resolution.excluded_db_patent_ids)
        scope_set = set(int(x) for x in stage7_selected_ids) if stage7_selected_ids else None
        per_id: dict[str, dict[str, Any]] = {}
        for t in targets:
            self.element_calls.append(
                {
                    "tid": t.target_element_id,
                    "scope_ids": list(stage7_selected_ids),
                    "strategy": params.retrieval_strategy,
                }
            )
            if t.target_element_id in self.fail_element_ids:
                raise ConnectionError("Remote Colab embedding endpoint unreachable (simulated).")
            raw_cands = self._elem_candidates_by_target.get(t.target_element_id, [])
            # Apply exclusions and scope BEFORE ranking (never after Top-K)
            eligible = [
                c
                for c in raw_cands
                if int(c["historical_patent_id"]) not in excl
                and (scope_set is None or int(c["historical_patent_id"]) in scope_set)
            ]
            rec = {
                "retrieval_run_id": f"ret-{t.target_element_id}-1",
                "invention_scope_id": invention_scope_id,
                "target_element_id": t.target_element_id,
                "target_element_name": t.target_element_name,
                "status": "completed",
                "semantic_query_formulation": params.query_formulation,
                "lexical_query_strategy": params.lexical_query_strategy,
                "candidate_representation": params.candidate_representation,
                "lexical_representation": params.lexical_representation,
                "scope_mode": params.scope_mode,
                "scope_label": f"manual_patents ({len(stage7_selected_ids)})" if stage7_selected_ids else params.scope_mode,
                "scope_patent_ids": list(stage7_selected_ids) or None,
                "excluded_patent_ids": sorted(excl),
                "config_fingerprint": params.config_fingerprint(),
                "retrieval_config": params.to_dict(),
                "final_ranking": eligible[: params.top_k],
                "cache_hit": self.elem_cache_hit,
                "dependency_snapshot": {
                    "target_element_id": t.target_element_id,
                    "target_element_name": t.target_element_name,
                    "all_invention_elements_hash": None,
                },
            }
            per_id[t.target_element_id] = rec
            if on_target_complete:
                on_target_complete(t.target_element_id, rec)
        return {"per_element_by_id": per_id, "summary_counts": {"completed": len(per_id), "total": len(targets), "cache_hits": 0, "failed": 0}}


def _make_p0257_session(*, session_id: str = "sess-p0257-45", duplicate_name: bool = False) -> WorkbenchSession:
    sess = WorkbenchSession(
        session_id=session_id,
        entry_mode="completed_case",
        source_patent_code="P0257",
        invention_title="Transmisyondaki durgun yağın tahliyesi",
        retrieval_input_provenance="ai_approved_hitl",
    )
    sess.leakage_resolution = {
        "source_patent_code": "P0257",
        "excluded_db_patent_ids": [96],
        "validation_status": "VERIFIED",
    }
    sess.intake_bundle = {
        "source_documents": [
            SourceDocument(
                document_id="DOC-BBF-P0257",
                document_type="bbf",
                title="BBF",
                text="Dişli ile pompa yağ tahliye haznesi içinde etkileşir. BBF_UNIQUE_MARKER_45",
                metadata={"file_name": "BBF_P0257.docx"},
            ).model_dump()
        ]
    }
    sess.invention_analysis = InventionAnalysisResult(
        invention_summary="Yağ tahliye düzeneği.",
        technical_problem="Durgun yağ birikmesi.",
        technical_solution="Dişli ve pompa ile yönlendirme.",
    ).model_dump()
    ev = [
        SourceEvidence(
            document_id="DOC-BBF-P0257",
            document_type="bbf",
            source_location="p.1",
            quote="Dişli ile pompa yağ tahliye haznesi içinde etkileşir.",
        )
    ]
    elems = [
        ExtractedElement(element_id="E08", canonical_name="Dişli", element_type="component", technical_role="Dönen dişli.", evidence=ev).model_dump(),
        ExtractedElement(element_id="E09", canonical_name="Pompa", element_type="component", technical_role="Yağ pompası.", evidence=ev).model_dump(),
        ExtractedElement(element_id="E10", canonical_name="Hazne", element_type="component", technical_role="Yağ haznesi.", evidence=ev).model_dump(),
    ]
    if duplicate_name:
        elems.append(
            ExtractedElement(element_id="E16", canonical_name="Dişli", element_type="component", technical_role="İkinci dişli.", evidence=ev).model_dump()
        )
    sess.approved_elements = elems
    sess.review_status = "approved"
    return sess


class TestPhase45AutomatedTanimWorkflow(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.cache = WorkbenchCacheStore(self.tmp_dir / "cache")
        self.state_dir = self.tmp_dir / "state_store"
        self.recorder = ExecutionTraceRecorder()
        self.h_cfg = HistoricalGeneralDefinitionConfig(provider="mock", model="mock-llm")
        self.c_cfg = CaseSpecificAdaptationConfig(provider="mock", model="mock-llm")
        self.s_cfg = TanimGenerationConfig(provider="mock", model="mock-llm")
        self.pat_params = default_mvp_patent_params()
        self.elem_params = default_mvp_element_params()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_wf(self, sess, targets, *, policy=None, ret_svc=None, llm=None, auth=True, force=(), elem_params=None):
        return run_automated_tanim_workflow(
            sess,
            targets,
            policy_config=policy or AutomatedTanimPolicyConfig(),
            patent_params=self.pat_params,
            element_params=elem_params or self.elem_params,
            historical_config=self.h_cfg,
            case_specific_config=self.c_cfg,
            synthesis_config=self.s_cfg,
            cache=self.cache,
            recorder=self.recorder,
            retrieval_service=ret_svc or _FakeRetrievalService(),
            historical_llm=llm,
            case_specific_llm=llm,
            synthesis_llm=llm,
            authorize_remote_calls=auth,
            force_recompute_target_ids=force,
            state_dir=self.state_dir,
        )

    # Checks 1, 3, 4, 18: single target, only selected processed, shared patent retrieval once, no auto approval
    def test_01_single_target_shared_once_no_auto_approval(self) -> None:
        sess = _make_p0257_session()
        ret_svc = _FakeRetrievalService()
        llm = _DynamicFakeLLM()
        ckpt = self._run_wf(sess, ["E08"], ret_svc=ret_svc, llm=llm)
        self.assertEqual(ckpt["workflow_status"], "awaiting_review")
        self.assertEqual(len(ret_svc.patent_calls), 1)
        self.assertEqual([c["tid"] for c in ret_svc.element_calls], ["E08"])
        self.assertIn("E08", sess.generated_tanims_by_id)
        self.assertNotIn("E09", sess.generated_tanims_by_id)
        self.assertEqual(ckpt["summary"]["auto_approved_count"], 0)
        self.assertNotIn("E08", sess.approved_tanims_by_id)

    # Checks 2, 4, 5, 6: multi-target, shared patent once, independent per-target retrieval, duplicate canonical names
    def test_02_multi_target_and_duplicate_canonical_names(self) -> None:
        sess = _make_p0257_session(duplicate_name=True)
        ret_svc = _FakeRetrievalService()
        llm = _DynamicFakeLLM()
        ckpt = self._run_wf(sess, ["E08", "E16"], ret_svc=ret_svc, llm=llm)
        self.assertEqual(len(ret_svc.patent_calls), 1)
        self.assertEqual([c["tid"] for c in ret_svc.element_calls], ["E08", "E16"])
        self.assertIn("E08", sess.generated_tanims_by_id)
        self.assertIn("E16", sess.generated_tanims_by_id)
        self.assertNotEqual(
            sess.selected_historical_definitions_by_id["E08"][0]["historical_definition_id"],
            sess.selected_historical_definitions_by_id["E16"][0]["historical_definition_id"],
        )
        self.assertEqual(ckpt["summary"]["completed_count"], 2)

    # Check 7: manual patent selection pause/resume (service checkpoint AND LangGraph interrupt)
    def test_03_manual_patent_selection_pause_and_resume(self) -> None:
        sess = _make_p0257_session()
        ret_svc = _FakeRetrievalService()
        llm = _DynamicFakeLLM()
        pol = AutomatedTanimPolicyConfig(patent_selection_policy="manual")
        ckpt = self._run_wf(sess, ["E08"], policy=pol, ret_svc=ret_svc, llm=llm)
        self.assertEqual(ckpt["workflow_status"], "awaiting_patent_selection")
        self.assertEqual(len(ret_svc.element_calls), 0)

        # User picks patent 102 and resumes
        sess.selected_patent_ids = [102]
        resumed = resume_automated_tanim_workflow(
            sess,
            policy_config=pol,
            patent_params=self.pat_params,
            element_params=self.elem_params,
            historical_config=self.h_cfg,
            case_specific_config=self.c_cfg,
            synthesis_config=self.s_cfg,
            cache=self.cache,
            recorder=self.recorder,
            retrieval_service=ret_svc,
            historical_llm=llm,
            case_specific_llm=llm,
            synthesis_llm=llm,
            authorize_remote_calls=True,
            state_dir=self.state_dir,
        )
        self.assertEqual(resumed["workflow_status"], "awaiting_review")
        self.assertEqual(len(ret_svc.patent_calls), 1)  # reused!
        self.assertEqual(ret_svc.element_calls[0]["scope_ids"], [102])

        # LangGraph native interrupt/resume check
        graph = build_automated_tanim_orchestration_graph(
            patent_retrieval_fn=lambda s: {"final_ranking": [{"patent_id": 101, "patent_code": "P0420"}]},
            element_retrieval_fn=lambda tid, sc, s: {"status": "completed", "final_ranking": [{"final_rank": 1, "historical_patent_id": 101, "historical_element_id": 1, "historical_element_name": "d", "historical_patent_code": "P0420", "definitions": [{"definition_id": 1, "definition": "tanım"}]}]},
            tanim_generation_fn=lambda tid, sels, s: {"generated_tanim": {"execution_status": "completed", "validation_status": "valid"}, "errors": {}},
            use_interrupts=True,
        )
        cfg = {"configurable": {"thread_id": "t-pat-int"}}
        out1 = graph.invoke(
            {
                "invention_scope_id": "s1",
                "approved_elements": [{"element_id": "E08", "canonical_name": "Dişli"}],
                "selected_target_ids": ["E08"],
                "policy_config": {"patent_selection_policy": "manual", "historical_selection_policy": "auto_top_n"},
            },
            config=cfg,
        )
        self.assertIn("__interrupt__", out1)
        out2 = graph.invoke(Command(resume={"selected_patent_ids": [101]}), config=cfg)
        self.assertEqual(out2["workflow_status"], "awaiting_review")

    # Check 8: manual historical selection pause/resume
    def test_04_manual_historical_selection_pause_and_resume(self) -> None:
        sess = _make_p0257_session()
        ret_svc = _FakeRetrievalService()
        llm = _DynamicFakeLLM()
        pol = AutomatedTanimPolicyConfig(historical_selection_policy="manual")
        ckpt = self._run_wf(sess, ["E08"], policy=pol, ret_svc=ret_svc, llm=llm)
        self.assertEqual(ckpt["workflow_status"], "awaiting_historical_selection")
        self.assertEqual(ckpt["paused_target_ids"], ["E08"])
        self.assertEqual(len(llm.calls), 0)

        # User supplies manual selection and resumes
        sess.set_target_selections(
            "E08",
            [
                SelectedHistoricalDefinitionRecord(
                    invention_scope_id=sess.session_id,
                    target_element_id="E08",
                    target_element_name="Dişli",
                    historical_definition_id=5001,
                    historical_element_id=9002,
                    historical_element_name="tahrik dişlisi",
                    historical_patent_id=102,
                    historical_patent_code="P0102",
                    definition_text="Tahrik dişlisi tork aktarır.",
                    retrieval_run_id="ret-E08-1",
                    selection_method="manual",
                ).model_dump()
            ],
        )
        resumed = resume_automated_tanim_workflow(
            sess,
            policy_config=pol,
            patent_params=self.pat_params,
            element_params=self.elem_params,
            historical_config=self.h_cfg,
            case_specific_config=self.c_cfg,
            synthesis_config=self.s_cfg,
            cache=self.cache,
            recorder=self.recorder,
            retrieval_service=ret_svc,
            historical_llm=llm,
            case_specific_llm=llm,
            synthesis_llm=llm,
            authorize_remote_calls=True,
            state_dir=self.state_dir,
        )
        self.assertEqual(resumed["workflow_status"], "awaiting_review")
        self.assertEqual(len(ret_svc.element_calls), 1)  # retrieval reused!

    # Checks 9 & 10: diverse Top-N selection policy, duplicate text prevention & Phase 4.4 P0420 diversity-unavailable note
    def test_05_auto_diverse_historical_selection_and_p0420_observation(self) -> None:
        ret_rec = {
            "retrieval_run_id": "r1",
            "final_ranking": _FakeRetrievalService()._elem_candidates_by_target["E08"],
        }
        sel = select_historical_definitions_by_policy(
            ret_rec,
            invention_scope_id="s1",
            target_element_id="E08",
            target_element_name="Dişli",
            policy="auto_top_n",
            top_n=3,
        )
        self.assertEqual(sel["policy_version"], HISTORICAL_SELECTION_POLICY_VERSION)
        self.assertEqual(sel["distinct_patent_count"], 3)
        self.assertEqual(sel["distinct_element_count"], 3)
        self.assertFalse(sel["is_human_approved"])

        # Duplicate normalized text & single-patent P0420 case (mirrors Phase 4.4)
        single_patent = {
            "retrieval_run_id": "r2",
            "final_ranking": [
                {
                    "final_rank": 1,
                    "historical_element_id": 9001,
                    "historical_element_name": "kremayer dişli",
                    "historical_patent_id": 101,
                    "historical_patent_code": "P0420",
                    "definitions": [
                        {"definition_id": 4055, "definition": "Kremayer dişli birinci tanım."},
                        {"definition_id": 4056, "definition": "  kremayer dişli   birinci tanım.  "},  # dup text!
                        {"definition_id": 4061, "definition": "Kremayer dişli ikinci tanım."},
                        {"definition_id": 4062, "definition": "Kremayer dişli üçüncü tanım."},
                    ],
                }
            ],
        }
        sel2 = select_historical_definitions_by_policy(
            single_patent,
            invention_scope_id="s1",
            target_element_id="E08",
            target_element_name="Dişli",
            policy="auto_top_n",
            top_n=3,
        )
        self.assertEqual(len(sel2["selected_records"]), 3)
        self.assertEqual(sel2["skipped_duplicates_count"], 1)
        self.assertEqual(sel2["distinct_patent_count"], 1)
        self.assertTrue(any("diversity unavailable" in n.lower() for n in sel2["diversity_notes"]))

    # Checks 11 & 12: reuse existing E08 (Dişli) result while adding E09 (Pompa) independently
    def test_06_reuse_disli_and_add_pompa_without_rerunning_disli(self) -> None:
        sess = _make_p0257_session()
        ret_svc = _FakeRetrievalService()
        llm = _DynamicFakeLLM()
        self._run_wf(sess, ["E08"], ret_svc=ret_svc, llm=llm)
        calls_after_e08 = len(llm.calls)
        pat_calls_after_e08 = len(ret_svc.patent_calls)

        # Now request E09 only -> patent retrieval NOT repeated, E08 NOT regenerated
        self._run_wf(sess, ["E09"], ret_svc=ret_svc, llm=llm)
        self.assertEqual(len(ret_svc.patent_calls), pat_calls_after_e08)
        self.assertEqual([c["tid"] for c in ret_svc.element_calls], ["E08", "E09"])
        self.assertGreater(len(llm.calls), calls_after_e08)
        self.assertIn("E08", sess.generated_tanims_by_id)
        self.assertIn("E09", sess.generated_tanims_by_id)
        # Verify E08 and E09 have distinct historical selections
        e08_dids = {s["historical_definition_id"] for s in sess.selected_historical_definitions_by_id["E08"]}
        e09_dids = {s["historical_definition_id"] for s in sess.selected_historical_definitions_by_id["E09"]}
        self.assertTrue(e08_dids.isdisjoint(e09_dids))

    # Checks 13 & 14: dependency invalidation & Branch A/B strict isolation
    def test_07_dependency_invalidation_and_branch_isolation(self) -> None:
        sess = _make_p0257_session()
        ret_svc = _FakeRetrievalService()
        llm = _DynamicFakeLLM()
        self._run_wf(sess, ["E08", "E09"], ret_svc=ret_svc, llm=llm)

        # Branch A must NEVER receive BBF unique marker; Branch B must NEVER receive historical def text
        for sname, raw_txt, _ in llm.calls:
            if sname == "HistoricalGeneralDefinitionLLMOutput":
                self.assertNotIn("BBF_UNIQUE_MARKER_45", raw_txt)
            elif sname == "CaseSpecificAdaptationLLMOutput":
                self.assertNotIn("Kremayer dişli", raw_txt)
                self.assertNotIn("Tahrik dişlisi", raw_txt)

        # Change E08 historical selection -> invalidates E08 A & C only; E08 B & E09 stay valid!
        orig_sel = sess.selected_historical_definitions_by_id["E08"][:1]
        sess.set_target_selections("E08", orig_sel)
        st = sess.compute_per_element_tanim_status()
        self.assertEqual(st["E08"]["general_def_status"], "stale")
        self.assertEqual(st["E08"]["case_specific_status"], "completed")
        self.assertEqual(st["E08"]["final_tanim_status"], "stale")
        self.assertEqual(st["E09"]["general_def_status"], "completed")
        self.assertEqual(st["E09"]["final_tanim_status"], "completed")

    # Checks 15, 16, 17, 19, 30: original preserved, deterministic ref render (0 LLM), unresolved warnings, human review, İstem export
    def test_08_references_review_preservation_and_istem_export(self) -> None:
        sess = _make_p0257_session()
        ret_svc = _FakeRetrievalService()
        llm = _DynamicFakeLLM()
        self._run_wf(sess, ["E08"], ret_svc=ret_svc, llm=llm)
        gen = sess.generated_tanims_by_id["E08"]
        self.assertTrue(gen["has_unresolved_references"])
        self.assertEqual(gen["validation_status"], "valid_with_warnings")
        calls_before = len(llm.calls)

        # Deterministic reference update -> 0 LLM calls!
        upd = apply_reference_mapping_updates(
            sess,
            [
                {"element_id": "E08", "canonical_name": "Dişli", "reference_number": "6", "status": "approved"},
                {"element_id": "E09", "canonical_name": "Pompa", "reference_number": "3", "status": "approved"},
            ],
            state_dir=self.state_dir,
        )
        self.assertEqual(len(llm.calls), calls_before)
        self.assertIn("E08", upd["rerendered_target_ids"])
        self.assertIn("[6]", sess.generated_tanims_by_id["E08"]["generated_tanim"])
        self.assertIn("[3]", sess.generated_tanims_by_id["E08"]["generated_tanim"])

        # Export before approval -> 0 approved records
        exp0 = export_approved_tanims_for_istem_generation(sess)
        self.assertEqual(exp0["approved_count"], 0)
        self.assertFalse(exp0["ready_for_istem_generation"])

        # Edit and approve -> original preserved separately
        apply_tanim_human_review(
            sess,
            target_element_id="E08",
            action="edit_and_approve",
            edited_tanim_text="Pompa [3] ile etkileşen geliştirilmiş dişli [6].",
            reviewer_role="domain_expert",
            state_dir=self.state_dir,
        )
        exp1 = export_approved_tanims_for_istem_generation(sess)
        self.assertEqual(exp1["approved_count"], 1)
        self.assertTrue(exp1["ready_for_istem_generation"])
        self.assertTrue(exp1["approved_tanims"][0]["was_human_edited"])
        self.assertNotEqual(
            exp1["approved_tanims"][0]["original_generated_tanim"],
            exp1["approved_tanims"][0]["final_approved_tanim"],
        )

    # Checks 20, 21, 22, 23, 24: single-target revision, failure isolation, resume, remote error, no silent fallback
    def test_09_failure_isolation_resume_single_revision_no_fallback(self) -> None:
        sess = _make_p0257_session()
        ret_svc = _FakeRetrievalService(fail_element_ids={"E09"})
        llm = _DynamicFakeLLM()
        ckpt = self._run_wf(sess, ["E08", "E09"], ret_svc=ret_svc, llm=llm)
        self.assertEqual(ckpt["workflow_status"], "completed_with_errors")
        self.assertIn("E08", sess.generated_tanims_by_id)
        self.assertEqual(ckpt["target_statuses_by_id"]["E09"], "failed")
        # No silent fallback from hybrid_rrf to bm25!
        self.assertTrue(all(c["strategy"] == "hybrid_rrf" for c in ret_svc.element_calls))

        # Resume after endpoint recovers -> E09 succeeds, E08 not duplicated
        ret_svc.fail_element_ids.clear()
        resumed = resume_automated_tanim_workflow(
            sess,
            policy_config=AutomatedTanimPolicyConfig(),
            patent_params=self.pat_params,
            element_params=self.elem_params,
            historical_config=self.h_cfg,
            case_specific_config=self.c_cfg,
            synthesis_config=self.s_cfg,
            cache=self.cache,
            recorder=self.recorder,
            retrieval_service=ret_svc,
            historical_llm=llm,
            case_specific_llm=llm,
            synthesis_llm=llm,
            authorize_remote_calls=True,
            state_dir=self.state_dir,
        )
        self.assertEqual(resumed["workflow_status"], "awaiting_review")
        self.assertIn("E09", sess.generated_tanims_by_id)

        # Single-target revision updates E08 ONLY
        e09_before = sess.generated_tanims_by_id["E09"]["tanim_run_id"]
        revise_single_target_tanim(
            sess,
            "E08",
            feedback="Daha öz bir ifade kullan.",
            synthesis_config=self.s_cfg,
            cache=self.cache,
            recorder=self.recorder,
            synthesis_llm=llm,
            state_dir=self.state_dir,
        )
        self.assertEqual(sess.generated_tanims_by_id["E09"]["tanim_run_id"], e09_before)

    # Check 25: remote authorization required (no automatic live calls)
    def test_10_requires_explicit_remote_authorization(self) -> None:
        sess = _make_p0257_session()
        with self.assertRaises(PermissionError):
            self._run_wf(sess, ["E08"], auth=False)

    # Checks 26, 27, 28: anti-leakage exclusions before ranking & cached candidate leakage rejection
    def test_11_anti_leakage_pre_ranking_and_cache_checks(self) -> None:
        # Patent ranking containing excluded patent 96 must raise!
        with self.assertRaises(ValueError):
            select_patent_scope_by_policy(
                [{"patent_id": 96, "patent_code": "P0257"}],
                policy="auto_top_n",
                top_n=5,
                excluded_patent_ids=[96],
            )
        # Cached historical candidate containing excluded patent 96 must raise!
        with self.assertRaises(ValueError):
            select_historical_definitions_by_policy(
                {"final_ranking": [{"historical_patent_id": 96, "definitions": [{"definition_id": 1, "definition": "leak"}]}]},
                invention_scope_id="s1",
                target_element_id="E08",
                target_element_name="Dişli",
                policy="auto_top_n",
                excluded_patent_ids=[96],
            )
        # Pre-ranking exclusion removes patent 96 before Top-K in FakeRetrievalService
        sess = _make_p0257_session()
        ret_svc = _FakeRetrievalService(
            patent_ranking=[
                {"patent_id": 96, "patent_code": "P0257", "final_rank": 1},
                {"patent_id": 101, "patent_code": "P0420", "final_rank": 2},
            ]
        )
        llm = _DynamicFakeLLM()
        self._run_wf(sess, ["E08"], ret_svc=ret_svc, llm=llm)
        self.assertEqual(sess.selected_patent_ids, [101])

    # Check 29 + checkpoint recovery + progress table + frozen prompt hashes
    def test_12_checkpoint_recovery_progress_rows_and_frozen_hashes(self) -> None:
        sess = _make_p0257_session()
        ret_svc = _FakeRetrievalService()
        llm = _DynamicFakeLLM()
        self._run_wf(sess, ["E08"], ret_svc=ret_svc, llm=llm)
        ckpt = load_automated_workflow_checkpoint(sess.session_id, state_dir=self.state_dir)
        self.assertIsNotNone(ckpt)

        # Fresh session recovers persisted state offline (0 API calls)
        fresh = _make_p0257_session(session_id=sess.session_id)
        recover_automated_session_artifacts(fresh, state_dir=self.state_dir)
        self.assertIn("E08", fresh.generated_tanims_by_id)
        rows = build_target_progress_rows(fresh)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["ID"], "E08")

        # Verify all 7 frozen prompts are untouched byte-for-byte
        for rel_path, expected_sha in FROZEN_PROMPT_HASHES.items():
            actual = hashlib.sha256(Path(rel_path).read_bytes()).hexdigest()
            self.assertEqual(actual, expected_sha, f"Frozen prompt changed: {rel_path}")


if __name__ == "__main__":
    unittest.main()
