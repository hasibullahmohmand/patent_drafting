"""Comprehensive unit tests for the Semantic Unsur Evaluation Upgrade (27+ test cases).

All LLM calls are mocked; no external API calls, PostgreSQL queries, or Colab endpoints are used.
Verifies frozen extraction prompt SHA-256 hashes remain untouched.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from pydantic import BaseModel

from apps.developer_workbench.services.cache_store import WorkbenchCacheStore
from apps.developer_workbench.services.evaluation_store import (
    compare_extraction_attempts,
    compute_semantic_eval_cache_key,
    list_evaluations_for_attempt,
    list_extraction_attempts,
    load_extraction_attempt,
    load_semantic_evaluation,
    run_and_cache_semantic_evaluation,
    save_extraction_attempt,
    update_attempt_post_hitl,
)
from packages.domain.unsur import (
    ExtractedElement,
    SourceDocument,
    SourceEvidence,
    UnsurExtractionResult,
)
from packages.evaluation.semantic_evaluator import (
    ALIGNMENT_ALGORITHM_VERSION,
    METRIC_PROTOCOL_VERSION,
    SEMANTIC_EVAL_SCHEMA_VERSION,
    STRICT_SEMANTIC_TP_CATEGORIES,
    TAXONOMY_VERSION,
    GroundTruthElement,
    GroundTruthReference,
    LLMAdditionalJudgment,
    LLMPairJudgment,
    UnsurSemanticAdjudicationLLMOutput,
    aggregate_semantic_evaluations,
    apply_human_evaluation_correction,
    compute_prf_metrics,
    export_semantic_evaluation_csv,
    export_semantic_evaluation_json,
    generate_candidate_pairs,
    load_ground_truth_reference,
    map_legacy_category,
    run_deterministic_semantic_evaluation,
    run_llm_semantic_adjudication,
    solve_global_one_to_one_assignment,
)
from packages.evaluation.unsur_comparison import compare_elements
from packages.prompts import list_all_registered_prompts
from packages.prompts.unsur_semantic_evaluation import (
    DEFAULT_SEMANTIC_EVAL_PROMPT_VERSION,
    build_unsur_semantic_evaluation_messages,
    compute_unsur_semantic_eval_prompt_sha256,
    load_unsur_semantic_evaluation_prompt,
)

# Frozen prompt hashes captured prior to the Semantic Unsur Evaluation Upgrade.
FROZEN_PROMPT_SHA256 = {
    "packages/prompts/unsur_extraction_v1.md": "7a79fa4e427b755ced21992394fc1d65ea24dbff594e2318766caa27609ef530",
    "packages/prompts/unsur_extraction_v2.md": "eff0c76836131ac8ec15c77d220ba4529ad641a175a8e2167a954f30ad3876f2",
}


class _MockStructuredRunnable:
    def __init__(self, parent: _MockJudgeLLM, schema: type[BaseModel]) -> None:
        self._parent = parent
        self._schema = schema

    def invoke(self, messages: list[object]) -> BaseModel:
        self._parent.calls.append(messages)
        assert self._schema is UnsurSemanticAdjudicationLLMOutput
        return self._parent._output


class _MockJudgeLLM:
    """Mock StructuredChatModel implementing ``with_structured_output``."""

    def __init__(self, output: UnsurSemanticAdjudicationLLMOutput) -> None:
        self._output = output
        self.calls: list[list[object]] = []

    def with_structured_output(self, schema: type[BaseModel]) -> _MockStructuredRunnable:
        return _MockStructuredRunnable(self, schema)


def _doc(doc_id: str, text: str, doc_type: str = "bbf") -> SourceDocument:
    return SourceDocument(
        document_id=doc_id,
        document_type=doc_type,
        title=doc_id,
        text=text,
    )


def _elem(
    eid: str,
    name: str,
    *,
    quote: str = "",
    doc_id: str = "DOC-1",
    merged_terms: list[str] | None = None,
    alternatives: list[str] | None = None,
    role: str = "",
    parent_id: str | None = None,
) -> ExtractedElement:
    ev = [
        SourceEvidence(
            document_id=doc_id,
            document_type="bbf",
            source_location="p.1",
            evidence_modality="text",
            quote=quote if quote else f"{name} [unverified]",
        )
    ]
    return ExtractedElement(
        element_id=eid,
        canonical_name=name,
        element_type="component",
        parent_element_id=parent_id,
        technical_role=role or name,
        merged_terms=merged_terms or [],
        alternatives=alternatives or [],
        evidence=ev,
    )


def _gt(
    elements: list[tuple[str, str]],
    *,
    patent_id: str = "PSYN",
    version: str = "GT-B",
) -> GroundTruthReference:
    elems = [
        GroundTruthElement(
            reference_number=ref,
            name=name,
            source=f"synthetic_spec.docx#ref {ref}",
        )
        for ref, name in elements
    ]
    return GroundTruthReference(
        patent_id=patent_id,
        gt_version=version,  # type: ignore[arg-type]
        gt_label=f"Synthetic {version}",
        source_documents=["synthetic_spec.docx"],
        elements=elems,
        element_count=len(elems),
        gt_hash=hashlib.sha256(str(elements).encode("utf-8")).hexdigest(),
    )


class TestSemanticEvaluationUpgrade(unittest.TestCase):
    # 1. Turkish normalized exact matching (no synonym substitution)
    def test_01_turkish_normalized_exact_match(self) -> None:
        docs = [_doc("DOC-1", "Sistemde dişli ve ana mahfaza yer alır.")]
        gt = _gt([("1", "Dişli"), ("2", "Ana mahfaza"), ("3", "Flanş")])
        ext = UnsurExtractionResult(
            elements=[
                _elem("E01", "DİŞLİ", quote="dişli"),
                _elem("E02", "Ana muhafaza", quote="ana mahfaza"),  # NOT exact match!
                _elem("E03", "Bağlantı flanşı", quote=""),
            ]
        )
        res = run_deterministic_semantic_evaluation(gt, ext, docs)
        self.assertEqual(res.exact_metrics.tp, 1)
        self.assertEqual(res.exact_metrics.fp, 2)
        self.assertEqual(res.exact_metrics.fn, 2)
        self.assertEqual(res.exact_metrics.precision_display, "33.3% (1/3)")
        self.assertEqual(res.exact_metrics.recall_display, "33.3% (1/3)")

    # 2. Semantic equivalence with different names
    def test_02_semantic_equivalence_different_names(self) -> None:
        docs = [_doc("DOC-1", "Ana muhafaza parçaları taşır.")]
        gt = _gt([("2", "Ana mahfaza")])
        ext = UnsurExtractionResult(elements=[_elem("E01", "Ana muhafaza", quote="Ana muhafaza")])
        res = run_deterministic_semantic_evaluation(gt, ext, docs)
        self.assertEqual(res.exact_metrics.tp, 0)
        self.assertEqual(res.expert_rows[0].automated_category, "SEMANTIC_EQUIVALENT")
        self.assertEqual(res.provisional_semantic_metrics.tp, 1)

    # 3. Identity-preserving abstraction differences (incl. Turkish -n + -u morphology)
    def test_03_identity_preserving_abstraction_difference(self) -> None:
        docs = [_doc("DOC-1", "Bağlantı flanşı ve kilit somunu ile akış yönlendirme kanalı.")]
        gt = _gt([("5", "Flanş"), ("10", "Somun"), ("601", "Kanal")])
        ext = UnsurExtractionResult(
            elements=[
                _elem("E01", "Bağlantı flanşı", quote="Bağlantı flanşı"),
                _elem("E02", "Kilit somunu", quote="kilit somunu"),
                _elem("E03", "Akış yönlendirme kanalı", quote="akış yönlendirme kanalı"),
            ]
        )
        res = run_deterministic_semantic_evaluation(gt, ext, docs)
        self.assertEqual(res.exact_metrics.tp, 0)
        self.assertEqual(res.provisional_semantic_metrics.tp, 3)
        cats = {r.expert_ref: r.automated_category for r in res.expert_rows}
        self.assertEqual(cats["5"], "IDENTITY_PRESERVING_ABSTRACTION_DIFFERENCE")
        self.assertEqual(cats["10"], "IDENTITY_PRESERVING_ABSTRACTION_DIFFERENCE")
        self.assertEqual(cats["601"], "IDENTITY_PRESERVING_ABSTRACTION_DIFFERENCE")

    # 4. Related terms representing different physical entities MUST NOT falsely match
    def test_04_related_terms_different_physical_entities(self) -> None:
        docs = [_doc("DOC-1", "Akışkan tahliye sistemi ve güç aktarım sistemi ayrı gruplardır.")]
        gt = _gt([("1", "Akışkan tahliye sistemi"), ("A", "Ana şaft")])
        ext = UnsurExtractionResult(
            elements=[
                _elem("E01", "Güç aktarım sistemi", quote="güç aktarım sistemi"),
                _elem("E02", "Pompa giriş mili", quote=""),
            ]
        )
        res = run_deterministic_semantic_evaluation(gt, ext, docs)
        self.assertEqual(res.provisional_semantic_metrics.tp, 0)
        self.assertNotIn(
            res.expert_rows[0].automated_category,
            STRICT_SEMANTIC_TP_CATEGORIES,
        )

    # 5. Multiple competing candidates exposed for one expert element
    def test_05_competing_candidates_for_one_expert(self) -> None:
        docs = [_doc("DOC-1", "Hazne mahfazası içinde yağ toplama haznesi bulunur.")]
        gt = _gt([("4", "Hazne")])
        ext = UnsurExtractionResult(
            elements=[
                _elem("E03", "Hazne mahfazası", quote="Hazne mahfazası"),
                _elem("E16", "Yağ toplama haznesi", quote="yağ toplama haznesi"),
            ]
        )
        res = run_deterministic_semantic_evaluation(gt, ext, docs)
        row = res.expert_rows[0]
        self.assertEqual(row.automated_ai_element_id, "E16")
        self.assertGreaterEqual(len(row.competing_candidates), 2)
        self.assertGreater(
            row.competing_candidates[0].candidate_score,
            row.competing_candidates[1].candidate_score,
        )

    # 6. Global one-to-one assignment via Hungarian algorithm
    def test_06_global_hungarian_assignment(self) -> None:
        # Row 0 prefers col 0 (0.9) vs col 1 (0.8); Row 1 can ONLY match col 0 (0.85) vs col 1 (0.0).
        # Greedy picks (0->0, 1->unmatched) = 0.9; Hungarian picks (0->1, 1->0) = 1.65!
        pairs = solve_global_one_to_one_assignment([[0.9, 0.8], [0.85, 0.0]])
        self.assertEqual(pairs, {0: 1, 1: 0})

    # 7. Prevention of greedy incorrect alignment (Hazne vs Hazne mahfazası)
    def test_07_prevents_greedy_steal(self) -> None:
        gt = _gt([("4", "Hazne"), ("8", "Kanatçık")])
        ext = UnsurExtractionResult(
            elements=[
                _elem("E03", "Hazne mahfazası"),
                _elem("E09", "Akış basınçlandırma elemanı", merged_terms=[]),
                _elem("E14", "Sabit akış yönlendirme kanatçığı"),
                _elem("E16", "Yağ toplama haznesi"),
            ]
        )
        res = run_deterministic_semantic_evaluation(gt, ext, [])
        by_ref = {r.expert_ref: r.automated_ai_element_id for r in res.expert_rows}
        self.assertEqual(by_ref["4"], "E16")
        self.assertEqual(by_ref["8"], "E14")

    # 8. Duplicate AI elements cannot inflate Recall
    def test_08_duplicate_ai_elements_do_not_inflate_recall(self) -> None:
        gt = _gt([("6", "Dişli")])
        ext = UnsurExtractionResult(
            elements=[
                _elem("E01", "Dişli"),
                _elem("E02", "Dişli"),
                _elem("E03", "Tahrik dişlisi"),
            ]
        )
        res = run_deterministic_semantic_evaluation(gt, ext, [])
        self.assertEqual(res.provisional_semantic_metrics.tp, 1)
        self.assertEqual(res.provisional_semantic_metrics.fn, 0)
        self.assertEqual(res.provisional_semantic_metrics.fp, 2)
        self.assertEqual(res.provisional_semantic_metrics.recall, 1.0)
        self.assertAlmostEqual(res.provisional_semantic_metrics.precision or 0.0, 1 / 3, places=4)

    # 9. One-to-many granularity relationship surfaced separately
    def test_09_one_to_many_granularity_detected(self) -> None:
        gt = _gt([("201", "Birinci mahfaza"), ("202", "İkinci mahfaza")])
        ext = UnsurExtractionResult(elements=[_elem("E01", "Hazne mahfazası")])
        res = run_deterministic_semantic_evaluation(gt, ext, [])
        self.assertGreaterEqual(len(res.one_to_many_groups), 1)
        self.assertLessEqual(res.provisional_semantic_metrics.tp, 1)

    # 10. Many-to-one granularity relationship surfaced separately
    def test_10_many_to_one_granularity_detected(self) -> None:
        gt = _gt([("9", "Açıklık")])
        ext = UnsurExtractionResult(
            elements=[
                _elem("E12", "Hazne mahfazası açıklığı"),
                _elem("E15", "Ana muhafaza açıklığı"),
            ]
        )
        res = run_deterministic_semantic_evaluation(gt, ext, [])
        self.assertEqual(len(res.many_to_one_groups), 1)
        self.assertEqual(res.provisional_semantic_metrics.tp, 1)

    # 11. Additional supported elements (verified quote in source doc)
    def test_11_additional_supported_element(self) -> None:
        docs = [_doc("DOC-1", "Sistemde talaş dedektörü ve bilyalı rulman yer alır.")]
        gt = _gt([("6", "Dişli")])
        ext = UnsurExtractionResult(
            elements=[
                _elem("E01", "Dişli"),
                _elem("E02", "Talaş dedektörü", quote="talaş dedektörü"),
            ]
        )
        res = run_deterministic_semantic_evaluation(gt, ext, docs)
        self.assertEqual(res.provisional_semantic_metrics.fp, 1)  # still FP against expert list
        self.assertEqual(res.additional_ai_rows[0].automated_category, "ADDITIONAL_SUPPORTED")
        self.assertEqual(res.source_groundedness_summary["source_supported_ai_elements"], 2)

    # 12. Unsupported elements (no verified quote)
    def test_12_unsupported_element(self) -> None:
        docs = [_doc("DOC-1", "Sadece dişli mevcuttur.")]
        gt = _gt([("6", "Dişli")])
        ext = UnsurExtractionResult(
            elements=[
                _elem("E01", "Dişli", quote="dişli"),
                _elem("E02", "Hayali bileşen", quote="böyle bir parça belgede yok"),
            ]
        )
        res = run_deterministic_semantic_evaluation(gt, ext, docs)
        self.assertEqual(res.additional_ai_rows[0].automated_category, "UNSUPPORTED")

    # 13. Uncertain match via mocked LLM judge (never forced as TP)
    def test_13_uncertain_match_via_mock_llm(self) -> None:
        docs = [_doc("DOC-1", "Belirsiz parça detayı eksik.")]
        gt = _gt([("A", "Ana şaft")])
        ext = UnsurExtractionResult(elements=[_elem("E18", "Pompa giriş mili", quote="Belirsiz parça")])
        mock_out = UnsurSemanticAdjudicationLLMOutput(
            patent_id="PSYN",
            expert_judgments=[
                LLMPairJudgment(
                    expert_ref="A",
                    expert_name="Ana şaft",
                    selected_ai_element_id="E18",
                    match_category="UNCERTAIN",
                    source_availability="uncertain",
                    confidence="LOW",
                    explanation="İki farklı şaft olup olmadığı metinden kesinleştirilemedi.",
                )
            ],
            additional_ai_judgments=[
                LLMAdditionalJudgment(
                    ai_element_id="E18",
                    match_category="UNCERTAIN",
                    confidence="LOW",
                    explanation="Ana şaftla aynı fiziksel parça olduğu belirsiz.",
                )
            ],
        )
        mock_llm = _MockJudgeLLM(mock_out)
        res = run_llm_semantic_adjudication(gt, ext, docs, mock_llm, provider="mock", model="mock-judge")
        self.assertEqual(len(mock_llm.calls), 1)
        self.assertEqual(res.expert_rows[0].automated_category, "UNCERTAIN")
        self.assertEqual(res.provisional_semantic_metrics.tp, 0)
        self.assertIsNone(res.human_confirmed_semantic_metrics)

    # 14. Precision, Recall and F1 math
    def test_14_prf_math(self) -> None:
        m = compute_prf_metrics(tp=14, fp=6, fn=6)
        self.assertEqual(m.fp, 6)
        self.assertEqual(m.fn, 6)
        self.assertAlmostEqual(m.precision or 0.0, 0.70, places=4)
        self.assertAlmostEqual(m.recall or 0.0, 0.70, places=4)
        self.assertAlmostEqual(m.f1 or 0.0, 0.70, places=4)
        self.assertEqual(m.recall_display, "70.0% (14/20)")

    # 15. Empty-list metric handling
    def test_15_empty_list_metrics(self) -> None:
        m = compute_prf_metrics(tp=0, fp=0, fn=0)
        self.assertIsNone(m.precision)
        self.assertIsNone(m.recall)
        self.assertIsNone(m.f1)
        self.assertEqual(m.precision_display, "N/A (0/0)")
        self.assertEqual(m.f1_display, "N/A")

    # 16. GT-A (Excel) and GT-B (Tarifname) strict separation
    def test_16_gt_a_and_gt_b_separation(self) -> None:
        gt_b = load_ground_truth_reference("P0257", gt_version="GT-B")
        gt_a = load_ground_truth_reference("P0257", gt_version="GT-A")
        self.assertEqual(gt_b.gt_version, "GT-B")
        self.assertEqual(gt_a.gt_version, "GT-A")
        self.assertEqual(gt_b.element_count, 20)
        self.assertEqual(gt_a.element_count, 19)
        self.assertNotEqual(gt_b.gt_hash, gt_a.gt_hash)

    # 17. Provisional vs human-confirmed metrics separation
    def test_17_provisional_vs_human_confirmed(self) -> None:
        gt = _gt([("1", "Dişli")])
        ext = UnsurExtractionResult(elements=[_elem("E01", "Dişli")])
        ev = run_deterministic_semantic_evaluation(gt, ext, [])
        self.assertEqual(ev.provisional_semantic_metrics.tp, 1)
        self.assertIsNone(ev.human_confirmed_semantic_metrics)
        self.assertEqual(ev.human_review_status, "pending")

        approved = apply_human_evaluation_correction(ev, row_key="", approve_all=True)
        self.assertIsNotNone(approved.human_confirmed_semantic_metrics)
        assert approved.human_confirmed_semantic_metrics is not None
        self.assertEqual(approved.human_confirmed_semantic_metrics.tp, 1)
        self.assertEqual(approved.human_review_status, "approved")

    # 18. Human correction, conflict blocking & metric recalculation
    def test_18_human_correction_conflict_block_and_recalc(self) -> None:
        gt = _gt([("1", "Dişli"), ("2", "Mil")])
        ext = UnsurExtractionResult(elements=[_elem("E01", "Dişli"), _elem("E02", "Şaft")])
        ev = run_deterministic_semantic_evaluation(gt, ext, [])
        # Conflict: assigning E01 (already strict TP for ref 1) as strict TP for ref 2 must fail!
        with self.assertRaises(ValueError):
            apply_human_evaluation_correction(
                ev,
                row_kind="expert",
                row_key="2",
                new_category="SEMANTIC_EQUIVALENT",
                new_ai_element_id="E01",
                new_ai_name="Dişli",
            )
        # Valid correction: assign E02 -> Mil
        ev2 = apply_human_evaluation_correction(
            ev,
            row_kind="expert",
            row_key="2",
            new_category="SEMANTIC_EQUIVALENT",
            new_ai_element_id="E02",
            new_ai_name="Şaft",
            human_notes="Aynı mil parçası",
            approve_row=True,
        )
        # Automated original MUST remain untouched!
        r2 = next(r for r in ev2.expert_rows if r.expert_ref == "2")
        self.assertEqual(r2.automated_category, "MISSING")
        self.assertEqual(r2.human_category, "SEMANTIC_EQUIVALENT")
        self.assertEqual(r2.human_review_status, "corrected")
        # Approve ref 1 as well -> human-confirmed TP becomes 2
        ev3 = apply_human_evaluation_correction(ev2, row_kind="expert", row_key="1", approve_row=True)
        assert ev3.human_confirmed_semantic_metrics is not None
        self.assertEqual(ev3.human_confirmed_semantic_metrics.tp, 2)

    # 19. Immutable extraction attempt history (never overwrites)
    def test_19_immutable_attempt_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "attempts"
            docs = [_doc("DOC-1", "Dişli mevcuttur.")]
            ext = UnsurExtractionResult(elements=[_elem("E01", "Dişli", quote="Dişli")])
            a1 = save_extraction_attempt(
                raw_extraction=ext.model_dump(),
                source_documents=docs,
                patent_code="PSYN",
                extraction_config={"model": "m1", "prompt_version": "v2"},
                attempts_dir=tdir,
            )
            a2 = save_extraction_attempt(
                raw_extraction=ext.model_dump(),
                source_documents=docs,
                patent_code="PSYN",
                extraction_config={"model": "m1", "prompt_version": "v2"},
                attempts_dir=tdir,
            )
            self.assertNotEqual(a1.attempt_id, a2.attempt_id)
            listed = list_extraction_attempts("PSYN", attempts_dir=tdir)
            self.assertEqual(len(listed), 2)

    # 20. Original vs post-HITL evaluation separation
    def test_20_original_vs_post_hitl_separation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "attempts"
            docs = [_doc("DOC-1", "Dişli mevcuttur.")]
            ext = UnsurExtractionResult(elements=[_elem("E01", "Dişli", quote="Dişli")])
            a1 = save_extraction_attempt(
                raw_extraction=ext.model_dump(),
                source_documents=docs,
                patent_code="PSYN",
                attempts_dir=tdir,
            )
            updated = update_attempt_post_hitl(
                a1.attempt_id,
                [{"element_id": "E01", "canonical_name": "Dişli", "element_type": "component"}, {"element_id": "E02", "canonical_name": "Yeni Parça", "element_type": "component"}],
                patent_code="PSYN",
                source_documents=docs,
                attempts_dir=tdir,
            )
            reloaded = load_extraction_attempt(a1.attempt_id, patent_code="PSYN", attempts_dir=tdir)
            self.assertEqual(len(reloaded.raw_extraction["elements"]), 1)
            self.assertEqual(len(updated.post_hitl_approved_elements or []), 2)

    # 21. Evaluation caching & invalidation (all reproducibility dimensions)
    def test_21_evaluation_cache_and_invalidation(self) -> None:
        gt = _gt([("1", "Dişli")])
        ext = UnsurExtractionResult(elements=[_elem("E01", "Dişli")])
        k1 = compute_semantic_eval_cache_key(
            extraction_content_hash="abc123",
            attempt_id="att-1",
            gt_version=gt.gt_version,
            gt_hash=gt.gt_hash,
            source_context_hash="src1",
            evaluation_mode="deterministic_local",
            eval_prompt_hash=None,
            eval_provider="local",
            eval_model="deterministic_local",
        )
        k2 = compute_semantic_eval_cache_key(
            extraction_content_hash="abc123",
            attempt_id="att-1",
            gt_version=gt.gt_version,
            gt_hash=gt.gt_hash,
            source_context_hash="src1",
            evaluation_mode="deterministic_local",
            eval_prompt_hash=None,
            eval_provider="local",
            eval_model="deterministic_local",
        )
        k3 = compute_semantic_eval_cache_key(
            extraction_content_hash="abc123",
            attempt_id="att-1",
            gt_version=gt.gt_version,
            gt_hash=gt.gt_hash,
            source_context_hash="src1",
            evaluation_mode="llm_assisted",
            eval_prompt_hash="p-hash",
            eval_provider="openai",
            eval_model="other-model",
        )
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)

        with tempfile.TemporaryDirectory() as tmp:
            cache = WorkbenchCacheStore(Path(tmp) / "cache")
            ed = Path(tmp) / "evals"
            r1 = run_and_cache_semantic_evaluation(
                attempt_id="att-1", gt_ref=gt, raw_extraction=ext.model_dump(), source_documents=[], cache=cache, evals_dir=ed
            )
            self.assertFalse(r1.cache_hit)
            r2 = run_and_cache_semantic_evaluation(
                attempt_id="att-1", gt_ref=gt, raw_extraction=ext.model_dump(), source_documents=[], cache=cache, evals_dir=ed
            )
            self.assertTrue(r2.cache_hit)
            self.assertEqual(len(list_evaluations_for_attempt("att-1", evals_dir=ed)), 1)
            loaded = load_semantic_evaluation("att-1", r1.eval_run_id, evals_dir=ed)
            self.assertEqual(loaded.eval_run_id, r1.eval_run_id)

    # 22. Evaluation prompt versioning & v1 freeze protection
    def test_22_evaluation_prompt_versioning_and_freeze(self) -> None:
        loaded = load_unsur_semantic_evaluation_prompt(DEFAULT_SEMANTIC_EVAL_PROMPT_VERSION)
        self.assertEqual(loaded.version, "v1")
        self.assertIn("fiziksel", loaded.system_prompt.lower())
        # Frozen v1 ignores custom_prompts override attempts
        v1_sha = compute_unsur_semantic_eval_prompt_sha256("v1")
        self.assertEqual(
            compute_unsur_semantic_eval_prompt_sha256("v1", custom_prompts={"v1": "override attempt"}),
            v1_sha,
        )
        # run_llm_semantic_adjudication explicitly refuses custom_prompt_text on frozen v1
        mock_out = UnsurSemanticAdjudicationLLMOutput(patent_id="PSYN")
        with self.assertRaises(ValueError):
            run_llm_semantic_adjudication(
                _gt([("1", "Dişli")]),
                UnsurExtractionResult(elements=[_elem("E01", "Dişli")]),
                [],
                _MockJudgeLLM(mock_out),
                prompt_version="v1",
                custom_prompt_text="override attempt",
            )
        custom = load_unsur_semantic_evaluation_prompt(
            "custom_exp",
            custom_prompts={"custom_exp": "Özel değerlendirme talimatı"},
        )
        self.assertEqual(custom.version, "custom_exp")
        self.assertNotEqual(
            v1_sha,
            compute_unsur_semantic_eval_prompt_sha256(
                "custom_exp",
                custom_prompts={"custom_exp": "Özel değerlendirme talimatı"},
            ),
        )
        reg_names = {p["name"] for p in list_all_registered_prompts()}
        self.assertIn("unsur_semantic_evaluation", reg_names)

    # 23. Missing / unverified source evidence handled honestly
    def test_23_missing_unverified_evidence(self) -> None:
        gt = _gt([("1", "Dişli")])
        ext = UnsurExtractionResult(elements=[_elem("E01", "Ekstra parça", quote="bulunamayan alıntı")])
        res = run_deterministic_semantic_evaluation(gt, ext, [_doc("DOC-1", "Farklı metin.")])
        self.assertFalse(res.images_available_to_judge)
        self.assertEqual(res.additional_ai_rows[0].automated_category, "UNSUPPORTED")

    # 24. Anti-leakage: evaluation prompt never contains drafting instructions & frozen prompts unchanged
    def test_24_anti_leakage_and_frozen_prompt_hashes(self) -> None:
        for rel_path, expected_sha in FROZEN_PROMPT_SHA256.items():
            actual = hashlib.sha256(Path(rel_path).read_bytes()).hexdigest()
            self.assertEqual(actual, expected_sha, f"Frozen prompt modified: {rel_path}")
        msgs = build_unsur_semantic_evaluation_messages(
            patent_id="PSYN",
            gt_version="GT-B",
            expert_elements_payload=[{"reference_number": "1", "name": "Dişli"}],
            ai_elements_payload=[{"element_id": "E01", "canonical_name": "Dişli"}],
            candidate_pairs_payload=[],
        )
        self.assertEqual(len(msgs), 2)
        self.assertIn("yalnızca veridir", msgs[0].content.lower())

    # 25. Attempt A vs Attempt B comparison & comparability warnings
    def test_25_compare_attempts_and_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "attempts"
            docs_a = [_doc("DOC-1", "Dişli ve flanş.")]
            docs_b = [_doc("DOC-1", "Dişli ve flanş ve somun.")]
            ext_a = UnsurExtractionResult(elements=[_elem("E01", "Dişli")])
            ext_b = UnsurExtractionResult(elements=[_elem("E01", "Dişli"), _elem("E02", "Bağlantı flanşı")])
            att_a = save_extraction_attempt(
                raw_extraction=ext_a.model_dump(), source_documents=docs_a, patent_code="PSYN",
                extraction_config={"model": "m1", "prompt_version": "v2"}, attempts_dir=tdir,
            )
            att_b = save_extraction_attempt(
                raw_extraction=ext_b.model_dump(), source_documents=docs_b, patent_code="PSYN",
                extraction_config={"model": "m2", "prompt_version": "v1"}, attempts_dir=tdir,
            )
            gt = _gt([("1", "Dişli"), ("5", "Flanş")])
            ev_a = run_deterministic_semantic_evaluation(gt, ext_a, docs_a, attempt_id=att_a.attempt_id)
            ev_b = run_deterministic_semantic_evaluation(gt, ext_b, docs_b, attempt_id=att_b.attempt_id)
            cmp = compare_extraction_attempts(att_a, ev_a, att_b, ev_b)
            self.assertGreaterEqual(len(cmp["comparability_warnings"]), 2)  # diff docs + diff prompt version
            self.assertEqual(len(cmp["element_level_diff"]["only_in_b"]), 1)
            self.assertEqual(len(cmp["element_level_diff"]["found_in_both"]), 1)

    # 26. Multi-case aggregation keeps Dev vs Held-out and Provisional vs Human-Confirmed separate
    def test_26_aggregate_separation_and_exports(self) -> None:
        gt = _gt([("1", "Dişli")])
        ext = UnsurExtractionResult(elements=[_elem("E01", "Dişli")])
        ev_dev = run_deterministic_semantic_evaluation(gt, ext, [])
        ev_ho = apply_human_evaluation_correction(ev_dev, row_key="", approve_all=True)
        agg = aggregate_semantic_evaluations(
            [ev_dev, ev_ho],
            split_labels_by_patent={"PSYN": "dev"},
        )
        self.assertIn("dev|provisional|GT-B", agg["groups"])
        self.assertIn("dev|human_confirmed|GT-B", agg["groups"])
        self.assertEqual(agg["groups"]["dev|provisional|GT-B"]["patent_count"], 1)
        self.assertEqual(agg["groups"]["dev|human_confirmed|GT-B"]["patent_count"], 1)
        csv_text = export_semantic_evaluation_csv(ev_dev)
        self.assertTrue(csv_text.startswith("\ufeff"))
        parsed_json = json.loads(export_semantic_evaluation_json(ev_dev))
        self.assertEqual(parsed_json["schema_version"], SEMANTIC_EVAL_SCHEMA_VERSION)
        self.assertEqual(parsed_json["alignment_algorithm_version"], ALIGNMENT_ALGORITHM_VERSION)
        self.assertEqual(parsed_json["taxonomy_version"], TAXONOMY_VERSION)
        self.assertEqual(parsed_json["metric_protocol_version"], METRIC_PROTOCOL_VERSION)

    # 27. Backward compatibility with legacy taxonomy labels & compare_elements
    def test_27_backward_compatibility(self) -> None:
        self.assertEqual(map_legacy_category("EXACT_MATCH"), "EXACT_MATCH")
        self.assertEqual(map_legacy_category("CONFIRMED_SEMANTIC_MATCH"), "SEMANTIC_EQUIVALENT")
        self.assertEqual(
            map_legacy_category("ABSTRACTION_DIFFERENCE"),
            "IDENTITY_PRESERVING_ABSTRACTION_DIFFERENCE",
        )
        self.assertEqual(map_legacy_category("MISSING_FROM_AI"), "MISSING")
        gt = _gt([("1", "Dişli")])
        ext = UnsurExtractionResult(elements=[_elem("E01", "Dişli")])
        legacy = compare_elements(gt.to_expert_reference(), ext, [])
        self.assertEqual(legacy.exact_metrics.tp, 1)


if __name__ == "__main__":
    unittest.main()
