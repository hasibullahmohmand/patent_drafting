"""Unit tests for Phase 2.2 OpenAI GPT-6.1 Terra adapter and evaluation suite."""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any, Sequence
import unittest
from unittest import mock

from langchain_core.messages import BaseMessage
from openai.lib._pydantic import to_strict_json_schema

from packages.domain.unsur import (
    ExtractedElement,
    InventionAnalysisResult,
    SourceDocument,
    SourceEvidence,
    UnsurExtractionResult,
)
from packages.evaluation.unsur_cases import (
    SUPPORTED_PATENT_IDS,
    ExpertElement,
    ExpertReference,
    assert_allowed_model_input_path,
    load_patent_evaluation_case,
)
from packages.evaluation.unsur_comparison import (
    compare_elements,
    compute_aggregate_metrics,
    validate_source_evidence,
)
from packages.evaluation.unsur_runner import (
    evaluate_patent_case,
    main as runner_main,
    write_evaluation_artifacts,
)
from packages.models.llms.base import LLMConfig, create_chat_model, load_llm_config
from packages.models.llms.openai_adapter import (
    DEFAULT_OPENAI_MODEL,
    OpenAIStructuredChatModel,
    _build_chat_openai_kwargs,
    create_openai_chat_model,
    estimate_openai_cost,
)


def _ev(
    doc_id: str = "DOC-1",
    doc_type: str = "bbf",
    loc: str = "Bölüm C / Unsur 1",
    quote: str = "Ana mahfaza üzerinde pompa yer alır.",
) -> SourceEvidence:
    return SourceEvidence(
        document_id=doc_id,
        document_type=doc_type,
        source_location=loc,
        quote=quote,
    )


class _FakeStructuredRunnable:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload
        self.received_config: dict[str, Any] | None = None

    def invoke(
        self,
        messages: Sequence[BaseMessage],
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        del messages
        self.received_config = config
        return self._payload


class _FakeChatOpenAI:
    def __init__(self, payloads: dict[type[Any], dict[str, Any]]) -> None:
        self._payloads = payloads
        self.last_kwargs: dict[str, Any] | None = None
        self.last_runnable: _FakeStructuredRunnable | None = None

    def with_structured_output(
        self,
        schema: type[Any],
        *,
        method: str,
        strict: bool,
        include_raw: bool,
    ) -> _FakeStructuredRunnable:
        self.last_kwargs = {
            "schema": schema,
            "method": method,
            "strict": strict,
            "include_raw": include_raw,
        }
        runnable = _FakeStructuredRunnable(self._payloads[schema])
        self.last_runnable = runnable
        return runnable


class TestOpenAIAdapter(unittest.TestCase):
    def test_build_kwargs_responses_api_reasoning_and_temperature_rules(self) -> None:
        cfg_default = LLMConfig(
            provider="openai",
            model=DEFAULT_OPENAI_MODEL,
            temperature=0.2,
            max_tokens=4096,
            timeout_seconds=90.0,
            max_retries=3,
        )
        kwargs = _build_chat_openai_kwargs(cfg_default, api_key="sk-secret-value")
        self.assertEqual(kwargs["model"], "gpt-6.1-terra")
        self.assertTrue(kwargs["use_responses_api"])
        self.assertFalse(kwargs["store"])
        self.assertEqual(kwargs["reasoning"], {"effort": "medium"})
        self.assertEqual(kwargs["max_tokens"], 4096)
        self.assertEqual(kwargs["timeout"], 90.0)
        self.assertEqual(kwargs["max_retries"], 3)
        # Active reasoning must NOT send temperature.
        self.assertNotIn("temperature", kwargs)
        self.assertNotIn("base_url", kwargs)

        # temperature IS allowed when reasoning effort is 'none'.
        cfg_none = LLMConfig(
            provider="openai",
            model=DEFAULT_OPENAI_MODEL,
            reasoning_effort="none",
            temperature=0.0,
        )
        kwargs_none = _build_chat_openai_kwargs(cfg_none, api_key="sk-secret-value")
        self.assertEqual(kwargs_none["reasoning"], {"effort": "none"})
        self.assertEqual(kwargs_none["temperature"], 0.0)

    def test_rejects_empty_model_invalid_effort_and_missing_api_key(self) -> None:
        with self.assertRaises(ValueError):
            _build_chat_openai_kwargs(
                LLMConfig(provider="openai", model=""),
                api_key="sk-secret",
            )

        with self.assertRaises(ValueError):
            _build_chat_openai_kwargs(
                LLMConfig(provider="openai", model=DEFAULT_OPENAI_MODEL, reasoning_effort="ultra"),
                api_key="sk-secret",
            )

        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
            with self.assertRaises(ValueError) as ctx:
                create_openai_chat_model(
                    LLMConfig(provider="openai", model=DEFAULT_OPENAI_MODEL),
                    env_file="__missing__.env",
                )
        self.assertIn("OPENAI_API_KEY", str(ctx.exception))

        # Provider dispatch keeps non-openai deferred.
        with self.assertRaises(NotImplementedError):
            create_chat_model(LLMConfig(provider="anthropic", model="some-model"))

    def test_load_llm_config_supports_phase2_2_env_vars(self) -> None:
        env = {
            "LLM_PROVIDER": "openai",
            "LLM_MODEL": "gpt-6.1-terra",
            "LLM_REASONING_EFFORT": "high",
            "LLM_MAX_RETRIES": "4",
            "LLM_STORE": "false",
            "LLM_USE_RESPONSES_API": "true",
            "LLM_TEMPERATURE": "",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            cfg = load_llm_config(env_file="__missing__.env")
        self.assertEqual(cfg.provider, "openai")
        self.assertEqual(cfg.model, "gpt-6.1-terra")
        self.assertEqual(cfg.reasoning_effort, "high")
        self.assertEqual(cfg.max_retries, 4)
        self.assertFalse(cfg.store)
        self.assertTrue(cfg.use_responses_api)
        self.assertIsNone(cfg.temperature)

    def test_strict_json_schemas_omit_unsupported_min_length(self) -> None:
        for schema_cls in (InventionAnalysisResult, UnsurExtractionResult):
            strict_schema = to_strict_json_schema(schema_cls)
            serialized = json.dumps(strict_schema)
            self.assertNotIn("minLength", serialized)
            self.assertTrue(strict_schema.get("additionalProperties") is False)

    def test_cost_estimation_standard_long_context_and_no_double_counting(self) -> None:
        cost_std, tier_std = estimate_openai_cost(
            "gpt-6.1-terra",
            input_tokens=100_000,
            cached_input_tokens=20_000,
            output_tokens=10_000,
        )
        # (80k * $1.00 + 20k * $0.05 + 10k * $5.00) / 1M = 0.08 + 0.001 + 0.05 = 0.131
        self.assertEqual(tier_std, "standard")
        self.assertAlmostEqual(cost_std or 0.0, 0.131, places=6)

        cost_long, tier_long = estimate_openai_cost(
            "gpt-6.1-terra-2026-10-01",
            input_tokens=300_000,
            cached_input_tokens=0,
            output_tokens=10_000,
        )
        # (300k * $2.00 + 10k * $7.50) / 1M = 0.6 + 0.075 = 0.675
        self.assertEqual(tier_long, "long_context")
        self.assertAlmostEqual(cost_long or 0.0, 0.675, places=6)

        cost_none, tier_none = estimate_openai_cost(
            "gpt-6.1-terra",
            input_tokens=None,
            output_tokens=500,
        )
        self.assertIsNone(cost_none)
        self.assertIsNone(tier_none)

    def test_telemetry_capture_and_validation_failure_recording(self) -> None:
        raw_msg = SimpleNamespace(
            response_metadata={"model_name": "gpt-6.1-terra-2026-10-01"},
            usage_metadata={
                "input_tokens": 1000,
                "output_tokens": 500,
                "input_token_details": {"cache_read": 200},
                "output_token_details": {"reasoning": 300},
            },
        )
        valid_analysis = InventionAnalysisResult(
            invention_summary="Özet",
            technical_problem="Problem",
            technical_solution="Çözüm",
        )
        fake_ok = _FakeChatOpenAI(
            {
                InventionAnalysisResult: {
                    "raw": raw_msg,
                    "parsed": valid_analysis,
                    "parsing_error": None,
                }
            }
        )
        adapter = OpenAIStructuredChatModel(
            LLMConfig(provider="openai", model="gpt-6.1-terra"),
            chat_model=fake_ok,
        )
        out = adapter.with_structured_output(InventionAnalysisResult).invoke([])
        self.assertEqual(out.invention_summary, "Özet")
        self.assertEqual(fake_ok.last_kwargs["method"], "json_schema")
        self.assertTrue(fake_ok.last_kwargs["strict"])
        self.assertTrue(fake_ok.last_kwargs["include_raw"])
        self.assertEqual(fake_ok.last_runnable.received_config, {"callbacks": []})

        self.assertEqual(len(adapter.call_records), 1)
        rec = adapter.call_records[0]
        self.assertEqual(rec.returned_model, "gpt-6.1-terra-2026-10-01")
        self.assertEqual(rec.input_tokens, 1000)
        self.assertEqual(rec.cached_input_tokens, 200)
        self.assertEqual(rec.output_tokens, 500)
        self.assertEqual(rec.reasoning_tokens, 300)
        self.assertEqual(rec.validation_failures, 0)
        # Ensure reasoning tokens are NOT double-counted: (800*1 + 200*0.05 + 500*5)/1e6 = 0.00331
        self.assertAlmostEqual(rec.estimated_cost_usd or 0.0, 0.00331, places=6)

        fake_fail = _FakeChatOpenAI(
            {
                InventionAnalysisResult: {
                    "raw": raw_msg,
                    "parsed": None,
                    "parsing_error": ValueError("bad json"),
                }
            }
        )
        adapter_fail = OpenAIStructuredChatModel(
            LLMConfig(provider="openai", model="gpt-6.1-terra"),
            chat_model=fake_fail,
        )
        with self.assertRaises(ValueError):
            adapter_fail.with_structured_output(InventionAnalysisResult).invoke([])
        self.assertEqual(adapter_fail.call_records[0].validation_failures, 1)


class TestComparisonMetricsAndEvidence(unittest.TestCase):
    def _sample_docs(self) -> list[SourceDocument]:
        return [
            SourceDocument(
                document_id="DOC-1",
                document_type="bbf",
                text=(
                    "Ana mahfaza üzerinde pompa yer alır. "
                    "Sabitleyici eleman tutucuyu bağlar. "
                    "Ek olarak sensör hazneye yerleştirilir."
                ),
            )
        ]

    def test_exact_one_to_one_duplicates_candidates_granularity_and_adjusted(self) -> None:
        docs = self._sample_docs()
        expert_ref = ExpertReference(
            patent_id="P-SYN",
            title="Test",
            has_explicit_hierarchy=True,
            elements=[
                ExpertElement(name="Ana mahfaza", reference_number="2"),
                ExpertElement(name="Pompa", reference_number="3", parent_reference_number="2"),
                ExpertElement(name="Sabitleme elemanı", reference_number="4"),
                ExpertElement(name="Dişli", reference_number="5"),
                ExpertElement(name="Kelepçe grubu", reference_number="6"),
            ],
        )
        extraction = UnsurExtractionResult(
            elements=[
                ExtractedElement(
                    element_id="E01",
                    canonical_name="  ANA   MAHFÂZA ".replace("Â", "A"),
                    element_type="component",
                    evidence=[_ev(quote="Ana mahfaza üzerinde pompa yer alır.")],
                ),
                # Duplicate normalized name -> must NOT count as second TP.
                ExtractedElement(
                    element_id="E02",
                    canonical_name="ana mahfaza",
                    element_type="component",
                    evidence=[_ev(quote="Ana mahfaza üzerinde pompa yer alır.")],
                ),
                ExtractedElement(
                    element_id="E03",
                    canonical_name="pompa",
                    element_type="component",
                    parent_element_id="E01",
                    evidence=[_ev(quote="Ana mahfaza üzerinde pompa yer alır.")],
                ),
                ExtractedElement(
                    element_id="E04",
                    canonical_name="Sabitleyici eleman",
                    element_type="component",
                    evidence=[_ev(quote="Sabitleyici eleman tutucuyu bağlar.")],
                ),
                ExtractedElement(
                    element_id="E05",
                    canonical_name="Kelepçe",
                    element_type="component",
                    evidence=[_ev(quote="Sabitleyici eleman tutucuyu bağlar.")],
                ),
                ExtractedElement(
                    element_id="E06",
                    canonical_name="Sensör",
                    element_type="component",
                    evidence=[_ev(quote="Ek olarak sensör hazneye yerleştirilir.")],
                ),
            ]
        )
        res = compare_elements(expert_ref, extraction, docs)
        # Exact TP = 2 (Ana mahfaza, Pompa), FP = 6 - 2 = 4, FN = 5 - 2 = 3
        self.assertEqual(res.exact_metrics.tp, 2)
        self.assertEqual(res.exact_metrics.fp, 4)
        self.assertEqual(res.exact_metrics.fn, 3)
        self.assertAlmostEqual(res.exact_metrics.precision, 2 / 6, places=4)
        self.assertAlmostEqual(res.exact_metrics.recall, 2 / 5, places=4)
        self.assertEqual(res.duplicate_ai_elements, ["E02"])
        self.assertIsNone(res.adjusted_metrics)
        self.assertEqual(len(res.semantic_candidates), 1)
        self.assertEqual(len(res.granularity_differences), 1)
        self.assertTrue(res.hierarchy_evaluation.evaluable)
        self.assertEqual(res.hierarchy_evaluation.correct_edges, 1)

        # Explicit human confirmation computes separate adjusted metrics.
        res_adj = compare_elements(
            expert_ref,
            extraction,
            docs,
            confirmed_semantic_pairs={"Sabitleme elemanı": "Sabitleyici eleman"},
        )
        self.assertEqual(res_adj.exact_metrics.tp, 2)  # exact untouched
        self.assertIsNotNone(res_adj.adjusted_metrics)
        self.assertEqual(res_adj.adjusted_metrics.tp, 3)

        # Aggregate metrics + zero-denominator safety.
        agg = compute_aggregate_metrics([res])
        self.assertAlmostEqual(agg.macro_f1, res.exact_metrics.f1, places=4)
        self.assertEqual(agg.micro.tp, 2)
        empty_agg = compute_aggregate_metrics([])
        self.assertEqual(empty_agg.micro.precision, 0.0)
        self.assertEqual(empty_agg.micro.f1, 0.0)

    def test_source_evidence_validation_statuses(self) -> None:
        docs = self._sample_docs()
        extraction = UnsurExtractionResult(
            elements=[
                ExtractedElement(
                    element_id="E01",
                    canonical_name="Pompa",
                    element_type="component",
                    evidence=[_ev(quote="Ana mahfaza üzerinde pompa yer alır.")],
                ),
                ExtractedElement(
                    element_id="E02",
                    canonical_name="Valf",
                    element_type="component",
                    evidence=[_ev(quote="Kaynakta olmayan bir cümle.")],
                ),
                ExtractedElement(
                    element_id="E03",
                    canonical_name="Gövde",
                    element_type="component",
                    evidence=[_ev(doc_id="DOC-MISSING", quote="herhangi")],
                ),
                ExtractedElement(
                    element_id="E04",
                    canonical_name="Bağlantı Flanşı",
                    element_type="component",
                    evidence=[_ev(quote="Ana mahfaza üzerinde pompa yer alır.")],
                ),
                ExtractedElement(
                    element_id="E05",
                    canonical_name="Sensör",
                    element_type="component",
                    evidence=[_ev(doc_type="wrong_type", quote="sensör")],
                ),
            ]
        )
        summary = validate_source_evidence(extraction, docs)
        by_id = {r.element_id: r for r in summary.per_element}
        self.assertEqual(by_id["E01"].evidence_status, "VERIFIED_QUOTE")
        self.assertEqual(by_id["E02"].evidence_status, "UNVERIFIED_QUOTE")
        self.assertEqual(by_id["E03"].evidence_status, "INVALID_DOCUMENT_REF")
        self.assertEqual(by_id["E04"].evidence_status, "VERIFIED_QUOTE_REVIEW_SUPPORT")
        self.assertTrue(by_id["E04"].semantic_review_needed)
        self.assertEqual(by_id["E05"].evidence_status, "INVALID_DOCUMENT_REF")
        self.assertTrue(summary.hierarchy_valid)


class TestLeakageRunnerAndArtifacts(unittest.TestCase):
    def test_anti_leakage_guard_blocks_forbidden_files(self) -> None:
        for bad in (
            "data/evaluation/#P0257/application_as_filed.pdf",
            "data/evaluation/#P0485/P0485_Bir_Kelepce_Duzenegi_Tarifname.docx",
            "data/evaluation/#P0257/Araştırma Raporu.docx",
            "data/evaluation/#P0271/P0271_search_results_patent-embeddings.xlsx",
            "data/processed/TUSAŞ_Tarifname_Consolidated.xlsx",
            "data/evaluation/prepared/expert_references.json",
        ):
            with self.assertRaises(ValueError):
                assert_allowed_model_input_path(bad)

        # Legitimate pre-drafting inputs pass.
        assert_allowed_model_input_path("data/evaluation/#P0257/BBF FM.STR.0024T EGOKMEN.docx")
        assert_allowed_model_input_path("data/evaluation/#P0257/Buluşçu ile Soru Cevap.docx")

    def test_runner_blocks_without_authorization_flag(self) -> None:
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            code = runner_main(["--all"])
        self.assertEqual(code, 2)
        self.assertIn("ABORTED", buf.getvalue())

    def test_evaluate_case_and_write_artifacts_without_overwriting(self) -> None:
        docs = [
            SourceDocument(
                document_id="P-T-BBF",
                document_type="bbf",
                text="Sistem bir pompa ve bir hazne içerir.",
            )
        ]
        expert = ExpertReference(
            patent_id="P0257",
            title="Test",
            elements=[ExpertElement(name="Pompa", reference_number="3")],
        )
        from packages.evaluation.unsur_cases import PatentEvaluationCase

        case = PatentEvaluationCase(
            patent_id="P0257",
            source_documents=docs,
            expert_reference=expert,
        )
        raw_msg = SimpleNamespace(
            response_metadata={"model_name": "gpt-6.1-terra"},
            usage_metadata={"input_tokens": 100, "output_tokens": 50},
        )
        fake = _FakeChatOpenAI(
            {
                InventionAnalysisResult: {
                    "raw": raw_msg,
                    "parsed": InventionAnalysisResult(
                        invention_summary="Pompalı sistem",
                        technical_problem="Sorun",
                        technical_solution="Çözüm",
                    ),
                    "parsing_error": None,
                },
                UnsurExtractionResult: {
                    "raw": raw_msg,
                    "parsed": UnsurExtractionResult(
                        elements=[
                            ExtractedElement(
                                element_id="E01",
                                canonical_name="Pompa",
                                element_type="component",
                                evidence=[
                                    SourceEvidence(
                                        document_id="P-T-BBF",
                                        document_type="bbf",
                                        source_location="Paragraf 1",
                                        quote="Sistem bir pompa ve bir hazne içerir.",
                                    )
                                ],
                            )
                        ]
                    ),
                    "parsing_error": None,
                },
            }
        )
        llm = OpenAIStructuredChatModel(
            LLMConfig(provider="openai", model="gpt-6.1-terra"),
            chat_model=fake,
        )
        outcome = evaluate_patent_case(case, llm)
        self.assertEqual(outcome.comparison.exact_metrics.tp, 1)
        self.assertEqual(len(outcome.call_records), 2)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            run_1 = write_evaluation_artifacts(
                out_dir,
                "baseline_v1",
                [outcome],
                requested_model="gpt-6.1-terra",
                reasoning_effort="medium",
                prompt_version="v1",
            )
            run_2 = write_evaluation_artifacts(
                out_dir,
                "baseline_v1",
                [outcome],
                requested_model="gpt-6.1-terra",
                reasoning_effort="medium",
                prompt_version="v1",
            )
            self.assertNotEqual(run_1, run_2)
            self.assertTrue((run_1 / "run_metadata.json").is_file())
            self.assertTrue((run_1 / "summary.json").is_file())
            self.assertTrue((run_1 / "evaluation_report.md").is_file())
            self.assertTrue((run_1 / "comparison_review.csv").is_file())
            self.assertTrue((run_1 / "P0257" / "ai_elements.json").is_file())
            self.assertTrue((run_1 / "P0257" / "expert_elements.json").is_file())

            report = (run_1 / "evaluation_report.md").read_text(encoding="utf-8")
            self.assertIn("| Expert Unsur | AI Unsur | Match Status |", report)
            self.assertIn("| Patent ID | Expert Count | AI Count | TP | FP | FN | Precision | Recall | F1 |", report)

            csv_bytes = (run_1 / "comparison_review.csv").read_bytes()
            self.assertTrue(csv_bytes.startswith(b"\xef\xbb\xbf"))
            rows = list(csv.reader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
            self.assertEqual(rows[1][0], "P0257")
            self.assertEqual(rows[1][2], "Pompa")

    def test_local_real_cases_load_cleanly_without_leakage(self) -> None:
        eval_root = Path("data/evaluation")
        if not (eval_root / "prepared" / "expert_references.json").is_file():
            self.skipTest("Local prepared evaluation dataset not present.")

        expected_counts = {"P0257": 20, "P0485": 11, "P0271": 10}
        for pid in SUPPORTED_PATENT_IDS:
            case = load_patent_evaluation_case(pid, eval_root=eval_root)
            self.assertEqual(case.patent_id, pid)
            self.assertGreaterEqual(len(case.source_documents), 2)
            self.assertEqual(len(case.expert_reference.elements), expected_counts[pid])
            # Ensure no personal IDs leaked into prepared BBF text.
            for doc in case.source_documents:
                self.assertNotIn("27892780148", doc.text)
                self.assertNotIn("10259617966", doc.text)


if __name__ == "__main__":
    unittest.main()
