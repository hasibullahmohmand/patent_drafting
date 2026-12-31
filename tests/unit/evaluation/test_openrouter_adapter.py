"""Unit tests for the OpenRouter Chat Completions LLM adapter and wiring."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from typing import Any, Sequence
import unittest
from unittest import mock

from langchain_core.messages import BaseMessage, HumanMessage

from apps.developer_workbench.services.registry_service import load_safe_env_summary
from packages.domain.unsur import InventionAnalysisResult
from packages.models.llms.base import LLMConfig, create_chat_model, load_llm_config
from packages.models.llms.openrouter_adapter import (
    DEFAULT_OPENROUTER_BASE_URL,
    DEFAULT_OPENROUTER_MODEL,
    OpenRouterStructuredChatModel,
    _build_chat_openrouter_kwargs,
    create_openrouter_chat_model,
    estimate_openrouter_cost,
)


def _sample_analysis_dict() -> dict[str, Any]:
    return {
        "invention_summary": "Sızdırmaz tahliye sistemi özeti.",
        "technical_problem": "Yüksek basınçta kaçak oluşumu.",
        "technical_solution": "Flanşlı conta yapısı ile sızdırmazlık.",
        "prior_art_summary": None,
        "bbf_group_headings_detected": ["C. Buluşun Açıklaması"],
    }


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
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload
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
        runnable = _FakeStructuredRunnable(self._payload)
        self.last_runnable = runnable
        return runnable


class TestOpenRouterAdapter(unittest.TestCase):
    def test_build_kwargs_defaults_and_reasoning_via_extra_body(self) -> None:
        cfg = LLMConfig(
            provider="openrouter",
            model=DEFAULT_OPENROUTER_MODEL,
            reasoning_effort="medium",
            temperature=0.2,
            max_tokens=4096,
            timeout_seconds=90.0,
            max_retries=3,
        )
        kwargs = _build_chat_openrouter_kwargs(
            cfg,
            api_key="sk-or-secret",
            default_headers={"HTTP-Referer": "https://example.local", "X-Title": "ARIES"},
        )
        self.assertEqual(kwargs["model"], "nvidia/nemotron-3.5-super-vl:free")
        self.assertEqual(kwargs["base_url"], DEFAULT_OPENROUTER_BASE_URL)
        self.assertFalse(kwargs["use_responses_api"])
        self.assertNotIn("store", kwargs)
        self.assertNotIn("reasoning", kwargs)
        self.assertEqual(kwargs["extra_body"], {"reasoning": {"effort": "medium"}})
        self.assertEqual(kwargs["temperature"], 0.2)
        self.assertEqual(kwargs["max_tokens"], 4096)
        self.assertEqual(kwargs["timeout"], 90.0)
        self.assertEqual(kwargs["max_retries"], 3)
        self.assertEqual(
            kwargs["default_headers"],
            {"HTTP-Referer": "https://example.local", "X-Title": "ARIES"},
        )

        cfg_no_reason = LLMConfig(
            provider="openrouter",
            model=DEFAULT_OPENROUTER_MODEL,
            base_url="https://custom.openrouter.test/api/v1",
            reasoning_effort=None,
        )
        kwargs_no_reason = _build_chat_openrouter_kwargs(cfg_no_reason, api_key="sk-or-secret")
        self.assertEqual(kwargs_no_reason["base_url"], "https://custom.openrouter.test/api/v1")
        self.assertNotIn("extra_body", kwargs_no_reason)
        self.assertNotIn("default_headers", kwargs_no_reason)

    def test_validation_errors_for_empty_model_invalid_effort_and_missing_key(self) -> None:
        with self.assertRaises(ValueError):
            _build_chat_openrouter_kwargs(
                LLMConfig(provider="openrouter", model=""),
                api_key="sk-or-secret",
            )

        with self.assertRaises(ValueError):
            _build_chat_openrouter_kwargs(
                LLMConfig(
                    provider="openrouter",
                    model=DEFAULT_OPENROUTER_MODEL,
                    reasoning_effort="ultra",
                ),
                api_key="sk-or-secret",
            )

        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}, clear=False):
            with self.assertRaises(ValueError) as ctx:
                create_openrouter_chat_model(
                    LLMConfig(provider="openrouter", model=DEFAULT_OPENROUTER_MODEL),
                    env_file="__missing__.env",
                )
        self.assertIn("OPENROUTER_API_KEY", str(ctx.exception))

    def test_load_llm_config_and_factory_for_openrouter(self) -> None:
        env = {
            "LLM_PROVIDER": "openrouter",
            "LLM_MODEL": DEFAULT_OPENROUTER_MODEL,
            "LLM_BASE_URL": "",
            "LLM_USE_RESPONSES_API": "",
            "LLM_REASONING_EFFORT": "high",
            "OPENROUTER_API_KEY": "sk-or-test-key",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            cfg = load_llm_config(env_file="__missing__.env")
            self.assertEqual(cfg.provider, "openrouter")
            self.assertEqual(cfg.model, DEFAULT_OPENROUTER_MODEL)
            self.assertFalse(cfg.use_responses_api)
            model = create_chat_model(cfg)

        self.assertIsInstance(model, OpenRouterStructuredChatModel)
        self.assertEqual(model.init_kwargs["base_url"], DEFAULT_OPENROUTER_BASE_URL)
        self.assertFalse(model.init_kwargs["use_responses_api"])
        self.assertNotIn("api_key", model.init_kwargs)
        self.assertEqual(model.init_kwargs["extra_body"], {"reasoning": {"effort": "high"}})

    def test_structured_output_free_cost_and_token_usage_fallback(self) -> None:
        raw_msg = SimpleNamespace(
            content="",
            usage_metadata={},
            response_metadata={
                "model_name": DEFAULT_OPENROUTER_MODEL,
                "token_usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 45,
                    "prompt_tokens_details": {"cached_tokens": 20},
                    "completion_tokens_details": {"reasoning_tokens": 15},
                },
            },
        )
        fake_chat = _FakeChatOpenAI(
            {"raw": raw_msg, "parsed": _sample_analysis_dict(), "parsing_error": None}
        )
        adapter = OpenRouterStructuredChatModel(
            LLMConfig(
                provider="openrouter",
                model=DEFAULT_OPENROUTER_MODEL,
                reasoning_effort="medium",
            ),
            chat_model=fake_chat,
        )
        runnable = adapter.with_structured_output(InventionAnalysisResult)
        result = runnable.invoke([HumanMessage(content="analiz et")])

        self.assertEqual(fake_chat.last_kwargs["method"], "json_schema")
        self.assertTrue(fake_chat.last_kwargs["strict"])
        self.assertTrue(fake_chat.last_kwargs["include_raw"])
        self.assertEqual(fake_chat.last_runnable.received_config, {"callbacks": []})
        self.assertEqual(result.invention_summary, "Sızdırmaz tahliye sistemi özeti.")
        self.assertEqual(len(adapter.call_records), 1)
        rec = adapter.call_records[0]
        self.assertEqual(rec.input_tokens, 120)
        self.assertEqual(rec.output_tokens, 45)
        self.assertEqual(rec.cached_input_tokens, 20)
        self.assertEqual(rec.reasoning_tokens, 15)
        self.assertEqual(rec.estimated_cost_usd, 0.0)
        self.assertEqual(rec.pricing_tier, "free")
        self.assertEqual(rec.validation_failures, 0)

        # Reported cost overrides :free heuristic when present
        reported_msg = SimpleNamespace(response_metadata={"cost": 0.0123})
        self.assertEqual(
            estimate_openrouter_cost("some/paid-model", raw_message=reported_msg),
            (0.0123, "openrouter_reported"),
        )

    def test_markdown_fenced_json_fallback_when_parsed_is_none(self) -> None:
        fenced = "```json\n" + json.dumps(_sample_analysis_dict(), ensure_ascii=False) + "\n```"
        raw_msg = SimpleNamespace(content=fenced, usage_metadata={}, response_metadata={})
        fake_chat = _FakeChatOpenAI(
            {"raw": raw_msg, "parsed": None, "parsing_error": "no parsed object"}
        )
        adapter = OpenRouterStructuredChatModel(
            LLMConfig(provider="openrouter", model=DEFAULT_OPENROUTER_MODEL),
            chat_model=fake_chat,
        )
        result = adapter.with_structured_output(InventionAnalysisResult).invoke(
            [HumanMessage(content="analiz et")]
        )
        self.assertEqual(result.technical_problem, "Yüksek basınçta kaçak oluşumu.")
        self.assertEqual(adapter.call_records[0].validation_failures, 0)

    def test_unparseable_output_raises_and_records_validation_failure(self) -> None:
        raw_msg = SimpleNamespace(
            content="Bu geçerli bir JSON değil.",
            usage_metadata={},
            response_metadata={},
        )
        fake_chat = _FakeChatOpenAI(
            {"raw": raw_msg, "parsed": None, "parsing_error": ValueError("bad json")}
        )
        adapter = OpenRouterStructuredChatModel(
            LLMConfig(provider="openrouter", model=DEFAULT_OPENROUTER_MODEL),
            chat_model=fake_chat,
        )
        with self.assertRaises(ValueError):
            adapter.with_structured_output(InventionAnalysisResult).invoke(
                [HumanMessage(content="analiz et")]
            )
        self.assertEqual(len(adapter.call_records), 1)
        self.assertEqual(adapter.call_records[0].validation_failures, 1)

    def test_api_error_surfaces_openrouter_provider_and_raw_metadata(self) -> None:
        class _FakeAPIError(Exception):
            def __init__(self) -> None:
                super().__init__("Error code: 503 - Provider returned error")
                self.status_code = 503
                self.body = {
                    "message": "Provider returned error",
                    "code": 503,
                    "metadata": {
                        "provider_name": "NVIDIA",
                        "raw": "content safety screening is temporarily unavailable",
                    },
                }

        class _FailingRunnable:
            def invoke(
                self,
                messages: Sequence[BaseMessage],
                config: dict[str, Any] | None = None,
            ) -> dict[str, Any]:
                del messages, config
                raise _FakeAPIError()

        class _FailingChat:
            def with_structured_output(
                self,
                schema: type[Any],
                *,
                method: str,
                strict: bool,
                include_raw: bool,
            ) -> _FailingRunnable:
                del schema, method, strict, include_raw
                return _FailingRunnable()

        adapter = OpenRouterStructuredChatModel(
            LLMConfig(provider="openrouter", model=DEFAULT_OPENROUTER_MODEL),
            chat_model=_FailingChat(),
        )
        with self.assertRaises(RuntimeError) as ctx:
            adapter.with_structured_output(InventionAnalysisResult).invoke(
                [HumanMessage(content="analiz et")]
            )
        msg = str(ctx.exception)
        self.assertIn("HTTP 503", msg)
        self.assertIn("NVIDIA", msg)
        self.assertIn(DEFAULT_OPENROUTER_MODEL, msg)
        self.assertIn("content safety screening is temporarily unavailable", msg)
        self.assertEqual(len(adapter.call_records), 1)

    def test_safe_env_summary_reports_openrouter_key_and_base_url(self) -> None:
        env = {
            "LLM_PROVIDER": "openrouter",
            "LLM_MODEL": DEFAULT_OPENROUTER_MODEL,
            "LLM_BASE_URL": "",
            "OPENROUTER_API_KEY": "sk-or-secret-do-not-leak",
            "OPENAI_API_KEY": "",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            summary = load_safe_env_summary(env_file="__missing__.env")
        llm = summary["llm"]
        self.assertEqual(llm["provider"], "openrouter")
        self.assertEqual(llm["model"], DEFAULT_OPENROUTER_MODEL)
        self.assertEqual(llm["api_key_env_var"], "OPENROUTER_API_KEY")
        self.assertTrue(llm["api_key_configured"])
        self.assertIn("openrouter.ai", llm["base_url"])
        self.assertNotIn("sk-or-secret-do-not-leak", json.dumps(summary))


if __name__ == "__main__":
    unittest.main()
