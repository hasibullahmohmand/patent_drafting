"""Model adapters (fake, OpenRouter with injected transport), catalog, hosted-tracing guard and local tracing."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from evaluation.tracing import TraceRecorder
from evaluation.tracing.guard import HostedTracingEnabled, ensure_no_hosted_tracing
from evaluation.tracing.records import ErrorClass, classify_exception
from models.base import ExternalCallBlocked, ModelMismatchError, ModelSpec
from models.catalog import CANDIDATES, estimate_cost_usd, free_variant_id, verify_free_variants
from models.env import get_secret, read_env_file
from models.factory import build_chat_model
from models.openrouter import OpenRouterChatModel, fetch_key_status, validate_model_id

FAKE_KEY = "sk-test-not-a-real-key-123"


def _transport(model="google/gemma-4-31b-it", content='{"ok": true}', sink=None):
    def send(url, headers, payload, timeout):
        if sink is not None:
            sink.append({"url": url, "headers": headers, "payload": payload})
        return {"id": "gen-1", "model": model, "provider": "TestProvider",
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 3, "cost": 0.0001}}
    return send


@pytest.fixture
def env_file(tmp_path):
    p = tmp_path / ".env"
    p.write_text(f'# comment\nexport OPENROUTER_API_KEY="{FAKE_KEY}"\nOTHER=1\n', encoding="utf-8")
    return p


def _model(env_file, **kw):
    defaults = dict(model_id="google/gemma-4-31b-it", env_file=env_file, allow_network=True, transport=_transport())
    defaults.update(kw)
    return OpenRouterChatModel(**defaults)


def test_env_parsing(env_file, tmp_path):
    assert read_env_file(env_file) == {"OPENROUTER_API_KEY": FAKE_KEY, "OTHER": "1"}
    assert get_secret("OPENROUTER_API_KEY", env_file) == FAKE_KEY
    assert read_env_file(tmp_path / "missing.env") == {}


def test_openrouter_refuses_corporate_or_unclassified_data(env_file):
    m = _model(env_file)
    with pytest.raises(ExternalCallBlocked):
        m.invoke([HumanMessage("x")], data_classification="corporate_confidential")
    with pytest.raises(ExternalCallBlocked):
        m.invoke([HumanMessage("x")])


def test_openrouter_kill_switch_and_missing_key(env_file, tmp_path, monkeypatch):
    monkeypatch.delenv("ARIES_ALLOW_EXTERNAL_CALLS", raising=False)
    with pytest.raises(ExternalCallBlocked, match="disabled"):
        _model(env_file, allow_network=None).invoke([HumanMessage("x")], data_classification="synthetic")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ExternalCallBlocked, match="not found"):
        _model(tmp_path / "none.env").invoke([HumanMessage("x")], data_classification="synthetic")


@pytest.mark.parametrize("bad", ["openrouter/auto", "~google/gemma", "google/gemma-latest", "gemma"])
def test_floating_aliases_and_routers_rejected(bad):
    with pytest.raises(ValueError):
        validate_model_id(bad)


def test_payload_disables_fallbacks_and_key_not_leaked(env_file, tmp_path):
    sink = []
    m = _model(env_file, transport=_transport(sink=sink))
    rec = TraceRecorder(tmp_path / "t")
    rec.start_trace("t", data_classification="synthetic")
    out = m.invoke([SystemMessage("s"), HumanMessage("u")], data_classification="synthetic", config={"callbacks": [rec.handler()]})
    rec.end_trace()
    payload = sink[0]["payload"]
    assert payload["provider"] == {"allow_fallbacks": False, "require_parameters": True}
    assert payload["model"] == "google/gemma-4-31b-it" and payload["seed"] == 42 and payload["response_format"] == {"type": "json_object"}
    assert out.usage_metadata["total_tokens"] == 14
    stored = (tmp_path / "t" / "spans.jsonl").read_text(encoding="utf-8") + (tmp_path / "t" / "traces.jsonl").read_text(encoding="utf-8")
    assert FAKE_KEY not in stored and FAKE_KEY not in json.dumps(payload)


def test_model_mismatch_raises(env_file):
    with pytest.raises(ModelMismatchError):
        _model(env_file, transport=_transport(model="google/gemma-4-26b-a4b-it")).invoke([HumanMessage("x")], data_classification="synthetic")


def test_catalog_candidates_and_cost():
    assert len(CANDIDATES) == 5 and all(validate_model_id(c.model_id) for c in CANDIDATES)
    assert estimate_cost_usd("google/gemma-4-31b-it", 1_000_000, 0) == pytest.approx(CANDIDATES[2].usd_per_m_input)


def test_fake_model_needs_explicit_responder():
    with pytest.raises(ValueError):
        build_chat_model(ModelSpec("fake", "fake/x"))
    m = build_chat_model(ModelSpec("fake", "fake/x"), responder=lambda msgs, meta: json.dumps({"v": meta.get("prompt_version")}))
    assert json.loads(m.invoke([HumanMessage("a b")], prompt_version="p1").content) == {"v": "p1"}


def test_hosted_tracing_guard():
    ensure_no_hosted_tracing({})
    with pytest.raises(HostedTracingEnabled):
        ensure_no_hosted_tracing({"LANGSMITH_TRACING": "true"})
    with pytest.raises(HostedTracingEnabled):
        ensure_no_hosted_tracing({"LANGCHAIN_API_KEY": "x"})


def test_error_classification():
    assert classify_exception(ExternalCallBlocked("x")) == ErrorClass.POLICY_BLOCKED
    assert classify_exception(ModelMismatchError("x")) == ErrorClass.MODEL_MISMATCH


def test_key_status_drops_label_and_key(env_file):
    seen = {}

    def getter(url, headers, timeout):
        seen["auth"] = headers["Authorization"]
        return {"data": {"label": "sk-or-v1-abc...xyz", "limit": 5, "usage": 0, "is_free_tier": False}}
    status = fetch_key_status(env_file=env_file, getter=getter)
    assert status == {"limit": 5, "usage": 0, "is_free_tier": False}
    assert seen["auth"].endswith(FAKE_KEY) and FAKE_KEY not in json.dumps(status)


def test_free_variants_require_zero_price_and_never_substitute():
    entry = {"pricing": {"prompt": "0", "completion": "0"}, "architecture": {"input_modalities": ["text"]}, "supported_parameters": ["seed"]}
    catalog = {free_variant_id(c.model_id): dict(entry) for c in CANDIDATES}
    catalog[free_variant_id(CANDIDATES[1].model_id)] = {**entry, "pricing": {"prompt": "0", "completion": "0.000001"}}
    del catalog[free_variant_id(CANDIDATES[2].model_id)]
    rows = {r["paid_model_id"]: r for r in verify_free_variants(catalog)}
    assert rows[CANDIDATES[0].model_id]["usable"] and rows[CANDIDATES[0].model_id]["model_id"].endswith(":free")
    assert not rows[CANDIDATES[1].model_id]["usable"] and "non-zero" in rows[CANDIDATES[1].model_id]["reason"]
    assert not rows[CANDIDATES[2].model_id]["usable"] and not rows[CANDIDATES[2].model_id]["listed"]
    assert all(r["model_id"].endswith(":free") for r in rows.values())


def test_require_parameters_is_sent(env_file):
    sink = []
    _model(env_file, transport=_transport(sink=sink), model_id="google/gemma-4-31b-it:free").invoke([HumanMessage("x")], data_classification="synthetic")
    assert sink[0]["payload"]["provider"]["require_parameters"] is True and sink[0]["payload"]["model"].endswith(":free")


def test_rate_limit_classified():
    assert classify_exception(RuntimeError('openrouter_http_429: {"error": "temporarily rate-limited upstream"}')) == ErrorClass.RATE_LIMITED
