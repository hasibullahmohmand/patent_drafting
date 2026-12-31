"""The test screen's record of what one action did, and the paid-model budget guard."""

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from patent_api.auth import AuthBoundary
from patent_api.db.connection import connect_database
from patent_api.db.migrations import discover_migrations, run_migrations
from patent_api.main import PersistentWorkspaceService, SpanAwareMockLLMProvider, create_app
from patent_api.services import run_trace

from packages.models.errors import ModelError
from packages.models.llm_gateway import (
    LLMRequest,
    OpenRouterLLMProvider,
    SharedRequestBudget,
)

TEXT = "Sensör (12) akış hattındaki basıncı ölçer.\n\nValf (30) akışkan debisini sınırlar."


def _client(settings, tmp_path: Path) -> TestClient:
    with connect_database(settings, autocommit=True) as conn:
        run_migrations(conn, discover_migrations(Path("deploy/migrations")))
    app = create_app(
        settings=settings,
        auth=AuthBoundary(mode="dev_single_user"),
        storage_root=tmp_path / "s",
    )
    return TestClient(app)


def _examine(client: TestClient) -> None:
    client.post("/projects", json={"project_key": "T-1", "title": "Akış"}).raise_for_status()
    client.post(
        "/projects/T-1/sources?source_role=invention_disclosure",
        files={"file": ("b.txt", TEXT.encode(), "text/plain")},
    ).raise_for_status()
    client.post("/projects/T-1/workflow/advance", json={}).raise_for_status()


def test_run_record_names_nodes_and_keeps_model_calls(
    isolated_database_settings, tmp_path, monkeypatch
):
    monkeypatch.setenv("PATENT_TRACING_ENABLED", "1")
    client = _client(isolated_database_settings, tmp_path)
    _examine(client)
    body = client.get("/projects/T-1/runs").json()
    assert body["recording"] is True
    assert [r["action"] for r in body["runs"]] == ["POST workflow/advance", "POST sources"]
    newest = body["runs"][0]
    stages = [n["stage"] for n in newest["nodes"]]
    assert stages.index("invention_analysis") < stages.index("technical_extraction")
    assert all(n["duration_ms"] >= 0 and n["status"] for n in newest["nodes"])
    call = next(c for c in newest["llm_calls"] if c["node"] == "technical_extraction")
    assert "basıncı ölçer" in call["user_prompt"] and call["response"]
    # The record is a development aid and must not mix with the drafting artifacts.
    types = {a["artifact_type"] for a in client.get("/projects/T-1/artifacts").json()["artifacts"]}
    assert "invention_analysis" in types and "run_trace" not in types


def test_nothing_is_recorded_unless_enabled(isolated_database_settings, tmp_path, monkeypatch):
    monkeypatch.delenv("PATENT_TRACING_ENABLED", raising=False)
    client = _client(isolated_database_settings, tmp_path)
    _examine(client)
    assert client.get("/projects/T-1/runs").json() == {"recording": False, "runs": []}


def test_refused_action_is_recorded_with_its_status(
    isolated_database_settings, tmp_path, monkeypatch
):
    monkeypatch.setenv("PATENT_TRACING_ENABLED", "1")
    client = _client(isolated_database_settings, tmp_path)
    _examine(client)
    assert client.post("/projects/T-1/retrieval").status_code == 400
    assert client.get("/projects/T-1/runs?limit=1").json()["runs"][0]["status_code"] == 400
    # A search the expert starts counts as a run of the search step.
    newest = client.get("/projects/T-1/runs?limit=1").json()["runs"][0]
    assert [n["stage"] for n in newest["nodes"]] == ["corporate_retrieval"]


def test_paid_model_needs_a_budget(isolated_database_settings, tmp_path, monkeypatch):
    monkeypatch.setenv("PATENT_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setenv("OPENROUTER_GENERATOR_MODEL", "firma/ucretli")
    monkeypatch.setenv("OPENROUTER_VISION_MODEL", "firma/ucretli")
    monkeypatch.delenv("OPENROUTER_BUDGET_USD", raising=False)
    with pytest.raises(ModelError, match="Paid OpenRouter model"):
        PersistentWorkspaceService(isolated_database_settings, storage_root=tmp_path)
    monkeypatch.setenv("OPENROUTER_BUDGET_USD", "2")
    service = PersistentWorkspaceService(isolated_database_settings, storage_root=tmp_path)
    assert service.get_runtime_info()["llm_model_id"] == "firma/ucretli"


def test_requests_stop_when_the_budget_is_spent():
    sent: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(
            200,
            json={
                "model": "firma/ucretli",
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 1.5},
            },
        )

    provider = OpenRouterLLMProvider(
        model_id="firma/ucretli",
        api_key="test",
        allow_paid_models=True,
        shared_budget=SharedRequestBudget(max_cost_usd=1.0),
        transport=httpx.MockTransport(answer),
    )
    request = LLMRequest(
        prompt_version="t", system_prompt="s", user_prompt="u", output_schema_name="x"
    )
    assert provider.generate_json(request, timeout_seconds=5).estimated_cost_usd == 1.5
    with pytest.raises(ModelError, match="cost budget exhausted"):
        provider.generate_json(request, timeout_seconds=5)
    assert len(sent) == 1 and b'"include":true' in sent[0].content.replace(b" ", b"")


def test_a_long_action_can_be_watched_without_its_prompts(
    isolated_database_settings, tmp_path, monkeypatch
):
    monkeypatch.delenv("PATENT_TRACING_ENABLED", raising=False)
    client = _client(isolated_database_settings, tmp_path)
    seen: list[dict] = []
    plain = SpanAwareMockLLMProvider.generate_json

    def watched(self, request, **options):
        seen.append(run_trace.progress("T-1"))
        return plain(self, request, **options)

    monkeypatch.setattr(SpanAwareMockLLMProvider, "generate_json", watched)
    _examine(client)
    assert "technical_extraction" in {p["stage"] for p in seen}
    assert all(p["active"] and set(p).isdisjoint({"user_prompt", "response"}) for p in seen)
    assert client.get("/projects/T-1/progress").json() == {"active": False}
    assert client.get("/projects/yok/progress").status_code == 404
