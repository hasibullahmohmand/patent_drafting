"""Waiting for a provider's rate limit, and the wording that reaches the expert."""

import httpx
import pytest

from packages.agents.element_definition import _ending_in_name, _naming_records, _without_ids
from packages.domain.base import DomainModel
from packages.governance.security import DataClassification, GovernanceService
from packages.models.errors import ModelError, reason_for_expert
from packages.models.llm_gateway import (
    LLMGateway,
    LLMProviderRegistry,
    LLMRequest,
    OpenRouterLLMProvider,
    RequestPacer,
)


class Answer(DomainModel):
    ok: bool


class _Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _ask(handler, *, wait: float = 300.0):
    clock = _Clock()
    registry = LLMProviderRegistry()
    registry.register(
        "openrouter",
        OpenRouterLLMProvider(
            model_id="firma/model",
            api_key="test",
            allow_paid_models=True,
            request_budget=200,
            transport=httpx.MockTransport(lambda request: handler(clock)),
        ),
    )
    waits: list[float] = []
    gateway = LLMGateway(
        registry,
        GovernanceService(),
        rate_limit_wait_seconds=wait,
        wait_hook=waits.append,
        pacer=RequestPacer(clock, clock.sleep),
    )

    def ask() -> Answer:
        return gateway.invoke_structured(
            provider_key="openrouter",
            request=LLMRequest(
                prompt_version="t", system_prompt="s", user_prompt="u", output_schema_name="Answer"
            ),
            response_model=Answer,
            actor_id="a",
            project_key=None,
            classification=DataClassification.PUBLIC,
        )[0]

    return ask, waits


def _ok() -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok": true}'}}]})


def test_every_request_gets_through_a_limit_per_minute():
    served: list[float] = []

    def handler(clock):
        served[:] = [t for t in served if clock.now - t < 60]
        if len(served) >= 20:
            return httpx.Response(429, json={"error": "rate_limited"})
        served.append(clock.now)
        return _ok()

    ask, waits = _ask(handler)
    assert all(ask().ok for _ in range(66))
    assert waits


def test_a_limit_that_lasts_too_long_fails_at_once_with_its_reason():
    calls = []

    def handler(clock):
        calls.append(1)
        return httpx.Response(429, headers={"Retry-After": "40000"}, json={"error": "daily"})

    ask, waits = _ask(handler)
    with pytest.raises(ModelError) as failure:
        ask()
    with pytest.raises(ModelError):
        ask()
    assert len(calls) == 2 and not waits
    assert "istek sınırı" in reason_for_expert(failure.value)


class _Element:
    element_id = "el-1"
    canonical_name = "hazne mahfazası"


def test_a_definition_ends_in_the_name_and_number_of_its_element():
    own = "[[el-1]]"
    open_end = "ana muhafaza [[el-2]] üzerinde, hazne mahfazası tabanı [[el-3]] ile yağı tutan"
    assert _ending_in_name(open_end, _Element()) == f"{open_end} bir hazne mahfazası {own}"
    complete = "yağı tutan en az bir hazne mahfazası"
    assert _ending_in_name(complete, _Element()) == f"{complete} {own}"
    assert _ending_in_name(f"{complete} {own}", _Element()) == f"{complete} {own}"


def test_notes_name_elements_and_patents_instead_of_ids():
    names = {"E02": "hazne mahfazası", "E19": "yağ haznesi"}
    assert _without_ids("Yağ haznesi [E19] ayrı; [E02] ile çelişiyor.", names) == (
        "Yağ haznesi ayrı; hazne mahfazası ile çelişiyor."
    )

    class Record:
        definition_id = 18966
        element_name = "kanatçık"
        source_file_name = "P0075_Bir Kontrol Yüzeyi Sistemi.xlsx"

    assert _naming_records("18966: işi farklı.", [Record()]) == "kanatçık (P0075): işi farklı."
