"""What a real model does differently from a test double."""

import json

import httpx

from packages.models.llm_gateway import LLMRequest, OpenRouterLLMProvider

REQUEST = LLMRequest(
    prompt_version="t",
    system_prompt="s",
    user_prompt="u",
    output_schema_name="Out",
    json_schema={"type": "object"},
)


def _ask(*answers: httpx.Response) -> tuple[str, list[dict]]:
    sent: list[dict] = []
    waiting = iter(answers)

    def _handle(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return next(waiting)

    provider = OpenRouterLLMProvider(
        model_id="firma/model",
        api_key="k",
        allow_paid_models=True,
        transport=httpx.MockTransport(_handle),
    )
    return provider.generate_json(REQUEST, timeout_seconds=5).raw_json, sent


def _answer(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_json_in_a_code_block_is_read_and_storing_providers_are_excluded():
    answer, sent = _ask(_answer('```json\n{"a": 1}\n```'))
    assert json.loads(answer) == {"a": 1}
    assert sent[0]["provider"]["data_collection"] == "deny"


def test_a_refused_schema_is_sent_as_text_instead():
    refused = httpx.Response(400, text="output_format.schema: unsupported keyword")
    answer, sent = _ask(refused, _answer('{"a": 1}'))
    assert json.loads(answer) == {"a": 1}
    assert "response_format" in sent[0] and "response_format" not in sent[1]
    assert '{"type": "object"}' in sent[1]["messages"][0]["content"]
