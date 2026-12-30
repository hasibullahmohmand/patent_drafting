import httpx
import pandas as pd
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from openai import RateLimitError

from packages.domain.schemas import DefinitionSuggestions
from packages.evaluation.try_definition_agent import EXAMPLES, report, when_free, why_refused
from packages.rag.clean_data import COLUMNS, build
from packages.rag.corporate_search import CorporateSearch


class RecordingModel:
    """Always gives the same good answer and remembers everything it was shown."""

    def __init__(self):
        self.seen = ""

    def with_structured_output(self, schema, include_raw):
        def answer(messages):
            self.seen += " ".join(message.content for message in messages)
            texts = ["yağı savuran kanatçık", "dişlinin üzerinde bulunan kanatçık", "biriken yağı savuran kanatçık"]
            parsed = DefinitionSuggestions(element_name="kanatçık", suggestions=[{"text": t} for t in texts])
            return {"raw": AIMessage(""), "parsed": parsed, "parsing_error": None}

        return RunnableLambda(answer)


def test_model_never_sees_the_expert_answer(tmp_path):
    rows = [
        ("8", "kanatçık", "uzmanın yazdığı gizli cevap olan kanatçık (8)", "(0, 0)", "sistem", "P0257_a.xlsx", "kanatçık"),
        ("3", "kanatçık", "havayı yönlendiren kanatçık (3)", "(0, 0)", "sistem", "P0001_b.xlsx", "kanatçık"),
    ]
    pd.DataFrame(rows, columns=list(COLUMNS)).to_excel(tmp_path / "raw.xlsx", index=False)
    build(tmp_path / "raw.xlsx").to_csv(tmp_path / "clean.csv", index=False, encoding="utf-8-sig")

    model = RecordingModel()
    text = "\n".join(report(CorporateSearch(tmp_path / "clean.csv"), model, EXAMPLES[0]))
    assert "havayı yönlendiren" in model.seen and "gizli cevap" not in model.seen
    assert "gizli cevap" in text.split("What the expert really wrote")[1]


def busy_error():
    response = httpx.Response(429, request=httpx.Request("POST", "https://example.com"))
    return RateLimitError("busy", response=response, body=None)


def test_busy_model_is_asked_again():
    answers = [busy_error(), busy_error(), "done"]

    def call():
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    assert when_free(call, waits=(0, 0, 0)) == "done"


def test_model_that_stays_busy_stops_with_the_error():
    def call():
        raise busy_error()

    with pytest.raises(RateLimitError):
        when_free(call, waits=(0, 0))


def refused(message: str, raw: str | None = None) -> RateLimitError:
    body = {"message": message, "code": 429, "metadata": {"raw": raw} if raw else {}}
    response = httpx.Response(429, request=httpx.Request("POST", "https://example.com"))
    return RateLimitError(f"Error code: 429 - {body}", response=response, body=body)


def test_does_not_wait_when_the_daily_limit_is_reached():
    calls = []

    def call():
        calls.append(1)
        raise refused("Rate limit exceeded: free-models-per-day")

    with pytest.raises(RateLimitError):
        when_free(call, waits=(0, 0))
    assert len(calls) == 1


def test_shows_the_reason_of_the_provider():
    assert why_refused(refused("Provider returned error", "model is overloaded")) == "model is overloaded"
    assert why_refused(refused("Provider returned error")) == "Provider returned error"
