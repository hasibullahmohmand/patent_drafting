import pandas as pd
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

from packages.graphs.drafting import build_drafting_graph, reopen, waiting_for
from packages.rag.clean_data import COLUMNS, build
from packages.rag.corporate_search import CorporateSearch

TEXT = "Gövdeye bir menteşe takılıyor. Kanat bu menteşe ile katlanıyor."
CONFIG = {"configurable": {"thread_id": "test"}}


class Model:
    """Gives a simple valid answer for every kind of question in the flow."""

    def __init__(self, broken=()):
        self.broken = broken

    def with_structured_output(self, schema, include_raw):
        def answer(messages):
            request = messages[1].content
            name = request.split("Unsur: ")[1].split("\n")[0] if "Unsur: " in request else "kanat"
            data = {
                "FoundElements": {"elements": [{"name": n, "function": "işlevi", "sentence": 1} for n in ("gövde", "kanat", "menteşe")]},
                "PartNames": {"names": []},
                "DefinitionSuggestions": {"element_name": name, "suggestions": [
                    {"text": f"{t} {name}"} for t in ("takılan", "katlanan", "roketle katlanan")]},
                "SupportCheck": {"unsupported": [{"quote": "roketle", "explanation": "metinde yok"}]},
                "Background": {"problem": "sorun", "purpose": "amaç"},
                "ClaimPlan": {"independent": ["gövde", "kanat"], "new": ["kanat"]},
            }[schema.__name__]
            parsed = None if schema.__name__ in self.broken else schema(**data)
            return {"raw": AIMessage(""), "parsed": parsed, "parsing_error": None}

        return RunnableLambda(answer)


@pytest.fixture
def search(tmp_path):
    row = ("8", "kanat", "taşıma sağlayan kanat (8)", "(0, 0)", "uçak", "P0001_a.xlsx", "kanat")
    pd.DataFrame([row], columns=list(COLUMNS)).to_excel(tmp_path / "raw.xlsx", index=False)
    build(tmp_path / "raw.xlsx").to_csv(tmp_path / "clean.csv", index=False, encoding="utf-8-sig")
    return CorporateSearch(tmp_path / "clean.csv")


def test_flow_stops_for_the_expert_three_times_and_then_writes_claims(search):
    graph = build_drafting_graph(Model(), search)
    stop = waiting_for(graph.invoke({"title": "mekanizma", "text": TEXT}, CONFIG))
    assert stop["step"] == "parts" and len(stop["candidates"]) == 3

    stop = waiting_for(graph.invoke(Command(resume=stop["candidates"][:2]), CONFIG))
    assert stop["step"] == "definitions" and len(stop["suggestions"]) == 2  # the expert removed one part
    options = stop["suggestions"][0]["options"]
    assert [bool(o["warnings"]) for o in options] == [False, False, True]

    chosen = [{"name": s["name"], "text": s["options"][1]["text"]} for s in stop["suggestions"]]
    chosen[0]["text"] = "uzmanın değiştirdiği " + chosen[0]["name"]
    stop = waiting_for(graph.invoke(Command(resume=chosen), CONFIG))
    assert stop["step"] == "plan"

    stop = waiting_for(graph.invoke(Command(resume=stop["plan"]), CONFIG))
    assert stop["step"] == "claims" and len(stop["claims"]) == 2 and stop["problems"] == []
    assert "uzmanın değiştirdiği" in stop["claims"][0]["text"].lower()

    stop["claims"][0]["text"] += " İkinci cümle."
    result = graph.invoke(Command(resume=stop["claims"]), CONFIG)
    assert waiting_for(result) is None and len(result["specification"]) == 6
    assert any("tek cümle" in problem for problem in result["problems"])


def test_expert_can_go_back_and_unchanged_parts_are_not_written_again(search):
    model = Model()
    graph = build_drafting_graph(model, search)
    stop = waiting_for(graph.invoke({"title": "mekanizma", "text": TEXT}, CONFIG))
    stop = waiting_for(graph.invoke(Command(resume=stop["candidates"][:2]), CONFIG))
    first = stop["suggestions"]

    reopen(graph, CONFIG, "parts")
    stop = waiting_for(graph.invoke(None, CONFIG))
    assert stop["step"] == "parts" and len(stop["candidates"]) == 3
    model.broken = ("DefinitionSuggestions",)  # would fail if they were written again
    added = {"name": "kilit", "function": "tutar"}
    stop = waiting_for(graph.invoke(Command(resume=[*stop["candidates"][:2], added]), CONFIG))
    assert stop["suggestions"][:2] == first and stop["suggestions"][2]["element"]["evidence"] == "Uzman ekledi."


def test_flow_goes_on_when_the_model_fails(search):
    graph = build_drafting_graph(Model(broken=("DefinitionSuggestions", "ClaimPlan")), search)
    stop = waiting_for(graph.invoke({"title": "mekanizma", "text": TEXT}, CONFIG))
    stop = waiting_for(graph.invoke(Command(resume=stop["candidates"]), CONFIG))
    assert all(s["options"] == [] and s["problems"] for s in stop["suggestions"])
    stop = waiting_for(graph.invoke(Command(resume=[{"name": "kanat", "text": "elle yazılan kanat"}]), CONFIG))
    assert stop["plan"]["independent"] == ["kanat"]


def test_option_that_could_not_be_checked_says_so(search):
    graph = build_drafting_graph(Model(broken=("SupportCheck",)), search)
    stop = waiting_for(graph.invoke({"title": "mekanizma", "text": TEXT}, CONFIG))
    stop = waiting_for(graph.invoke(Command(resume=stop["candidates"]), CONFIG))
    assert all(o["warnings"] for s in stop["suggestions"] for o in s["options"])


def test_critic_warning_about_the_inventors_own_words_is_ignored(search):
    class Fussy(Model):
        def with_structured_output(self, schema, include_raw):
            if schema.__name__ != "SupportCheck":
                return super().with_structured_output(schema, include_raw)
            quotes = [{"quote": "takılan", "explanation": "yok"}, {"quote": "en az bir", "explanation": "yok"}]
            return RunnableLambda(lambda _: {"parsed": schema(unsupported=quotes)})

    graph = build_drafting_graph(Fussy(), search)
    stop = waiting_for(graph.invoke({"title": "mekanizma", "text": TEXT}, CONFIG))
    stop = waiting_for(graph.invoke(Command(resume=stop["candidates"][:1]), CONFIG))
    assert not any(o["warnings"] for o in stop["suggestions"][0]["options"])
