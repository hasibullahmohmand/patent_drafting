import pandas as pd
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

from packages.graphs.drafting import build_drafting_graph, own_options, reopen, waiting_for
from packages.rag.clean_data import COLUMNS, build
from packages.rag.corporate_search import CorporateSearch
from packages.graphs.drafting import validate_plan_answer, checked_definitions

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
                "TidyList": {"rows": [{"number": 1, "name": "gövde"}]},
                "NameMatches": {"rows": []},
                "Subjects": {"rows": []},
                "PartNames": {"names": ["pim"] if "pim" in request.lower() else []},
                "Description": {"function": "kanadı kilitler", "sentence": 1},
                "Questions": {"questions": ["Kanat kaç derece dönüyor?"]},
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


def approve_parts(graph, parts, answers=()):
    """The expert approves the parts and gives the answers of the inventor."""
    stop = waiting_for(graph.invoke(Command(resume=parts), CONFIG))
    assert stop["step"] == "questions"
    return choose_patents(graph, waiting_for(graph.invoke(Command(resume=list(answers)), CONFIG)))


def choose_patents(graph, stop):
    if stop["step"] != "patents":
        return stop
    return waiting_for(graph.invoke(Command(resume=[p["code"] for p in stop["patents"]]), CONFIG))


def test_flow_stops_for_every_decision_and_then_writes_claims(search):
    graph = build_drafting_graph(Model(), search)
    stop = waiting_for(graph.invoke({"title": "mekanizma", "text": TEXT}, CONFIG))
    assert stop["step"] == "parts" and len(stop["candidates"]) == 3

    stop = approve_parts(graph, stop["candidates"][:2])
    assert stop["step"] == "definitions" and len(stop["suggestions"]) == 2  # the expert removed one part
    options = stop["suggestions"][0]["options"]
    assert [bool(o["warnings"]) for o in options] == [True, False, False]  # the most complete one first

    chosen = [{"name": s["name"], "text": s["options"][1]["text"]} for s in stop["suggestions"]]
    chosen[0]["text"] = "uzmanın değiştirdiği " + chosen[0]["name"]
    stop = waiting_for(graph.invoke(Command(resume=chosen), CONFIG))
    assert stop["step"] == "plan"

    stop = waiting_for(graph.invoke(Command(resume=stop["plan"]), CONFIG))
    assert stop["step"] == "claims" and len(stop["claims"]) == 2 and stop["problems"] == []
    assert "uzmanın değiştirdiği" in stop["claims"][0]["text"].lower()

    stop["claims"][0]["text"] += " İkinci cümle."
    stop = waiting_for(graph.invoke(Command(resume=stop["claims"]), CONFIG))
    assert stop["step"] == "claims" and any("tek cümle" in problem for problem in stop["problems"])
    result = graph.invoke(Command(resume=stop["claims"]), CONFIG)
    assert waiting_for(result)["step"] == "claims"  # unchanged submission cannot waive a structural failure
    fixed = result["claims"]
    fixed[0]["text"] = fixed[0]["text"].removesuffix(" İkinci cümle.")
    result = graph.invoke(Command(resume=fixed), CONFIG)
    assert waiting_for(result)["step"] == "specification" and len(result["specification"]) == 6
    result = graph.invoke(Command(resume={"sections": result["specification"]}), CONFIG)
    assert waiting_for(result)["step"] == "specification"  # missing expert fields still require review
    sections = [{**s, "paragraphs": [TEXT if "[UZMAN" in p else p for p in s["paragraphs"]]} for s in result["specification"]]
    result = graph.invoke(Command(resume={"sections": sections}), CONFIG)
    assert waiting_for(result) is None and result["specification_approved"]


def test_expert_can_go_back_and_unchanged_parts_are_not_written_again(search):
    model = Model()
    graph = build_drafting_graph(model, search)
    stop = waiting_for(graph.invoke({"title": "mekanizma", "text": TEXT}, CONFIG))
    stop = approve_parts(graph, stop["candidates"][:2])
    first = stop["suggestions"]

    reopen(graph, CONFIG, "parts")
    stop = waiting_for(graph.invoke(None, CONFIG))
    assert stop["step"] == "parts" and len(stop["candidates"]) == 3
    model.broken = ("DefinitionSuggestions",)  # would fail if they were written again
    added = {"name": "kilit", "function": "tutar"}
    stop = approve_parts(graph, [*stop["candidates"][:2], added])
    assert stop["suggestions"][:2] == first and stop["suggestions"][2]["element"]["evidence"] == "Uzman ekledi."


def test_flow_goes_on_when_the_model_fails(search):
    graph = build_drafting_graph(Model(broken=("DefinitionSuggestions", "ClaimPlan")), search)
    stop = waiting_for(graph.invoke({"title": "mekanizma", "text": TEXT}, CONFIG))
    stop = approve_parts(graph, stop["candidates"])
    assert all(s["options"] == [] and s["problems"] for s in stop["suggestions"] if not s["records"])
    assert all(s["options"] for s in stop["suggestions"] if s["records"])
    stop = waiting_for(graph.invoke(Command(resume=[{"name": "kanat", "text": "elle yazılan kanat"}]), CONFIG))
    assert stop["plan"]["independent"] == ["kanat"]


def test_option_that_could_not_be_checked_says_so(search):
    graph = build_drafting_graph(Model(broken=("SupportCheck",)), search)
    stop = waiting_for(graph.invoke({"title": "mekanizma", "text": TEXT}, CONFIG))
    stop = approve_parts(graph, stop["candidates"])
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
    stop = approve_parts(graph, stop["candidates"][:1])
    assert not any(o["warnings"] for o in stop["suggestions"][0]["options"])


ANSWERS = [
    {"part": "gövde", "kind": "function", "question": "?", "answer": "Yükü taşır. Kanadı pim kilitler."},
    {"part": "kanat", "kind": "place", "question": "?", "answer": "bilinmiyor"},
    {"part": "", "kind": "general", "question": "?", "answer": "Evet."},
]


def test_answers_correct_the_parts_and_add_new_ones(search):
    graph = build_drafting_graph(Model(), search)
    stop = waiting_for(graph.invoke({"title": "mekanizma", "text": TEXT}, CONFIG))
    stop = approve_parts(graph, stop["candidates"], ANSWERS)
    assert stop["step"] == "revision" and stop["changed"] == ["gövde", "pim"]  # unknown and unclear answers are not used
    assert stop["candidates"][0]["function"] == "Yükü taşır. Kanadı pim kilitler."
    text = graph.get_state(CONFIG).values["text"]
    assert "Gövde: Yükü taşır." in text and "Evet" not in text
    stop = choose_patents(graph, waiting_for(graph.invoke(Command(resume=stop["candidates"]), CONFIG)))
    assert [s["name"] for s in stop["suggestions"]] == ["gövde", "menteşe", "kanat", "pim"]

    reopen(graph, CONFIG, "questions")  # without the answers everything is as before
    stop = waiting_for(graph.invoke(None, CONFIG))
    assert stop["step"] == "questions"
    stop = choose_patents(graph, waiting_for(graph.invoke(Command(resume=[]), CONFIG)))
    values = graph.get_state(CONFIG).values
    assert stop["step"] == "definitions" and values["text"] == TEXT and len(values["elements"]) == 3


def test_expert_decides_early_what_is_defended(search):
    graph = build_drafting_graph(Model(broken=("ClaimPlan",)), search)  # the model is not asked
    stop = waiting_for(graph.invoke({"title": "mekanizma", "text": TEXT}, CONFIG))
    roles = {"gövde": "known", "menteşe": "new", "kanat": "dependent"}
    stop = approve_parts(graph, [{**e, "role": roles[e["name"]]} for e in stop["candidates"]])
    chosen = [{"name": s["name"], "text": s["options"][0]["text"]} for s in stop["suggestions"]]
    stop = waiting_for(graph.invoke(Command(resume=chosen), CONFIG))
    assert stop["plan"] == {"independent": ["gövde", "menteşe"], "new": ["menteşe"]}


def test_common_corporate_name_is_found_without_the_model(search, monkeypatch):
    monkeypatch.setattr("packages.graphs.drafting.COMMON_NAME", 1)
    graph = build_drafting_graph(Model(), search)
    stop = waiting_for(graph.invoke({"title": "mekanizma", "text": TEXT}, CONFIG))
    parts = [e for e in stop["candidates"] if e["name"] != "kanat"]
    answer = {"part": "gövde", "kind": "place", "question": "?", "answer": "Gövde bir kanat ile bağlanır."}
    assert "kanat" in approve_parts(graph, parts, [answer])["changed"]


def test_negative_report_never_asks_model_to_invent_a_new_part(search):
    graph = build_drafting_graph(Model(broken=("ClaimPlan",)), search)
    state = {"title": "mekanizma", "text": TEXT,
             "report": [{"number": 1, "text": "kanat", "novelty": False, "inventive_step": False}],
             "elements": [{"name": "kanat", "role": "known", "report_numbers": [1]}],
             "definitions": [{"name": "kanat", "text": "katlanan kanat"}]}
    result = graph.nodes["plan_claims"].invoke(state)
    assert result["plan"]["new"] == [] and result["plan_warnings"]
    with pytest.raises(ValueError, match="gerekçe"):
        validate_plan_answer({"independent": ["kanat"], "new": ["kanat"]}, state)
    validate_plan_answer({"independent": ["kanat"], "new": ["kanat"],
                          "decision_reason": "Uzmanın yeni belgeyle güncellediği savunma kararı."}, state)


def test_corporate_match_is_offered_without_model_generation(search):
    graph = build_drafting_graph(Model(broken=("DefinitionSuggestions",)), search)
    stop = waiting_for(graph.invoke({"title": "mekanizma", "text": TEXT}, CONFIG))
    stop = approve_parts(graph, [e for e in stop["candidates"] if e["name"] == "kanat"])
    suggestion = stop["suggestions"][0]
    assert suggestion["options"] and suggestion["options"][0]["source_ids"] == ["P0001-R2"]
    assert suggestion["options"][0]["text"] == "taşıma sağlayan kanat"


def test_plan_cannot_add_an_unapproved_part_or_depend_on_a_missing_part():
    state = {"definitions": [{"name": "kapak", "text": "kapatan kapak"}]}
    for plan in [{"independent": ["kapak"], "new": []}, {"independent": ["kapak"], "new": ["pim"]},
                 {"independent": ["kapak", "pim"], "new": ["kapak"]}]:
        with pytest.raises(ValueError):
            validate_plan_answer(plan, state)


def test_definition_sources_must_belong_to_the_selected_element():
    state = {"suggestions": [{"name": "kapak", "records": [{"source_id": "P0001-R2"}]}]}
    chosen = [{"name": "kapak", "text": "kapatan kapak", "source_ids": ["P0001-R2"]}]
    assert checked_definitions(chosen, state) == chosen
    with pytest.raises(ValueError):
        checked_definitions([{**chosen[0], "source_ids": ["P9999-R1"]}], state)


def test_new_names_reach_every_later_step(search):
    class Turkish(Model):
        def with_structured_output(self, schema, include_raw):
            if schema.__name__ != "TidyList":
                return super().with_structured_output(schema, include_raw)
            rows = [{"number": 1, "name": "gövde"}, {"number": 2, "name": "mafsal"}, {"number": 3, "name": "kanat"}]
            return RunnableLambda(lambda messages: {"raw": AIMessage(""), "parsed": schema(rows=rows), "parsing_error": None})

    graph = build_drafting_graph(Turkish(), search, large_model=True)
    stop = waiting_for(graph.invoke({"title": "mekanizma", "text": TEXT}, CONFIG))
    assert [(c["name"], c["text_name"]) for c in stop["candidates"]] == [("gövde", ""), ("mafsal", "menteşe"), ("kanat", "")]
    approve_parts(graph, stop["candidates"])
    text = graph.get_state(CONFIG).values["text"]
    assert text == "Gövdeye bir mafsal (menteşe) takılıyor. Kanat bu mafsal (menteşe) ile katlanıyor."
    reopen(graph, CONFIG, "parts")  # another name: the text starts again from the document
    stop = waiting_for(graph.invoke(None, CONFIG))
    parts = [{**c, "name": "bağlantı"} if c["name"] == "mafsal" else c for c in stop["candidates"]]
    graph.invoke(Command(resume=parts), CONFIG)
    assert "mafsal" not in graph.get_state(CONFIG).values["text"]


def test_large_model_always_writes_for_this_invention_and_records_stay_below(search):
    graph = build_drafting_graph(Model(), search, large_model=True)
    stop = waiting_for(graph.invoke({"title": "mekanizma", "text": TEXT}, CONFIG))
    parts = [{**c, "function": "taşıma sağlar"} for c in stop["candidates"] if c["name"] == "kanat"]
    item = approve_parts(graph, parts)["suggestions"][0]
    assert [o.get("scope", "own") for o in item["options"]] == ["own", "own", "own", "chosen", "all"]
    assert item["options"][-1]["source_ids"] == ["P0001-R2"] and len(item["records"]) == 1
    names = [{"name": "kanat", "text": item["options"][1]["text"], "source_ids": item["options"][1]["source_ids"]}]
    assert waiting_for(graph.invoke(Command(resume=names), CONFIG))["step"] == "plan"


def test_definitions_are_written_with_the_names_that_the_expert_chose():
    seen = []

    class Reader(Model):
        def with_structured_output(self, schema, include_raw):
            if schema.__name__ != "DefinitionSuggestions":
                return super().with_structured_output(schema, include_raw)

            def answer(messages):
                seen.append(messages[1].content)
                texts = ("mahfazaya bağlanan kanat", "cluster casing'e bağlanan kanat", "dönen kanat")
                return {"raw": AIMessage(""), "parsed": schema(element_name="kanat", suggestions=[{"text": t} for t in texts])}
            return RunnableLambda(answer)

    part = {"name": "kanat", "function": "Cluster casing'e bağlanır.", "relations": ["cluster casing üzerinde durur"], "evidence": "x"}
    elements = [part, {"name": "mahfaza", "text_name": "cluster casing", "function": "", "relations": [], "evidence": "x"}]
    options, problems = own_options(Reader(), part, "mekanizma", "Kanat kapak (mahfaza (cluster casing))'ya bağlanır.", elements)
    assert "cluster casing" not in seen[0].lower() and "kapak" not in seen[0]
    left = [any("eski ad" in w for w in o["warnings"]) for o in options]
    assert left == [False, True, False] and problems  # the model repeated it, so the expert is told
