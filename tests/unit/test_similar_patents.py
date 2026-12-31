import pandas as pd
import pytest
from langgraph.types import Command

from packages.domain.schemas import TechnicalElement
from packages.graphs.drafting import build_drafting_graph, waiting_for
from packages.rag.clean_data import COLUMNS, build
from packages.rag.corporate_search import CorporateSearch
from packages.rag.similar_patents import similar_patents
from test_drafting import CONFIG, TEXT, Model

ROWS = [("8", "kanat", "taşıma sağlayan kanat (8)", "(0, 0)", "uçak kanadı", "P0001_a.xlsx", "kanat"),
        ("1", "gövde", "kanadı taşıyan gövde (1)", "(0, 0)", "katlanır yapı", "P0002_a.xlsx", "gövde, kanat"),
        ("2", "kanat", "gövdeye takılan kanat (2)", "(0, 0)", "katlanır yapı", "P0002_a.xlsx", "gövde, kanat")]


@pytest.fixture
def search(tmp_path):
    pd.DataFrame(ROWS, columns=list(COLUMNS)).to_excel(tmp_path / "raw.xlsx", index=False)
    build(tmp_path / "raw.xlsx").to_csv(tmp_path / "clean.csv", index=False, encoding="utf-8-sig")
    return CorporateSearch(tmp_path / "clean.csv")


def test_patent_with_more_parts_of_the_invention_comes_first(search):
    parts = [TechnicalElement(name=n, function="", evidence="cümle") for n in ("gövde", "kanat")]
    patents = similar_patents(search, "mekanizma", parts, set())
    assert [(p["code"], p["parts"]) for p in patents] == [("P0002", ["gövde", "kanat"]), ("P0001", ["kanat"])]
    assert [p["code"] for p in similar_patents(search, "mekanizma", parts, {"P0002"})] == ["P0001"]


def test_similar_patents_and_the_whole_database_are_two_choices(search):
    def definitions(chosen, thread):
        config = {"configurable": {"thread_id": thread}}
        graph = build_drafting_graph(Model(), search)
        stop = waiting_for(graph.invoke({"title": "mekanizma", "text": TEXT}, config))
        parts = [{**p, "function": "belirtilmemiş"} for p in stop["candidates"] if p["name"] in ("gövde", "kanat")]
        graph.invoke(Command(resume=[{**p, "function": ""} for p in parts]), config)
        stop = waiting_for(graph.invoke(Command(resume=[]), config))
        assert stop["step"] == "patents"
        stop = waiting_for(graph.invoke(Command(resume=chosen), config))
        return {s["name"]: s for s in stop["suggestions"]}

    def patents(suggestion, scope):
        return {option["source_ids"][0].split("-")[0] for option in suggestion["options"] if option["scope"] == scope}

    first = definitions(["P0001"], "one")
    assert patents(first["kanat"], "chosen") == {"P0001"} and patents(first["kanat"], "all") == {"P0001", "P0002"}
    assert patents(first["gövde"], "chosen") == set() and patents(first["gövde"], "all") == {"P0002"}
    everywhere = definitions([], "all")["kanat"]
    assert patents(everywhere, "chosen") == set() and patents(everywhere, "all") == {"P0001", "P0002"}
    assert len(everywhere["records"]) == 2


def test_only_patents_of_the_list_can_be_chosen(search):
    graph = build_drafting_graph(Model(), search)
    stop = waiting_for(graph.invoke({"title": "mekanizma", "text": TEXT}, CONFIG))
    graph.invoke(Command(resume=[{**p, "function": ""} for p in stop["candidates"]]), CONFIG)
    graph.invoke(Command(resume=[]), CONFIG)
    with pytest.raises(ValueError):
        graph.invoke(Command(resume=["P9999"]), CONFIG)


def test_published_patent_of_the_invention_itself_is_never_used(search):
    config = {"configurable": {"thread_id": "itself"}}
    graph = build_drafting_graph(Model(), search)
    stop = waiting_for(graph.invoke({"title": "mekanizma", "text": TEXT}, config))
    graph.invoke(Command(resume=[{**p, "function": ""} for p in stop["candidates"] if p["name"] == "kanat"]), config)
    graph.invoke(Command(resume=[]), config)
    stop = waiting_for(graph.invoke(Command(resume={"chosen": ["P0001", "P0002"], "itself": ["P0002"]}), config))
    assert {s for o in stop["suggestions"][0]["options"] for s in o["source_ids"]} == {"P0001-R2"}
    state = graph.get_state(config).values
    assert state["exclude_patents"] == ["P0002"] and [p["code"] for p in state["patents"]] == ["P0001"] and state["chosen_patents"] == ["P0001"]
