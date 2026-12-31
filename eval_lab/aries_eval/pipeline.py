"""The workflow under test, as a LangGraph graph. Each node is one place an error can start."""

import re
from typing import TypedDict

from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from . import prompts, variants
from .cases import Case
from .corpus import Definition, Patent
from .llm import Model, OutputError
from .retrieval import Retriever
from .text import NUMERAL, strip_numerals

NODES = (
    "extract_elements",
    "select_patents",
    "retrieve_definitions",
    "write_general",
    "write_specific",
)
NODE_LABELS = {
    "extract_elements": "Unsur çıkarımı",
    "select_patents": "En yakın 5 patent",
    "retrieve_definitions": "Tanım arama",
    "write_general": "Genel tanım",
    "write_specific": "Buluşa özgü tanım",
}


class Element(BaseModel):
    name: str
    function: str = ""
    evidence: list[str] = Field(default_factory=list)


class Extraction(BaseModel):
    elements: list[Element]


class GeneralDefinition(BaseModel):
    definition: str
    used_sources: list[int] = Field(default_factory=list)


class SpecificDefinition(BaseModel):
    name: str
    definition: str = ""
    evidence: list[str] = Field(default_factory=list)


class SpecificDefinitions(BaseModel):
    items: list[SpecificDefinition]


class State(TypedDict, total=False):
    case: Case
    elements: list[Element]
    patents: list[Patent]
    candidates: dict[str, list[Definition]]
    general: dict[str, GeneralDefinition]
    specific: dict[str, SpecificDefinition]
    failures: dict[str, str]


def step(name: str, function):
    """A named operation, so that it becomes its own span inside the node."""
    return RunnableLambda(function).with_config(run_name=name)


def clean_name(name: str) -> str:
    return re.sub(r"\s+", " ", strip_numerals(name)).strip(" .,;:")


def build_graph(
    model: Model,
    retriever: Retriever,
    repetition: int = 1,
    given: list[Element] | None = None,
    until: str = "write_specific",
    extraction: str = "lab",
    definitions: str = "lab",
):
    """`given` replaces extraction with the answer key: it tests the later nodes alone."""

    def extract_elements(state: State) -> State:
        if given is not None:
            return {"elements": given}
        case = state["case"]
        if extraction == "lab":
            user = f"Buluşun başlığı: {case.title}\n\n{case.numbered()}"
            found = model.ask(
                prompts.EXTRACT, user, Extraction, repetition=repetition, images=case.figure_paths
            ).elements
        else:
            found = [
                Element(
                    name=e.canonical_name, function=e.technical_function or "", evidence=e.span_ids
                )
                for e in variants.extract(model, case, extraction, repetition)
            ]
        unique: dict[str, Element] = {}
        for e in found:
            name = clean_name(e.name)
            if name:
                unique.setdefault(name.casefold(), e.model_copy(update={"name": name}))
        return {"elements": list(unique.values())}

    def select_patents(state: State) -> State:
        case = state["case"]
        names = ", ".join(e.name for e in state["elements"])
        description = f"{case.title}. Unsurlar: {names}. {case.text[:1500]}"
        return {"patents": retriever.select_patents(description)}

    def retrieve_definitions(state: State) -> State:
        def search(e: Element) -> list[Definition]:
            return retriever.definitions_for(e.name, e.function, state["patents"])

        return {
            "candidates": {
                e.name: step(f"search:{e.name}", search).invoke(e) for e in state["elements"]
            }
        }

    def write_general(state: State) -> State:
        if definitions == "karma":
            return {}
        general: dict[str, GeneralDefinition] = {}
        failures: dict[str, str] = {}

        def write(e: Element) -> GeneralDefinition:
            sources = state["candidates"][e.name]
            if definitions == "uygulama":
                text, used = variants.general(model, e.name, e.function, sources, repetition)
                return GeneralDefinition(definition=text, used_sources=used)
            lines = [
                f"[{i}] {d.name} ({d.title}): {strip_numerals(d.text)}"
                for i, d in enumerate(sources, start=1)
            ]
            user = f"Unsur: {e.name}\n\nKurumsal tanımlar:\n" + ("\n".join(lines) or "yok")
            answer = model.ask(prompts.GENERAL, user, GeneralDefinition, repetition=repetition)
            used = [i for i in answer.used_sources if 1 <= i <= len(sources)]
            return answer.model_copy(update={"used_sources": used})

        for e in state["elements"]:
            try:
                general[e.name] = step(f"write:{e.name}", write).invoke(e)
            except OutputError as error:
                failures[f"write_general|{e.name}"] = str(error)
        return {"general": general, "failures": failures}

    def write_specific(state: State) -> State:
        case = state["case"]
        general = {name: item.definition for name, item in state.get("general", {}).items()}
        if definitions == "uygulama":
            names = [e.name for e in state["elements"]]
            written = variants.specific(model, case, names, general, repetition)
            return {
                "specific": {
                    n: SpecificDefinition(name=n, definition=d) for n, d in written.items()
                }
            }
        if definitions == "karma":
            system, user = variants.mixed_request(case, state["candidates"])
            answer = model.ask(system, user, SpecificDefinitions, repetition=repetition)
            return {"specific": {clean_name(i.name): i for i in answer.items}}
        lines = [f"- {e.name}: {general.get(e.name, '')}" for e in state["elements"]]
        user = f"{case.title}\n\n{case.numbered()}\n\nUnsurlar ve genel tanımları:\n" + "\n".join(
            lines
        )
        answer = model.ask(prompts.SPECIFIC, user, SpecificDefinitions, repetition=repetition)
        return {"specific": {clean_name(i.name): i for i in answer.items}}

    functions = {
        "extract_elements": extract_elements,
        "select_patents": select_patents,
        "retrieve_definitions": retrieve_definitions,
        "write_general": write_general,
        "write_specific": write_specific,
    }
    graph = StateGraph(State)
    previous = START
    for name in NODES[: NODES.index(until) + 1]:
        graph.add_node(name, functions[name])
        graph.add_edge(previous, name)
        previous = name
    graph.add_edge(previous, END)
    return graph.compile()


def leaks_case_detail(definition: str) -> str | None:
    """Rule check that needs no judge: numerals and numbers must not be in a general definition."""
    if NUMERAL.search(definition):
        return "referans numarası içeriyor"
    if re.search(r"\d", definition):
        return "sayı veya ölçü içeriyor"
    return None
