"""The complete drafting flow, from the text of an invention to a claim set.

    find parts -> EXPERT -> write definitions -> EXPERT -> plan claims -> EXPERT
    -> claims and check -> EXPERT -> specification

The flow stops at every EXPERT step (`interrupt`) and goes on when the expert answers, so
nothing written by a model reaches the claims without approval. LangGraph remembers where
each project stopped. `reopen` goes back to an earlier EXPERT step.
"""

from dataclasses import asdict
from typing import Protocol, TypedDict

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from packages.agents.claims import ApprovedDefinition, ClaimPlan, add_used_parts, suggest_plan, write_claims
from packages.agents.critic import check_one_sentence, check_references, check_support
from packages.agents.element_definitions import new_words, suggest_definitions
from packages.agents.invention_analysis import analyze_invention, mentions, split_sentences
from packages.agents.specification import write_specification
from packages.domain.schemas import Claim, TechnicalElement
from packages.rag.corporate_search import CorporateRecord

MAX_SENTENCES = 4  # about one part; more only distracts a small model


# EXPERT step -> the step before it
BEFORE = {
    "parts": "find_parts",
    "definitions": "write_definitions",
    "plan": "plan_claims",
    "claims": "write_and_check",
}


class Search(Protocol):
    """CorporateSearch (files) or DatabaseSearch (PostgreSQL)."""

    def search(self, element_name: str, title: str = "", other_elements: list[str] | None = None,
               exclude_patents: set[str] | None = None, limit: int = 5, function: str = "") -> list[CorporateRecord]: ...


class DraftState(TypedDict, total=False):
    title: str
    text: str
    exclude_patents: list[str]
    candidates: list[dict]  # TechnicalElement, everything the model found
    elements: list[dict]  # TechnicalElement, approved by the expert
    dropped: list[str]
    suggestions: list[dict]  # one per element: name, element, options, records, problems
    definitions: list[dict]  # ApprovedDefinition, chosen by the expert
    plan: dict  # ClaimPlan
    style: str  # form of the claims, see packages.agents.claims
    claims: list[dict]
    references: dict[str, str]
    problems: list[str]
    specification: list[dict]  # Section


def sentences_about(name: str, text: str) -> list[str]:
    return [s for s in split_sentences(text) if mentions(s, name)][:MAX_SENTENCES]


def grounded(element: TechnicalElement, text: str) -> TechnicalElement:
    """Use the inventor's own sentences instead of the relations that the model wrote.

    If the expert replaced the inventor's word by the corporate term, the text does not have
    the new name; then the evidence sentence is used.
    """
    sentences = sentences_about(element.name, text) or [element.evidence, *element.relations]
    return element.model_copy(update={"relations": sentences})


def check_options(llm: BaseChatModel, options: list[dict], invention: str) -> None:
    """One question to the critic for all three options; warnings are added to the option.

    A small model also complains about words that are in the text, or about "en az bir". So a
    warning is kept only if the quoted words contain something that the inventor did not write.
    """
    try:
        issues = check_support(llm, "\n".join(o["text"] for o in options), invention)
    except ValueError:
        for option in options:
            option["warnings"].append("Denetçi bu öneriyi kontrol edemedi.")
        return
    for issue in issues:
        unknown = new_words(issue.quote, invention)
        for option in options:
            if unknown and issue.quote.casefold() in option["text"].casefold():
                warning = f"Buluş metninde geçmiyor: {', '.join(unknown)}"
                if warning not in option["warnings"]:
                    option["warnings"].append(warning)


def formal_problems(claims: list[Claim], references: dict[str, str]) -> list[str]:
    return [
        f"{claim.number}. istem, '{issue.quote}': {issue.explanation}"
        for claim in claims
        for issue in check_one_sentence(claim) + check_references(claim.text, references)
    ]


def build_drafting_graph(llm: BaseChatModel, search: Search, checkpointer=None):
    """Compile the flow. Pass a database checkpointer to keep projects after a restart."""

    def find_parts(state: DraftState) -> DraftState:
        tell = get_stream_writer()
        analysis = analyze_invention(llm, state["text"], lambda done, total: tell({"done": done, "total": total}))
        return {"candidates": [e.model_dump() for e in analysis.elements],
                "dropped": [*analysis.not_a_part, *analysis.not_in_text]}

    def approve_parts(state: DraftState) -> DraftState:
        answer = interrupt({"step": "parts", "candidates": state["candidates"], "dropped": state["dropped"]})
        elements = []
        for element in answer:  # a part added by the expert has no evidence yet
            sentence = next(iter(sentences_about(element["name"], state["text"])), "Uzman ekledi.")
            elements.append(TechnicalElement(**{**element, "evidence": element.get("evidence") or sentence}).model_dump())
        if not elements:
            raise ValueError("En az bir unsur onaylanmalı.")
        return {"elements": elements}

    def write_definitions(state: DraftState) -> DraftState:
        names = [element["name"] for element in state["elements"]]
        earlier = {s["name"]: s for s in state.get("suggestions", []) if s["options"]}
        tell = get_stream_writer()
        suggestions = []
        for number, data in enumerate(state["elements"]):
            tell({"done": number, "total": len(names), "name": data["name"]})
            known = earlier.get(data["name"])
            if known and known["element"] == data:  # nothing changed since the last time
                suggestions.append(known)
                continue
            element = grounded(TechnicalElement(**data), state["text"])
            others = [name for name in names if name != element.name]
            records = search.search(element.name, state["title"], others, function=element.function,
                                    exclude_patents=set(state.get("exclude_patents", [])))
            item = {"name": element.name, "element": data, "records": [asdict(r) for r in records],
                    "options": [], "problems": []}
            try:
                result = suggest_definitions(llm, element, state["title"], records, others)
            except ValueError as error:
                item["problems"].append(str(error))
            else:
                item["options"] = [{**s.model_dump(), "warnings": []} for s in result.output.suggestions]
                item["problems"] = result.problems
                facts = "\n".join([f"{element.name}: {element.function}", *element.relations])
                check_options(llm, item["options"], facts)
            suggestions.append(item)
        return {"suggestions": suggestions}

    def approve_definitions(state: DraftState) -> DraftState:
        answer = interrupt({"step": "definitions", "suggestions": state["suggestions"]})
        if not answer:
            raise ValueError("En az bir tanım onaylanmalı.")
        return {"definitions": [asdict(ApprovedDefinition(d["name"], d["text"])) for d in answer]}

    def plan_claims(state: DraftState) -> DraftState:
        names = list(dict.fromkeys(d["name"] for d in state["definitions"]))
        try:
            plan = suggest_plan(llm, state["title"], state["text"], names)
        except ValueError:  # the expert can still choose the parts
            plan = ClaimPlan(independent=names, new=names[-1:])
        plan = add_used_parts(plan, [ApprovedDefinition(**d) for d in state["definitions"]])
        return {"plan": plan.model_dump()}

    def approve_plan(state: DraftState) -> DraftState:
        answer = dict(interrupt({"step": "plan", "plan": state["plan"]}))
        style = answer.pop("style", state.get("style", "characterized"))
        return {"plan": ClaimPlan(**answer).model_dump(), "style": style}

    def write_and_check(state: DraftState) -> DraftState:
        definitions = [ApprovedDefinition(**d) for d in state["definitions"]]
        result = write_claims(state["title"], definitions, ClaimPlan(**state["plan"]), state["style"])
        return {"claims": [c.model_dump() for c in result.claims], "references": result.references,
                "problems": result.problems + formal_problems(result.claims, result.references)}

    def approve_claims(state: DraftState) -> DraftState:
        answer = interrupt({"step": "claims", "claims": state["claims"], "problems": state["problems"]})
        claims = [Claim(**claim) for claim in answer]
        if answer == state["claims"]:
            return {"claims": answer}
        return {"claims": answer, "problems": formal_problems(claims, state["references"])}

    def write_description(state: DraftState) -> DraftState:
        claims = [Claim(**claim) for claim in state["claims"]]
        sections = write_specification(llm, state["title"], state["text"], claims, state["references"])
        return {"specification": [asdict(section) for section in sections]}

    graph = StateGraph(DraftState)
    steps = [find_parts, approve_parts, write_definitions, approve_definitions, plan_claims, approve_plan,
             write_and_check, approve_claims, write_description]
    for step in steps:
        graph.add_node(step.__name__, step)
    for first, second in zip([START, *(s.__name__ for s in steps)], [*(s.__name__ for s in steps), END]):
        graph.add_edge(first, second)
    return graph.compile(checkpointer=checkpointer or InMemorySaver())


def waiting_for(result: dict) -> dict | None:
    """What the expert is asked now, or None if the flow has finished."""
    stops = result.get("__interrupt__")
    return stops[0].value if stops else None


def reopen(graph, config: dict, step: str) -> None:
    """Go back to an EXPERT step. Later results are made again after the new answer."""
    graph.update_state(config, {}, as_node=BEFORE[step])
