"""The complete drafting flow, from the text of an invention to a claim set.

    find parts -> EXPERT -> questions to the inventor -> EXPERT (answers)
    -> corrections -> EXPERT -> write definitions -> EXPERT -> plan claims -> EXPERT
    -> claims and check -> EXPERT -> specification

Without answers the corrections are skipped.

The flow stops at every EXPERT step (`interrupt`) and goes on when the expert answers, so
nothing written by a model reaches the claims without approval. LangGraph remembers where
each project stopped. `reopen` goes back to an earlier EXPERT step.
"""

import re
from dataclasses import asdict
from typing import Protocol, TypedDict

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from packages.agents.claims import ApprovedDefinition, ClaimPlan, add_used_parts, mentioned, suggest_plan, write_claims
from packages.agents.critic import check_one_sentence, check_references, check_support
from packages.agents.duplicates import join_duplicates
from packages.agents.element_definitions import new_words, suggest_definitions
from packages.agents.general_term import checked_general_term, suggest_general_term
from packages.agents.invention_analysis import (
    analyze_invention, describe_part, is_the_invention, mentions, merge_names, possible_names, read_sentences,
    same_name, split_sentences,
)
from packages.agents.name_matches import other_names_of
from packages.agents.questions import answer_sentences, is_useful, says_nothing, write_questions
from packages.agents.relations import missing_suffixes, reversed_places
from packages.agents.report_roles import link_to_report, subjects_of
from packages.agents.specification import write_specification
from packages.agents.validation import (
    add_evidence, claim_review, claim_traceability, resolve_review, review_problems, source_text, specification_review,
)
from packages.agents.tidy_parts import renamed_again, tidy_new_parts, tidy_parts, with_new_names, without_old_names
from packages.domain.schemas import Claim, TechnicalElement
from packages.domain.research import feature_role
from packages.rag.similar_patents import similar_patents
from packages.rag.corporate_search import CorporateRecord, normalize

COMMON_NAME = 10  # patents
MAX_SENTENCES = 4  # about one part; more only distracts a small model


# EXPERT step -> the step before it
WRITTEN = 2  # raised when definitions are written in another way, so that old ones are written again
EXAMPLES = 3  # corporate definitions that show the model the wording of the company
SEARCHED = 30  # records per part and scope, before those of other kinds of parts are left out
MAX_CORPORATE = 4  # options from the similar patents, and as many from the whole database
BEFORE = {
    "parts": "find_parts",
    "questions": "ask_inventor",
    "revision": "apply_answers",
    "patents": "find_patents",
    "definitions": "write_definitions",
    "plan": "plan_claims",
    "claims": "write_and_check",
    "specification": "write_description",
}


class Search(Protocol):
    """CorporateSearch (files) or DatabaseSearch (PostgreSQL)."""

    def search(self, element_name: str, title: str = "", other_elements: list[str] | None = None,
               exclude_patents: set[str] | None = None, limit: int = 5, function: str = "",
               only_patents: set[str] | None = None) -> list[CorporateRecord]: ...

    def names_in_use(self, names: list[str], min_patents: int) -> set[str]: ...


class DraftState(TypedDict, total=False):
    title: str
    text: str  # what the inventor wrote, with the answers
    original_text: str  # without the answers
    document_text: str  # without the answers and without the new names of the parts
    exclude_patents: list[str]
    report: list[dict]  # elements of the research report: number, text, is_new
    report_documents: list[str]  # patents that the report compares
    report_unclear: list[int]  # elements of the report that name none of the parts
    report_review_note: str
    candidates: list[dict]  # TechnicalElement, everything the model found
    elements: list[dict]  # TechnicalElement, approved by the expert
    dropped: list[str]
    left_out: dict[str, str]  # parts that are shown but not ticked: name -> reason
    revised_left_out: dict[str, str]  # the same for the parts from the answers
    questions: list[dict]  # Question
    answers: list[dict]  # part, kind, question, answer
    approved_parts: list[dict]  # TechnicalElement, before the answers
    revised: list[dict]  # TechnicalElement, with the answers
    changed: list[str]  # parts that are new or different because of the answers
    patents: list[dict]  # similar earlier patents: code, title, parts
    chosen_patents: list[str]  # their definitions are preferred
    suggestions: list[dict]  # one per element: name, element, options, records, problems
    definitions: list[dict]  # ApprovedDefinition, chosen by the expert
    plan: dict  # ClaimPlan
    general_proposal: dict  # a common name for parts that replace each other: name, text, members
    general: dict  # the same, if the expert uses it in claim 1
    plan_warnings: list[str]
    plan_decision_reason: str
    style: str  # form of the claims, see packages.agents.claims
    claims: list[dict]
    references: dict[str, str]
    problems: list[str]
    check_again: bool  # the expert must see new problems in the claims
    specification: list[dict]  # Section
    claims_review: dict
    specification_review: dict
    claim_resolutions: list[dict]
    specification_resolutions: list[dict]
    expert_evidence: list[dict]
    claim_traceability: list[dict]
    specification_approved: bool
    figure_captions: list[str]


def sentences_about(name: str, text: str) -> list[str]:
    return [s for s in split_sentences(text) if mentions(s, name)][:MAX_SENTENCES]


def grounded(element: TechnicalElement, text: str) -> TechnicalElement:
    """Use the inventor's own sentences instead of the relations that the model wrote.

    If the expert replaced the inventor's word by the corporate term, the text does not have
    the new name; then the evidence sentence is used.
    """
    sentences = sentences_about(element.name, text) or [element.evidence]
    approved = [relation for relation in element.relations if len(relation.split()) > 2]  # not only a name
    return element.model_copy(update={"relations": list(dict.fromkeys(sentences + approved))})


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


def is_same_part(record: CorporateRecord) -> bool:
    return record.same_name or record.related_name or record.match_kind == "synonym"


def corporate_options(records: list[CorporateRecord], scope: str) -> list[dict]:
    """The best earlier definitions as options, every text once."""
    options: dict[str, dict] = {}
    for record in records:
        if record.definition in options or len(options) == MAX_CORPORATE:
            continue
        warnings = ["Kurumsal tanım adayıdır; eski buluşa özgü özellik ve bağlantıları güncel buluşla karşılaştırın."]
        if not record.same_name:
            warnings.append(f"Kurumsal kayıttaki ad '{record.element_name}'; seçtiğiniz terimle tutarlılığını kontrol edin.")
        options[record.definition] = {"text": record.definition, "source_ids": [record.source_id], "warnings": warnings, "scope": scope}
    return list(options.values())


def own_options(llm: BaseChatModel, data: dict, title: str, text: str, elements: list[dict],
                records: list[CorporateRecord] = ()) -> tuple[list[dict], list[str]]:
    """Three definitions for this invention, checked, the most complete one first; and what the agent could not repair.

    The facts come only from the text of the inventor. `records` are examples of the company's wording.
    """
    names = [e["name"] for e in elements]

    def renamed(value: str) -> str:
        return without_old_names(with_new_names(value, elements), elements)

    data = {**data, "function": renamed(data["function"]), "relations": [renamed(r) for r in data["relations"]], "evidence": renamed(data["evidence"])}
    element = grounded(TechnicalElement(**data), renamed(text))
    old_names = {e["text_name"]: e["name"] for e in elements if e.get("text_name")}
    result = suggest_definitions(llm, element, title, list(records), [name for name in names if name != element.name], old_names)
    options = [{**s.model_dump(), "text": without_old_names(s.text, elements), "warnings": []} for s in reversed(result.output.suggestions)]
    for option in options:
        left = [f"'{old}'" for old, new in old_names.items() if mentions(option["text"], old) and not mentions(new, old)]
        if left:
            option["warnings"].append(f"Belgedeki eski ad kalmış: {', '.join(left)}")
    check_options(llm, options, "\n".join([f"{element.name}: {element.function}", *element.relations]))
    for option in options:
        option["warnings"] += reversed_places(option["text"], element.name, names, text)
        option["warnings"] += missing_suffixes(option["text"], names)
    return options, result.problems


def formal_problems(claims: list[Claim], references: dict[str, str]) -> list[str]:
    return [
        f"{claim.number}. istem, '{issue.quote}': {issue.explanation}"
        for claim in claims
        for issue in check_one_sentence(claim) + check_references(claim.text, references)
    ]


def validate_plan_answer(answer: dict, state: dict) -> None:
    names = {d["name"] for d in state.get("definitions", [])}
    independent, new = set(answer.get("independent", [])), set(answer.get("new", []))
    if general := checked_general_term(answer.get("general"), sorted(names)):
        if independent & set(general["members"]):
            raise ValueError("Ortak adın kapsadığı unsurlar bağımlı istemde olmalı.")
        new |= set(general["members"])  # the common name is defended because of these parts
        independent |= new
    if not new or not new <= independent or not independent <= names:
        raise ValueError("Bağımsız istemde yalnızca onaylı unsurları seçin ve savunulacak en az bir unsuru uzman olarak belirleyin.")
    if state.get("report"):
        features = {r["number"]: r for r in state["report"]}
        parts = {e["name"]: e for e in state.get("elements", [])}
        overrides = [n for n in new if not any(  # a part can also be named in other, known features
            number in features and feature_role(features[number]) == "new" for number in parts.get(n, {}).get("report_numbers", []))]
        if general and any(n not in overrides for n in general["members"]):
            overrides = [n for n in overrides if n not in general["members"]]
        if overrides and len(answer.get("decision_reason", "").strip()) < 10:
            raise ValueError("Rapordan farklı veya raporda eşlenmemiş savunma tercihinizin gerekçesini yazın.")


def checked_definitions(answer: list[dict], state: dict) -> list[dict]:
    if not answer:
        raise ValueError("En az bir tanım onaylanmalı.")
    sources = {s["name"]: {r["source_id"] for r in s["records"]} for s in state["suggestions"]}
    for item in answer:
        if item["name"] not in sources or not set(item.get("source_ids", [])) <= sources[item["name"]]:
            raise ValueError("Tanım yalnızca bu unsur için getirilen kurumsal kaynaklara bağlanabilir.")
    return [asdict(ApprovedDefinition(d["name"], d["text"], d.get("source_ids", []))) for d in answer]


def build_drafting_graph(llm: BaseChatModel, search: Search, checkpointer=None, *, large_model: bool = False):
    """Compile the flow. Pass a database checkpointer to keep projects after a restart.

    A `large_model` reads the text once, a small one also reads every sentence alone.
    """

    def find_parts(state: DraftState) -> DraftState:
        tell = get_stream_writer()
        analysis = analyze_invention(llm, state["text"], lambda done, total: tell({"done": done, "total": total}),
                                     every_sentence=not large_model)
        parts = [e for e in analysis.elements if not is_the_invention(e.name, state["title"])] or analysis.elements
        whole = [e.name for e in analysis.elements if e not in parts]
        parts, unclear = link_to_report(parts, state.get("report", []), subjects_of(llm, parts, state.get("report", [])) if large_model else None)
        parts, joined = join_duplicates(parts, state["text"])
        parts, left_out = tidy_parts(llm, state["title"], parts, search, set(state.get("exclude_patents", [])),
                                     large_model=large_model, text=state["text"])
        return {"candidates": [e.model_dump() for e in parts], "left_out": left_out, "report_unclear": unclear,
                "dropped": [*whole, *joined, *analysis.not_a_part, *analysis.not_in_text]}

    def checked_elements(answer: list[dict], state: DraftState) -> DraftState:
        elements = []
        for element in answer:  # a part added by the expert has no evidence yet
            if not set(element.get("report_numbers", [])) <= {r["number"] for r in state.get("report", [])}:
                raise ValueError("Unsurun bağlı olduğu rapor maddesi bulunamadı.")
            sentence = next(iter(sentences_about(element["name"], state["text"])), "Uzman ekledi.")
            elements.append(TechnicalElement(**{**element, "evidence": element.get("evidence") or sentence}).model_dump())
        if not elements:
            raise ValueError("En az bir unsur onaylanmalı.")
        return {"elements": elements}

    def approve_parts(state: DraftState) -> DraftState:
        answer = interrupt({"step": "parts", "candidates": state["candidates"], "dropped": state["dropped"]})
        parts = checked_elements(answer, state)["elements"]
        parts = [{**e, "evidence": with_new_names(e["evidence"], parts)} for e in parts]
        document = state.get("document_text") or state.get("original_text", state["text"])
        text = with_new_names(document, parts)
        return {"elements": parts, "approved_parts": parts, "document_text": document, "original_text": text, "text": text}

    def ask_inventor(state: DraftState) -> DraftState:
        elements = [TechnicalElement(**e) for e in state["elements"]]
        text = state.get("original_text", state["text"])
        questions = [q.model_dump() for q in write_questions(llm, state["title"], text, elements)]
        # Questions that were answered before stay, so going back does not lose an answer.
        old = [{k: a[k] for k in ("part", "kind", "question")} for a in state.get("answers", [])]
        return {"questions": old + [q for q in questions if q["question"] not in {o["question"] for o in old}]}

    def receive_answers(state: DraftState) -> DraftState:
        answers = interrupt({"step": "questions", "questions": state["questions"]})
        answers = [a for a in answers if is_useful(a["part"], a["answer"].strip())]
        original = state.get("original_text", state["text"])
        answers = [{**a, "answer": with_new_names(a["answer"], state["approved_parts"])} for a in answers]
        added = [s for a in answers for s in answer_sentences(a["part"], a["answer"])]
        return {"answers": answers, "original_text": original, "text": "\n".join([original, *added])}

    def apply_answers(state: DraftState) -> DraftState:
        """Correct the parts with the answers and look for parts that only the answers mention."""
        if not state["answers"]:
            return {"elements": state["approved_parts"], "revised": [], "revised_left_out": {}, "changed": []}
        elements, changed = {e["name"]: dict(e) for e in state["approved_parts"]}, []
        for item in state["answers"]:
            element = elements.get(item["part"])
            if element is None:
                continue
            answer = item["answer"].strip()
            if item["kind"] == "function" or says_nothing(element["function"]):
                element["function"] = answer
            elif answer not in element["relations"]:
                element["relations"] = [*element["relations"], answer]
            element["evidence"] = answer_sentences(item["part"], answer)[0]
            changed.append(item["part"])
        sentences = [s for a in state["answers"] for s in split_sentences(a["answer"])]
        # A document with questions and answers can also say what a known part does.
        for name, element in elements.items():
            if says_nothing(element["function"]) and any(mentions(s, name) for s in sentences):
                told = describe_part(llm, name, sentences)
                if not says_nothing(told.function):
                    element.update(function=told.function, evidence=told.evidence)
                    changed.append(name)
        found, _ = read_sentences(llm, sentences)
        # The model misses a name now and then. A name that is common in the corporate table is not missed.
        possible = possible_names(sentences)
        common = search.names_in_use(possible, COMMON_NAME)
        for name in [n for n in possible if n in common]:
            if not any(re.search(rf"\b{name}\b", longer) for longer in [*found, *elements]):
                found.append(name)
        # Other names of a known part, and rows that were not needed, are no new parts.
        seen = {n for e in [*state["candidates"], *elements.values()] for n in (e.get("text_name"), e["name"] if e["name"] in state.get("left_out", {}) else "") if n}
        new: list[TechnicalElement] = []
        for name in merge_names(found):
            if name in seen or any(same_name(name, known) or same_name(known, name) for known in elements) or name in state["dropped"] or is_the_invention(name, state["title"]):
                continue
            new.append(describe_part(llm, name, sentences))
        known = [TechnicalElement(**e) for e in elements.values()]
        new, left_out = tidy_new_parts(llm, state["title"], known, new, search, set(state.get("exclude_patents", [])),
                                       large_model=large_model, text=state["text"])
        return {"revised": [*elements.values(), *(part.model_dump() for part in new)], "revised_left_out": left_out,
                "changed": list(dict.fromkeys([*changed, *(part.name for part in new)]))}

    def approve_revision(state: DraftState) -> DraftState:
        answer = interrupt({"step": "revision", "candidates": state["revised"], "changed": state["changed"]})
        parts = checked_elements(answer, state)["elements"]

        def updated(text: str) -> str:
            return with_new_names(renamed_again(text, state["approved_parts"], parts), parts)

        text = updated(state["text"])
        if state.get("document_text"):  # from the original, so that names changed several times do not pile up
            text = "\n".join([with_new_names(state["document_text"], parts),
                              *(updated(s) for a in state["answers"] for s in answer_sentences(a["part"], a["answer"]))])
        return {"elements": [{**e, "evidence": updated(e["evidence"])} for e in parts], "text": text}

    def find_patents(state: DraftState) -> DraftState:
        elements = [TechnicalElement(**e) for e in state["elements"]]
        return {"patents": similar_patents(search, state["title"], elements, set(state.get("exclude_patents", [])))}

    def approve_patents(state: DraftState) -> DraftState:
        answer = interrupt({"step": "patents", "patents": state["patents"]})
        chosen, itself = (answer["chosen"], answer["itself"]) if isinstance(answer, dict) else (answer, [])
        if not {*chosen, *itself} <= {p["code"] for p in state["patents"]}:
            raise ValueError("Seçilen patent listede yok.")
        # A published patent used for a trial must not find its own definitions.
        return {"chosen_patents": [code for code in dict.fromkeys(chosen) if code not in itself],
                "patents": [p for p in state["patents"] if p["code"] not in itself],
                "exclude_patents": list(dict.fromkeys([*state.get("exclude_patents", []), *itself]))}

    def write_definitions(state: DraftState) -> DraftState:
        offered = {p["code"] for p in state.get("patents", [])}
        chosen = [code for code in state.get("chosen_patents", []) if code in offered]
        names = [element["name"] for element in state["elements"]]
        earlier = {s["name"]: s for s in state.get("suggestions", []) if s["options"]}
        excluded = sorted(state.get("exclude_patents", []))
        tell = get_stream_writer()

        def is_known(data: dict) -> bool:  # nothing changed since the last time
            known = earlier.get(data["name"])
            return bool(known) and {**known["element"], "role": ""} == {**data, "role": ""} and known.get("patents", []) == chosen and known.get("excluded", []) == excluded and (known.get("written") == WRITTEN or not large_model)

        # Two separate choices for the expert: the similar patents and the whole database.
        scopes: dict[str, dict[str, list[CorporateRecord]]] = {}
        for data in state["elements"]:
            if not is_known(data):
                question = dict(title=state["title"], other_elements=[n for n in names if n != data["name"]], function=data["function"],
                                exclude_patents=set(excluded), limit=SEARCHED)
                scopes[data["name"]] = {"chosen": search.search(data["name"], **question, only_patents=set(chosen)) if chosen else [],
                                        "all": search.search(data["name"], **question)}
        # A close text can describe another part of the same machine, so the name must fit too.
        unclear = {name: list(dict.fromkeys(normalize(r.element_name) for records in found.values() for r in records))
                   for name, found in scopes.items() if not any(is_same_part(r) for records in found.values() for r in records)}
        others_of = other_names_of(llm, [TechnicalElement(**e) for e in state["elements"] if e["name"] in unclear], unclear)
        suggestions = []
        for number, data in enumerate(state["elements"]):
            tell({"done": number, "total": len(names), "name": data["name"]})
            if is_known(data):
                suggestions.append(earlier[data["name"]])
                continue
            accepted = others_of.get(data["name"], set())
            fitting = {scope: [r for r in found if is_same_part(r) or normalize(r.element_name) in accepted] for scope, found in scopes[data["name"]].items()}
            options = [o for scope, found in fitting.items() for o in corporate_options(found, scope)]
            used = {source for option in options for source in option["source_ids"]}
            item = {"name": data["name"], "element": data, "options": options,
                    "records": [asdict(r) for r in {r.source_id: r for found in fitting.values() for r in found if r.source_id in used}.values()],
                    "problems": [], "patents": chosen, "excluded": excluded}
            if options and not large_model:  # a small model is slow and weak, so it writes only if nothing was found
                suggestions.append(item)
                continue
            examples = list({r.definition: r for found in fitting.values() for r in found}.values())[:EXAMPLES] if large_model else []
            try:
                written, item["problems"] = own_options(llm, data, state["title"], state["text"], state["elements"], examples)
                item["options"] = [*written, *options]
                item["written"] = WRITTEN
                item["records"] += [asdict(r) for r in examples if r.source_id not in used]
            except ValueError as error:
                item["problems"].append(str(error))
            suggestions.append(item)
        return {"suggestions": suggestions}

    def approve_definitions(state: DraftState) -> DraftState:
        answer = interrupt({"step": "definitions", "suggestions": state["suggestions"]})
        return {"definitions": checked_definitions(answer, state)}

    def plan_claims(state: DraftState) -> DraftState:
        names = list(dict.fromkeys(d["name"] for d in state["definitions"]))
        role = {e["name"]: e.get("role", "") for e in state["elements"]}
        new = [name for name in names if role.get(name) == "new"]
        warnings = []
        if state.get("report") or any(role.values()):
            # The model must never replace a negative, unresolved or expert-assigned report decision.
            independent = [n for n in names if role.get(n) in ("new", "known")]
            plan = ClaimPlan(independent=independent or names, new=new)
        else:
            try:
                plan = suggest_plan(llm, state["title"], state["text"], names)
            except ValueError:
                plan = ClaimPlan(independent=names, new=[])
        if not plan.new:
            warnings.append("Savunulacak unsur belirlenmedi. Araştırma raporunu inceleyip uzman kararını girin; sistem yeni unsur seçmez.")
        expanded = add_used_parts(plan, [ApprovedDefinition(**d) for d in state["definitions"]])
        for name in set(expanded.independent) - set(plan.independent):
            warnings.append(f"'{name}' başka bir tanımda kullanıldığı için bağımsız isteme önerildi; rapordaki rolünü kontrol edin.")
        functions = {e["name"]: e.get("function", "") for e in state["elements"] if e["name"] in names}
        general = suggest_general_term(llm, state["text"], functions) if large_model else {}
        if not set(general.get("members", [])) & set(expanded.new):
            general = {}  # none of them is defended in claim 1
        if general:  # 'pim, üzerine mandal takılan' belongs to the claim of the 'mandal'
            text = {d["name"]: d["text"] for d in reversed(state["definitions"])}
            stay = [n for n in expanded.independent if n not in general["members"]]
            used = {n for name in stay for n in mentioned(text[name], names) if n != name} | set(mentioned(general["text"], names))
            moved = [n for n in stay if n not in used and mentioned(text[n], general["members"])]
            if len(moved) < len(stay):
                expanded = ClaimPlan(independent=[n for n in expanded.independent if n not in moved], new=[n for n in expanded.new if n not in moved])
        return {"plan": expanded.model_dump(), "plan_warnings": warnings, "plan_decision_reason": "",
                "general_proposal": general, "general": {}}

    def approve_plan(state: DraftState) -> DraftState:
        answer = dict(interrupt({"step": "plan", "plan": state["plan"], "warnings": state.get("plan_warnings", []),
                                 "general": state.get("general_proposal", {})}))
        validate_plan_answer(answer, state)
        style = answer.pop("style", state.get("style", "characterized"))
        reason = answer.pop("decision_reason", "")
        general = checked_general_term(answer.pop("general", None), [d["name"] for d in state["definitions"]])
        if general:
            answer = {part: [*answer.get(part, []), general["name"]] for part in ("independent", "new")}
        return {"general": general, "plan": ClaimPlan(**answer).model_dump(), "style": style, "plan_decision_reason": reason}

    def write_and_check(state: DraftState) -> DraftState:
        definitions = [ApprovedDefinition(**d) for d in state["definitions"]]
        result = write_claims(state["title"], definitions, ClaimPlan(**state["plan"]), state["style"], state.get("general"))
        claims = [c.model_dump() for c in result.claims]
        updated = {**state, "claims": claims, "references": result.references}
        review = claim_review(llm, updated, claims)
        return {"claims": claims, "references": result.references, "claims_review": review,
                "claim_resolutions": [], "claim_traceability": claim_traceability(updated, claims),
                "specification_approved": False, "specification": [], "specification_review": {},
                "problems": list(dict.fromkeys([*result.problems, *review_problems(review)]))}

    def approve_claims(state: DraftState) -> DraftState:
        """Every edit is checked. Repeating an unchanged answer cannot waive an issue."""
        answer = interrupt({"step": "claims", "claims": state["claims"], "problems": state["problems"]})
        payload = {"claims": answer} if isinstance(answer, list) else answer
        claims = [Claim(**c).model_dump() for c in payload["claims"]]
        evidence = add_evidence(state, payload.get("evidence", []))
        updated = {**state, "claims": claims, "expert_evidence": evidence}
        resolutions = payload.get("resolutions", [])
        review = resolve_review(claim_review(llm, updated, claims), resolutions, updated)
        return {"claims": claims, "claims_review": review, "claim_resolutions": resolutions,
                "expert_evidence": evidence, "claim_traceability": claim_traceability(updated, claims),
                "problems": review_problems(review), "check_again": not review["passed"],
                "figure_captions": payload.get("figure_captions", state.get("figure_captions", [])),
                "specification_approved": False}

    def write_description(state: DraftState) -> DraftState:
        claims = [Claim(**claim) for claim in state["claims"]]
        plan = state["plan"]
        own_parts = [d["name"] for d in state["definitions"] if d["name"] in plan["new"] or d["name"] not in plan["independent"]]
        sections = write_specification(llm, state["title"], source_text(state), claims, state["references"], own_parts,
                                       state.get("report_documents", []))
        data = [asdict(section) for section in sections]
        data = [{**s, "paragraphs": [without_old_names(p, state["elements"]) for p in s["paragraphs"]]} for s in data]
        captions = state.get("figure_captions", [])
        if captions:
            data = [{**s, "paragraphs": captions} if s["title"] == "ŞEKİLLERİN KISA AÇIKLAMASI" else s for s in data]
        return {"specification": data, "specification_review": {}, "specification_resolutions": [], "specification_approved": False}

    def check_description(state: DraftState) -> DraftState:
        review = resolve_review(specification_review(llm, state, state["specification"]),
                                state.get("specification_resolutions", []), state, state["specification"])
        return {"specification_review": review, "problems": review_problems(review), "specification_approved": False}

    def approve_specification(state: DraftState) -> DraftState:
        answer = interrupt({"step": "specification", "sections": state["specification"],
                            "review": state["specification_review"]})
        sections = answer["sections"]
        evidence = add_evidence(state, answer.get("evidence", []))
        updated = {**state, "expert_evidence": evidence, "specification": sections}
        resolutions = answer.get("resolutions", [])
        all_resolutions = [*state.get("claim_resolutions", []), *resolutions]
        claims_checked = resolve_review(claim_review(llm, updated, state["claims"]), all_resolutions, updated)
        review = resolve_review(specification_review(llm, updated, sections), resolutions, updated, sections)
        passed = claims_checked["passed"] and review["passed"]
        return {"specification": sections, "specification_review": review, "claims_review": claims_checked,
                "specification_resolutions": resolutions, "expert_evidence": evidence,
                "claim_resolutions": [r for r in all_resolutions if r["issue_id"] in {i["id"] for i in claims_checked["issues"]}],
                "problems": list(dict.fromkeys([*review_problems(claims_checked), *review_problems(review)])),
                "specification_approved": passed, "check_again": not passed}

    graph = StateGraph(DraftState)
    steps = [find_parts, approve_parts, ask_inventor, receive_answers, apply_answers, approve_revision,
             find_patents, approve_patents, write_definitions,
             approve_definitions, plan_claims, approve_plan, write_and_check, approve_claims, write_description,
             check_description, approve_specification]
    for step in steps:
        graph.add_node(step.__name__, step)
    for first, second in zip([START, *(s.__name__ for s in steps)], [*(s.__name__ for s in steps), END]):
        if first not in ("apply_answers", "find_patents", "approve_claims", "approve_specification"):
            graph.add_edge(first, second)
    graph.add_conditional_edges("apply_answers", lambda state: "approve_revision" if state["changed"] else "find_patents",
                                ["approve_revision", "find_patents"])
    graph.add_conditional_edges("find_patents", lambda state: "approve_patents" if state["patents"] else "write_definitions",
                                ["approve_patents", "write_definitions"])
    graph.add_conditional_edges("approve_claims", lambda state: "approve_claims" if state["check_again"] else "write_description",
                                ["approve_claims", "write_description"])
    graph.add_conditional_edges("approve_specification", lambda state: "approve_specification" if state["check_again"] else END,
                                ["approve_specification", END])
    return graph.compile(checkpointer=checkpointer or InMemorySaver())


def waiting_for(result: dict) -> dict | None:
    """What the expert is asked now, or None if the flow has finished."""
    stops = result.get("__interrupt__")
    return stops[0].value if stops else None


def reopen(graph, config: dict, step: str) -> None:
    """Go back to an EXPERT step. Later results are made again after the new answer."""
    before = BEFORE[step]
    if step == "plan" and "general_proposal" not in graph.get_state(config).values:
        before = "approve_definitions"  # a project of an older version: propose the plan again, now with a common name
    graph.update_state(config, {"specification_approved": False}, as_node=before)
