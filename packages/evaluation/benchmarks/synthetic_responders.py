"""Scripted responders for the deterministic fake model on ``synthetic_pilot_v1``.

``oracle`` answers consistently with the synthetic gold labels; ``noisy`` injects known errors
(a missed element, a prior-art element returned as current, a paraphrased non-verbatim evidence
quote, a wrong reference number, an unknown cited source, a dimension transferred into the general
branch, historical text copied into the case-specific branch). Tests use them to prove that the
validators, metrics and traces detect each error class. They are infrastructure fixtures: any metric
computed from them says nothing about a real model.
"""

from __future__ import annotations

import json
import re

from langchain_core.messages import BaseMessage

from agents import element_definitions as defs
from agents.element_suggestions import MINIMAL_PROMPT_VERSION
from evaluation.benchmarks.synthetic_cases import CASES, gold_lookup, qrels_for
from models.fake import message_text

_ID = re.compile(r"id=(\S+)")


def _sentence_with(text: str, name: str) -> str:
    stem = name.lower()[:6]
    for sentence in re.split(r"(?<=[.;])\s+|\n", text):
        if stem in sentence.lower():
            return sentence.strip()
    return ""


def _extraction(user: str, prompt_version: str, noisy: bool) -> dict:
    case = next((c for c in CASES if c.text[:80] in user), None)
    if case is None:
        return {"elements": [], "research_features": [], "excluded_prior_art_elements": []}
    elements = [{"name": g.name, "reference": g.reference, "type": "physical", "evidence": _sentence_with(case.text, g.name), "source": "text"}
                for g in case.elements]
    prior = [{"name": p, "reason": "tekniğin bilinen durumu"} for p in case.prior_art_elements]
    if noisy:
        elements = elements[:-1]  # missed element
        elements.append({"name": case.prior_art_elements[0], "reference": None, "type": "physical",
                         "evidence": _sentence_with(case.text, case.prior_art_elements[0]), "source": "text"})  # prior art leak
        elements[0]["evidence"] = "Bu eleman sistemin temel parçasıdır."  # not verbatim
        elements[1]["reference"] = "99"  # reference not in the text
        prior = prior[1:]
    if prompt_version == MINIMAL_PROMPT_VERSION:
        prior = []
    return {"elements": elements, "research_features": [{"text": f, "evidence": f} for f in case.research_features],
            "excluded_prior_art_elements": prior}


def _element_name(user: str) -> str:
    match = re.search(r"^Element: (.+)$", user, re.MULTILINE)
    return match.group(1).strip() if match else ""


def _general(user: str, noisy: bool) -> dict:
    name = _element_name(user)
    shown = _ID.findall(user)
    relevant = [d for d, g in qrels_for(name).items() if g == 2 and d in shown]
    if not relevant:
        return {"general_definition": None, "source_definition_ids": [], "no_suitable_candidate": True, "excluded_specifics": []}
    text = re.search(rf"id={re.escape(relevant[0])} \|[^\n]*\n\s+(.+)", user).group(1).strip()
    out = {"general_definition": text, "source_definition_ids": relevant[:2], "no_suitable_candidate": False, "excluded_specifics": []}
    if noisy:
        out["general_definition"] = text + " Kalınlığı 3 mm olan alüminyum plakadır."
        out["source_definition_ids"] = relevant[:1] + ["sdef_999"]
    return out


def _case_specific(user: str, noisy: bool) -> dict:
    name = _element_name(user)
    passages = user.split("<<<", 1)[-1].split(">>>", 1)[0]
    sentence = _sentence_with(passages, name)
    if not sentence:
        return {"case_specific_description": None, "evidence_quotes": [], "insufficient_evidence": True}
    out = {"case_specific_description": sentence, "evidence_quotes": [sentence], "insufficient_evidence": False}
    if noisy and gold_lookup(name) and gold_lookup(name)[1].reference in ("1", "10", "20", "30"):
        out["case_specific_description"] = sentence + " Bileşen, ekipman veya parça yerleştirilen ve yükü bağlı olduğu yapıya aktaran plaka biçimli bir elemandır."
    return out


def make_responder(kind: str = "oracle"):
    noisy = kind == "noisy"

    def respond(messages: list[BaseMessage], metadata: dict) -> str:
        user = message_text(messages[-1])
        version = metadata.get("prompt_version", "")
        if version.startswith("element_extraction"):
            return json.dumps(_extraction(user, version, noisy), ensure_ascii=False)
        if version == defs.GENERAL_PROMPT_VERSION:
            return json.dumps(_general(user, noisy), ensure_ascii=False)
        if version == defs.CASE_SPECIFIC_PROMPT_VERSION:
            return json.dumps(_case_specific(user, noisy), ensure_ascii=False)
        if version == defs.SINGLE_BRANCH_PROMPT_VERSION:
            g, c = _general(user, noisy), _case_specific(user, noisy)
            text = " ".join(t for t in (g["general_definition"], c["case_specific_description"]) if t) or None
            return json.dumps({"definition": text, "source_definition_ids": g["source_definition_ids"], "evidence_quotes": c["evidence_quotes"]}, ensure_ascii=False)
        if version == defs.PARAMETRIC_PROMPT_VERSION:
            name = _element_name(user)
            return json.dumps({"general_definition": f"{name}, bağlı olduğu sistemde belirli bir teknik işlevi yerine getiren elemandır.",
                               "source_definition_ids": [], "no_suitable_candidate": False, "excluded_specifics": []}, ensure_ascii=False)
        if version.startswith("judge"):
            return judge_response(user)
        return "{}"

    return respond


def judge_response(user: str) -> str:
    """Deterministic judge stub: scores 2 and quotes the first line of the evaluated output as evidence."""
    criteria = re.findall(r"^- criterion_id=(\S+)", user, re.MULTILINE)
    output = user.split("OUTPUT TO EVALUATE:", 1)[-1].strip().splitlines()
    quote = next((line.strip() for line in output if len(line.strip()) > 10), "")
    return json.dumps({"criteria": [{"criterion_id": c, "score": 2, "evidence": [quote[:120]], "rationale": "stub"} for c in criteria]},
                      ensure_ascii=False)


def invalid_json_first(responder, times: int = 1):
    """Wrap a responder so the first ``times`` calls return invalid JSON (retry tests)."""
    state = {"n": 0}

    def respond(messages, metadata):
        state["n"] += 1
        return "not json at all" if state["n"] <= times else responder(messages, metadata)

    return respond
