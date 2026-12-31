"""Three alternative definitions per *approved* element, from two separated knowledge branches.

Why this module exists
----------------------
After element approval the definition step receives, per element, (a) general technical knowledge:
the top historical definitions retrieved by contextual RAG (leakage-filtered, with source IDs), and
(b) case-specific knowledge: verbatim evidence from the current invention. The model must keep the
two apart (``general_knowledge`` cites only retrieved source IDs; ``case_facts`` cite only verbatim
evidence) and then write three alternatives:

* D1 ``general``  - broad, reusable definition grounded in general knowledge;
* D2 ``case``     - definition by structure and function in this invention;
* D3 ``combined`` - general definition narrowed with the essential case facts.

It recommends one with a short reason. The recommendation is an AI suggestion, not expert review.
All approved elements go into one call to save repeated prompt tokens and requests.
"""

from __future__ import annotations

import json
import re

_REF = re.compile(r"\(\d+[a-zA-Z]?\)")

PROMPT_VERSION = "definition_alternatives.v2"  # v2: researcher-verified general principles as input
REQUIRED_KEYS = ("definitions",)
STYLES = ("general", "case", "combined")

SYSTEM_PROMPT = """You write Turkish patent element definitions. Output ONLY compact JSON, no explanations.
For each element you get its term, verbatim case evidence and retrieved historical definitions (general knowledge, with ids).
Rules:
- general_knowledge: facts taken only from the retrieved definitions, each with its source ids. Skip invention-specific details of those
  patents (reference numerals, counts, dimensions, materials, positions). Empty list if nothing is reusable. "verified_principles"
  were checked to apply to this invention: prefer them; never use "excluded_historical_details".
- case_facts: facts of the current invention, each with an exact evidence substring.
- Write exactly three one-sentence definitions without reference numerals:
  D1 general (from general_knowledge), D2 case (structure/function in this invention), D3 combined (general narrowed by essential case facts).
- Never add materials, numbers or features absent from the inputs.
- recommended: the best id for claims; reason <= 20 words.
Schema:
{"definitions":[{"element_id":str,"general_knowledge":[{"fact":str,"sources":[str]}],"case_facts":[{"fact":str,"evidence":str}],
 "alternatives":[{"id":"D1","style":"general","text":str},{"id":"D2","style":"case","text":str},{"id":"D3","style":"combined","text":str}],
 "recommended":"D1"|"D2"|"D3","reason":str}]}"""


def build_user(title: str | None, elements: list[dict], retrieved: dict[str, list[dict]], max_retrieved: int = 3,
               research: dict | None = None) -> str:
    from agents.knowledge_research import applicable

    items = []
    for e in elements:
        hits = [{"id": h["definition_id"], "name": h["element_name"], "text": h["text"]} for h in retrieved.get(e["id"], [])[:max_retrieved]]
        item = {"element_id": e["id"], "term": e.get("term") or e["name"], "name": e["name"], "kind": e.get("kind"),
                "evidence": e.get("evidence_all") or [e.get("evidence")], "retrieved": hits}
        if research is not None:
            item["verified_principles"] = applicable(research, e["id"])
            item["excluded_historical_details"] = [d["detail"] for d in ((research.get("elements") or {}).get(e["id"]) or {}).get("historical_specific", [])]
        items.append(item)
    return f"INVENTION: {title or '-'}\nELEMENTS:\n" + json.dumps(items, ensure_ascii=False, separators=(",", ":"))


def structural_issues(parsed: dict, element_ids: list[str], retrieved: dict[str, list[dict]], text: str) -> list[str]:
    issues = []
    by_id = {d.get("element_id"): d for d in parsed.get("definitions") or [] if isinstance(d, dict)}
    for eid in element_ids:
        d = by_id.get(eid)
        if d is None:
            issues.append(f"{eid}:missing")
            continue
        alts = d.get("alternatives") or []
        if [a.get("id") for a in alts] != ["D1", "D2", "D3"] or any(not (a.get("text") or "").strip() for a in alts):
            issues.append(f"{eid}:not_three_alternatives")
        if d.get("recommended") not in ("D1", "D2", "D3"):
            issues.append(f"{eid}:bad_recommendation")
        allowed = {h["definition_id"] for h in retrieved.get(eid, [])}
        for g in d.get("general_knowledge") or []:
            if not set(g.get("sources") or []) <= allowed or not g.get("sources"):
                issues.append(f"{eid}:general_fact_unsourced")
        for c in d.get("case_facts") or []:
            if (c.get("evidence") or "") not in text:
                issues.append(f"{eid}:case_evidence_not_verbatim")
        for a in alts:
            if _REF.search(a.get("text") or ""):
                issues.append(f"{eid}:{a.get('id')}:reference_numeral_in_definition")
    return issues
