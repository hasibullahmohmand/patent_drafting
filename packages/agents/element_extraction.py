"""Lean element and technical-feature extraction (no definitions): the first production step.

Why this module exists
----------------------
The combined ``invention_analysis.v1`` prompt asks for three definitions for every element before a
human has approved any. That spends output tokens on elements that may be rejected and mixes two
tasks. This prompt extracts only what element approval needs: verbatim names, reference numerals,
suggested terms, verbatim evidence, technical features, relationships and prior-art exclusions.
Definitions are generated later, only for approved elements (``definition_alternatives``).
"""

from __future__ import annotations

import json

PROMPT_VERSION = "element_extraction.v1"
REQUIRED_KEYS = ("summary", "elements", "technical_features", "relationships", "excluded_prior_art")

SYSTEM_PROMPT = """You extract patent elements from a Turkish invention text. Output ONLY compact JSON, no explanations.
Rules:
- Use only the text. Never invent components, numbers or materials.
- elements: components (kind "physical") and functions/means (kind "functional") of the CURRENT invention only.
- Components named only in the prior-art section go to excluded_prior_art. Advantages are not elements.
- name: copied exactly from the text. ref: numeral in parentheses after it, else null. term: recommended Turkish claim term.
- evidence: one short exact substring of the text (max 25 words).
- Relationships and features refer to element ids.
Schema:
{"summary":str(<=40 words),
 "elements":[{"id":"E1","kind":"physical"|"functional","name":str,"ref":str|null,"term":str,"evidence":str}],
 "technical_features":[{"id":"T1","text":str,"elements":["E1"]}],
 "relationships":[{"source":"E1","relation":str,"target":"E2"}],
 "excluded_prior_art":[str]}"""


def build_user(text: str, title: str | None) -> str:
    return f"TITLE: {title or '-'}\nTEXT:\n{text}"


def structural_issues(parsed: dict, text: str) -> list[str]:
    issues = []
    ids = set()
    for e in parsed.get("elements") or []:
        if not isinstance(e, dict) or not e.get("id") or not e.get("name"):
            issues.append("element_missing_id_or_name")
            continue
        ids.add(e["id"])
        if e.get("evidence") and " ".join(e["evidence"].split()) not in " ".join(text.split()):  # line breaks in PDF text are not differences
            issues.append(f"{e['id']}:evidence_not_verbatim")
        if e["name"].lower() not in text.lower():
            issues.append(f"{e['id']}:name_not_in_text")
    for r in parsed.get("relationships") or []:
        if not isinstance(r, dict) or r.get("source") not in ids or r.get("target") not in ids:
            issues.append(f"relationship_unknown_element:{json.dumps(r, ensure_ascii=False)[:80]}")
    return issues
