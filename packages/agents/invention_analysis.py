"""Invention analysis: element, functional-element and technical-feature extraction with terminology
refinement and three alternative definitions per element (versioned prompt + structural checks).

Why this module exists
----------------------
This is the first agent of the agreed workflow. It reads only the current invention text
(disclosure form or research report, never a final patent) and returns one JSON object that keeps
the entities separate:

* ``physical_elements`` and ``functional_elements`` — original names copied verbatim from the text,
  a suggested patent term, verbatim evidence, three alternative definitions and a recommended one
  with a justification;
* ``technical_features`` and ``technical_relationships`` — what the invention does and how the
  elements interact, each with verbatim evidence;
* ``excluded_prior_art_elements`` — components named only in the prior-art description.

The definitions produced here are *drafts from the invention text alone*. The two-branch definition
agent (general knowledge from retrieved historical patents; case-specific knowledge from the
invention) refines them after human element approval; nothing here replaces that step.
"""

from __future__ import annotations

PROMPT_VERSION = "invention_analysis.v1"

SYSTEM_PROMPT = """You are a patent analyst. Analyse the CURRENT INVENTION described in a Turkish invention text and return ONLY one JSON object.

Rules:
1. Use only the given text. Never invent components, features, numbers or materials.
2. Physical elements are tangible components of the current invention. Functional elements are functions/means performed by the invention (e.g. "titreşim sönümleme"), not components.
3. Components that appear only in the prior-art / known-technique section belong to "excluded_prior_art_elements", never to the element lists. Advantages are not elements.
4. "original_name" must be copied exactly as written in the text (Turkish). "reference" is the numeral in parentheses after the name, or null.
5. "suggested_patent_term" is the term you recommend for patent claims (Turkish, generic and precise).
6. "evidence" must be an exact substring of the text.
7. Give exactly three alternative definitions per element (Turkish, one sentence each, generic enough for patent use, without reference numerals), recommend one and justify the choice briefly.
8. Relationships use element ids as "source"/"target".

JSON schema:
{
  "invention_summary": str,
  "physical_elements": [{"element_id": "E1", "original_name": str, "reference": str|null, "suggested_patent_term": str, "evidence": str,
                         "alternative_definitions": [{"definition_id": "D1", "text": str}, {"definition_id": "D2", "text": str}, {"definition_id": "D3", "text": str}],
                         "recommended_definition_id": "D1"|"D2"|"D3", "selection_justification": str}],
  "functional_elements": [{"element_id": "F1", "original_name": str, "suggested_patent_term": str, "evidence": str, "performed_by": [element ids],
                           "alternative_definitions": [three as above], "recommended_definition_id": str, "selection_justification": str}],
  "technical_features": [{"feature_id": "T1", "description": str, "evidence": str, "involved_elements": [element ids]}],
  "technical_relationships": [{"source": element id, "relation": str, "target": element id, "evidence": str}],
  "excluded_prior_art_elements": [{"name": str, "evidence": str}]
}"""

USER_TEMPLATE = "INVENTION TEXT ({role}):\n{text}"
REQUIRED_KEYS = ("physical_elements", "functional_elements", "technical_features", "technical_relationships")
_ELEMENT_KEYS = ("element_id", "original_name", "suggested_patent_term", "evidence", "alternative_definitions",
                 "recommended_definition_id", "selection_justification")


def build_messages(text: str, role: str) -> tuple[str, str]:
    return SYSTEM_PROMPT, USER_TEMPLATE.format(role=role, text=text)


def structural_issues(parsed: dict) -> list[str]:
    """Schema problems that make the output unusable downstream (empty list = structurally valid)."""
    issues = [f"missing key {k}" for k in REQUIRED_KEYS if not isinstance(parsed.get(k), list)]
    ids: set[str] = set()
    for group in ("physical_elements", "functional_elements"):
        for i, e in enumerate(parsed.get(group) or []):
            if not isinstance(e, dict):
                issues.append(f"{group}[{i}] not an object")
                continue
            ids.add(str(e.get("element_id")))
            missing = [k for k in _ELEMENT_KEYS if e.get(k) in (None, "", [])]
            if missing:
                issues.append(f"{group}[{i}] missing {missing}")
            defs = e.get("alternative_definitions") or []
            if len(defs) != 3:
                issues.append(f"{group}[{i}] has {len(defs)} alternative definitions (expected 3)")
            def_ids = {str(d.get("definition_id")) for d in defs if isinstance(d, dict)}
            if e.get("recommended_definition_id") is not None and str(e.get("recommended_definition_id")) not in def_ids:
                issues.append(f"{group}[{i}] recommended definition not among alternatives")
    for i, r in enumerate(parsed.get("technical_relationships") or []):
        if not isinstance(r, dict) or str(r.get("source")) not in ids or str(r.get("target")) not in ids:
            issues.append(f"technical_relationships[{i}] references unknown element ids")
    return issues
