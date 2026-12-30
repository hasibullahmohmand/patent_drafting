"""element_definitions: two-branch definition drafting (general knowledge vs case-specific knowledge).

Why this module exists
----------------------
A claim-ready element definition combines two kinds of knowledge that must never be mixed up:

* **General technical knowledge** — what this kind of element generally is and does, learned from
  *historical* patents' definitions (retrieved by ``contextual_rag`` from other patent families).
  Geometry, placement, dimensions, materials, connections and reference numerals of those old
  patents are invention-specific and must not be transferred.
* **Case-specific knowledge** — how the element is realised in the *current* invention, supported
  only by verbatim evidence from the current invention's documents (BBF / research report).

Each branch has its own versioned prompt and output schema, so the branches can be evaluated,
reviewed and ablated independently. ``PROMPTS`` also registers the ablation variants used in
architecture experiments: a single combined prompt (no branch separation) and a general branch
without retrieval (model's parametric knowledge only, flagged as such).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from domain.normalization import turkish_lower

GENERAL_PROMPT_VERSION = "definition_general.v1"
CASE_SPECIFIC_PROMPT_VERSION = "definition_case_specific.v1"
SINGLE_BRANCH_PROMPT_VERSION = "definition_single_branch.v1"  # architecture ablation
PARAMETRIC_PROMPT_VERSION = "definition_general_parametric.v1"  # retrieval ablation (no RAG)

GENERAL_SYSTEM = """You are a patent engineer's assistant drafting Turkish patent element definitions.
Write a GENERAL technical definition of the element using ONLY the historical definitions supplied below.
They come from OTHER, older patents.
Rules:
1. Keep only general technical knowledge: what this kind of element is and what it generally does.
2. Never transfer invention-specific details of the old patents: geometry, shape, placement, connections to
   other parts, dimensions, quantities, materials or reference numbers. List anything you left out under "excluded_specifics".
3. Use only candidates that describe the same technical element (same name, a synonym, or an equivalent part).
   Cite the IDs of the candidates you used in "source_definition_ids".
4. If no candidate describes the same technical element, return "no_suitable_candidate": true and
   "general_definition": null. Do not write a definition from your own knowledge.
5. Write in Turkish. Return ONLY valid JSON with exactly this schema:
{"general_definition": str|null, "source_definition_ids": [str], "no_suitable_candidate": bool, "excluded_specifics": [str]}"""

GENERAL_USER = """Element: {name}
Element type: {element_type}
Historical definitions from other patents:
{candidates}
Return the JSON object."""

CASE_SPECIFIC_SYSTEM = """You are a patent engineer's assistant drafting Turkish patent element definitions.
Describe how the element is realised in the CURRENT invention, using ONLY the current-invention evidence below.
Rules:
1. Every statement must be supported by a verbatim quote copied from the evidence; list the quotes in "evidence_quotes".
2. Do not use knowledge from other patents or general background knowledge.
3. Do not describe prior-art systems mentioned in the evidence as part of the current invention.
4. If the evidence does not describe the element, return "insufficient_evidence": true and "case_specific_description": null.
5. Write in Turkish. Return ONLY valid JSON with exactly this schema:
{"case_specific_description": str|null, "evidence_quotes": [str], "insufficient_evidence": bool}"""

CASE_SPECIFIC_USER = """Element: {name}
Evidence from the element extraction step: {extraction_evidence}
Current-invention document excerpts:
<<<
{passages}
>>>
Return the JSON object."""

SINGLE_BRANCH_SYSTEM = """You are a patent engineer's assistant drafting Turkish patent element definitions.
Write one definition of the element using the historical definitions from other patents and the current-invention
evidence below. Return ONLY valid JSON with exactly this schema:
{"definition": str|null, "source_definition_ids": [str], "evidence_quotes": [str]}"""

SINGLE_BRANCH_USER = """Element: {name}
Historical definitions from other patents:
{candidates}
Current-invention document excerpts:
<<<
{passages}
>>>
Return the JSON object."""

PARAMETRIC_SYSTEM = """You are a patent engineer's assistant drafting Turkish patent element definitions.
Write a short GENERAL technical definition of the element from your own technical knowledge (no sources are given).
Do not invent geometry, dimensions, materials or reference numbers. Write in Turkish. Return ONLY valid JSON:
{"general_definition": str|null, "source_definition_ids": [], "no_suitable_candidate": false, "excluded_specifics": []}"""

PARAMETRIC_USER = """Element: {name}
Element type: {element_type}
Return the JSON object."""

PROMPTS = {
    GENERAL_PROMPT_VERSION: (GENERAL_SYSTEM, GENERAL_USER, ("general_definition", "source_definition_ids", "no_suitable_candidate")),
    CASE_SPECIFIC_PROMPT_VERSION: (CASE_SPECIFIC_SYSTEM, CASE_SPECIFIC_USER, ("case_specific_description", "evidence_quotes", "insufficient_evidence")),
    SINGLE_BRANCH_PROMPT_VERSION: (SINGLE_BRANCH_SYSTEM, SINGLE_BRANCH_USER, ("definition", "source_definition_ids", "evidence_quotes")),
    PARAMETRIC_PROMPT_VERSION: (PARAMETRIC_SYSTEM, PARAMETRIC_USER, ("general_definition",)),
}

MAX_CANDIDATE_CHARS = 600
MAX_PASSAGE_CHARS = 3000


@dataclass(frozen=True)
class DefinitionCandidate:
    definition_id: str
    element_name: str
    text: str
    specificity_markers: tuple[str, ...] = ()


def format_candidates(candidates: list[DefinitionCandidate]) -> str:
    if not candidates:
        return "(none)"
    lines = []
    for c in candidates:
        marker = f" [markers: {', '.join(c.specificity_markers)}]" if c.specificity_markers else ""
        lines.append(f"- id={c.definition_id} | element={c.element_name}{marker}\n  {c.text[:MAX_CANDIDATE_CHARS]}")
    return "\n".join(lines)


def select_evidence_passages(text: str, name: str, max_chars: int = MAX_PASSAGE_CHARS) -> str:
    """Paragraphs of the current-invention text that mention the element (by its word stems)."""
    stems = [w[:5] for w in re.findall(r"\w+", turkish_lower(name)) if len(w) >= 3]
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    hits = [p for p in paragraphs if stems and all(s in turkish_lower(p) for s in stems)]
    if not hits:
        hits = [p for p in paragraphs if any(s in turkish_lower(p) for s in stems)]
    out, used = [], 0
    for p in hits:
        if used + len(p) > max_chars:
            break
        out.append(p)
        used += len(p) + 1
    return "\n".join(out)


def build_prompt(version: str, **fields) -> tuple[str, str, tuple[str, ...]]:
    system, user, required = PROMPTS[version]
    return system, user.format(**fields), required
