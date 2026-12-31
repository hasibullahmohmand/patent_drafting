"""Claims generation (baseline, no claims RAG): Turkish patent claims from approved elements and definitions.

Why this module exists
----------------------
Claims are drafted only from what the workflow has approved: the selected definitions of approved
elements, their reference numerals, technical relationships and features from the invention text,
plus the prior-art component names (so they are not presented as the novelty). Final patent
documents are never inputs. A historical claims corpus (claims RAG) can later add style examples
through ``style_examples``; the baseline runs without it.

Style follows Turkish practice: independent claim 1 with a preamble and the characterising part
"... olup, özelliği; ... içermesidir.", dependent claims "... göre ... olup, özelliği; ...", reference
numerals in parentheses after each element term, antecedent basis ("bir X" first, then "söz konusu X"
/ "X").
"""

from __future__ import annotations

import json

PROMPT_VERSION = "claims.v2"
# v2 (after the first live run, v1 outputs kept in data/demo/e2e_20261231_092648): v1 let prior-art components into the
# preamble and asked for 3-7 dependent claims, which produced unsupported features; v2 forbids both, fixes the dependent-claim
# subject and Turkish suffix placement, and adds the invention's own text as the support source.
REQUIRED_KEYS = ("claims",)

SYSTEM_PROMPT = """You are a Turkish patent attorney drafting claims. Output ONLY compact JSON, no explanations.
Rules:
- Every feature must be stated in SOURCE TEXT or the approved definitions. Never add values, directions, quantities, data transfer,
  positions or functions that are not written there. Fewer claims are better than unsupported claims.
- PRIOR ART COMPONENTS belong to other systems: never mention them in any claim.
- Claim 1 (independent): "<subject from the title> olup, özelliği; <approved elements and their relations> içermesidir."
- Dependent claims (0-5, only for further features explicitly in SOURCE TEXT): "İstem <n>'e göre <same subject as claim 1> olup, özelliği;
  <element> ... olmasıdır." The subject is always the claimed system/device, never an element.
- Write each element with its approved term and its reference numeral in parentheses. Turkish case suffixes go on the word, before the
  numeral: "taşıyıcı plakanın (1)", never "taşıyıcı plaka (1)'nın".
- Antecedent basis: introduce an element with "bir" the first time, refer to it later without "bir".
- Number claims from 1; depends_on is null for claim 1.
Schema: {"claims":[{"no":1,"type":"independent"|"dependent","depends_on":int|null,"text":str}]}"""

REVISION_SUFFIX = """
Revise the CURRENT CLAIMS to resolve the CRITIC ISSUES that target claims. Keep correct parts unchanged. Same schema."""


def build_user(title: str | None, approved: list[dict], relationships: list[dict], features: list[dict], prior_art: list[str],
               style_examples: list[str] | None = None, source_text: str = "") -> str:
    elements = [{"id": e["id"], "term": e["term"], "ref": e.get("ref"), "definition": e["definition"]} for e in approved]
    parts = [f"INVENTION: {title or '-'}",
             "APPROVED ELEMENTS:\n" + json.dumps(elements, ensure_ascii=False, separators=(",", ":")),
             "RELATIONSHIPS:\n" + json.dumps(relationships, ensure_ascii=False, separators=(",", ":")),
             "FEATURES:\n" + json.dumps([f.get("text") for f in features], ensure_ascii=False),
             "PRIOR ART COMPONENTS (never claim): " + (", ".join(prior_art) or "-"),
             "SOURCE TEXT (current invention):\n" + (source_text or "-")]
    if style_examples:
        parts.append("STYLE EXAMPLES (style only, do not copy content):\n" + "\n".join(style_examples))
    return "\n".join(parts)


def build_revision_user(base_user: str, claims: list[dict], issues: list[dict]) -> str:
    return (base_user + "\nCURRENT CLAIMS:\n" + json.dumps(claims, ensure_ascii=False, separators=(",", ":"))
            + "\nCRITIC ISSUES:\n" + json.dumps(issues, ensure_ascii=False, separators=(",", ":")))
