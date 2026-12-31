"""General & case-specific knowledge research for approved elements (prompt-based).

Why this module exists
----------------------
Retrieved historical definitions mix two kinds of content: reusable technical knowledge (what kind of
component it is, its function, the principle it works by) and details specific to the historical
invention (positions, counts, dimensions, materials, reference numerals, co-operating parts). Only the
first may inform the current draft, and only when it applies to the current invention.

For every approved element the agent returns:

* ``general_principles``  - reusable functions/principles, each with the historical source ids and an
  applicability judgement for the current invention, supported by an exact substring of the current
  source text (``applicability_evidence``);
* ``historical_specific`` - invention-specific details found in the sources, listed so that they can be
  excluded (they are never passed on as knowledge);
* ``case_facts``          - facts of the current invention with exact evidence.

``validate`` checks provenance deterministically: sources must have been retrieved for that element and
evidence must be verbatim in the current source text. A principle whose applicability evidence is not
verbatim is kept but marked ``applicability: "unverified"`` and is not passed to the definition step.
"""

from __future__ import annotations

import json

PROMPT_VERSION = "knowledge_research.v1"
REQUIRED_KEYS = ("elements",)

SYSTEM_PROMPT = """You separate reusable technical knowledge from invention-specific details. Output ONLY compact JSON.
For each element you get its approved term, verbatim evidence from the CURRENT invention and retrieved HISTORICAL definitions (with ids).
Rules:
- general_principles: reusable function or working principle of this kind of component, stated generally (Turkish, one short sentence),
  with the historical ids it comes from. Decide if it applies to the CURRENT invention: applies true only if the current evidence
  supports it; applicability_evidence = exact substring of the CURRENT text that supports it, else null; reason <= 15 words.
  Paraphrases and different terminology are fine if the meaning matches.
- historical_specific: details that belong only to the historical invention (positions, counts, dimensions, materials, reference
  numerals, other parts it cooperates with). These must never be reused.
- case_facts: facts of the current invention with an exact evidence substring.
- Never invent sources, numbers or materials.
Schema: {"elements":[{"element_id":str,"general_principles":[{"principle":str,"sources":[str],"applies":bool,
"applicability_evidence":str|null,"reason":str}],"historical_specific":[{"detail":str,"source":str}],
"case_facts":[{"fact":str,"evidence":str}]}]}"""


def build_user(title: str | None, approved: list[dict], retrieved: dict[str, list[dict]], source_text: str, max_retrieved: int = 3) -> str:
    items = [{"element_id": e["id"], "term": e.get("term") or e["name"], "evidence": e.get("evidence"),
              "historical": [{"id": h["definition_id"], "name": h["element_name"], "text": h["text"]} for h in retrieved.get(e["id"], [])[:max_retrieved]]}
             for e in approved]
    return (f"INVENTION: {title or '-'}\nCURRENT TEXT:\n{source_text}\n\nELEMENTS:\n"
            + json.dumps(items, ensure_ascii=False, separators=(",", ":")))


def validate(parsed: dict, approved: list[dict], retrieved: dict[str, list[dict]], source_text: str) -> tuple[dict, list[str]]:
    issues, out = [], {}
    flat = " ".join(source_text.split())

    def verbatim(q) -> bool:  # whitespace-insensitive: PDF text wraps lines inside phrases
        return bool(q) and " ".join(str(q).split()) in flat

    by_id = {x.get("element_id"): x for x in parsed.get("elements") or [] if isinstance(x, dict)}
    for e in approved:
        x = by_id.get(e["id"]) or {}
        allowed = {h["definition_id"] for h in retrieved.get(e["id"], [])}
        principles = []
        for p in x.get("general_principles") or []:
            if not isinstance(p, dict) or not p.get("principle"):
                continue
            sources = [s for s in p.get("sources") or [] if s in allowed]
            if len(sources) < len(p.get("sources") or []):
                issues.append(f"{e['id']}:principle_source_not_retrieved")
            ev = p.get("applicability_evidence") or None
            if not p.get("applies"):
                status = "not_applicable"
            elif verbatim(ev):
                status = "applies_verified"
            else:
                status = "unverified"
                issues.append(f"{e['id']}:applicability_evidence_not_verbatim")
            principles.append({"principle": str(p["principle"]), "sources": sources, "applicability": status,
                               "applicability_evidence": ev, "reason": str(p.get("reason") or "")[:160]})
        facts = [{"fact": str(f.get("fact")), "evidence": f.get("evidence"), "verbatim": verbatim(f.get("evidence"))}
                 for f in x.get("case_facts") or [] if isinstance(f, dict) and f.get("fact")]
        specific = [{"detail": str(d.get("detail")), "source": d.get("source")} for d in x.get("historical_specific") or []
                    if isinstance(d, dict) and d.get("detail")]
        if not x:
            issues.append(f"{e['id']}:missing")
        out[e["id"]] = {"term": e.get("term"), "general_principles": principles, "historical_specific": specific, "case_facts": facts}
    return {"elements": out}, issues


def applicable(research: dict, element_id: str) -> list[dict]:
    """Principles that may be passed on: applicability verified against the current source text."""
    return [{"principle": p["principle"], "sources": p["sources"]} for p in ((research.get("elements") or {}).get(element_id) or {}).get("general_principles", [])
            if p["applicability"] == "applies_verified"]
