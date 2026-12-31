"""Element naming: up to three alternative patent names per extracted element, with provenance.

Why this module exists
----------------------
Historical retrieval is used for *terminology assistance*, not to copy historical elements into the
current invention. For each extracted element (original source name, reference and evidence kept
unchanged) the agent sees the retrieved historical element names *with their definitions* and
proposes up to three alternative patent names:

* ``basis: "historical"`` - a retrieved historical term, accepted only when it denotes the same
  component: the model must state what the current element does (from the evidence) and what the
  historical element does (from its definition) and declare the relation (same component, synonym or
  translation). High retrieval/embedding similarity alone is never enough;
* ``basis: "original"``   - an AI-formed name, used when no historical term is functionally equivalent;
* ``basis: "source_name"`` - the element's own name from the document, added when nothing else survives.

Why the change (v1 -> v2): in a live run (synthetic:P9102) v1 suggested "metal braket" (a rigid mounting
bracket, also a prior-art component of that case) as a name for "menteşe" (hinge), because the retrieved
definition shared the word "gövde". v2 asks for an explicit functional-equivalence statement and
``normalize`` rejects a historical name when:

* the cited source was not retrieved for this element;
* the relation is not same_component / synonym / translation, or ``same_function`` is not true;
* the stated actions are not grounded (current action in the case evidence, historical action in the
  cited definition) or share no content word (lexical supplementary guard, not the decision itself);
* the name is a prior-art component of the current case or the name of another extracted element.

Rejected names are kept in ``rejected`` with the reason, so the reviewer sees what was discarded.
Additional elements the model thinks may exist are returned separately in ``additional_suggestions``;
they require evidence, are shown to the reviewer only and are never inserted into approved elements.
"""

from __future__ import annotations

import json

from graphs.drafting.e2e_checks import tr_lower
from graphs.drafting.grounding import matches, stems, vocabulary

PROMPT_VERSION = "element_naming.v2"
REQUIRED_KEYS = ("names", "additional_suggestions")
MAX_ALTERNATIVES = 3
EQUIVALENT_RELATIONS = ("same_component", "synonym", "translation")

SYSTEM_PROMPT = """You suggest Turkish patent names for invention elements. Output ONLY compact JSON, no explanations.
For each element you get its original name, evidence from the current invention and retrieved historical terms with their definitions.
Rules:
- Give 1-3 alternative names that denote the SAME component with the SAME function as in the evidence. Never rename it into a
  different component. Similar wording or a shared object (e.g. both attach to the body) is NOT equivalence.
- basis "historical": only when a retrieved term denotes the same component. Give its ids in sources and fill "equivalence":
  current_action = what the element does in the evidence (verb phrase in Turkish without its object, words from the evidence),
  current_object = what it acts on or is attached to (words from the evidence),
  historical_action / historical_object = the same for the historical element (words from its definition),
  relation = "same_component" | "synonym" | "translation" | "not_equivalent", same_function = true/false.
- If no retrieved term is equivalent, use basis "original" (your own precise name, sources []), equivalence null.
- Never suggest a prior-art component as a name. Do not take features from historical definitions; names only. reason <= 12 words.
- additional_suggestions: components the invention may need but the text does not clearly describe; evidence is an exact
  substring if one hints at it, else null. Empty list if none.
Schema: {"names":[{"element_id":"E1","alternatives":[{"name":str,"basis":"historical"|"original","sources":[str],
"equivalence":{"current_action":str,"current_object":str,"historical_action":str,"historical_object":str,"relation":str,"same_function":bool}|null,"reason":str}]}],
"additional_suggestions":[{"name":str,"reason":str,"evidence":str|null}]}"""


def build_user(title: str | None, elements: list[dict], retrieved: dict[str, list[dict]], max_terms: int = 5,
               prior_art: list[str] | None = None) -> str:
    items = []
    for e in elements:
        hits = [{"id": h["definition_id"], "term": h["element_name"], "definition": (h.get("text") or "")[:200]}
                for h in retrieved.get(e["id"], [])[:max_terms]]
        items.append({"element_id": e["id"], "original_name": e["name"], "kind": e.get("kind"), "evidence": e.get("evidence"),
                      "historical_terms": hits})
    pa = f"\nPRIOR-ART COMPONENTS (never use as names): {', '.join(prior_art)}" if prior_art else ""
    return f"INVENTION: {title or '-'}{pa}\nELEMENTS:\n" + json.dumps(items, ensure_ascii=False, separators=(",", ":"))


def _grounded(statement: str, reference: str) -> bool:
    """At least half of the statement's content words occur (by stem match) in the reference text."""
    words = [w for _, w in stems(statement)]
    if not words:
        return False
    ref = vocabulary(reference)
    hit = sum(1 for w in words if matches(w, ref))
    return hit * 2 >= len(words)


def _shares_content(a: str, b: str, ignore: str = "") -> bool:
    """Shared content word between two action phrases; words of the acted-on objects are ignored (a hinge and a bracket
    both act on the body: the shared object says nothing about equal function)."""
    bw, skip = vocabulary(b), vocabulary(ignore)
    return any(matches(w, bw) and not matches(w, skip) for _, w in stems(a))


def check_equivalence(alt: dict, element: dict, cited: list[dict], *, source_text: str, prior_art: list[str],
                      other_names: list[str]) -> str | None:
    """Return a rejection reason for a historical name, or None when the equivalence claim is supported."""
    name = tr_lower(alt["name"])
    if name in {tr_lower(p) for p in prior_art}:
        return "prior_art_component"
    if name in {tr_lower(n) for n in other_names}:
        return "name_of_another_extracted_element"
    eq = alt.get("equivalence") if isinstance(alt.get("equivalence"), dict) else None
    if not eq:
        return "equivalence_not_stated"
    if eq.get("relation") not in EQUIVALENT_RELATIONS or eq.get("same_function") is not True:
        return f"model_declared_not_equivalent:{eq.get('relation')}"
    cur, hist = str(eq.get("current_action") or ""), str(eq.get("historical_action") or "")
    objects = f"{eq.get('current_object') or ''} {eq.get('historical_object') or ''}"
    evidence = " ".join(filter(None, [element.get("evidence") or "", element.get("name") or "", source_text]))
    if not _grounded(f"{cur} {eq.get('current_object') or ''}", evidence):
        return "current_action_not_in_evidence"
    defs = " ".join(f"{h['element_name']} {h.get('text') or ''}" for h in cited)
    if not _grounded(f"{hist} {eq.get('historical_object') or ''}", defs):
        return "historical_action_not_in_cited_definition"
    if eq.get("relation") != "translation" and not _shares_content(cur, hist, objects):
        return "actions_differ"
    return None


def equivalence_check_label(eq: dict | None) -> str:
    """How an accepted historical name was confirmed (shown to the reviewer)."""
    if (eq or {}).get("relation") == "translation":
        return "model_judgement_only:cross_lingual_no_lexical_confirmation"
    return "model_judgement+grounded_action_overlap"


def normalize(parsed: dict, elements: list[dict], retrieved: dict[str, list[dict]], text: str,
              prior_art: list[str] | None = None) -> tuple[dict, list[str]]:
    """Clean model output: at most three names, provenance and functional equivalence checked. Returns (naming, issues)."""
    prior_art = list(prior_art or [])
    issues, names = [], {}
    by_id = {n.get("element_id"): n for n in parsed.get("names") or [] if isinstance(n, dict)}
    for e in elements:
        hits = {h["definition_id"]: h for h in retrieved.get(e["id"], [])}
        others = [o["name"] for o in elements if o["id"] != e["id"]]
        alts, rejected = [], []
        for a in (by_id.get(e["id"]) or {}).get("alternatives") or []:
            name = " ".join(str(a.get("name") or "").split())
            if not name or any(tr_lower(x["name"]) == tr_lower(name) for x in alts):
                continue
            sources = [s for s in a.get("sources") or [] if s in hits]
            basis = a.get("basis") if a.get("basis") in ("historical", "original") else "original"
            eq = a.get("equivalence") if isinstance(a.get("equivalence"), dict) else None
            entry = {"name": name, "basis": basis, "sources": sources, "source_terms": sorted({hits[s]["element_name"] for s in sources}),
                     "reason": str(a.get("reason") or "")[:120]}
            if basis == "historical" and not sources:
                issues.append(f"{e['id']}:historical_name_without_valid_source:{name}")
                entry["basis"] = "original"
            elif basis == "historical":
                why = check_equivalence({**a, "name": name}, e, [hits[s] for s in sources], source_text=text, prior_art=prior_art,
                                        other_names=others)
                if why:
                    issues.append(f"{e['id']}:historical_name_rejected:{name}:{why}")
                    rejected.append({**entry, "equivalence": eq, "rejection": why})
                    if tr_lower(name) not in (tr_lower(e["name"]), tr_lower(e.get("term") or "")) or why == "prior_art_component":
                        continue
                    # the document's own name stays available, but without claiming historical provenance
                    entry = {**entry, "basis": "source_name", "sources": [], "source_terms": [], "reason": "document name (historical match not confirmed)"}
                entry["equivalence"], entry["equivalence_check"] = eq, equivalence_check_label(eq)
            if tr_lower(name) in {tr_lower(p) for p in prior_art}:
                issues.append(f"{e['id']}:prior_art_name_rejected:{name}")
                rejected.append({**entry, "rejection": "prior_art_component"})
                continue
            alts.append(entry)
        if len(alts) > MAX_ALTERNATIVES:
            issues.append(f"{e['id']}:more_than_three_names")
            alts = alts[:MAX_ALTERNATIVES]
        if not alts:
            issues.append(f"{e['id']}:no_supported_names_source_name_kept")
            alts = [{"name": e["name"], "basis": "source_name", "sources": [], "source_terms": [], "reason": "document name kept"}]
        names[e["id"]] = {"original_name": e["name"], "ref": e.get("ref"), "extraction_term": e.get("term"), "evidence": e.get("evidence"),
                          "alternatives": alts, "rejected": rejected}
    extra = []
    for s in parsed.get("additional_suggestions") or []:
        if not isinstance(s, dict) or not s.get("name"):
            continue
        ev = s.get("evidence") or None
        extra.append({"name": str(s["name"]), "reason": str(s.get("reason") or "")[:160], "evidence": ev,
                      "evidence_verbatim": bool(ev) and ev in text, "status": "requires_evidence_not_approved"})
    return {"names": names, "additional_suggestions": extra}, issues
