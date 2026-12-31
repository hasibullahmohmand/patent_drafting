"""Critic agent: structured review of the draft claims and specification (production workflow step).

Why this module exists
----------------------
The critic is part of drafting, not evaluation: it returns actionable issues (severity, category,
target, problem, suggestion, evidence) that drive at most one revision of claims and/or specification.
It sees the deterministic check results so it does not spend tokens re-finding them. Its output is
not a quality score; evaluation judges run separately on saved outputs.
"""

from __future__ import annotations

import json

PROMPT_VERSION = "critic.v2"
# v2: the critic gets the invention's own text and must check every claim/description feature against it (v1 passed a draft whose
# dependent claims added unsupported features and whose claim 1 listed prior-art components).
REQUIRED_KEYS = ("issues", "overall")
SEVERITIES = ("high", "medium", "low")
CATEGORIES = ("support", "antecedent_basis", "clarity", "reference_numerals", "prior_art", "consistency", "scope", "unsupported_content")

SYSTEM_PROMPT = """You review a Turkish patent draft. Output ONLY compact JSON, no explanations outside it.
Check every feature of each claim and of the description against SOURCE TEXT: a feature not written there is a high
"unsupported_content" issue. Prior-art components mentioned in claims or described as part of the invention: high "prior_art".
Also check antecedent basis, clarity, reference numerals, Turkish claim form (dependent claim subject must be the claimed system),
consistency between claims and description, and claim scope.
Also consider the DETERMINISTIC CHECKS given. Report at most 8 issues, most severe first; each problem and suggestion <= 30 words.
target: "claim:<no>" or "spec:<section key>". overall: "revise" if any high or medium issue, else "pass".
Schema: {"issues":[{"severity":"high"|"medium"|"low","category":"support"|"antecedent_basis"|"clarity"|"reference_numerals"|"prior_art"|
"consistency"|"scope"|"unsupported_content","target":str,"problem":str,"suggestion":str,"evidence":str}],"overall":"pass"|"revise"}"""


def build_user(approved: list[dict], prior_art: list[str], claims: list[dict], spec_text: str, checks: list[dict], source_text: str = "") -> str:
    elements = [{"term": e["term"], "ref": e.get("ref"), "definition": e["definition"], "evidence": e.get("evidence")} for e in approved]
    failed = [c for c in checks if not c.get("passed")]
    return "\n".join([
        "APPROVED ELEMENTS:\n" + json.dumps(elements, ensure_ascii=False, separators=(",", ":")),
        "PRIOR ART COMPONENTS: " + (", ".join(prior_art) or "-"),
        "SOURCE TEXT (current invention):\n" + (source_text or "-"),
        "CLAIMS:\n" + "\n".join(f"{c['no']}. {c['text']}" for c in claims),
        "SPECIFICATION:\n" + spec_text,
        "DETERMINISTIC CHECKS (failed):\n" + (json.dumps(failed, ensure_ascii=False, separators=(",", ":")) if failed else "none"),
    ])


def needs_revision(critique: dict) -> bool:
    return critique.get("overall") == "revise" or any(i.get("severity") in ("high", "medium") for i in critique.get("issues") or [])


def issues_for(critique: dict, prefix: str) -> list[dict]:
    return [i for i in critique.get("issues") or [] if str(i.get("target", "")).startswith(prefix) and i.get("severity") in ("high", "medium")]
