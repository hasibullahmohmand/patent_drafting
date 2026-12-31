"""Specification (description) generation in Turkish patent sections, consistent with the claims.

Why this module exists
----------------------
The description must support every claim, use the same approved terms and reference numerals, and
describe the prior art only from the invention text's own prior-art section (never from final patent
documents). Sections follow the Turkish layout: Teknik Alan, Tekniğin Bilinen Durumu, Buluşun Amacı,
Buluşun Kısa Açıklaması, Şekillerin Açıklaması (only when figures exist), Referans Numaraları,
Buluşun Detaylı Açıklaması, Sanayiye Uygulanabilirlik.
"""

from __future__ import annotations

import json

PROMPT_VERSION = "specification.v2"
# v2: prior-art components only in teknigin_bilinen_durumu (v1 described them as parts of the invention), no unsupported details,
# Turkish suffix placement, teknik_alan as a sentence, SOURCE TEXT as the support source.
SECTIONS = ("teknik_alan", "teknigin_bilinen_durumu", "bulusun_amaci", "kisa_aciklama", "sekillerin_aciklamasi",
            "referans_numaralari", "detayli_aciklama", "sanayiye_uygulanabilirlik")
SECTION_TITLES = {
    "teknik_alan": "Teknik Alan", "teknigin_bilinen_durumu": "Tekniğin Bilinen Durumu", "bulusun_amaci": "Buluşun Amacı",
    "kisa_aciklama": "Buluşun Kısa Açıklaması", "sekillerin_aciklamasi": "Şekillerin Açıklaması",
    "referans_numaralari": "Referans Numaraları", "detayli_aciklama": "Buluşun Detaylı Açıklaması",
    "sanayiye_uygulanabilirlik": "Sanayiye Uygulanabilirlik",
}
REQUIRED_KEYS = SECTIONS

SYSTEM_PROMPT = """You are a Turkish patent attorney writing the description for given claims. Output ONLY compact JSON, no explanations.
Rules:
- Every statement about the invention must be supported by SOURCE TEXT, the approved definitions or the claims. Never add values,
  directions, quantities, data transfer, positions, materials or embodiments that are not written there.
- Prior-art components appear only in teknigin_bilinen_durumu (from PRIOR ART TEXT); never describe them as parts of the invention.
- teknik_alan: one sentence "Buluş, ... ile ilgilidir."
- Use exactly the approved terms with reference numerals in parentheses, consistently with the claims. Turkish case suffixes go on the
  word before the numeral: "taşıyıcı plakanın (1)".
- Every claim feature must be described in detayli_aciklama. Keep it concise and formal (Turkish patent style).
- sekillerin_aciklamasi: [] when there are no figures. referans_numaralari: every numeral used, with its term.
- bulusun_amaci: list of objects, each "Buluşun bir amacı, ..." style.
Schema: {"teknik_alan":str,"teknigin_bilinen_durumu":str,"bulusun_amaci":[str],"kisa_aciklama":str,"sekillerin_aciklamasi":[str],
"referans_numaralari":[{"ref":str,"term":str}],"detayli_aciklama":str,"sanayiye_uygulanabilirlik":str}"""

REVISION_SUFFIX = """
Revise the CURRENT SPECIFICATION to resolve the CRITIC ISSUES that target the specification. Keep correct parts unchanged. Same schema."""


def build_user(title: str | None, prior_art_text: str, advantages: str, approved: list[dict], relationships: list[dict],
               claims: list[dict], figures: list[str] | None = None, source_text: str = "") -> str:
    elements = [{"term": e["term"], "ref": e.get("ref"), "definition": e["definition"]} for e in approved]
    return "\n".join([
        f"INVENTION: {title or '-'}",
        "PRIOR ART TEXT:\n" + (prior_art_text or "-"),
        "ADVANTAGES TEXT:\n" + (advantages or "-"),
        "SOURCE TEXT (current invention):\n" + (source_text or "-"),
        "APPROVED ELEMENTS:\n" + json.dumps(elements, ensure_ascii=False, separators=(",", ":")),
        "RELATIONSHIPS:\n" + json.dumps(relationships, ensure_ascii=False, separators=(",", ":")),
        "CLAIMS:\n" + "\n".join(f"{c['no']}. {c['text']}" for c in claims),
        "FIGURES: " + (json.dumps(figures, ensure_ascii=False) if figures else "none"),
    ])


def build_revision_user(base_user: str, spec: dict, issues: list[dict]) -> str:
    return (base_user + "\nCURRENT SPECIFICATION:\n" + json.dumps(spec, ensure_ascii=False, separators=(",", ":"))
            + "\nCRITIC ISSUES:\n" + json.dumps(issues, ensure_ascii=False, separators=(",", ":")))


def to_text(spec: dict, title: str | None = None) -> str:
    out = [title or ""]
    for key in SECTIONS:
        value = spec.get(key)
        if key == "sekillerin_aciklamasi" and not value:
            continue
        out.append(f"\n{SECTION_TITLES[key]}")
        if key == "referans_numaralari":
            out.extend(f"{r.get('ref')}. {r.get('term')}" for r in value or [])
        elif isinstance(value, list):
            out.extend(value)
        else:
            out.append(value or "")
    return "\n".join(out).strip()
