"""Semantic source-grounding verifier for selected definitions and claims.

Why this module exists
----------------------
The lexical gate (``graphs.drafting.grounding``) compares word stems. It produced false alarms for
paraphrases and inflections (e.g. "desteklendiği" in P9101) and cannot see meaning. The verifier asks
a model to split each text into technical statements and classify each one against the CURRENT source
text, with an exact supporting quote:

* ``supported``            - stated in the source (same words);
* ``paraphrase_supported`` - same meaning in different words/terminology;
* ``historical_detail``    - not in the source, but present in the HISTORICAL definitions shown (leak);
* ``unsupported``          - in neither (invented detail).

``validate`` checks the quotes deterministically: a supported/paraphrase statement whose quote is not
verbatim in the source becomes ``unverified_support`` (a warning). A text fails only on verified
``historical_detail`` or ``unsupported`` statements. Lexical findings are reported next to it as
supplementary warnings; they no longer decide validity on their own.
"""

from __future__ import annotations

import json

PROMPT_VERSION = "grounding_verifier.v1"
REQUIRED_KEYS = ("items",)
BLOCKING = ("historical_detail", "unsupported")

SYSTEM_PROMPT = """You verify that patent texts are grounded in the CURRENT invention source. Output ONLY compact JSON.
For each item split the text into its technical statements (features, functions, relations; ignore boilerplate such as
"olup, özelliği", reference numerals and the element names themselves). Classify each statement:
supported (stated in SOURCE), paraphrase_supported (same meaning in other words or terminology), historical_detail (not in SOURCE
but found in HISTORICAL), unsupported (in neither). source_quote = exact substring of SOURCE supporting it, else null.
historical_quote = exact substring of HISTORICAL for historical_detail, else null. reason <= 15 words.
Judge meaning, not word overlap. Do not rewrite the texts.
Schema: {"items":[{"item_id":str,"statements":[{"statement":str,"status":str,"source_quote":str|null,"historical_quote":str|null,"reason":str}]}]}"""


def build_user(items: list[dict], source_text: str, historical_texts: list[str]) -> str:
    hist = "\n".join(f"- {t}" for t in dict.fromkeys(historical_texts) if t)
    return (f"SOURCE:\n{source_text}\n\nHISTORICAL:\n{hist or '-'}\n\nITEMS:\n"
            + json.dumps([{"item_id": i["item_id"], "text": i["text"]} for i in items], ensure_ascii=False, separators=(",", ":")))


def _norm(t: str) -> str:
    return " ".join((t or "").split()).casefold()


def validate(parsed: dict, items: list[dict], source_text: str, historical_texts: list[str]) -> list[dict]:
    src, hist = _norm(source_text), _norm(" ".join(historical_texts))
    by_id = {x.get("item_id"): x for x in parsed.get("items") or [] if isinstance(x, dict)}
    rows = []
    for it in items:
        stmts = []
        for s in (by_id.get(it["item_id"]) or {}).get("statements") or []:
            if not isinstance(s, dict):
                continue
            status = s.get("status") if s.get("status") in ("supported", "paraphrase_supported", "historical_detail", "unsupported") else "unknown"
            q, hq = s.get("source_quote"), s.get("historical_quote")
            quote_ok = bool(q) and _norm(q) in src
            if status in ("supported", "paraphrase_supported") and not quote_ok:
                status = "unverified_support"
            if status == "historical_detail" and hq and _norm(hq) not in hist:
                status = "unsupported"  # claimed historical origin not found: still not grounded in the source
            stmts.append({"statement": str(s.get("statement") or ""), "status": status, "source_quote": q, "source_quote_verbatim": quote_ok,
                          "historical_quote": hq, "reason": str(s.get("reason") or "")[:160]})
        blocking = [s for s in stmts if s["status"] in BLOCKING]
        rows.append({"item_id": it["item_id"], "text": it["text"], "statements": stmts, "verified": bool(by_id.get(it["item_id"])),
                     "passed": bool(by_id.get(it["item_id"])) and not blocking,
                     "blocking": [s["statement"] for s in blocking],
                     "warnings": [s["statement"] for s in stmts if s["status"] in ("unverified_support", "unknown")]})
    return rows
