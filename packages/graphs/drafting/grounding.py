"""Source-grounding validation gate: historical retrieval must not add invention-specific features.

Why this module exists
----------------------
In the live run of 2026-12-31 (synthetic:P9102), the AI-recommended combined definition of
"kilit mandalı" took "yuvaya geçen ve geri çekilebilen" from a retrieved historical definition. The
claims agent then put "yuvaya geçen" into claim 1, although the invention text says nothing about a
slot. Neither the critic nor the structural checks caught it.

The gate compares the content words of a text (Turkish-lowercased, function words and claim
boilerplate removed) with the support vocabulary of the case. Two words match when they share a
prefix of 4 letters, or of 3 letters for short roots (``tutan``/``tutmak``):

* ``supported``        - stem occurs in the invention text, the title or an approved term;
* ``historical_only``  - stem is absent from the invention but occurs in a retrieved historical
                         definition: historical knowledge has leaked into the case (blocking);
* ``ungrounded``       - stem occurs in neither (model paraphrase or invention): a warning shown to the
                         reviewer, not blocking, because inflection/paraphrase cause false alarms.

It runs (1) after definition selection: a selected definition with historical-only content is
replaced by the most grounded alternative under the AI policy, or sent to the human reviewer under
the interrupt policy, who may choose another alternative, edit it, or explicitly accept it with a
justification (recorded as such); and (2) after claims generation: claims must not contain
historical-only content unless it belongs to a definition the reviewer explicitly accepted. Failing
claims are sent to the single critic revision; if they still fail, the draft is marked
``needs_review``. It is a lexical gate: it cannot judge meaning and is no substitute for review.
"""

from __future__ import annotations

import re

from graphs.drafting.e2e_checks import tr_lower

STEM = 4
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
# Function words, claim boilerplate and generic definition vocabulary (lowercase, >= 4 letters; matched by stem).
STOPWORDS = frozenset("""
olup olan olarak olmasıdır olması olmak özelliği özellikle içermesidir içeren içerir içermektedir içermekte istem isteme istemde göre
üzere şekilde şekli biçimde biçimli için ilgili ilgilidir ayrıca diğer daha veya ancak buna böylece sayesinde tarafından arasında
kadar halinde durumunda edilen eden edilir yapılan yapılmış sağlayan sağlar sağlamak bulunan bulunur bulunmaktadır mevcut
söz konusu herhangi birlikte birbirine itibaren eleman elemanı elemandır parça parçası bileşen yapı yapısı düzenek sistem sistemi
mekanizma mekanizması cihaz cihazı buluş buluşa buluşun tanım belirli olduğu bulunduğu
""".split())


def stems(text: str) -> list[tuple[str, str]]:
    """(stem, word) pairs of content words."""
    out = []
    for w in _WORD.findall(tr_lower(text or "")):
        if len(w) < 4 or w in STOPWORDS or w[:STEM] in _STOP_STEMS:
            continue
        out.append((w[:STEM], w))
    return out


_STOP_STEMS = frozenset(w[:STEM] for w in STOPWORDS if len(w) >= 6)  # long boilerplate words also match by stem (e.g. "içermesidir")


def vocabulary(*texts: str) -> frozenset:
    """Content words (full forms) of the texts."""
    return frozenset(w for t in texts for _, w in stems(t))


def _common(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def matches(word: str, vocab: frozenset) -> bool:
    if word in vocab:
        return True
    for v in vocab:
        c = _common(word, v)
        if c >= STEM or (c >= 3 and c >= min(len(word), len(v)) - 2):
            return True
    return False


def classify(text: str, support: frozenset, historical: frozenset) -> dict:
    hist, ungr = {}, {}
    for s, w in stems(text):
        if s in hist or s in ungr or matches(w, support):
            continue
        (hist if matches(w, historical) else ungr)[s] = w
    return {"historical_only": sorted(hist.values()), "ungrounded": sorted(ungr.values()), "passed": not hist}


def support_vocabulary(invention_text: str, title: str | None, approved: list[dict], accepted_texts: list[str] = ()) -> frozenset:
    terms = " ".join(f"{e.get('term', '')} {e.get('name', '')}" for e in approved)
    return vocabulary(invention_text, title or "", terms, *accepted_texts)


def historical_vocabulary(retrieval: dict) -> frozenset:
    return vocabulary(*(h.get("text", "") for hits in (retrieval.get("by_element") or {}).values() for h in hits))


def check_definitions(selected: list[dict], definitions: dict, support: frozenset, historical: frozenset) -> list[dict]:
    """Per selected definition: gate result plus the gate result of every alternative (for substitution/review)."""
    by_id = {d.get("element_id"): d for d in definitions.get("definitions") or []}
    rows = []
    for s in selected:
        alts = {a.get("id"): classify(a.get("text", ""), support, historical) for a in (by_id.get(s["id"]) or {}).get("alternatives") or []}
        rows.append({"element_id": s["id"], "term": s.get("term"), "definition_id": s.get("definition_id"), "text": s.get("definition", ""),
                     **classify(s.get("definition", ""), support, historical), "alternatives": alts})
    return rows


def most_grounded(row: dict) -> str | None:
    """Best passing alternative: fewest ungrounded words; prefers the case-style D2 on ties."""
    ok = [(len(r["ungrounded"]), 0 if aid == "D2" else 1, aid) for aid, r in row["alternatives"].items() if r["passed"]]
    return min(ok)[2] if ok else None


def check_claims(claims: list[dict], support: frozenset, historical: frozenset) -> list[dict]:
    return [{"claim": c.get("no"), **classify(c.get("text", ""), support, historical)} for c in claims]


def as_issues(claim_rows: list[dict]) -> list[dict]:
    """Failed claim-gate rows in the critic's issue format (fed to the single revision)."""
    return [{"severity": "high", "category": "unsupported_content", "target": f"claim:{r['claim']}",
             "problem": "Historical-only content not in the invention text: " + ", ".join(r["historical_only"]),
             "suggestion": "Remove these features or replace them with wording from SOURCE TEXT.", "evidence": "source_grounding_gate"}
            for r in claim_rows if not r["passed"]]
