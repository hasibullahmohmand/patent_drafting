"""Source-grounded final review. Approval does not bypass an unresolved check.

Historical definitions are style/provenance, never evidence of current-invention facts.
Model findings can be adjudicated explicitly with source quotes; structural failures and
unavailable checks cannot be waived. A draft edit invalidates earlier adjudications.
"""

import hashlib
import json
import re

from packages.agents.claims import element_spans, mentioned
from packages.agents.critic import check_one_sentence, check_references, check_support, ends_with_term
from packages.agents.specification import claim_body
from packages.agents.tidy_parts import without_old_names
from packages.domain.schemas import Claim
from packages.domain.review import EvidenceNote
from packages.rag.corporate_search import normalize, remove_reference_numbers


CHECKS = 2  # raised when the checks change, so that a stored review is made again


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def add_evidence(state: dict, notes: list[dict]) -> list[dict]:
    stored = list(state.get("expert_evidence", []))
    for raw in notes:
        note = EvidenceNote(**raw).model_dump()
        if note not in stored:
            stored.append(note)
    return stored


def source_text(state: dict, *, background: bool = False) -> str:
    notes = [f"[{n['source']}] {n['text']}" for n in state.get("expert_evidence", [])
             if background or n["kind"] == "current_invention"]
    if general := state.get("general"):  # the expert approved the name, so the critic must not take it for a new part
        notes.append(f"[Uzman kararı] '{general['name']}', şu unsurların ortak adıdır: {', '.join(general['members'])}.")
    return "\n".join([state["text"], *notes])


def _issue(issues: list, code: str, location: str, quote: str, explanation: str,
           *, resolvable: bool = False, scope: str = "current") -> None:
    item = {"code": code, "location": location, "quote": quote, "explanation": explanation,
            "resolvable": resolvable, "source_scope": scope, "resolved": False}
    if item not in issues:
        issues.append(item)


def _finish(digest: str, issues: list[dict]) -> dict:
    for item in issues:
        item["id"] = fingerprint([digest, item])[:24]
    return {"fingerprint": digest, "passed": not issues,
            "checked": not any(i["code"] == "check_unavailable" for i in issues), "issues": issues}


def _support(llm, issues, draft, source, location, *, scope="current", code="unsupported_feature"):
    # The numerals are new in this draft and are checked by code; the model only took them for wrong numbers of the report.
    try:
        found = check_support(llm, remove_reference_numbers(draft), source)
    except Exception:
        _issue(issues, "check_unavailable", location, "Denetim tamamlanamadı",
               "Kaynak desteği kontrol edilemedi. Yerel modeli kontrol edip yeniden denetleyin.")
        return
    for item in found:
        _issue(issues, code, location, item.quote, item.explanation, resolvable=True, scope=scope)


def _terms(issues, text, references, location, aliases=None):
    for start, end, name in element_spans(text, list(references.values())):
        number = next(n for n, term in references.items() if term == name)
        if not re.match(r"\s*\([^)]+\)", text[end:]):
            _issue(issues, "missing_reference", location, text[start:end],
                   f"Kilitli '{name}' teriminden sonra ({number}) referansı bulunmalı.")
    for alias, canonical in (aliases or {}).items():
        if alias != canonical and mentioned(text, [alias]):
            _issue(issues, "inconsistent_term", location, alias, f"Bu unsurun onaylı adı '{canonical}'.")


def _aliases(state):
    return {r["element_name"]: s["name"] for s in state.get("suggestions", []) for r in s["records"]
            if r.get("match_kind") == "synonym" and r["element_name"] != s["name"]}


def claim_traceability(state: dict, claims: list[dict]) -> list[dict]:
    rows = []
    for claim in claims:
        names = mentioned(claim["text"], [e["name"] for e in state.get("elements", [])])
        for name in names:
            element = next(e for e in state["elements"] if e["name"] == name)
            rows.append({"claim": claim["number"], "element": name,
                         "reference": next((n for n, t in state["references"].items() if t == name), ""),
                         "report_numbers": element.get("report_numbers", []),
                         "corporate_source_ids": list(dict.fromkeys(s for d in state.get("definitions", [])
                             if d["name"] == name for s in d.get("source_ids", []))),
                         "evidence": element.get("evidence", ""),
                         "evidence_in_source": normalize(element.get("evidence", "")) in normalize(source_text(state))
                                               if element.get("evidence") else False})
    return rows


def claim_review(llm, state: dict, claims: list[dict]) -> dict:
    source = without_old_names(source_text(state), state.get("elements", []))
    refs = state["references"]
    digest = fingerprint([CHECKS, claims, refs, source, state.get("plan"), _aliases(state)])
    previous = state.get("claims_review", {})
    if previous.get("fingerprint") == digest and previous.get("checked"):
        return {**previous, "passed": not previous["issues"], "issues": [{**i, "resolved": False} for i in previous["issues"]]}
    issues = []
    numbers = [c["number"] for c in claims]
    if not claims or numbers != list(range(1, len(claims) + 1)):
        _issue(issues, "invalid_numbering", "İstem takımı", str(numbers), "İstem numaraları benzersiz ve 1'den başlayarak ardışık olmalı.")
    for raw in claims:
        claim = Claim(**raw)
        location = f"İstem {claim.number}"
        parent = claim.depends_on
        written = [int(n) for n in re.findall(r"\bİstem\s+(\d+)", claim.text, re.IGNORECASE)]
        if parent is not None and (parent not in numbers or written != [parent]):
            _issue(issues, "invalid_dependency", location, claim.text,
                   "Bağlı olunan istem mevcut olmalı; metindeki bağlılık ile seçilen üst istem aynı olmalı.")
        if parent is None and written:
            _issue(issues, "invalid_dependency", location, claim.text, "Bağımsız istem metninde başka bir isteme bağlılık bulunuyor.")
        if parent is not None and parent in numbers:
            body = claim_body(claim)
            names = [term for n, term in refs.items() if n != "1"]
            own = next((name for name in sorted(names, key=len, reverse=True)
                        if body and ends_with_term(remove_reference_numbers(body), name)), None)
            if own:
                available, visited, ancestor = set(), set(), parent
                by_number = {c["number"]: c for c in claims}
                while ancestor in by_number and ancestor not in visited:
                    visited.add(ancestor)
                    available.update(mentioned(by_number[ancestor]["text"], names))
                    ancestor = by_number[ancestor].get("depends_on")
                plain = normalize(remove_reference_numbers(body))
                here = {name for name in names if re.search(rf"\bbir {re.escape(normalize(name))}\b", plain)}  # 'en az bir halka' introduces it
                needed = set(mentioned(body, names)) - {own} - here
                for name in sorted(needed - available):
                    _issue(issues, "missing_antecedent", location, name,
                           f"'{name}' bağlı olunan istem zincirinde tanıtılmamış. Bağlılığı veya tanımı düzeltin.")
        for item in check_one_sentence(claim) + check_references(claim.text, refs):
            _issue(issues, item.type.value, location, item.quote, item.explanation)
        _terms(issues, claim.text, refs, location, _aliases(state))
        if claim.number == 1:
            for name in state.get("plan", {}).get("independent", []):
                if name not in mentioned(claim.text, [name]):
                    _issue(issues, "missing_element", location, name, f"Onaylı bağımsız istem planındaki '{name}' metinden çıkarılmış. Planı veya istemi düzeltin.")
        _support(llm, issues, claim.text, source, location)
    return _finish(digest, issues)


def technical_text(sections: list[dict]) -> str:
    return "\n".join(p for s in sections if s["title"] not in ("ÖNCEKİ TEKNİK", "PARÇA REFERANSLARI", "ŞEKİLLERİN KISA AÇIKLAMASI")
                     for p in s["paragraphs"])


def specification_review(llm, state: dict, sections: list[dict]) -> dict:
    current, background = (without_old_names(source_text(state, background=b), state.get("elements", [])) for b in (False, True))
    digest = fingerprint([CHECKS, sections, state["claims"], state["references"], current, background])
    previous = state.get("specification_review", {})
    if previous.get("fingerprint") == digest and previous.get("checked"):
        return {**previous, "passed": not previous["issues"], "issues": [{**i, "resolved": False} for i in previous["issues"]]}
    issues = []
    titles = [s["title"] for s in sections]
    expected = ["TEKNİK ALAN", "ÖNCEKİ TEKNİK", "BULUŞUN KISA AÇIKLAMASI", "ŞEKİLLERİN KISA AÇIKLAMASI", "PARÇA REFERANSLARI", "BULUŞUN DETAYLI AÇIKLAMASI"]
    if titles != expected:
        _issue(issues, "missing_section", "Tarifname", ", ".join(titles), "Tarifnamenin onaylı bölüm yapısı korunmalı.")
    for section in sections:
        text = "\n".join(section["paragraphs"])
        if "[UZMAN" in text or not text.strip():
            _issue(issues, "incomplete_section", section["title"], text, "Eksik uzman alanını doldurun veya durumunu açıkça belirtin.")
        if section["title"] == "PARÇA REFERANSLARI":
            expected_refs = [f"{n}. {name}" for n, name in state["references"].items()]
            if section["paragraphs"] != expected_refs:
                _issue(issues, "wrong_reference", section["title"], text, "Parça referansları onaylı istemlerin terim ve numaralarıyla aynı olmalı.")
            continue
        for item in check_references(text, state["references"]):
            _issue(issues, item.type.value, section["title"], item.quote, item.explanation)
        if section["title"] == "ŞEKİLLERİN KISA AÇIKLAMASI":
            continue  # figures remain an expert-reviewed future-phase input
        _support(llm, issues, text, background if section["title"] == "ÖNCEKİ TEKNİK" else current,
                 section["title"], scope="background" if section["title"] == "ÖNCEKİ TEKNİK" else "current")
    for claim in state["claims"]:
        _support(llm, issues, claim["text"], technical_text(sections), f"İstem {claim['number']} → tarifname",
                 scope="specification", code="claim_not_supported")
    return _finish(digest, issues)


def resolve_review(review: dict, resolutions: list[dict], state: dict, sections=None) -> dict:
    pools = {"current": source_text(state), "background": source_text(state, background=True),
             "specification": technical_text(sections or state.get("specification", []))}
    by_id = {r["issue_id"]: r for r in resolutions}
    issues = []
    for issue in review["issues"]:
        item = {**issue, "resolved": False}
        resolution = by_id.get(issue["id"])
        if resolution and issue["resolvable"] and len(resolution.get("reason", "").strip()) >= 10:
            quote = normalize(resolution.get("evidence", ""))
            if not quote or len(quote) >= 10 and quote in normalize(pools[issue["source_scope"]]):
                item.update(resolved=True, resolution=resolution, reviewed_by="uzman")
        issues.append(item)
    return {**review, "issues": issues, "passed": review["checked"] and all(i["resolved"] for i in issues)}


def review_problems(review: dict) -> list[str]:
    return [f"{i['location']}: {i['explanation']} ({i['quote']})" for i in review["issues"] if not i["resolved"]]
