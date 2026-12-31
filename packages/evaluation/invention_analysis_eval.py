"""Deterministic scoring of ``agents.invention_analysis`` outputs against synthetic gold.

All scores are automatic. Name matching uses Turkish lower-casing and 5-character stem prefixes so
inflected forms ("sönümleyiciler") match; "semantic" terminology quality is approximated lexically
here and judged separately by the (provisional) LLM judge.
"""

from __future__ import annotations

import re

from agents.invention_analysis import structural_issues
from domain.normalization import turkish_lower
from evaluation.benchmarks.synthetic_cases import SyntheticCase

_TOKEN = re.compile(r"[0-9a-zçğıöşüâîû]+")
_PRIOR_HEADERS = ("tekniğin bilinen durumu", "en yakın patent", "bilinen çözüm", "mevcut çözüm")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(turkish_lower(text or ""))


def _stem(tok: str) -> str:
    return tok[:5]


def stem_match(pred: str, gold: str) -> bool:
    """Every gold token has a prediction token with the same 5-character prefix (and vice versa for length)."""
    p, g = {_stem(t) for t in _tokens(pred)}, [_stem(t) for t in _tokens(gold)]
    return bool(g) and all(t in p for t in g) and len(p) <= len(g) + 1


def _norm_ws(text: str) -> str:
    return " ".join(turkish_lower(text or "").split())


def verbatim(quote: str, text: str) -> bool:
    q = _norm_ws(quote).strip(" .\"'")
    return bool(q) and q in _norm_ws(text)


def supported_by_text(name: str, text: str) -> bool:
    stems = {_stem(t) for t in _tokens(text)}
    toks = _tokens(name)
    return bool(toks) and all(_stem(t) in stems for t in toks)


def prior_art_section(text: str) -> str:
    out, keep = [], False
    for line in text.splitlines():
        low = turkish_lower(line)
        if line.startswith("#"):
            # "…tekniğin bilinen durumundan farklı olan unsurları" introduces the CURRENT invention
            keep = any(h in low for h in _PRIOR_HEADERS) and "farklı" not in low
            continue
        if keep:
            out.append(line)
    return "\n".join(out)


def _token_f1(a: str, b: str) -> float:
    x, y = {_stem(t) for t in _tokens(a)}, {_stem(t) for t in _tokens(b)}
    if not x or not y:
        return 0.0
    inter = len(x & y)
    return 0.0 if not inter else round(2 * inter / (len(x) + len(y)), 4)


def match_gold(case: SyntheticCase, elements: list[dict]) -> tuple[dict, list[dict]]:
    """Map predicted physical elements to gold (name, alias, suggested term, or same reference + shared stem)."""
    mapping, rows = {}, []
    for e in elements:
        names = [str(e.get("original_name") or ""), str(e.get("suggested_patent_term") or "")]
        ref = str(e.get("reference") or "").strip("() ") or None
        hit = None
        for g in case.elements:
            if g.name in mapping:
                continue
            candidates = (g.name, *g.aliases)
            if any(stem_match(n, c) for n in names for c in candidates):
                hit = g
                break
            if ref and ref == g.reference and any(_token_f1(n, g.name) > 0 for n in names):
                hit = g
                break
        if hit:
            mapping[hit.name] = e
        rows.append({"original_name": names[0], "suggested_patent_term": names[1], "reference": ref, "gold": hit.name if hit else None})
    return mapping, rows


def score(case: SyntheticCase, parsed: dict) -> dict:
    text = case.text
    prior_text = prior_art_section(text)
    phys = [e for e in parsed.get("physical_elements") or [] if isinstance(e, dict)]
    func = [e for e in parsed.get("functional_elements") or [] if isinstance(e, dict)]
    feats = [f for f in parsed.get("technical_features") or [] if isinstance(f, dict)]
    rels = [r for r in parsed.get("technical_relationships") or [] if isinstance(r, dict)]
    issues = structural_issues(parsed)
    mapping, rows = match_gold(case, phys)
    tp = len(mapping)
    p = tp / len(phys) if phys else 0.0
    r = tp / len(case.elements)
    prior_leaks = [e.get("original_name") for e in phys if any(stem_match(str(e.get("original_name") or ""), pa) for pa in case.prior_art_elements)]
    unsupported = [e.get("original_name") for e in phys if not supported_by_text(str(e.get("original_name") or ""), text)]
    evid = [verbatim(str(e.get("evidence") or ""), text) for e in phys + func]
    ref_ok = [str(e.get("reference") or "").strip("() ") == g.reference for g in case.elements if (e := mapping.get(g.name))]
    term_exact, term_f1 = [], []
    for g in case.elements:
        e = mapping.get(g.name)
        if e is None:
            continue
        term = str(e.get("suggested_patent_term") or "")
        term_exact.append(any(stem_match(term, c) for c in (g.name, *g.aliases)))
        term_f1.append(max(_token_f1(term, c) for c in (g.name, *g.aliases)))
    feat_ok = [verbatim(str(f.get("evidence") or ""), text) and not (prior_text and verbatim(str(f.get("evidence") or ""), prior_text)) for f in feats]
    ids = {str(e.get("element_id")) for e in phys + func}
    rel_ok = [str(x.get("source")) in ids and str(x.get("target")) in ids and verbatim(str(x.get("evidence") or ""), text) for x in rels]
    forbidden = {g.name: g.forbidden_in_general for g in case.elements}
    def_total, def_ok, def_violations = 0, 0, []
    for e in phys:
        gold_name = next((gn for gn, me in mapping.items() if me is e), None)
        for d in e.get("alternative_definitions") or []:
            t = str((d or {}).get("text") or "") if isinstance(d, dict) else str(d)
            def_total += 1
            bad = []
            if re.search(r"\(\s*\d+\s*\)", t):
                bad.append("reference_numeral")
            if any(stem_match_any(t, pa) for pa in case.prior_art_elements):
                bad.append("prior_art_content")
            if gold_name and any(turkish_lower(f) in turkish_lower(t) for f in forbidden.get(gold_name, ())):
                bad.append("unsupported_specific_detail")
            if bad:
                def_violations.append({"element": e.get("original_name"), "definition_id": (d or {}).get("definition_id") if isinstance(d, dict) else None, "issues": bad})
            else:
                def_ok += 1
    rate = lambda xs: round(sum(1 for x in xs if x) / len(xs), 4) if xs else None  # noqa: E731
    return {
        "structurally_valid": not issues, "structural_issues": issues[:20],
        "n_physical": len(phys), "n_functional": len(func), "n_features": len(feats), "n_relationships": len(rels),
        "element_tp": tp, "element_precision": round(p, 4), "element_recall": round(r, 4),
        "element_f1": round(2 * p * r / (p + r), 4) if p + r else 0.0, "missed_gold": [g.name for g in case.elements if g.name not in mapping],
        "prior_art_leaks": prior_leaks, "unsupported_elements": unsupported, "hallucination_count": len(set(prior_leaks) | set(unsupported)),
        "evidence_verbatim_rate": rate(evid), "reference_accuracy": rate(ref_ok),
        "terminology_exact_rate": rate(term_exact), "terminology_token_f1": round(sum(term_f1) / len(term_f1), 4) if term_f1 else None,
        "feature_correctness_proxy": rate(feat_ok), "relationship_validity": rate(rel_ok),
        "definitions_total": def_total, "definition_faithfulness_proxy": round(def_ok / def_total, 4) if def_total else None,
        "definition_violations": def_violations[:20], "three_definitions_rate": rate([len(e.get("alternative_definitions") or []) == 3 for e in phys + func]),
        "element_mapping": rows,
    }


def stem_match_any(text: str, phrase: str) -> bool:
    """``phrase`` occurs in ``text`` as consecutive stem-matching tokens."""
    t, ph = [_stem(x) for x in _tokens(text)], [_stem(x) for x in _tokens(phrase)]
    return bool(ph) and any(t[i:i + len(ph)] == ph for i in range(len(t) - len(ph) + 1))


def consistency(runs: list[dict]) -> dict:
    """Agreement across repetitions of one model on one case (matched gold sets and raw element names)."""
    def jacc(a, b):
        return 1.0 if not a and not b else len(a & b) / len(a | b)
    gold_sets = [set(x["gold"] for x in r["element_mapping"] if x["gold"]) for r in runs]
    name_sets = [set(" ".join(_tokens(x["original_name"])) for x in r["element_mapping"]) for r in runs]
    pairs = [(i, j) for i in range(len(runs)) for j in range(i + 1, len(runs))]
    f1s = [r["element_f1"] for r in runs]
    mean = sum(f1s) / len(f1s) if f1s else 0.0
    return {"repetitions": len(runs),
            "gold_set_jaccard": round(sum(jacc(gold_sets[i], gold_sets[j]) for i, j in pairs) / len(pairs), 4) if pairs else None,
            "element_name_jaccard": round(sum(jacc(name_sets[i], name_sets[j]) for i, j in pairs) / len(pairs), 4) if pairs else None,
            "element_f1_std": round((sum((x - mean) ** 2 for x in f1s) / len(f1s)) ** 0.5, 4) if f1s else None}
