"""Independent per-agent evaluation, end-to-end evaluation and error-propagation analysis.

Why this module exists
----------------------
Each agent is evaluated on its own before the full chain is trusted:

* ``suggest_elements`` — element P/R/F1 against gold (aliases accepted), prior-art leakage,
  research-feature confusion, reference-number accuracy;
* ``contextual_rag`` — Recall@k, nDCG@k and Hit@k against graded relevance, leakage checks;
* ``element_definitions`` — per branch: grounding, cited-source relevance, correct no-match
  behaviour, expected-concept coverage, forbidden-detail transfer, evidence verbatim rate.

Two evaluation modes run the *same node code*: ``end_to_end`` (each node consumes upstream outputs)
and ``oracle_input`` (a node in its own graph receives gold inputs: gold elements for retrieval;
gold elements plus gold-relevant candidates for definitions). The difference between the modes
estimates how much of a node's error is propagated from upstream rather than its own.

Scoring here uses the synthetic gold of ``synthetic_pilot_v1``; real-data scoring will use the
expert-verified annotation pilot once it exists. Coverage scores (concept/fact stems) are cheap
automatic proxies, reported as such.
"""

from __future__ import annotations

from domain.normalization import normalize_element_name, turkish_lower
from evaluation.benchmarks.synthetic_cases import SyntheticCase, qrels_for
from evaluation.retrieval_metrics import hit_at_k, ndcg_at_k, recall_at_k


def _names_match(pred: str, gold) -> bool:
    norm = normalize_element_name(pred)
    return norm == normalize_element_name(gold.name) or norm in {normalize_element_name(a) for a in gold.aliases}


def _prf(tp: int, n_pred: int, n_gold: int) -> dict:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}


def score_extraction(case: SyntheticCase, state: dict) -> dict:
    preds = state.get("extracted_elements", [])
    matched_gold, rows, ref_ok = set(), [], 0
    for p in preds:
        gold = next((g for g in case.elements if g.name not in matched_gold and _names_match(p["name"], g)), None)
        if gold:
            matched_gold.add(gold.name)
            ref_ok += int((p.get("source_local_reference") or None) == gold.reference)
        rows.append({"prediction": p["name"], "matched_gold": gold.name if gold else None})
    prior = {normalize_element_name(x) for x in case.prior_art_elements}
    leaks = [p["name"] for p in preds if normalize_element_name(p["name"]) in prior]
    features = [turkish_lower(f) for f in case.research_features]
    confusions = [p["name"] for p in preds if any(turkish_lower(p["name"]) in f for f in features)]
    tp = len(matched_gold)
    return {"n_pred": len(preds), "n_gold": len(case.elements), "tp": tp, **_prf(tp, len(preds), len(case.elements)),
            "prior_art_leaks": len(leaks), "prior_art_leak_names": leaks, "feature_confusions": len(confusions),
            "reference_accuracy_on_matched": round(ref_ok / tp, 4) if tp else None,
            "missed": [g.name for g in case.elements if g.name not in matched_gold], "parse_status": (state.get("extraction") or {}).get("status")}


def score_retrieval(case: SyntheticCase, state: dict, k: int = 10) -> dict:
    per_element, recalls, ndcgs, hits, no_match = [], [], [], [], 0
    for entry in ((state.get("retrieval") or {}).get("by_element") or {}).values():
        qrels = qrels_for(entry["name"])
        ranked = [c["definition_id"] for c in entry["candidates"]]
        if not any(g >= 2 for g in qrels.values()):
            no_match += 1
            per_element.append({"element": entry["name"], "relevant": 0, "note": "no directly reusable definition in KB (no-match case)"})
            continue
        r, n, h = recall_at_k(ranked, qrels, k, threshold=2), ndcg_at_k(ranked, qrels, k), hit_at_k(ranked, qrels, k, threshold=2)
        recalls.append(r); ndcgs.append(n); hits.append(h)
        per_element.append({"element": entry["name"], f"recall@{k}": r, f"ndcg@{k}": n, f"hit@{k}": h,
                            "relevant_missed": [d for d, g in qrels.items() if g >= 2 and d not in ranked]})
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None  # noqa: E731
    return {"elements_scored": len(recalls), "no_match_elements": no_match, f"recall@{k}": mean(recalls), f"ndcg@{k}": mean(ndcgs),
            f"hit@{k}": mean(hits), "per_element": per_element}


def _coverage(text: str, stems: tuple[str, ...]) -> float | None:
    if not stems:
        return None
    low = turkish_lower(text or "")
    return round(sum(1 for s in stems if turkish_lower(s) in low) / len(stems), 4)


def score_definitions(case: SyntheticCase, state: dict) -> dict:
    general, specific = state.get("general_definitions") or {}, state.get("case_specific_definitions") or {}
    single = state.get("single_branch_definitions") or {}
    rows = []
    for a in state.get("approved_elements", []):
        eid, name = a["approved_element_id"], a["name"]
        gold = next((g for g in case.elements if _names_match(name, g)), None)
        qrels = qrels_for(name)
        g = (general.get(eid) or {})
        g_res = g.get("result") or {}
        shown = g.get("candidate_ids", [])
        relevant_shown = [d for d in shown if qrels.get(d, 0) >= 2]
        cited = [str(x) for x in g_res.get("source_definition_ids") or []]
        c_res = (specific.get(eid) or {}).get("result") or {}
        s_res = (single.get(eid) or {}).get("result") or {}
        g_text = g_res.get("general_definition") or s_res.get("definition") or ""
        row = {
            "element": name, "gold_element": gold.name if gold else None,
            "general_has_definition": bool(g_res.get("general_definition")),
            "general_declared_no_match": bool(g_res.get("no_suitable_candidate")),
            "general_no_match_expected": not relevant_shown,
            "general_no_match_correct": (bool(g_res.get("no_suitable_candidate")) == (not relevant_shown)) if g else None,
            "general_cited_relevant_precision": round(sum(1 for c in cited if qrels.get(c, 0) >= 2) / len(cited), 4) if cited else None,
            "general_concept_coverage_proxy": _coverage(g_text, gold.general_concepts) if gold and g_text else None,
            "general_forbidden_transfer": [f for f in (gold.forbidden_in_general if gold else ()) if turkish_lower(f) in turkish_lower(g_text)],
            "case_specific_has_description": bool(c_res.get("case_specific_description")),
            "case_fact_coverage_proxy": _coverage(c_res.get("case_specific_description") or s_res.get("definition") or "", gold.case_facts) if gold else None,
            "general_knowledge_source": g.get("knowledge_source"),
        }
        rows.append(row)
    def rate(key):
        vals = [r[key] for r in rows if r[key] is not None]
        return round(sum(1 for v in vals if v) / len(vals), 4) if vals else None
    def mean(key):
        vals = [r[key] for r in rows if isinstance(r[key], (int, float)) and not isinstance(r[key], bool)]
        return round(sum(vals) / len(vals), 4) if vals else None
    return {"elements": len(rows), "general_definition_rate": rate("general_has_definition"), "general_no_match_accuracy": rate("general_no_match_correct"),
            "general_cited_relevant_precision": mean("general_cited_relevant_precision"), "general_concept_coverage_proxy": mean("general_concept_coverage_proxy"),
            "general_forbidden_transfer_count": sum(len(r["general_forbidden_transfer"]) for r in rows),
            "case_specific_description_rate": rate("case_specific_has_description"), "case_fact_coverage_proxy": mean("case_fact_coverage_proxy"),
            "per_element": rows}


def validator_summary(state: dict, node: str | None = None) -> dict:
    rows = [v for v in state.get("validations", []) if node is None or v["node"] == node]
    failed = [v["name"] for v in rows if not v["passed"]]
    return {"checks": len(rows), "failed": len(failed), "pass_rate": round(1 - len(failed) / len(rows), 4) if rows else None,
            "failed_checks": sorted(set(failed))}
