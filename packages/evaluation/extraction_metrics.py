"""Element-extraction evaluation: precision, recall and F1 with aliases and manual mappings.

Why this module exists
----------------------
Element names vary ("kelepçe" vs "kelepçe tutucu", BBF vs final patent wording), so exact string
equality alone under-counts correct extractions. Matching therefore proceeds in explicit tiers:

1. ``exact``   – normalized name equals a reference name (patent name, Excel names, canonical name);
2. ``alias``   – normalized name equals an expert-accepted alias;
3. ``manual``  – an expert mapping file assigns the prediction to a reference (or to ``no_match``).

Everything else is **unresolved**. Unresolved predictions are listed with *candidate* references
(token overlap) for human review, but candidates are never counted as matches. Two numbers are
reported: ``strict`` (unresolved counted as false positives) and ``optimistic_bound`` (unresolved
predictions that have a candidate counted as true positives). Only ``strict`` with verified
references may be read as an evaluation result; references are flagged when unverified.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from domain.elements import ExtractedElement, ReferenceElement, VerificationStatus
from domain.normalization import normalize_element_name
from rag.retrieval.text import tokenize

CANDIDATE_JACCARD = 0.5


@dataclass(frozen=True)
class ReferenceAnnotation:
    decision: str  # accept | reject | edit | ""
    canonical_name: str | None
    aliases: tuple[str, ...]


def load_reference_annotations(path: Path | None) -> dict[str, ReferenceAnnotation]:
    if not path or not Path(path).exists():
        return {}
    out = {}
    with Path(path).open(encoding="utf-8-sig") as h:
        for row in csv.DictReader(h):
            decision = (row.get("expert_decision(accept|reject|edit)") or "").strip().lower()
            aliases = tuple(a.strip() for a in (row.get("accepted_aliases(; separated)") or "").split(";") if a.strip())
            canonical = (row.get("canonical_name") or "").strip() or None
            if decision or aliases or canonical:
                out[row["reference_element_id"]] = ReferenceAnnotation(decision, canonical, aliases)
    return out


def load_manual_mappings(path: Path | None) -> dict[tuple[str, str], str]:
    """CSV columns: case_id, prediction_name, reference_element_id (or 'no_match')."""
    if not path or not Path(path).exists():
        return {}
    with Path(path).open(encoding="utf-8-sig") as h:
        return {
            (row["case_id"], normalize_element_name(row["prediction_name"])): row["reference_element_id"].strip()
            for row in csv.DictReader(h)
            if row.get("reference_element_id", "").strip()
        }


def _names(ref: ReferenceElement, ann: ReferenceAnnotation | None) -> tuple[set[str], set[str]]:
    names = {normalize_element_name(n) for n in (ref.patent_name, *ref.excel_names) if n}
    if ann and ann.canonical_name:
        names.add(normalize_element_name(ann.canonical_name))
    aliases = {normalize_element_name(a) for a in ref.accepted_aliases}
    if ann:
        aliases |= {normalize_element_name(a) for a in ann.aliases}
    return names, aliases - names


def _jaccard(a: str, b: str) -> float:
    ta, tb = set(tokenize(a)), set(tokenize(b))
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def evaluate_case(
    predictions: Sequence[ExtractedElement],
    references: Sequence[ReferenceElement],
    annotations: dict[str, ReferenceAnnotation] | None = None,
    manual: dict[tuple[str, str], str] | None = None,
) -> dict:
    annotations, manual = annotations or {}, manual or {}
    refs = [r for r in references if annotations.get(r.reference_element_id, ReferenceAnnotation("", None, ())).decision != "reject"]
    verified = all(
        r.verification_status is VerificationStatus.EXPERT_VERIFIED
        or annotations.get(r.reference_element_id, ReferenceAnnotation("", None, ())).decision in ("accept", "edit")
        for r in refs
    )
    name_index = {r.reference_element_id: _names(r, annotations.get(r.reference_element_id)) for r in refs}
    matched_refs: dict[str, str] = {}
    rows = []
    seen_pred: set[str] = set()
    for p in predictions:
        norm = normalize_element_name(p.name)
        if norm in seen_pred:
            rows.append({"prediction": p.name, "status": "duplicate_prediction", "reference_element_id": None, "tier": None})
            continue
        seen_pred.add(norm)
        tier, target = None, None
        mapped = manual.get((p.case_id, norm))
        if mapped == "no_match":
            tier = "manual_no_match"
        elif mapped:
            tier, target = "manual", mapped
        else:
            for rid, (names, aliases) in name_index.items():
                if rid in matched_refs:
                    continue
                if norm in names:
                    tier, target = "exact", rid
                    break
                if norm in aliases:
                    tier, target = "alias", rid
            if target and target in matched_refs:
                tier, target = None, None
        if target and target not in matched_refs:
            matched_refs[target] = p.name
            rows.append({"prediction": p.name, "status": "matched", "reference_element_id": target, "tier": tier})
        elif tier == "manual_no_match":
            rows.append({"prediction": p.name, "status": "false_positive_verified", "reference_element_id": None, "tier": tier})
        else:
            cands = sorted(
                ((rid, max((_jaccard(norm, n) for n in names | aliases), default=0)) for rid, (names, aliases) in name_index.items() if rid not in matched_refs),
                key=lambda x: -x[1],
            )
            cands = [(rid, round(s, 2)) for rid, s in cands if s >= CANDIDATE_JACCARD][:3]
            rows.append({"prediction": p.name, "status": "unresolved", "reference_element_id": None, "tier": None, "candidates": cands})

    tp = sum(r["status"] == "matched" for r in rows)
    unresolved = [r for r in rows if r["status"] == "unresolved"]
    n_pred = sum(r["status"] != "duplicate_prediction" for r in rows)
    with_cand = sum(1 for r in unresolved if r.get("candidates"))

    def prf(tp_, npred, nref):
        p = tp_ / npred if npred else 0.0
        r = tp_ / nref if nref else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}

    return {
        "references": len(refs),
        "references_verified": verified,
        "predictions": n_pred,
        "duplicates": sum(r["status"] == "duplicate_prediction" for r in rows),
        "matched": tp,
        "matched_by_tier": {t: sum(r.get("tier") == t and r["status"] == "matched" for r in rows) for t in ("exact", "alias", "manual")},
        "unresolved": len(unresolved),
        "unresolved_with_candidate": with_cand,
        "strict": prf(tp, n_pred, len(refs)),
        "optimistic_bound": prf(min(tp + with_cand, len(refs)), n_pred, len(refs)),
        "unmatched_references": [rid for rid in name_index if rid not in matched_refs],
        "rows": rows,
    }


def write_unresolved_csv(case_results: Iterable[tuple[str, str, dict]], path: Path, ref_names: dict[str, str]) -> None:
    """Export unresolved predictions for manual mapping (feeds ``load_manual_mappings``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as h:
        w = csv.writer(h)
        w.writerow(["case_id", "condition", "prediction_name", "candidate_references", "reference_element_id", "note"])
        for case_id, condition, result in case_results:
            for row in result["rows"]:
                if row["status"] == "unresolved":
                    cands = "; ".join(f"{rid} ({ref_names.get(rid, '?')}, j={s})" for rid, s in row.get("candidates", []))
                    w.writerow([case_id, condition, row["prediction"], cands, "", ""])
