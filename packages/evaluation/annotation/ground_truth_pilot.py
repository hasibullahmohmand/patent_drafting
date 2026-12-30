"""Versioned ground-truth annotation pilot: audit, blinded workbook, hidden key and importer.

Nothing here creates ground truth. The builder audits what exists and prepares empty annotation
fields; only the importer turns *filled-in human judgements* into qrels and labelled entities, and
it never treats an empty cell as a judgement.

Entities stay separate, each with its own sheet and JSONL file:

* research features            (``research_features``)
* extracted elements           (``extracted_elements``; model outputs, none on real data yet)
* approved elements            (``approved_elements``; expert decisions, empty until reviewed)
* reference elements           (``reference_elements``; 142 auto-generated, unverified)
* retrieval relevance          (``retrieval_relevance``; 0 irrelevant / 1 partially reusable / 2 directly reusable)
* general technical knowledge  (``general_knowledge``; from historical patents only)
* case-specific knowledge      (``case_specific_knowledge``; from current-invention evidence only)
* reference claims/specifications (``reference_documents``; pointers only, reference-only material)

Blinding: retrieval candidates are pooled from every available run, deduplicated, shuffled with a
fixed seed and shown with an opaque ``item_id``. Methods, ranks, scores and specificity flags live
only in the hidden key (``_key/annotation_key_v1.jsonl``), which annotators must not open.
The 300-query weak-label benchmark is untouched and stays a separate diagnostic.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from domain.identifiers import stable_id
from domain.normalization import normalize_element_name

PILOT_VERSION = "ground_truth_pilot_v1"
GRADE_LABELS = {0: "irrelevant", 1: "partially reusable", 2: "directly reusable"}
NAME_RELATION_CHOICES = ("same_name_same_concept", "same_name_different_concept", "different_name_equivalent", "related_not_equivalent", "unrelated")
KNOWLEDGE_SCOPE_CHOICES = ("general_reusable", "contains_case_specific_details", "case_specific_only", "unclear")
QUERY_NO_MATCH_CHOICES = ("has_match", "no_match", "unsure")
REFERENCE_DECISIONS = ("accept", "reject", "edit")
FEATURE_DECISIONS = ("current_invention_feature", "prior_art", "general_background", "not_a_feature")
ELEMENT_TYPES = ("physical", "functional", "process_step", "software", "material", "unclear")
DEFAULT_METHODS = ("R1_exact_name", "R2_bm25|A", "R5_lexical_only|A", "R2_bm25|E", "R5_lexical_only|E")
KEY_NOTICE = "HIDDEN KEY - annotators must not open this file until annotation is finished."


@dataclass
class PilotConfig:
    retrieval_dir: Path  # Phase 2 retrieval run with benchmark/ and human/pilot_runs/
    kb_dir: Path  # data/processed (definitions.jsonl)
    cases_dir: Path  # data/processed/cases
    output_dir: Path
    n_queries: int = 24
    max_candidates: int = 12
    seed: int = 42
    methods: tuple[str, ...] = DEFAULT_METHODS
    extra_run_dirs: tuple[Path, ...] = ()  # e.g. Colab dense/hybrid pilot runs (same JSONL format)
    overwrite: bool = False
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------- loading
def _jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _method_from_file(name: str) -> str:
    stem = name.removesuffix(".jsonl")
    return stem.replace("__", "|")


def load_runs(cfg: PilotConfig) -> tuple[dict[str, dict[str, list[dict]]], set[str]]:
    """(method -> query_id -> ranking [{definition_id, score}], methods that came from extra run dirs)."""
    runs, extra = {}, set()
    dirs = [(cfg.retrieval_dir / "human" / "pilot_runs", False), *[(Path(d), True) for d in cfg.extra_run_dirs]]
    for d, is_extra in dirs:
        if not d.exists():
            if is_extra:
                raise FileNotFoundError(d)
            continue
        for f in sorted(d.glob("*.jsonl")):
            method = _method_from_file(f.name)
            if method in runs:
                raise ValueError(f"duplicate run for method {method} in {d}")
            runs[method] = {r["query_id"]: r["ranking"] for r in _jsonl(f)}
            if is_extra:
                extra.add(method)
    return runs, extra


def load_inputs(cfg: PilotConfig) -> dict:
    queries = _jsonl(cfg.retrieval_dir / "benchmark" / "queries.jsonl")
    refs = _jsonl(cfg.retrieval_dir / "benchmark" / "reference_elements.jsonl")
    defs = {d["definition_id"]: d for d in _jsonl(cfg.kb_dir / "definitions.jsonl")}
    docs = _jsonl(cfg.cases_dir / "case_documents.jsonl")
    features = _jsonl(cfg.cases_dir / "research_features.jsonl") if (cfg.cases_dir / "research_features.jsonl").exists() else []
    candidates_csv = cfg.retrieval_dir / "human" / "retrieval_relevance_annotation.csv"
    candidate_rows = list(csv.DictReader(candidates_csv.open(encoding="utf-8-sig"))) if candidates_csv.exists() else []
    return {"queries": queries, "pilot": [q for q in queries if q["benchmark"].startswith("pilot")],
            "weak": [q for q in queries if not q["benchmark"].startswith("pilot")], "refs": refs, "defs": defs, "docs": docs,
            "features": features, "candidate_rows": candidate_rows, "candidates_csv": candidates_csv,
            **dict(zip(("runs", "extra_methods"), load_runs(cfg)))}


# ---------------------------------------------------------------------------- audit
def audit(cfg: PilotConfig, data: dict) -> dict:
    pilot, refs, runs = data["pilot"], data["refs"], data["runs"]
    ref_by_id = {r["reference_element_id"]: r for r in refs}
    r1 = runs.get("R1_exact_name", {})
    rows = data["candidate_rows"]
    method_col = "retrieved_by(method:rank)"
    model_input_cases = sorted(p.name for p in (cfg.cases_dir / "model_inputs").glob("*") if p.is_dir()) if (cfg.cases_dir / "model_inputs").exists() else []
    dense_like = sorted(m for m in runs if m.startswith(("R3", "R4")) or "dense" in m or "hybrid" in m or m.startswith("R5_full"))
    return {
        "pilot_version": PILOT_VERSION,
        "pilot_queries": {
            "count": len(pilot), "cases": len({q["metadata"]["case_id"] for q in pilot}),
            "per_case": dict(Counter(q["metadata"]["case_id"] for q in pilot)),
            "explanation_scope": dict(Counter(q["metadata"].get("explanation_scope") for q in pilot)),
            "related_elements_source": dict(Counter(q["metadata"].get("related_elements_source") for q in pilot)),
            "reference_match_status": dict(Counter(ref_by_id.get(q["metadata"].get("reference_element_id"), {}).get("match_status") for q in pilot)),
            "with_cross_family_exact_name_hit": sum(1 for q in pilot if r1.get(q["query_id"])),
            "without_exact_name_hit": sum(1 for q in pilot if not r1.get(q["query_id"])),
            "note": "Query elements are a proxy built from the auto-generated reference list, not expert-approved elements.",
        },
        "candidate_records": {
            "file": str(data["candidates_csv"]), "rows": len(rows), "queries": len({r["query_id"] for r in rows}),
            "relevance_filled": sum(1 for r in rows if (r.get("relevance(0|1|2)") or "").strip()),
            "methods_per_row": dict(Counter(len((r.get(method_col) or "").split(";")) for r in rows)),
            "potentially_reusable_general": dict(Counter(r.get("potentially_reusable_general") for r in rows)),
            "note": "Kept unchanged. Not blinded (method:rank is visible), so the pilot workbook re-pools candidates blindly.",
        },
        "reference_elements": {
            "count": len(refs), "cases": len({r["case_id"] for r in refs}),
            "match_status": dict(Counter(r["match_status"] for r in refs)),
            "verification_status": dict(Counter(r["verification_status"] for r in refs)),
            "flags": dict(Counter(f for r in refs for f in r["flags"])),
            "evidence_sources": dict(Counter(e["source"] for r in refs for e in r["evidence"])),
            "used_by_pilot_queries": len({q["metadata"].get("reference_element_id") for q in pilot}),
            "note": "All auto-generated and unverified: they need expert accept/reject/edit before use as ground truth.",
        },
        "weak_benchmark": {"queries": len(data["weak"]), "benchmark_ids": sorted({q["benchmark"] for q in data["weak"]}),
                           "status": "preserved unchanged as a separate diagnostic (cross-family exact-name weak labels)"},
        "document_evidence": {
            "documents_by_role": dict(Counter(d["role"] for d in data["docs"])),
            "documents_excluded_from_model_input": sum(1 for d in data["docs"] if d.get("excluded_from_model_input")),
            "model_input_cases": len(model_input_cases),
            "research_features": len(data["features"]), "research_feature_cases": len({f["case_id"] for f in data["features"]}),
            "final_patents_reference_only": sum(1 for d in data["docs"] if d["role"] == "final_patent"),
        },
        "retrieval_runs_available": {m: len(v) for m, v in sorted(runs.items())},
        "dense_hybrid_runs_for_pilot": dense_like or "not_available: the Colab bge-m3 run used pilot_queries=0 and the corpus "
                                                    "embedding cache was not retained; re-run notebook 01 with USE_PILOT_QUERIES and merge as v1.1",
    }


def audit_markdown(a: dict) -> str:
    lines = [f"# Ground-truth pilot audit ({a['pilot_version']})", "", "Counts only; no dataset content.", ""]
    for section, values in a.items():
        if not isinstance(values, dict):
            lines += [f"- **{section}**: {values}"]
            continue
        lines += [f"## {section}", ""]
        for k, v in values.items():
            lines.append(f"- {k}: {v}")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------- sampling and pooling
def sample_queries(data: dict, n: int, seed: int) -> list[dict]:
    """Stratify by (case, exact-name hit) and draw round-robin so every case and both profiles appear."""
    r1 = data["runs"].get("R1_exact_name", {})
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for q in sorted(data["pilot"], key=lambda q: q["query_id"]):
        strata[(q["metadata"]["case_id"], bool(r1.get(q["query_id"])))].append(q)
    rng = random.Random(seed)
    for key in sorted(strata):
        rng.shuffle(strata[key])
    order = sorted(strata, key=lambda k: (not k[1], k[0]))  # alternate profiles via round-robin below
    picked: list[dict] = []
    while len(picked) < n and any(strata[k] for k in order):
        for key in order:
            if strata[key] and len(picked) < n:
                picked.append(strata[key].pop())
    return picked


def pool_candidates(query_id: str, runs: dict, methods: list[str], max_candidates: int) -> tuple[list[str], dict]:
    """Rank-interleaved union of all methods; returns (definition ids, id -> {method: rank, score})."""
    hits: dict[str, dict] = defaultdict(dict)
    for m in methods:
        for rank, r in enumerate(runs.get(m, {}).get(query_id, []) or [], start=1):
            hits[r["definition_id"]][m] = {"rank": rank, "score": r.get("score")}
    pooled: list[str] = []
    depth = max((len(runs.get(m, {}).get(query_id, []) or []) for m in methods), default=0)
    for rank in range(1, depth + 1):
        for m in methods:
            ranking = runs.get(m, {}).get(query_id, []) or []
            if rank <= len(ranking) and ranking[rank - 1]["definition_id"] not in pooled and len(pooled) < max_candidates:
                pooled.append(ranking[rank - 1]["definition_id"])
    return pooled, {d: hits[d] for d in pooled}


def _name_relation_hint(query_name: str, cand_name: str) -> str:
    a, b = normalize_element_name(query_name), normalize_element_name(cand_name or "")
    if a == b:
        return "exact_same_name"
    if set(a.split()) & set(b.split()):
        return "partial_name_overlap"
    return "different_name"


# ---------------------------------------------------------------------------- build
def build_pilot(cfg: PilotConfig) -> dict:
    out = Path(cfg.output_dir)
    if (out / f"pilot_manifest_v1.json").exists() and not cfg.overwrite:
        raise FileExistsError(f"{out} already holds a pilot; bump the version or pass overwrite")
    data = load_inputs(cfg)
    methods = [m for m in cfg.methods if m in data["runs"]] + sorted(data["extra_methods"] - set(cfg.methods))
    missing = [m for m in cfg.methods if m not in data["runs"]]
    a = audit(cfg, data)
    (out / "_key").mkdir(parents=True, exist_ok=True)
    (out / "entities").mkdir(parents=True, exist_ok=True)

    ref_by_id = {r["reference_element_id"]: r for r in data["refs"]}
    sampled = sample_queries(data, cfg.n_queries, cfg.seed)
    rng = random.Random(cfg.seed + 1)
    query_rows, items, key_rows = [], [], []
    for q in sampled:
        ref = ref_by_id.get(q["metadata"].get("reference_element_id"), {})
        pooled, provenance = pool_candidates(q["query_id"], data["runs"], methods, cfg.max_candidates)
        profile = "same_name_available" if data["runs"].get("R1_exact_name", {}).get(q["query_id"]) else "no_exact_name_hit"
        query_rows.append({"query_id": q["query_id"], "case_id": q["metadata"]["case_id"], "element_name": q["element_name"],
                           "invention_title": q.get("invention_title"), "reference_element_id": ref.get("reference_element_id"),
                           "element_context": (q.get("technical_explanation") or "")[:1500], "candidates_to_grade": len(pooled),
                           "query_no_match(has_match|no_match|unsure)": "", "best_item_id": "", "annotator": "", "note": ""})
        order = list(pooled)
        rng.shuffle(order)
        for pos, did in enumerate(order, start=1):
            d = data["defs"].get(did, {})
            item_id = stable_id("gti", [PILOT_VERSION, q["query_id"], did])
            items.append({"item_id": item_id, "query_id": q["query_id"], "position": pos, "element_name": q["element_name"],
                          "candidate_element_name": d.get("element_name_normalized"), "candidate_definition_text": d.get("definition_text"),
                          "candidate_patent_title": d.get("patent_title"),
                          "relevance(0|1|2)": "", "name_relation": "", "knowledge_scope": "", "annotator": "", "note": ""})
            key_rows.append({"item_id": item_id, "query_id": q["query_id"], "definition_id": did, "case_id": q["metadata"]["case_id"],
                             "query_profile": profile, "methods": provenance[did],
                             "name_relation_hint": _name_relation_hint(q["element_name"], d.get("element_name_normalized")),
                             "candidate_family": d.get("parent_project_code"), "quality_flags": d.get("quality_flags", [])})
    key_meta = {"notice": KEY_NOTICE, "pilot_version": PILOT_VERSION, "methods_pooled": methods, "max_candidates": cfg.max_candidates, "seed": cfg.seed}
    _write_jsonl(out / "_key" / "annotation_key_v1.jsonl", [key_meta, *key_rows])

    ref_rows, evidence_rows = _reference_rows(data["refs"])
    feature_rows = [{"feature_id": f["feature_id"], "case_id": f["case_id"], "source_role": f["source_role"], "text": f["text"][:2000],
                     "auto_label": f.get("label", {}).get("label"), "auto_label_rule": f.get("label", {}).get("rule"),
                     "decision(current_invention_feature|prior_art|general_background|not_a_feature)": "",
                     "maps_to_reference_element_ids(; separated)": "", "annotator": "", "note": ""} for f in data["features"]]
    sampled_cases = sorted({q["metadata"]["case_id"] for q in sampled})
    feature_rows = [r for r in feature_rows if r["case_id"] in sampled_cases]
    general_rows = [{"query_id": r["query_id"], "element_name": r["element_name"], "general_definition_gold": "", "source_item_ids(; separated)": "",
                     "no_general_definition_possible(yes|no)": "", "annotator": "", "note": ""} for r in query_rows]
    specific_rows = [{"query_id": r["query_id"], "case_id": r["case_id"], "element_name": r["element_name"], "case_specific_description_gold": "",
                      "evidence_quote_from_current_invention": "", "evidence_document_role(invention_disclosure_form|research_report)": "",
                      "annotator": "", "note": ""} for r in query_rows]
    ref_docs = [{"document_id": d["document_id"], "case_id": d["case_id"], "role": d["role"], "block_count": d.get("block_count"),
                 "usage": "reference_only_never_model_input"} for d in data["docs"] if d["role"] == "final_patent" and d["case_id"] in sampled_cases]
    extracted_schema = [{"extracted_element_id": "", "case_id": "", "run_id": "", "model_id": "", "prompt_version": "", "name": "", "evidence_quote": "",
                         "status": "no model extraction has been run on real data yet; filled from future local runs"}]
    approved_schema = [{"approved_element_id": "", "case_id": "", "name": "", "derived_from_extracted_or_reference_id": "", "element_type": "",
                        "approved_by": "", "approved_on": "", "note": "empty until expert review; never auto-filled"}]

    for name, rows in (("queries_v1", query_rows), ("retrieval_items_v1", items), ("reference_elements_v1", ref_rows),
                       ("reference_evidence_v1", evidence_rows), ("research_features_v1", feature_rows), ("general_knowledge_v1", general_rows),
                       ("case_specific_knowledge_v1", specific_rows), ("reference_documents_v1", ref_docs)):
        _write_jsonl(out / "entities" / f"{name}.jsonl", rows)

    workbook = out / f"{PILOT_VERSION}.xlsx"
    _write_workbook(workbook, cfg, a, query_rows, items, general_rows, specific_rows, ref_rows, evidence_rows, feature_rows, ref_docs,
                    extracted_schema, approved_schema)
    (out / "audit_report_v1.json").write_text(json.dumps(a, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "audit_report_v1.md").write_text(audit_markdown(a), encoding="utf-8")
    manifest = {
        "pilot_version": PILOT_VERSION, "created": datetime.now().isoformat(timespec="seconds"), "seed": cfg.seed,
        "n_queries_sampled": len(query_rows), "n_items": len(items), "max_candidates": cfg.max_candidates,
        "methods_pooled": methods, "methods_requested_but_missing": missing,
        "profiles": dict(Counter(k["query_profile"] for k in key_rows if k)),
        "per_case_queries": dict(Counter(r["case_id"] for r in query_rows)),
        "name_relation_hints": dict(Counter(k["name_relation_hint"] for k in key_rows)),
        "grade_scale": GRADE_LABELS, "ground_truth_status": "empty: no human judgements collected yet",
        "inputs_sha256": {p.name: _sha256(p) for p in (cfg.retrieval_dir / "benchmark" / "queries.jsonl",
                                                        cfg.retrieval_dir / "benchmark" / "reference_elements.jsonl", cfg.kb_dir / "definitions.jsonl")},
        "key_sha256": _sha256(out / "_key" / "annotation_key_v1.jsonl"),
        "outputs": {"workbook": str(workbook), "key": str(out / "_key" / "annotation_key_v1.jsonl"), "entities": str(out / "entities")},
        "weak_benchmark": "unchanged, separate diagnostic",
    }
    (out / "pilot_manifest_v1.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _reference_rows(refs: list[dict]) -> tuple[list[dict], list[dict]]:
    ref_rows, ev_rows = [], []
    for r in sorted(refs, key=lambda r: (r["case_id"], _ref_sort(r.get("patent_reference")), r["reference_element_id"])):
        ref_rows.append({"reference_element_id": r["reference_element_id"], "case_id": r["case_id"], "patent_reference": r.get("patent_reference"),
                         "patent_name": r.get("patent_name"), "excel_references": "; ".join(map(str, r.get("excel_references") or [])),
                         "excel_names": "; ".join(r.get("excel_names") or []), "match_status": r["match_status"], "flags": "; ".join(r["flags"]),
                         "specification_mentions": r.get("specification_mentions"), "verification_status": r["verification_status"],
                         "expert_decision(accept|reject|edit)": "", "canonical_name": "", "accepted_aliases(; separated)": "", "element_type": "",
                         "bbf_name": "", "bbf_reference": "", "annotator": "", "note": ""})
        for i, e in enumerate(r["evidence"], start=1):
            ev_rows.append({"reference_element_id": r["reference_element_id"], "evidence_no": i, "source": e.get("source"),
                            "document_id": e.get("document_id"), "page_number": e.get("page_number"), "definition_id": e.get("definition_id"),
                            "quote": (e.get("quote") or "")[:1500],
                            "usage": "reference_only_never_model_input" if e.get("source") == "final_patent" else "historical_definition_record"})
    return ref_rows, ev_rows


def _ref_sort(v) -> tuple:
    s = str(v or "")
    return (0, int(s)) if s.isdigit() else (1, s)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _write_workbook(path, cfg, a, query_rows, items, general_rows, specific_rows, ref_rows, evidence_rows, feature_rows, ref_docs,
                    extracted_schema, approved_schema) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    readme = [
        f"{PILOT_VERSION} - human annotation pilot (local, confidential; do not share outside the project)",
        "",
        "Purpose: collect expert judgements. Nothing in this workbook is ground truth until a qualified annotator fills it in.",
        "Retrieval grades: 0 = irrelevant, 1 = partially reusable, 2 = directly reusable (as general technical knowledge for the element).",
        "Candidates are pooled from several retrieval methods and shuffled. Method, rank and score are hidden on purpose; do not try to infer them.",
        "Same-name candidates may describe a different concept (hard negatives); different-name candidates may be equivalent (synonyms).",
        "Use name_relation to record which case applies. Mark query_no_match = no_match if no candidate is reusable.",
        "General knowledge (general_knowledge) must come only from historical patents; case-specific knowledge only from the current invention's",
        "disclosure form or research report. Final patents (claims/specification) are reference-only and must never be pasted into model inputs.",
        "Leave a cell empty when you have not judged it. Empty is NOT the same as 0.",
        "Do not add personal or administrative information (names, e-mails, phone numbers) anywhere in this workbook.",
        "",
        f"Sampled queries: {len(query_rows)} of {a['pilot_queries']['count']} pilot queries; candidate items: {len(items)}; seed {cfg.seed}.",
        "The 300-query weak-label benchmark is a separate diagnostic and is not part of this pilot.",
        "Sheets: queries, retrieval_relevance, general_knowledge, case_specific_knowledge, reference_elements, reference_evidence,",
        "research_features, extracted_elements, approved_elements, reference_documents, legend.",
    ]
    for line in readme:
        ws.append([line])
    ws.column_dimensions["A"].width = 150
    legend = wb.create_sheet("legend")
    legend.append(["field", "value", "meaning"])
    for g, label in GRADE_LABELS.items():
        legend.append(["relevance(0|1|2)", g, label])
    for v in NAME_RELATION_CHOICES:
        legend.append(["name_relation", v, ""])
    for v in KNOWLEDGE_SCOPE_CHOICES:
        legend.append(["knowledge_scope", v, ""])
    for v in REFERENCE_DECISIONS:
        legend.append(["expert_decision", v, ""])
    for v in FEATURE_DECISIONS:
        legend.append(["research feature decision", v, ""])
    for v in ELEMENT_TYPES:
        legend.append(["element_type", v, ""])

    header_fill, input_fill = PatternFill("solid", fgColor="DDE7F3"), PatternFill("solid", fgColor="FFF7D6")
    validations = {
        "relevance(0|1|2)": '"0,1,2"', "name_relation": '"' + ",".join(NAME_RELATION_CHOICES) + '"',
        "knowledge_scope": '"' + ",".join(KNOWLEDGE_SCOPE_CHOICES) + '"',
        "query_no_match(has_match|no_match|unsure)": '"' + ",".join(QUERY_NO_MATCH_CHOICES) + '"',
        "expert_decision(accept|reject|edit)": '"' + ",".join(REFERENCE_DECISIONS) + '"',
        "element_type": '"' + ",".join(ELEMENT_TYPES) + '"',
        "decision(current_invention_feature|prior_art|general_background|not_a_feature)": '"' + ",".join(FEATURE_DECISIONS) + '"',
        "no_general_definition_possible(yes|no)": '"yes,no"',
        "evidence_document_role(invention_disclosure_form|research_report)": '"invention_disclosure_form,research_report"',
    }
    input_cols = set(validations) | {"best_item_id", "annotator", "note", "canonical_name", "accepted_aliases(; separated)", "bbf_name", "bbf_reference",
                                     "general_definition_gold", "source_item_ids(; separated)", "case_specific_description_gold",
                                     "evidence_quote_from_current_invention", "maps_to_reference_element_ids(; separated)"}

    def sheet(name, rows):
        s = wb.create_sheet(name)
        cols = list(rows[0].keys()) if rows else ["(empty)"]
        s.append(cols)
        for c in s[1]:
            c.font, c.fill = Font(bold=True), header_fill
        for r in rows:
            s.append([r.get(c) for c in cols])
        s.freeze_panes = "B2"
        n = max(2, len(rows) + 1)
        for i, c in enumerate(cols, start=1):
            letter = s.cell(row=1, column=i).column_letter
            long = c in ("candidate_definition_text", "element_context", "quote", "text", "general_definition_gold", "case_specific_description_gold")
            s.column_dimensions[letter].width = 70 if long else min(40, max(12, len(c) + 2))
            if c in validations:
                dv = DataValidation(type="list", formula1=validations[c], allow_blank=True, showErrorMessage=True)
                s.add_data_validation(dv)
                dv.add(f"{letter}2:{letter}{n}")
            if c in input_cols:
                for row in range(2, n + 1):
                    s.cell(row=row, column=i).fill = input_fill
        for row in s.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=isinstance(cell.value, str) and len(cell.value) > 50, vertical="top")
        return s

    sheet("queries", query_rows)
    sheet("retrieval_relevance", items)
    sheet("general_knowledge", general_rows)
    sheet("case_specific_knowledge", specific_rows)
    sheet("reference_elements", ref_rows)
    sheet("reference_evidence", evidence_rows)
    sheet("research_features", feature_rows)
    sheet("extracted_elements", extracted_schema)
    sheet("approved_elements", approved_schema)
    sheet("reference_documents", ref_docs)
    wb.save(path)


# ---------------------------------------------------------------------------- import
class AnnotationError(ValueError):
    pass


def import_annotations(workbook: Path, key_path: Path, output_dir: Path) -> dict:
    """Read filled judgements; write human qrels and per-method metrics. Empty cells are never judgements."""
    from openpyxl import load_workbook

    from evaluation.retrieval_metrics import evaluate_run

    wb = load_workbook(workbook, read_only=True, data_only=True)

    def rows(name):
        it = wb[name].iter_rows(values_only=True)
        header = next(it)
        return [dict(zip(header, r)) for r in it if any(v not in (None, "") for v in r)]

    key_lines = _jsonl(key_path)
    meta, key = key_lines[0], {k["item_id"]: k for k in key_lines[1:]}
    if meta.get("pilot_version") != PILOT_VERSION:
        raise AnnotationError("key and importer versions differ")
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    problems, judged, by_annotator = [], 0, Counter()
    for r in rows("retrieval_relevance"):
        grade = r.get("relevance(0|1|2)")
        if grade in (None, ""):
            continue
        try:
            g = int(grade)
        except (TypeError, ValueError):
            problems.append({"item_id": r.get("item_id"), "problem": f"invalid grade {grade!r}"})
            continue
        if g not in GRADE_LABELS or r.get("item_id") not in key:
            problems.append({"item_id": r.get("item_id"), "problem": "grade out of range or unknown item"})
            continue
        if not r.get("annotator"):
            problems.append({"item_id": r.get("item_id"), "problem": "missing annotator"})
            continue
        k = key[r["item_id"]]
        qrels[k["query_id"]][k["definition_id"]] = g
        judged += 1
        by_annotator[r["annotator"]] += 1
    queries = {r["query_id"]: r for r in rows("queries")}
    no_match = {q: r.get("query_no_match(has_match|no_match|unsure)") for q, r in queries.items() if r.get("query_no_match(has_match|no_match|unsure)")}
    runs: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for k in key.values():
        for m, info in k["methods"].items():
            runs[m].setdefault(k["query_id"], []).append((info["rank"], k["definition_id"]))
    # condensed lists: only judged items are kept, so unjudged candidates are excluded rather than assumed irrelevant
    run_lists = {m: {q: [d for _, d in sorted(v) if d in qrels.get(q, {})] for q, v in per_q.items()} for m, per_q in runs.items()}
    metrics = {m: evaluate_run(r, qrels)["summary"] for m, r in run_lists.items()} if qrels else {}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = {"pilot_version": PILOT_VERSION, "judged_items": judged, "judged_queries": len(qrels), "annotators": dict(by_annotator),
              "query_no_match": no_match, "problems": problems, "metrics_by_method_on_pool": metrics,
              "note": "Condensed-list metrics on the judged pool only (pool depth = max_candidates); unjudged items are excluded, not assumed 0. "
                      "Pool-based recall is relative to the pooled candidates, not to the whole corpus."}
    (out / "human_qrels_v1.json").write_text(json.dumps(qrels, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "import_report_v1.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
