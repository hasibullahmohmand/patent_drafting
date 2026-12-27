"""Pilot reference elements, pilot retrieval queries and human-annotation exports.

Why this module exists
----------------------
Preliminary evaluation needs references and queries grounded in the pilot invention cases:

* **Reference elements** compare the final patent's reference-numeral list, the specification
  text and the original Excel (Phase 1) entries of the same project. Agreements, conflicts and
  one-sided entries are flagged; everything is ``auto_generated_unverified``.
* **Pilot retrieval queries** use only information available *before* the final patent existed
  for context (disclosure-form title, research features from BBF/research report). The element
  list comes from the reference elements (a stand-in for an expert-approved element list).
* **Annotation exports** (CSV, UTF-8 with BOM for Excel) let experts verify references, add
  aliases and grade pooled retrieval candidates 0/1/2.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from domain.elements import EvidenceRef, ReferenceElement
from domain.identifiers import stable_id
from domain.normalization import normalize_element_name, normalize_reference, turkish_lower
from rag.documents.patent_reference_list import parse_reference_list
from rag.retrieval.corpus import family_key
from rag.retrieval.queries import MAX_EXPLANATION_CHARS, RetrievalQuery
from rag.retrieval.text import tokenize

PILOT_BENCHMARK = "pilot_case_elements.v1"
_TITLE_FIELD = re.compile(r"Buluş\s+Başlığı\s*:\s*([^|\n]+)", re.IGNORECASE)


def _read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as h:
        return [json.loads(line) for line in h if line.strip()]


def load_case_data(cases_dir: Path) -> dict:
    return {
        "documents": _read_jsonl(cases_dir / "case_documents.jsonl"),
        "blocks": _read_jsonl(cases_dir / "content_blocks.jsonl"),
        "features": _read_jsonl(cases_dir / "research_features.jsonl"),
    }


def build_reference_elements(case_data: dict, kb_elements: list[dict]) -> list[ReferenceElement]:
    docs_by_case: dict[str, list[dict]] = defaultdict(list)
    for d in case_data["documents"]:
        docs_by_case[d["case_id"]].append(d)
    blocks_by_doc: dict[str, list[dict]] = defaultdict(list)
    for b in case_data["blocks"]:
        blocks_by_doc[b["document_id"]].append(b)
    kb_by_family: dict[str, list[dict]] = defaultdict(list)
    for e in kb_elements:
        kb_by_family[family_key(e["parent_project_code"])].append(e)

    references: list[ReferenceElement] = []
    for case_id in sorted(docs_by_case):
        code = case_id.split(":", 1)[1]
        fam = family_key(code)
        kb = kb_by_family.get(fam, [])
        kb_docs = {e["document_id"] for e in kb}
        base_flags = ["multiple_kb_documents_in_family"] if len(kb_docs) > 1 else []
        finals = [
            d for d in docs_by_case[case_id]
            if d["role"] == "final_patent" and d["file_type"] == "pdf" and d["processed"]
        ]
        lines: list[tuple[str, dict]] = []
        body_text = ""
        if finals:
            final = sorted(finals, key=lambda d: d["archive_relative_path"])[0]
            for b in sorted(blocks_by_doc[final["document_id"]], key=lambda b: b["order"]):
                if b["administrative"]:
                    continue
                for line in b["text"].splitlines():
                    lines.append((line, b))
            body_text = turkish_lower("\n".join(line for line, _ in lines))
        entries = parse_reference_list("\n".join(line for line, _ in lines)) if lines else []

        kb_by_name: dict[str, list[dict]] = defaultdict(list)
        kb_by_ref: dict[str, list[dict]] = defaultdict(list)
        for e in kb:
            kb_by_name[e["name_normalized"]].append(e)
            kb_by_ref[e["reference"]].append(e)
        used_kb: set[str] = set()

        for entry in entries:
            norm = normalize_element_name(entry.name)
            ref = normalize_reference(entry.reference).value
            block = lines[entry.line_index][1]
            flags = list(base_flags)
            matched = kb_by_name.get(norm, [])
            status = "matched_name" if matched else "patent_only"
            if matched and not any(e["reference"] == ref for e in matched):
                flags.append("reference_number_differs_from_excel")
            if not matched and kb_by_ref.get(ref):
                matched = kb_by_ref[ref]
                status = "reference_match_name_differs"
                flags.append("ambiguous_mapping_review")
            used_kb.update(e["element_id"] for e in matched)
            mentions = body_text.count(turkish_lower(entry.name)) if body_text else None
            if mentions is not None and mentions <= 1:
                flags.append("rarely_mentioned_in_specification")
            references.append(
                ReferenceElement(
                    reference_element_id=stable_id("ref", [case_id, "patent", entry.reference, norm]),
                    case_id=case_id,
                    project_code=code,
                    patent_name=entry.name,
                    patent_reference=entry.reference,
                    excel_names=tuple(sorted({e["name"] for e in matched})),
                    excel_references=tuple(sorted({e["reference"] for e in matched})),
                    excel_element_ids=tuple(sorted(e["element_id"] for e in matched)),
                    normalized_name=norm,
                    match_status=status,
                    flags=tuple(flags),
                    specification_mentions=mentions,
                    evidence=(
                        EvidenceRef(source="final_patent", document_id=block["document_id"], block_id=block["block_id"],
                                    page_number=block.get("page_number"), quote=f"{entry.reference}. {entry.name}"),
                        *(EvidenceRef(source="excel", definition_id=e["definition_ids"][0]) for e in matched[:3]),
                    ),
                )
            )
        for e in kb:
            if e["element_id"] in used_kb:
                continue
            flags = list(base_flags)
            if not finals:
                flags.append("no_final_patent_in_archive")
            elif entries:
                flags.append("not_in_final_patent_reference_list")
            else:
                flags.append("reference_list_not_parsed")
            mentions = body_text.count(turkish_lower(e["name"])) if body_text else None
            references.append(
                ReferenceElement(
                    reference_element_id=stable_id("ref", [case_id, "excel", e["element_id"]]),
                    case_id=case_id,
                    project_code=code,
                    patent_name=None,
                    patent_reference=None,
                    excel_names=(e["name"],),
                    excel_references=(e["reference"],),
                    excel_element_ids=(e["element_id"],),
                    normalized_name=e["name_normalized"],
                    match_status="excel_only",
                    flags=tuple(flags),
                    specification_mentions=mentions,
                    evidence=tuple(EvidenceRef(source="excel", definition_id=d) for d in e["definition_ids"][:3]),
                )
            )
    return references


def write_reference_annotation_csv(references: list[ReferenceElement], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as h:
        w = csv.writer(h)
        w.writerow([
            "reference_element_id", "case_id", "patent_reference", "patent_name", "excel_references", "excel_names",
            "match_status", "flags", "specification_mentions",
            "expert_decision(accept|reject|edit)", "canonical_name", "accepted_aliases(; separated)",
            "bbf_name", "bbf_reference", "evidence_note", "annotator",
        ])
        for r in references:
            w.writerow([
                r.reference_element_id, r.case_id, r.patent_reference or "", r.patent_name or "",
                "; ".join(r.excel_references), "; ".join(r.excel_names), r.match_status, "; ".join(r.flags),
                "" if r.specification_mentions is None else r.specification_mentions, "", "", "", "", "", "", "",
            ])


def bbf_title(case_data: dict, case_id: str) -> str | None:
    """Invention title from the disclosure form's 'Buluş Başlığı' field (a non-personal field)."""
    bbf_docs = {d["document_id"] for d in case_data["documents"] if d["case_id"] == case_id and d["role"] == "invention_disclosure_form"}
    for b in case_data["blocks"]:
        if b["document_id"] in bbf_docs:
            match = _TITLE_FIELD.search(b["text"])
            if match:
                return " ".join(match.group(1).split())
    return None


def build_pilot_queries(case_data: dict, references: list[ReferenceElement], kb_definitions_by_family: dict[str, list[str]]):
    features_by_case: dict[str, list[dict]] = defaultdict(list)
    for f in case_data["features"]:
        features_by_case[f["case_id"]].append(f)
    refs_by_case: dict[str, list[ReferenceElement]] = defaultdict(list)
    for r in references:
        refs_by_case[r.case_id].append(r)

    queries = []
    for case_id, refs in sorted(refs_by_case.items()):
        if not case_id.startswith("davinci:"):
            continue  # Lift Up pilot cases have no BBF/final patent; used for extraction only
        title = bbf_title(case_data, case_id)
        feats = features_by_case.get(case_id, [])
        case_context = " ".join(f["text"] for f in feats)[:MAX_EXPLANATION_CHARS]
        fam = family_key(case_id.split(":", 1)[1])
        names = [r.patent_name or r.excel_names[0] for r in refs]
        for r, name in zip(refs, names):
            name_tokens = set(tokenize(name))
            specific = [f["text"] for f in feats if name_tokens and name_tokens <= set(tokenize(f["text"]))]
            explanation = " ".join(specific)[:MAX_EXPLANATION_CHARS] if specific else case_context
            queries.append(
                RetrievalQuery(
                    query_id=f"pilot_{stable_id('q', [r.reference_element_id])[2:]}",
                    benchmark=PILOT_BENCHMARK,
                    family_key=fam,
                    element_name=name,
                    invention_title=title,
                    technical_explanation=explanation or None,
                    related_elements=tuple(n for n in names if n != name),
                    held_out_texts=frozenset(kb_definitions_by_family.get(fam, [])),
                    metadata={
                        "case_id": case_id,
                        "reference_element_id": r.reference_element_id,
                        "explanation_scope": "element_specific_features" if specific else "case_level_features",
                        "related_elements_source": "auto_reference_list_proxy_for_approved_elements",
                    },
                )
            )
    return queries
