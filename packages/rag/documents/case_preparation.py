"""Pilot case preparation: inventory, selection, extraction, model-input export and report.

Why this module exists
----------------------
It turns extracted archive folders into structured, provenance-preserving case records:

* every file is inventoried with its role, project code and SHA-256 (also unprocessed ones);
* a small pilot is selected by explicit rules (complete DaVinci cases with disclosure form,
  research report and final patent; a few Lift Up research reports with knowledge-base
  coverage) or by an explicit ``--cases`` list;
* DOCX/PDF content is extracted, labelled (heuristically) and redacted;
* sanitized model-input files are written only for disclosure forms and research reports —
  final patents, inventor Q&A, prior-art and other files never become extraction inputs;
* a preparation report records actual counts, scanned pages, warnings and errors.

Real project identifiers are discovered from the data at run time; none are hard-coded.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from domain.cases import (
    CaseDocument,
    ContentBlock,
    ContentLabel,
    DocumentRole,
    ExtractedImage,
    LabelSource,
    PdfPageInfo,
    ResearchFeature,
)
from domain.identifiers import stable_id
from domain.normalization import turkish_lower
from rag.documents import classification as cls
from rag.documents.archives import sha256_file
from rag.documents.docx_extractor import extract_docx
from rag.documents.pdf_extractor import extract_pdf
from rag.documents.privacy import extract_person_names, redact_names
from rag.ingestion.jsonl_io import write_json, write_jsonl

MODEL_INPUT_ROLES = (DocumentRole.INVENTION_DISCLOSURE_FORM, DocumentRole.RESEARCH_REPORT)
SUPPORTED_SUFFIXES = (".docx", ".pdf")
DEFAULT_EXCLUDED_FOLDERS = ("gerek olmayanlar",)  # source folder meaning "not needed"
_LOCAL_REF = re.compile(r"\((\d{1,4}[a-z]?(?:\s*(?:,|ve|veya|-)\s*\d{1,4}[a-z]?)*)\)")
_BBF_ITEM = re.compile(r"^\s*unsur\s*\d+", re.IGNORECASE)
_SUMMARY_LIST_MARKER = "unsurlar aşağıdaki gibidir"


@dataclass
class InventoryFile:
    collection: str
    root: Path
    relative_path: str
    project_code: str | None
    role: DocumentRole
    role_rule: str
    tags: tuple[str, ...]
    excluded_folder: bool

    @property
    def path(self) -> Path:
        return self.root / self.relative_path

    @property
    def case_id(self) -> str | None:
        return f"{self.collection}:{self.project_code}" if self.project_code else None


@dataclass
class PreparationOutput:
    documents: list[CaseDocument] = field(default_factory=list)
    blocks: list[ContentBlock] = field(default_factory=list)
    images: list[ExtractedImage] = field(default_factory=list)
    pages: list[PdfPageInfo] = field(default_factory=list)
    features: list[ResearchFeature] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)
    person_names_found: int = 0


def inventory_collection(collection: str, root: Path, excluded_folders=DEFAULT_EXCLUDED_FOLDERS) -> list[InventoryFile]:
    files = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        name = path.name
        if name.lower() == "thumbs.db" or name.startswith("~$") or path.suffix.lower() == ".tmp":
            continue
        role, rule, tags = cls.classify_document(rel)
        parts = [turkish_lower(cls.repair_legacy_filename(p)) for p in PurePosixPath(rel).parts[:-1]]
        files.append(
            InventoryFile(
                collection=collection,
                root=root,
                relative_path=rel,
                project_code=cls.project_code_from_path(cls.repair_legacy_filename(rel)),
                role=role,
                role_rule=rule,
                tags=tags,
                excluded_folder=any(ex in p for p in parts for ex in excluded_folders),
            )
        )
    return files


def select_pilot_cases(
    inventory: list[InventoryFile],
    kb_project_codes: set[str],
    *,
    max_liftup: int = 4,
    explicit: list[str] | None = None,
) -> list[str]:
    by_case: dict[str, set[DocumentRole]] = defaultdict(set)
    for f in inventory:
        if f.case_id and not f.excluded_folder:
            by_case[f.case_id].add(f.role)
    if explicit:
        return [c for c in explicit if c in by_case]
    required = {DocumentRole.INVENTION_DISCLOSURE_FORM, DocumentRole.RESEARCH_REPORT, DocumentRole.FINAL_PATENT}
    davinci = sorted(c for c, roles in by_case.items() if c.startswith("davinci:") and required <= roles)
    davinci_codes = {c.split(":", 1)[1] for c in davinci}
    liftup = sorted(
        c
        for c, roles in by_case.items()
        if c.startswith("liftup:")
        and DocumentRole.RESEARCH_REPORT in roles
        and c.split(":", 1)[1] in kb_project_codes
        and c.split(":", 1)[1] not in davinci_codes
    )[:max_liftup]
    return davinci + liftup


def _features(blocks: list[ContentBlock], document: CaseDocument) -> list[ResearchFeature]:
    feats = []
    in_summary_list = False
    for b in blocks:
        if b.administrative or not b.text:
            continue
        lowered = turkish_lower(b.text)
        take = False
        if document.role is DocumentRole.RESEARCH_REPORT:
            if _SUMMARY_LIST_MARKER in lowered:
                in_summary_list = True
                continue
            if in_summary_list and b.kind != "list_item":
                in_summary_list = False
            take = b.label.rule == "report_feature_heading" or (in_summary_list and b.kind == "list_item")
        elif document.role is DocumentRole.INVENTION_DISCLOSURE_FORM:
            take = bool(_BBF_ITEM.match(b.text)) or (
                b.kind == "list_item" and b.label.rule.startswith("bbf_invention") and "farklı olan unsur" in " ".join(b.heading_path).lower()
            )
        if take:
            refs = tuple(r for group in _LOCAL_REF.findall(b.text) for r in re.split(r"\s*(?:,|ve|veya|-)\s*", group) if r)
            feats.append(
                ResearchFeature(
                    feature_id=stable_id("feat", [b.block_id]),
                    case_id=document.case_id,
                    document_id=document.document_id,
                    source_role=document.role,
                    block_id=b.block_id,
                    text=b.text,
                    local_references=refs,
                    label=cls.label(ContentLabel.CURRENT_INVENTION, "research_feature_rule", "medium"),
                )
            )
    return feats


def prepare_cases(
    inventory: list[InventoryFile],
    selected_cases: list[str],
    output_dir: Path,
    source_archives: dict[str, str],
) -> PreparationOutput:
    out = PreparationOutput()
    selected = set(selected_cases)
    for f in inventory:
        if f.case_id not in selected or f.excluded_folder:
            continue
        suffix = Path(f.relative_path).suffix.lower()
        document_id = stable_id("cdoc", [f.collection, f.relative_path])
        processed = suffix in SUPPORTED_SUFFIXES
        reasons = []
        if f.role not in MODEL_INPUT_ROLES:
            reasons.append(f"role_not_model_input:{f.role.value}")
        if "administrative" in f.tags:
            reasons.append("administrative_file")
        warnings: list[str] = [] if processed else [f"unsupported_format:{suffix or 'none'}"]
        blocks: list[ContentBlock] = []
        images: list[ExtractedImage] = []
        pages: list[PdfPageInfo] = []
        image_dir = output_dir / "images" / f.case_id.replace(":", "_") / document_id
        if processed:
            try:
                kwargs = dict(document_id=document_id, case_id=f.case_id, role=f.role, cases_root=output_dir, image_dir=image_dir)
                if suffix == ".docx":
                    res = extract_docx(f.path, **kwargs)
                    blocks, images, warnings = res.blocks, res.images, warnings + res.warnings
                else:
                    res = extract_pdf(f.path, **kwargs)
                    blocks, images, pages, warnings = res.blocks, res.images, res.pages, warnings + res.warnings
            except Exception as exc:  # noqa: BLE001 - record and continue with other files
                processed = False
                out.errors.append({"document_id": document_id, "case_id": f.case_id, "error": f"{type(exc).__name__}: {exc}"[:300]})
                warnings.append("processing_error")
        scanned = tuple(p.page_number for p in pages if p.scanned_suspect)
        if scanned:
            warnings.append(f"scanned_pages_ocr_deferred:{len(scanned)}")
            if f.role in MODEL_INPUT_ROLES and len(scanned) == len(pages):
                reasons.append("no_text_layer_ocr_deferred")
        doc = CaseDocument(
            document_id=document_id,
            case_id=f.case_id,
            collection=f.collection,
            project_code=f.project_code,
            role=f.role,
            role_rule=f.role_rule,
            tags=f.tags,
            source_archive=source_archives.get(f.collection, ""),
            archive_relative_path=f.relative_path,
            display_name=cls.repair_legacy_filename(Path(f.relative_path).name),
            file_type=suffix.lstrip("."),
            file_sha256=sha256_file(f.path),
            processed=processed,
            excluded_from_model_input=bool(reasons),
            exclusion_reasons=tuple(reasons),
            page_count=len(pages) or None,
            block_count=len(blocks),
            image_count=len(images),
            scanned_pages=scanned,
            warnings=tuple(sorted(set(warnings))),
        )
        out.documents.append(doc)
        out.blocks.extend(blocks)
        out.images.extend(images)
        out.pages.extend(pages)
    _redact_case_person_names(out)
    blocks_by_doc: dict[str, list[ContentBlock]] = defaultdict(list)
    for b in out.blocks:
        blocks_by_doc[b.document_id].append(b)
    for doc in out.documents:
        if doc.role in MODEL_INPUT_ROLES:
            out.features.extend(_features(blocks_by_doc[doc.document_id], doc))
    return out


def _redact_case_person_names(out: PreparationOutput) -> None:
    """Names found in a case's administrative blocks are redacted in all of its other blocks."""
    names_by_case: dict[str, set[str]] = defaultdict(set)
    admin_by_case: dict[str, list[str]] = defaultdict(list)
    for b in out.blocks:
        if b.administrative:
            admin_by_case[b.case_id].append(b.text)
    for case_id, texts in admin_by_case.items():
        names_by_case[case_id] = extract_person_names(texts)
    caption_updates: dict[str, str] = {}
    for idx, b in enumerate(out.blocks):
        names = names_by_case.get(b.case_id)
        if not names or b.administrative or not b.text:
            continue
        text, n = redact_names(b.text, names)
        if n:
            out.blocks[idx] = b.model_copy(update={"text": text, "redaction_count": b.redaction_count + n})
            caption_updates[b.block_id] = text
    for idx, img in enumerate(out.images):
        if img.caption_block_id in caption_updates:
            out.images[idx] = img.model_copy(update={"caption": caption_updates[img.caption_block_id]})
    out.person_names_found = sum(len(v) for v in names_by_case.values())


def model_input_payload(doc: CaseDocument, blocks: list[ContentBlock], images: list[ExtractedImage]) -> dict:
    """Sanitized extraction input: no administrative blocks, no file names, redacted text."""
    kept = [b for b in blocks if not b.administrative and b.text and b.label.rule != "report_search_metadata_section"]
    lines = []
    for b in kept:
        lines.append(f"## {b.text}" if b.kind == "heading" else b.text)
    return {
        "case_id": doc.case_id,
        "document_id": doc.document_id,
        "role": doc.role.value,
        "text": "\n".join(lines),
        "block_ids": [b.block_id for b in kept],
        "excluded_block_count": len(blocks) - len(kept),
        "images": [
            {
                "image_id": i.image_id,
                "relative_path": i.relative_path,
                "caption": i.caption,
                "label": i.label.label.value,
                "label_source": i.label.source.value,
                "label_rule": i.label.rule,
                "label_confidence": i.label.confidence,
            }
            for i in images
        ],
    }


def write_outputs(out: PreparationOutput, inventory: list[InventoryFile], selected: list[str], output_dir: Path, extra_report: dict) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "case_documents.jsonl", out.documents)
    write_jsonl(output_dir / "content_blocks.jsonl", out.blocks)
    write_jsonl(output_dir / "images.jsonl", out.images)
    write_jsonl(output_dir / "pdf_pages.jsonl", out.pages)
    write_jsonl(output_dir / "research_features.jsonl", out.features)

    inv_rows = [
        {
            "collection": f.collection,
            "case_id": f.case_id,
            "project_code": f.project_code,
            "archive_relative_path": f.relative_path,
            "display_name": cls.repair_legacy_filename(Path(f.relative_path).name),
            "role": f.role.value,
            "role_rule": f.role_rule,
            "tags": list(f.tags),
            "excluded_folder": f.excluded_folder,
            "selected_for_pilot": f.case_id in selected and not f.excluded_folder,
        }
        for f in inventory
    ]
    with (output_dir / "case_inventory.jsonl").open("w", encoding="utf-8", newline="\n") as h:
        for row in inv_rows:
            h.write(json.dumps(row, ensure_ascii=False) + "\n")

    blocks_by_doc: dict[str, list[ContentBlock]] = defaultdict(list)
    for b in out.blocks:
        blocks_by_doc[b.document_id].append(b)
    images_by_doc: dict[str, list[ExtractedImage]] = defaultdict(list)
    for i in out.images:
        images_by_doc[i.document_id].append(i)
    model_input_dir = output_dir / "model_inputs"
    exported = 0
    for doc in out.documents:
        if doc.excluded_from_model_input or not doc.processed:
            continue
        payload = model_input_payload(doc, blocks_by_doc[doc.document_id], images_by_doc[doc.document_id])
        target = model_input_dir / doc.case_id.replace(":", "_") / f"{doc.role.value}__{doc.document_id}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        write_json(target, payload)
        exported += 1

    # Human review sheet for heuristic image labels (expert label column left empty).
    with (output_dir / "image_label_annotation.csv").open("w", encoding="utf-8-sig", newline="") as h:
        w = csv.writer(h)
        w.writerow(["image_id", "case_id", "document_role", "relative_path", "caption", "heuristic_label", "heuristic_rule", "heuristic_confidence", "expert_label", "expert_note"])
        role_by_doc = {d.document_id: d.role.value for d in out.documents}
        for i in out.images:
            if role_by_doc.get(i.document_id) in {r.value for r in MODEL_INPUT_ROLES}:
                w.writerow([i.image_id, i.case_id, role_by_doc[i.document_id], i.relative_path, i.caption or "", i.label.label.value, i.label.rule, i.label.confidence, "", ""])

    report = build_preparation_report(out, inventory, selected, exported)
    report.update(extra_report)
    write_json(output_dir / "preparation_report.json", report)
    return report


def build_preparation_report(out: PreparationOutput, inventory: list[InventoryFile], selected: list[str], exported: int) -> dict:
    role_by_doc = {d.document_id: d.role.value for d in out.documents}
    per_case = {}
    for case in selected:
        docs = [d for d in out.documents if d.case_id == case]
        per_case[case] = {
            "documents": len(docs),
            "processed_documents": sum(d.processed for d in docs),
            "roles": dict(Counter(d.role.value for d in docs)),
            "text_blocks": sum(d.block_count for d in docs),
            "images": sum(d.image_count for d in docs),
            "scanned_pages": sum(len(d.scanned_pages) for d in docs),
            "model_input_documents": sum(not d.excluded_from_model_input and d.processed for d in docs),
        }
    label_counts: dict[str, Counter] = defaultdict(Counter)
    for i in out.images:
        label_counts[role_by_doc.get(i.document_id, "?")][i.label.label.value] += 1
    return {
        "report_type": "case_preparation",
        "label_source_note": "All block/image labels are heuristic (source=heuristic); none are expert-verified.",
        "inventory": {
            "files_total": len(inventory),
            "by_collection": dict(Counter(f.collection for f in inventory)),
            "by_role": dict(Counter(f.role.value for f in inventory)),
            "cases_discovered": len({f.case_id for f in inventory if f.case_id}),
            "files_without_project_code": sum(1 for f in inventory if not f.case_id),
            "files_in_excluded_folders": sum(f.excluded_folder for f in inventory),
        },
        "pilot": {
            "selected_cases": selected,
            "documents": len(out.documents),
            "processed_documents": sum(d.processed for d in out.documents),
            "unprocessed_documents_by_type": dict(Counter(d.file_type for d in out.documents if not d.processed)),
            "documents_by_role": dict(Counter(d.role.value for d in out.documents)),
            "text_blocks": len(out.blocks),
            "administrative_blocks_excluded": sum(b.administrative for b in out.blocks),
            "redactions_applied": sum(b.redaction_count for b in out.blocks),
            "person_names_collected_for_redaction": out.person_names_found,
            "images": len(out.images),
            "images_by_role_and_heuristic_label": {k: dict(v) for k, v in label_counts.items()},
            "pdf_pages": len(out.pages),
            "scanned_pages_ocr_deferred": sum(p.scanned_suspect for p in out.pages),
            "administrative_pdf_pages": sum(p.administrative for p in out.pages),
            "research_features": len(out.features),
            "model_input_files_exported": exported,
            "per_case": per_case,
        },
        "warnings": dict(Counter(w.split(":")[0] for d in out.documents for w in d.warnings)),
        "errors": out.errors,
        "expert_verified_labels": sum(1 for i in out.images if i.label.source is LabelSource.EXPERT_VERIFIED),
    }
