"""Document intake service for Mode A (New Invention) and Mode B (Completed Cases)."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from io import BytesIO
from pathlib import Path
import re
from typing import Any, Sequence
import zipfile

from PIL import Image

from apps.developer_workbench.services.anti_leakage import classify_case_files
from packages.domain.unsur import ImageMimeType, SourceDocument, SourceImage
from packages.evaluation.unsur_cases import (
    ExpertReference,
    assert_allowed_model_input_path,
    extract_bbf_text,
    extract_docx_paragraphs,
    extract_search_report_text,
    load_expert_reference,
    load_patent_evaluation_case,
)

SUPPORTED_TEXT_DOC_EXTS = frozenset({".docx", ".pdf", ".txt", ".md"})
SUPPORTED_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})
UNSUPPORTED_FORMAT_NOTES: dict[str, str] = {
    ".doc": "Legacy binary .doc is not supported. Convert to .docx or .txt.",
    ".pptx": "PowerPoint .pptx text/diagram parsing is not implemented yet.",
    ".cdr": "CorelDRAW .cdr vector files cannot be parsed locally. Export PNG/JPEG instead.",
    ".xlsx": "Excel files are used for corpus/ground-truth ingestion, not free-form BBF intake.",
    ".emf": "EMF vector graphics are not supported as multimodal LLM image inputs.",
    ".wmf": "WMF vector graphics are not supported as multimodal LLM image inputs.",
}


@dataclass
class IntakeBundle:
    """Unified output of Mode A or Mode B Document Intake."""

    mode: str  # "new_invention" | "completed_case"
    case_id: str
    title: str | None
    source_documents: list[SourceDocument]
    origin_tag: str  # "user_input" | "completed_case_pre_drafting"
    metadata: dict[str, Any] = field(default_factory=dict)
    document_hashes: dict[str, str] = field(default_factory=dict)
    image_hashes: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    unsupported_files: list[dict[str, str]] = field(default_factory=list)
    expert_reference: ExpertReference | None = None
    evaluation_only_files: list[dict[str, Any]] = field(default_factory=list)
    search_report_files: list[dict[str, Any]] = field(default_factory=list)
    image_inventory: list[dict[str, Any]] = field(default_factory=list)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _mime_from_ext(ext: str) -> ImageMimeType:
    if ext in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if ext == ".webp":
        return "image/webp"
    if ext == ".gif":
        return "image/gif"
    return "image/png"


def _save_image_bytes(
    raw_bytes: bytes,
    *,
    out_path: Path,
    image_id: str,
    document_id: str,
    source_location: str,
    mime_type: ImageMimeType,
    figure_label: str | None = None,
) -> tuple[SourceImage, str]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw_bytes)
    width: int | None = None
    height: int | None = None
    try:
        with Image.open(BytesIO(raw_bytes)) as im:
            width, height = im.size
    except Exception:
        pass
    digest = _sha256_bytes(raw_bytes)
    img = SourceImage(
        image_id=image_id,
        document_id=document_id,
        source_location=source_location,
        figure_label=figure_label,
        mime_type=mime_type,
        local_path=str(out_path).replace("\\", "/"),
        width=width,
        height=height,
    )
    return img, digest


def _extract_docx_media_images(
    docx_path: Path,
    *,
    document_id: str,
    out_dir: Path,
    seen_hashes: set[str],
    start_index: int = 1,
) -> tuple[list[SourceImage], dict[str, str]]:
    images: list[SourceImage] = []
    hashes: dict[str, str] = {}
    idx = start_index
    with zipfile.ZipFile(docx_path) as zf:
        media_names = sorted(
            n for n in zf.namelist()
            if n.startswith("word/media/") and Path(n).suffix.lower() in SUPPORTED_IMAGE_EXTS
        )
        for member in media_names:
            raw = zf.read(member)
            digest = _sha256_bytes(raw)
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            ext = Path(member).suffix.lower()
            img_id = f"{document_id}-IMG-{idx:02d}"
            out_path = out_dir / f"{img_id}{ext}"
            src_img, _ = _save_image_bytes(
                raw,
                out_path=out_path,
                image_id=img_id,
                document_id=document_id,
                source_location=f"{docx_path.name} / {member}",
                mime_type=_mime_from_ext(ext),
            )
            images.append(src_img)
            hashes[img_id] = digest
            idx += 1
    return images, hashes


def _extract_pdf_text_and_images(
    pdf_path: Path,
    *,
    document_id: str,
    out_dir: Path,
    seen_hashes: set[str],
    extract_images: bool = True,
) -> tuple[str, list[SourceImage], dict[str, str], list[str]]:
    warnings: list[str] = []
    pages_text: list[str] = []
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        for pno, page in enumerate(reader.pages, start=1):
            txt = (page.extract_text() or "").strip()
            if txt:
                pages_text.append(f"[Sayfa {pno}]\n{txt}")
    except Exception as exc:
        warnings.append(f"PDF text extraction error on {pdf_path.name}: {type(exc).__name__}: {exc}")

    full_text = "\n\n".join(pages_text).strip()
    if len(full_text) < 40:
        warnings.append(
            f"Scanned or image-only PDF detected ({pdf_path.name}): OCR is not implemented yet. "
            "Upload a verbatim .txt transcript or attach extracted technical images."
        )

    images: list[SourceImage] = []
    hashes: dict[str, str] = {}
    if extract_images:
        raw_pdf = pdf_path.read_bytes()
        streams = re.findall(
            rb"stream\r?\n(\xff\xd8\xff.*?\xff\xd9)\r?\nendstream",
            raw_pdf,
            flags=re.DOTALL,
        )
        for idx, raw_jpg in enumerate(streams, start=1):
            digest = _sha256_bytes(raw_jpg)
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            img_id = f"{document_id}-IMG-{idx:02d}"
            out_path = out_dir / f"{img_id}.jpg"
            src_img, _ = _save_image_bytes(
                raw_jpg,
                out_path=out_path,
                image_id=img_id,
                document_id=document_id,
                source_location=f"{pdf_path.name} / JPEG stream #{idx}",
                mime_type="image/jpeg",
            )
            images.append(src_img)
            hashes[img_id] = digest

    return full_text, images, hashes, warnings


def process_uploaded_invention_files(
    *,
    session_id: str,
    title: str | None,
    files: Sequence[tuple[str, bytes, str]],
    metadata: dict[str, Any] | None = None,
    uploads_root: Path | str = Path("evaluations/developer_workbench/uploads"),
    include_embedded_images: bool = True,
    doc_id_prefix: str = "NEW",
) -> IntakeBundle:
    """Process uploaded Mode A files locally without transmitting confidential content.

    ``files`` items are ``(filename, raw_bytes, document_type)`` where
    ``document_type`` is one of ``bbf``, ``search_report``, ``inventor_notes``,
    ``supporting_doc``, or ``technical_image``.
    """
    session_dir = Path(uploads_root) / session_id
    img_dir = session_dir / "images"
    session_dir.mkdir(parents=True, exist_ok=True)

    docs: list[SourceDocument] = []
    doc_hashes: dict[str, str] = {}
    img_hashes: dict[str, str] = {}
    seen_img_hashes: set[str] = set()
    standalone_images: list[tuple[SourceImage, str]] = []
    warnings: list[str] = []
    unsupported: list[dict[str, str]] = []

    doc_counter = 0
    for filename, raw_bytes, doc_type in files:
        safe_name = Path(filename).name
        ext = Path(safe_name).suffix.lower()
        target_path = session_dir / safe_name
        target_path.write_bytes(raw_bytes)

        if ext in UNSUPPORTED_FORMAT_NOTES:
            unsupported.append(
                {"file_name": safe_name, "extension": ext, "reason": UNSUPPORTED_FORMAT_NOTES[ext]}
            )
            continue

        if ext in SUPPORTED_IMAGE_EXTS or doc_type == "technical_image":
            if ext not in SUPPORTED_IMAGE_EXTS:
                unsupported.append(
                    {"file_name": safe_name, "extension": ext, "reason": f"Unsupported image format: {ext}"}
                )
                continue
            digest = _sha256_bytes(raw_bytes)
            if digest in seen_img_hashes:
                warnings.append(f"Duplicate image skipped: {safe_name}")
                continue
            seen_img_hashes.add(digest)
            img_prefix = "UPLOAD" if doc_id_prefix == "NEW" else doc_id_prefix
            img_id = f"{img_prefix}-IMG-{len(standalone_images) + 1:02d}"
            out_path = img_dir / f"{img_id}{ext}"
            s_img, _ = _save_image_bytes(
                raw_bytes,
                out_path=out_path,
                image_id=img_id,
                document_id="ATTACHED-IMAGES",
                source_location=f"Uploaded image: {safe_name}",
                mime_type=_mime_from_ext(ext),
                figure_label=Path(safe_name).stem,
            )
            standalone_images.append((s_img, digest))
            continue

        if ext not in SUPPORTED_TEXT_DOC_EXTS:
            unsupported.append(
                {
                    "file_name": safe_name,
                    "extension": ext,
                    "reason": f"Unsupported document format {ext!r}. Supported: .docx, .pdf, .txt, .md, PNG/JPEG/WEBP/GIF.",
                }
            )
            continue

        doc_counter += 1
        doc_id = f"{doc_id_prefix}-{doc_type.upper()}-{doc_counter:02d}"
        attached_imgs: list[SourceImage] = []
        text = ""

        if ext == ".docx":
            try:
                if doc_type == "bbf":
                    text = extract_bbf_text(target_path)
                elif doc_type == "search_report":
                    text = extract_search_report_text(target_path)
                else:
                    text = "\n\n".join(extract_docx_paragraphs(target_path))
            except ValueError as guard_err:
                # For user-uploaded new inventions, fall back to raw paragraph extraction with warning.
                warnings.append(f"{safe_name}: {guard_err}")
                text = "\n\n".join(extract_docx_paragraphs(target_path))
            if include_embedded_images:
                d_imgs, d_hashes = _extract_docx_media_images(
                    target_path,
                    document_id=doc_id,
                    out_dir=img_dir,
                    seen_hashes=seen_img_hashes,
                )
                attached_imgs.extend(d_imgs)
                img_hashes.update(d_hashes)
        elif ext == ".pdf":
            text, p_imgs, p_hashes, p_warns = _extract_pdf_text_and_images(
                target_path,
                document_id=doc_id,
                out_dir=img_dir,
                seen_hashes=seen_img_hashes,
                extract_images=include_embedded_images,
            )
            attached_imgs.extend(p_imgs)
            img_hashes.update(p_hashes)
            warnings.extend(p_warns)
            if not text:
                text = f"[No extractable text found in {safe_name}; scanned PDF requires transcript or OCR.]"
        else:
            text = raw_bytes.decode("utf-8", errors="replace").strip()

        if not text:
            warnings.append(f"{safe_name} yielded empty text and was skipped.")
            continue

        docs.append(
            SourceDocument(
                document_id=doc_id,
                document_type=doc_type,
                title=Path(safe_name).stem,
                text=text,
                metadata={
                    "file_name": safe_name,
                    "origin": "user_input",
                    "local_path": str(target_path).replace("\\", "/"),
                    "size_bytes": len(raw_bytes),
                    "file_sha256": _sha256_bytes(raw_bytes),
                },
                images=attached_imgs,
            )
        )
        doc_hashes[doc_id] = _sha256_text(text)

    if standalone_images:
        if docs:
            # Attach standalone images cleanly to the first document (reassign document_id).
            first_doc = docs[0]
            reassigned = [
                img.model_copy(update={"document_id": first_doc.document_id})
                for img, _ in standalone_images
            ]
            for img, digest in standalone_images:
                img_hashes[img.image_id] = digest
            docs[0] = first_doc.model_copy(update={"images": [*first_doc.images, *reassigned]})
        else:
            placeholder_id = "ATTACHED-IMAGES"
            docs.append(
                SourceDocument(
                    document_id=placeholder_id,
                    document_type="technical_image",
                    title="Uploaded technical images",
                    text="Teknik görseller eklendi (metin belge yüklenmedi).",
                    metadata={"origin": "user_input"},
                    images=[img for img, _ in standalone_images],
                )
            )
            for img, digest in standalone_images:
                img_hashes[img.image_id] = digest
            doc_hashes[placeholder_id] = _sha256_text(docs[0].text)

    return IntakeBundle(
        mode="new_invention",
        case_id=session_id,
        title=title.strip() if title and title.strip() else None,
        source_documents=docs,
        origin_tag="user_input",
        metadata=dict(metadata or {}),
        document_hashes=doc_hashes,
        image_hashes=img_hashes,
        warnings=warnings,
        unsupported_files=unsupported,
    )


def process_uploaded_test_case_files(
    *,
    session_id: str,
    patent_code: str,
    title: str | None,
    files: Sequence[tuple[str, bytes, str]],
    eval_root: Path | str = Path("data/evaluation"),
    metadata: dict[str, Any] | None = None,
    uploads_root: Path | str = Path("evaluations/developer_workbench/uploads"),
    include_embedded_images: bool = True,
) -> IntakeBundle:
    """Process manually uploaded Mode B (Test Mode) files for a selected test folder.

    Never auto-loads any files from the test folder. Uploaded filenames matching
    ground-truth / evaluation-only markers are blocked. Expert references from
    ``data/evaluation/prepared/expert_references.json`` are attached strictly
    for evaluation (never placed into ``source_documents``).
    """
    code = patent_code.strip().upper()
    e_root = Path(eval_root)
    folder_matches = sorted(
        d
        for d in e_root.iterdir()
        if d.is_dir()
        and d.name.lower() != "prepared"
        and not d.name.startswith(".")
        and code.lower() in d.name.lower()
    ) if e_root.is_dir() else []
    if not folder_matches:
        raise FileNotFoundError(f"No test patent folder found for {code!r} under {e_root}.")
    folder = folder_matches[0]

    allowed_files: list[tuple[str, bytes, str]] = []
    blocked_unsupported: list[dict[str, str]] = []
    blocked_warnings: list[str] = []
    for filename, raw_bytes, doc_type in files:
        safe_name = Path(filename).name
        try:
            assert_allowed_model_input_path(Path(safe_name), allow_search_reports=True)
        except ValueError as err:
            reason = f"Ground-truth / evaluation-only file blocked in Test Mode: {err}"
            blocked_unsupported.append(
                {
                    "file_name": safe_name,
                    "extension": Path(safe_name).suffix.lower(),
                    "reason": reason,
                }
            )
            blocked_warnings.append(reason)
            continue
        allowed_files.append((safe_name, raw_bytes, doc_type))

    if allowed_files:
        base_bundle = process_uploaded_invention_files(
            session_id=session_id,
            title=title,
            files=allowed_files,
            metadata=metadata,
            uploads_root=uploads_root,
            include_embedded_images=include_embedded_images,
            doc_id_prefix=code,
        )
        src_docs = list(base_bundle.source_documents)
        doc_hashes = dict(base_bundle.document_hashes)
        img_hashes = dict(base_bundle.image_hashes)
        warnings = [*blocked_warnings, *base_bundle.warnings]
        unsupported = [*blocked_unsupported, *base_bundle.unsupported_files]
    else:
        src_docs = []
        doc_hashes = {}
        img_hashes = {}
        warnings = list(blocked_warnings)
        unsupported = list(blocked_unsupported)

    expert_ref: ExpertReference | None = None
    try:
        expert_ref = load_expert_reference(code, eval_root=eval_root)
    except (FileNotFoundError, KeyError):
        expert_ref = None

    classified = classify_case_files(folder)
    resolved_title = (
        title.strip() if title and title.strip() else None
    ) or (expert_ref.title if expert_ref else None)

    return IntakeBundle(
        mode="completed_case",
        case_id=code,
        title=resolved_title,
        source_documents=src_docs,
        origin_tag="test_mode_manual_upload",
        metadata={
            **dict(metadata or {}),
            "patent_code": code,
            "folder_name": folder.name,
            "folder_path": str(folder).replace("\\", "/"),
            "manual_upload": True,
        },
        document_hashes=doc_hashes,
        image_hashes=img_hashes,
        warnings=warnings,
        unsupported_files=unsupported,
        expert_reference=expert_ref,
        evaluation_only_files=list(classified["evaluation_only_references"]),
        search_report_files=list(classified["search_reports"]),
    )


def remove_image_from_intake_bundle(
    bundle: dict[str, Any],
    *,
    document_id: str,
    image_id: str,
) -> tuple[dict[str, Any], bool]:
    """Return a copy of ``bundle`` with one image entry removed (files on disk untouched)."""
    removed = False
    new_docs: list[dict[str, Any]] = []
    for doc in bundle.get("source_documents") or []:
        if doc.get("document_id") == document_id:
            orig_imgs = list(doc.get("images") or [])
            kept_imgs = [img for img in orig_imgs if img.get("image_id") != image_id]
            if len(kept_imgs) != len(orig_imgs):
                removed = True
            new_docs.append({**doc, "images": kept_imgs})
        else:
            new_docs.append(doc)

    new_img_hashes = dict(bundle.get("image_hashes") or {})
    if image_id in new_img_hashes:
        del new_img_hashes[image_id]
        removed = True

    orig_inv = list(bundle.get("image_inventory") or [])
    new_inv = [item for item in orig_inv if item.get("image_id") != image_id]
    if len(new_inv) != len(orig_inv):
        removed = True

    updated = {
        **bundle,
        "source_documents": new_docs,
        "image_hashes": new_img_hashes,
        "image_inventory": new_inv,
    }
    return updated, removed


def load_completed_case_bundle(
    patent_code: str,
    *,
    eval_root: Path | str = Path("data/evaluation"),
    include_images: bool = True,
    include_search_report: bool = False,
) -> IntakeBundle:
    """Load strictly quarantined pre-drafting inputs for a completed patent case."""
    code = patent_code.strip().upper()
    case = load_patent_evaluation_case(
        code,
        eval_root=eval_root,
        include_images=include_images,
        include_search_report=include_search_report,
    )

    folder_matches = sorted(
        d for d in Path(eval_root).iterdir()
        if d.is_dir() and d.name.lower() != "prepared" and code.lower() in d.name.lower()
    )
    classified = classify_case_files(folder_matches[0]) if folder_matches else {
        "evaluation_only_references": [],
        "search_reports": [],
    }

    doc_hashes = {doc.document_id: _sha256_text(doc.text) for doc in case.source_documents}
    img_hashes: dict[str, str] = {}
    for item in case.image_inventory:
        if item.get("image_id") and item.get("sha256"):
            img_hashes[str(item["image_id"])] = str(item["sha256"])

    return IntakeBundle(
        mode="completed_case",
        case_id=code,
        title=case.expert_reference.title,
        source_documents=list(case.source_documents),
        origin_tag="completed_case_pre_drafting",
        metadata={
            "patent_code": code,
            "include_images": include_images,
            "include_search_report": include_search_report,
            "folder_path": str(folder_matches[0]).replace("\\", "/") if folder_matches else None,
        },
        document_hashes=doc_hashes,
        image_hashes=img_hashes,
        warnings=list(case.input_warnings),
        expert_reference=case.expert_reference,
        evaluation_only_files=list(classified["evaluation_only_references"]),
        search_report_files=list(classified["search_reports"]),
        image_inventory=list(case.image_inventory),
    )
