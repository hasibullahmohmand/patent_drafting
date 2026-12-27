"""PDF extraction: page-level text blocks, embedded images, scanned-page detection, rendering.

Why this module exists
----------------------
Final patents, prior-art patents and some disclosure forms are PDFs. Page numbers are the
natural provenance unit. Pages with (almost) no extractable text but with images are flagged
as scanned/image-only (``ocr_status="deferred"``) and rendered to PNG so a later OCR or
vision-model step can use them; OCR itself is intentionally not implemented here.

Filed applications start with filing-form, fee and bank pages; such administrative pages are
detected, their text blocks marked ``administrative`` and their images (barcodes, QR codes)
not exported.

Uses PyMuPDF (AGPL-3.0); acceptable for this research prototype, revisit before distribution.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from domain.cases import ContentBlock, DocumentRole, ExtractedImage, LabelAssignment, PdfPageInfo
from domain.identifiers import stable_id
from rag.documents import classification as cls
from rag.documents.privacy import is_administrative_page, redact

SCANNED_MAX_CHARS = 50
RENDER_DPI = 110
MIN_IMAGE_SIDE = 16


@dataclass
class PdfExtraction:
    blocks: list[ContentBlock] = field(default_factory=list)
    images: list[ExtractedImage] = field(default_factory=list)
    pages: list[PdfPageInfo] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def extract_pdf(
    path: Path,
    *,
    document_id: str,
    case_id: str,
    role: DocumentRole,
    cases_root: Path,
    image_dir: Path,
    render_scanned: bool = True,
) -> PdfExtraction:
    result = PdfExtraction()
    base_label: LabelAssignment = cls.section_label("", role) or cls.UNKNOWN
    seen_xrefs: set[int] = set()
    with pymupdf.open(str(path)) as doc:
        for page_index, page in enumerate(doc):
            page_number = page_index + 1
            page_text = page.get_text("text")
            images = page.get_images(full=True)
            char_count = len(page_text.strip())
            scanned = char_count < SCANNED_MAX_CHARS and len(images) > 0
            admin = is_administrative_page(page_text)

            render_path = None
            if scanned and render_scanned and not admin:
                target = image_dir / f"page_{page_number:04d}.png"
                target.parent.mkdir(parents=True, exist_ok=True)
                page.get_pixmap(dpi=RENDER_DPI).save(str(target))
                render_path = target.relative_to(cases_root).as_posix()
                sha = hashlib.sha256(target.read_bytes()).hexdigest()
                result.images.append(
                    ExtractedImage(
                        image_id=stable_id("img", [document_id, f"page{page_number}", sha]),
                        document_id=document_id,
                        case_id=case_id,
                        order=len(result.images),
                        anchor_block_id=None,
                        page_number=page_number,
                        relative_path=render_path,
                        sha256=sha,
                        origin="page_render",
                        label=base_label,
                    )
                )
            result.pages.append(
                PdfPageInfo(
                    document_id=document_id,
                    page_number=page_number,
                    char_count=char_count,
                    image_count=len(images),
                    scanned_suspect=scanned,
                    administrative=admin,
                    ocr_status="deferred" if scanned else "not_required",
                    render_path=render_path,
                )
            )

            for block in page.get_text("blocks", sort=True):
                text = block[4].strip()
                if not text or block[6] != 0:
                    continue
                redacted, n = redact(text)
                result.blocks.append(
                    ContentBlock(
                        block_id=stable_id("blk", [document_id, str(len(result.blocks))]),
                        document_id=document_id,
                        case_id=case_id,
                        order=len(result.blocks),
                        kind="page_text",
                        text=redacted,
                        page_number=page_number,
                        label=base_label,
                        administrative=admin,
                        redaction_count=n,
                    )
                )

            if admin:
                continue
            for img in images:
                xref = img[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                try:
                    data = doc.extract_image(xref)
                except Exception as exc:  # noqa: BLE001 - corrupt or unsupported image stream
                    result.warnings.append(f"image_extract_failed:p{page_number}:{type(exc).__name__}")
                    continue
                if not data or min(data.get("width", 0), data.get("height", 0)) < MIN_IMAGE_SIDE:
                    continue
                if scanned:
                    continue  # the full-page render already represents a scanned page
                blob = data["image"]
                sha = hashlib.sha256(blob).hexdigest()
                image_id = stable_id("img", [document_id, str(len(result.images)), sha])
                target = image_dir / f"{image_id}.{data.get('ext', 'bin')}"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(blob)
                result.images.append(
                    ExtractedImage(
                        image_id=image_id,
                        document_id=document_id,
                        case_id=case_id,
                        order=len(result.images),
                        anchor_block_id=None,
                        page_number=page_number,
                        relative_path=target.relative_to(cases_root).as_posix(),
                        sha256=sha,
                        width=data.get("width"),
                        height=data.get("height"),
                        origin="embedded",
                        label=base_label,
                    )
                )
    return result
