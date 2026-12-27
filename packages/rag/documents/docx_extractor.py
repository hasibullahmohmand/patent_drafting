"""DOCX extraction: ordered paragraphs, headings, tables, captions and embedded images.

Why this module exists
----------------------
Disclosure forms and research reports are Word documents whose *structure* carries meaning:
which question of the disclosure form a paragraph answers, or which report section (executive
summary, feature-vs-prior-art discussion, keywords) it belongs to. This module walks the body
in reading order (paragraphs and tables interleaved), keeps a heading path, anchors every
embedded image to the paragraph containing it, attaches the following figure caption and applies
the heuristic content labels and personal-data rules.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from domain.cases import ContentBlock, DocumentRole, ExtractedImage, LabelAssignment
from domain.identifiers import stable_id
from domain.normalization import turkish_lower
from rag.documents import classification as cls
from rag.documents.privacy import is_administrative_block, redact

_CAPTION_START = re.compile(r"^\s*(şekil|figure|fig\.)\b", re.IGNORECASE)
_HEADING_STYLE_LEVEL = (
    (re.compile(r"^heading\s*(\d)", re.I), None),
    (re.compile(r"^rp_title_level(\d)", re.I), None),
    (re.compile(r"^(title|başlık)$", re.I), 0),
)
_BBF_QUESTION = re.compile(r"(açıklayınız|ekleyiniz|belirtiniz|\?\s*$|ilişkin bilgiler)", re.I)
_BBF_SUBHEADING = re.compile(r"^.{3,80}:\s*$")
MIN_IMAGE_SIDE = 16
CAPTION_LOOKAHEAD = 3


@dataclass
class DocxExtraction:
    blocks: list[ContentBlock] = field(default_factory=list)
    images: list[ExtractedImage] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _heading_level(style_name: str) -> int | None:
    for pattern, fixed in _HEADING_STYLE_LEVEL:
        match = pattern.match(style_name or "")
        if match:
            return fixed if fixed is not None else int(match.group(1))
    return None


def _iter_body(document):
    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, document)
        elif child.tag == qn("w:tbl"):
            yield Table(child, document)


def _table_text(table: Table) -> str:
    rows = []
    for row in table.rows:
        cells: list[str] = []
        for cell in row.cells:
            text = " ".join(cell.text.split())
            if not cells or cells[-1] != text:  # merged cells repeat their text
                cells.append(text)
        rows.append(" | ".join(cells))
    return "\n".join(rows)


def _image_rids(paragraph: Paragraph) -> list[str]:
    element = paragraph._p
    rids = [b.get(qn("r:embed")) for b in element.iter(qn("a:blip"))]
    rids += [v.get(qn("r:id")) for v in element.iter("{urn:schemas-microsoft-com:vml}imagedata")]
    return [r for r in rids if r]


def _image_size(blob: bytes) -> tuple[int | None, int | None]:
    try:
        import pymupdf

        pix = pymupdf.Pixmap(blob)
        return pix.width, pix.height
    except Exception:  # noqa: BLE001 - unsupported formats (e.g. EMF) keep unknown size
        return None, None


def extract_docx(
    path: Path,
    *,
    document_id: str,
    case_id: str,
    role: DocumentRole,
    cases_root: Path,
    image_dir: Path,
) -> DocxExtraction:
    result = DocxExtraction()
    document = Document(str(path))
    heading_stack: list[tuple[int, str, LabelAssignment | None]] = []
    current_section: LabelAssignment | None = cls.section_label("", role)
    pending_images: list[int] = []  # indexes into result.images awaiting a caption
    blocks_since_image = 0
    seen_rids: dict[str, str] = {}

    def add_block(kind: str, text: str, style: str | None, label: LabelAssignment, admin: bool) -> ContentBlock:
        redacted, n = redact(text)
        block = ContentBlock(
            block_id=stable_id("blk", [document_id, str(len(result.blocks))]),
            document_id=document_id,
            case_id=case_id,
            order=len(result.blocks),
            kind=kind,
            text=redacted,
            style=style,
            heading_path=tuple(h[1][:120] for h in heading_stack),
            label=label,
            administrative=admin,
            redaction_count=n,
        )
        result.blocks.append(block)
        return block

    for item in _iter_body(document):
        if isinstance(item, Table):
            text = _table_text(item)
            if not text.strip():
                continue
            admin = is_administrative_block(text)
            add_block("table", text, item.style.name if item.style else None, cls.block_label(text, current_section), admin)
            blocks_since_image += 1
            continue

        paragraph: Paragraph = item
        style = paragraph.style.name if paragraph.style is not None else ""
        text = paragraph.text.strip()
        rids = _image_rids(paragraph)

        anchor_block: ContentBlock | None = None
        if text:
            is_caption = bool(_CAPTION_START.match(text)) and len(text) < 400 or style.lower() == "caption"
            level = None if is_caption else _heading_level(style)
            bbf_question = (
                role is DocumentRole.INVENTION_DISCLOSURE_FORM
                and not is_caption
                and (
                    (_BBF_QUESTION.search(text) and cls.section_label(text, role) is not None)
                    or _BBF_SUBHEADING.match(text)
                )
            )
            if level is not None or bbf_question:
                level = level if level is not None else (2 if _BBF_SUBHEADING.match(text) else 1)
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                parent = heading_stack[-1][2] if heading_stack else cls.section_label("", role)
                own = cls.section_label(text, role)
                if own is None and bbf_question and "tekniğin bilinen" in turkish_lower(text):
                    own = cls.label(cls.ContentLabel.PRIOR_ART, "bbf_prior_art_subheading", "medium")
                heading_label = own or parent
                feature_heading = (
                    role is DocumentRole.RESEARCH_REPORT
                    and own is None
                    and parent is not None
                    and parent.label is cls.ContentLabel.MIXED
                    and len(text) > 40
                )
                block_lbl = (
                    cls.label(cls.ContentLabel.CURRENT_INVENTION, "report_feature_heading", "medium")
                    if feature_heading
                    else (heading_label or cls.UNKNOWN)
                )
                anchor_block = add_block("heading", text, style, block_lbl, is_administrative_block(text))
                heading_stack.append((level, text, heading_label))
                current_section = heading_label
            elif is_caption:
                anchor_block = add_block("caption", text, style, cls.caption_label(text, current_section), False)
                if pending_images and blocks_since_image <= CAPTION_LOOKAHEAD:
                    for idx in pending_images:
                        img = result.images[idx]
                        result.images[idx] = img.model_copy(
                            update={
                                "caption": anchor_block.text,
                                "caption_block_id": anchor_block.block_id,
                                "label": cls.caption_label(anchor_block.text, current_section),
                            }
                        )
                    pending_images = []
            else:
                kind = "list_item" if "list" in style.lower() or paragraph._p.pPr is not None and paragraph._p.pPr.numPr is not None else "paragraph"
                anchor_block = add_block(kind, text, style, cls.block_label(text, current_section), is_administrative_block(text))
            blocks_since_image += 1
            if pending_images and blocks_since_image > CAPTION_LOOKAHEAD:
                pending_images = []

        if rids:
            if anchor_block is None:  # image-only paragraph: anchor it as an empty block
                anchor_block = add_block("paragraph", "", style, cls.block_label("", current_section), False)
            for rid in rids:
                part = document.part.related_parts.get(rid)
                if part is None or not hasattr(part, "blob"):
                    result.warnings.append(f"image_relationship_unresolved:{rid}")
                    continue
                blob = part.blob
                sha = hashlib.sha256(blob).hexdigest()
                width, height = _image_size(blob)
                if width is not None and height is not None and min(width, height) < MIN_IMAGE_SIDE:
                    result.warnings.append("skipped_tiny_image")
                    continue
                if rid in seen_rids:
                    result.warnings.append("repeated_image_reference")
                ext = Path(str(part.partname)).suffix.lower() or ".bin"
                image_id = stable_id("img", [document_id, str(len(result.images)), sha])
                target = image_dir / f"{image_id}{ext}"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(blob)
                seen_rids[rid] = image_id
                result.images.append(
                    ExtractedImage(
                        image_id=image_id,
                        document_id=document_id,
                        case_id=case_id,
                        order=len(result.images),
                        anchor_block_id=anchor_block.block_id,
                        relative_path=target.relative_to(cases_root).as_posix(),
                        sha256=sha,
                        width=width,
                        height=height,
                        caption=None,
                        origin="embedded",
                        label=cls.caption_label(None, current_section),
                    )
                )
                pending_images.append(len(result.images) - 1)
            blocks_since_image = 0
            if text and _CAPTION_START.match(text):  # caption in the same paragraph as the image
                for idx in pending_images:
                    result.images[idx] = result.images[idx].model_copy(
                        update={"caption": anchor_block.text, "caption_block_id": anchor_block.block_id,
                                "label": cls.caption_label(anchor_block.text, current_section)}
                    )
                pending_images = []
    return result
