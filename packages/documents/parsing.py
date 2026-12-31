"""Project source registration, real PDF/DOCX/TXT parsing, and SourceSpan evidence (Package C)."""

import base64
import hashlib
import re
import shutil
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from pydantic import Field
from pypdf import PdfReader

from packages.documents.docling_reader import (
    Block,
    DoclingError,
    docling_wanted,
    is_figure,
    look_of,
    lost_words,
    read_blocks,
    without_marker,
)
from packages.domain.enums import EvidenceType, RelationType, SourceType
from packages.domain.raw_sources import NonEmptyString, PositiveInteger, RawSourceModel
from packages.domain.sources import Evidence, SourceDocument, SourceReference
from packages.governance.security import DataClassification
from packages.ingestion.normalization import normalize_search_key
from packages.models.llm_gateway import ImageAttachment, LLMGateway, LLMRequest
from packages.prompts import load_prompt

MAX_SOURCE_FILE_BYTES = 50 * 1024 * 1024  # 50 MB
MAX_DOCX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024  # Zip-bomb protection
ALLOWED_EXTENSIONS = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".dxf": "application/dxf",
    ".stl": "model/stl",
    ".step": "application/step",
    ".stp": "application/step",
    ".iges": "model/iges",
    ".igs": "model/iges",
}

CAD_ASCII_PARSEABLE = {".dxf", ".stl", ".svg"}
CAD_CONVERSION_REQUIRED = {".step", ".stp", ".iges", ".igs"}

ParseStatus = Literal[
    "parsed",
    "partial_ocr_required",
    "ocr_required",
    "visual_registered_only",
    "cad_parsed_metadata",
    "cad_conversion_required",
    "unsupported",
]


class SourceSpan(RawSourceModel):
    """Immutable, traceable span extracted from a registered project source."""

    span_id: NonEmptyString
    source_id: NonEmptyString
    source_version: PositiveInteger = 1
    page_number: PositiveInteger | None = None
    section: str | None = None
    paragraph_number: PositiveInteger | None = None
    table_index: PositiveInteger | None = None
    row_index: PositiveInteger | None = None
    cell_index: PositiveInteger | None = None
    original_location: str | None = None
    text: NonEmptyString
    excerpt_sha256: str

    def to_evidence(self) -> Evidence:
        loc = (
            f"v{self.source_version}|{self.span_id}|sha256:{self.excerpt_sha256[:16]}"
            f"|{self.original_location or self.span_id}"
        )
        return Evidence(
            source_reference=SourceReference(
                source_id=self.source_id,
                page_number=self.page_number,
                section=self.section,
                paragraph_number=self.paragraph_number,
                original_location=loc,
            ),
            evidence_type=EvidenceType.EXPLICIT_TEXT,
            excerpt=self.text,
        )


class VisualBoundingBox(RawSourceModel):
    """Normalized [0..1] bounding box on a technical drawing/figure."""

    x_min: float = Field(ge=0.0, le=1.0)
    y_min: float = Field(ge=0.0, le=1.0)
    x_max: float = Field(ge=0.0, le=1.0)
    y_max: float = Field(ge=0.0, le=1.0)


class VisualElementObservation(RawSourceModel):
    """Visual detection of an element/reference numeral on a figure.

    Never promotes ``uncertain`` localization to a confirmed observation.
    """

    observation_id: NonEmptyString
    figure_number: NonEmptyString
    reference_number: str | None = None
    label: NonEmptyString
    matched_element_id: str | None = None
    bbox: VisualBoundingBox | None = None
    certainty: Literal["confirmed", "probable", "uncertain"] = "probable"
    notes: str = ""

    def to_visual_evidence(self, *, source_id: str, source_version: int = 1) -> Evidence:
        bbox_str = (
            f"bbox({self.bbox.x_min:.2f},{self.bbox.y_min:.2f},"
            f"{self.bbox.x_max:.2f},{self.bbox.y_max:.2f})"
            if self.bbox is not None
            else "bbox(unlocalized)"
        )
        return Evidence(
            source_reference=SourceReference(
                source_id=source_id,
                figure_number=self.figure_number,
                original_location=(
                    f"v{source_version}|{self.observation_id}|{bbox_str}|"
                    f"certainty:{self.certainty}"
                ),
            ),
            evidence_type=(
                EvidenceType.VISUAL_OBSERVATION
                if self.certainty != "uncertain"
                else EvidenceType.MODEL_INFERENCE
            ),
            excerpt=(
                f"Fig. {self.figure_number}: {self.label} "
                f"(ref={self.reference_number or '-'}, certainty={self.certainty})"
            ),
        )


class VisualRelationObservation(RawSourceModel):
    """Spatial, geometric, structural, or connection relation observed in a figure."""

    relation_id: NonEmptyString
    figure_number: NonEmptyString
    subject_label: NonEmptyString
    target_label: NonEmptyString
    relation_type: RelationType = RelationType.POSITIONAL
    description: NonEmptyString
    certainty: Literal["confirmed", "probable", "uncertain"] = "probable"


class CrossModalComparisonFinding(RawSourceModel):
    """Comparison between textual extraction and visual drawing observations."""

    finding_id: NonEmptyString
    kind: Literal[
        "matched",
        "visual_only_unmentioned_in_text",
        "text_only_missing_in_figure",
        "reference_mismatch",
        "uncertain_localization",
    ]
    description: NonEmptyString
    related_element_id: str | None = None
    figure_number: str | None = None
    requires_expert_review: bool = True


class VisualAnalysisOutput(RawSourceModel):
    figure_number: NonEmptyString = "1"
    observations: tuple[VisualElementObservation, ...] = ()
    relations: tuple[VisualRelationObservation, ...] = ()


class VisualDrawingAnalysis(RawSourceModel):
    """Persisted multimodal analysis of a drawing/figure with cross-modal reconciliation."""

    source_id: NonEmptyString
    source_sha256: NonEmptyString
    source_version: PositiveInteger = 1
    figure_number: NonEmptyString
    observations: tuple[VisualElementObservation, ...] = ()
    relations: tuple[VisualRelationObservation, ...] = ()
    cross_modal_findings: tuple[CrossModalComparisonFinding, ...] = ()
    provider_id: str = "deterministic-visual"
    model_id: str = "visual-analyzer-v1"
    is_mock: bool = True


class VisualRegionAnnotation(RawSourceModel):
    """Expert-supplied mapping between a registered drawing/figure and an element."""

    annotation_id: NonEmptyString
    source_id: NonEmptyString
    figure_number: NonEmptyString
    element_id: NonEmptyString
    region_label: NonEmptyString
    expert_id: NonEmptyString


@dataclass(frozen=True, slots=True)
class RegisteredProjectSource:
    project_key: str
    source_id: str
    source_type: SourceType
    file_name: str
    media_type: str
    size_bytes: int
    sha256: str
    version: int
    storage_ref: str
    document: SourceDocument


@dataclass(frozen=True, slots=True)
class ExtractedVisualAsset:
    """Traceable local visual asset extracted from a standalone image, DOCX, or PDF."""

    asset_id: str
    parent_source_id: str
    parent_source_version: int
    parent_file_sha256: str
    figure_number: str
    file_name: str
    media_type: str
    image_sha256: str
    storage_ref: str
    page_number: int | None
    document_location: str
    caption: str = ""
    # Last text paragraph before the picture; tells which part of a report it belongs to.
    paragraph_number: int | None = None
    extraction_kind: Literal[
        "standalone_image",
        "docx_embedded",
        "pdf_raster",
        "pdf_vector_region",
    ] = "standalone_image"


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    source: RegisteredProjectSource
    status: ParseStatus
    spans: tuple[SourceSpan, ...]
    missing_text_pages: tuple[int, ...] = ()
    extracted_visuals: tuple[ExtractedVisualAsset, ...] = ()
    vector_drawing_pages: tuple[int, ...] = ()
    notes: str = ""


def compute_bytes_sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"
_CAPTION_RE = re.compile(r"^\s*(?:şekil|sekil|figure|fig\.?|resim)\s*(\d+)", re.IGNORECASE)
_PICTURE_TYPES = (".png", ".jpg", ".jpeg")
# The logo on the cover page of corporate reports says nothing about the invention.
_LOGO_SHA256 = frozenset({"d9e11a10fb91532ea7b2769c3002f7161b7529f33c85fee0a50302f88f31945b"})


def _docx_nodes(node: ET.Element) -> Iterator[ET.Element]:
    """All nodes in reading order. Word stores a text box twice; the fallback copy is skipped."""
    if node.tag != _FALLBACK:
        yield node
        for child in node:
            yield from _docx_nodes(child)


def _docx_text(node: ET.Element) -> str:
    return "".join(n.text or "" for n in _docx_nodes(node) if n.tag == f"{_W}t").strip()


def _docx_pictures(
    body: ET.Element, targets: dict[str, str]
) -> list[tuple[str, int | None, str]]:
    """Media file, preceding paragraph number and caption of each picture in the text."""
    flow: list[tuple[str, int, list[str]]] = []
    counter = 0
    for child in body:
        is_paragraph = child.tag == f"{_W}p"
        paragraphs = [child] if is_paragraph else child.findall(f".//{_W}tc/{_W}p")
        for paragraph in paragraphs:
            text = _docx_text(paragraph)
            style = paragraph.find(f"./{_W}pPr/{_W}pStyle")
            heading = style is not None and style.get(f"{_W}val", "").lower().startswith("heading")
            if is_paragraph and text and not heading:
                counter += 1
            links = (
                n.get(f"{_REL}id" if n.tag.endswith("}imagedata") else f"{_REL}embed")
                for n in _docx_nodes(paragraph)
            )
            flow.append((text, counter, [targets[i] for i in links if i and i in targets]))

    found: dict[str, tuple[str, int | None, str]] = {}
    for place, (own_text, number, members) in enumerate(flow):
        after = next((text for text, _, _ in flow[place + 1 :] if text), "")
        before = next((text for text, _, _ in reversed(flow[:place]) if text), "")
        caption = next((t for t in (own_text, after, before) if _CAPTION_RE.match(t)), "")
        for member in members:
            found.setdefault(member, (member, number, caption))
    return list(found.values())


def _sanitize_file_name(file_name: str) -> str:
    if not isinstance(file_name, str) or not file_name.strip():
        raise ValueError("file_name is required.")
    if ".." in file_name or "/" in file_name or "\\" in file_name or "\x00" in file_name:
        raise ValueError("Invalid file_name: path traversal characters are forbidden.")
    return Path(file_name).name


def verify_source_integrity(source: RegisteredProjectSource) -> bytes:
    """Read source bytes from storage and verify SHA-256 matches registration."""
    path = Path(source.storage_ref)
    if not path.is_file():
        raise ValueError(f"Registered source file is missing: {source.source_id}")
    content = path.read_bytes()
    actual = compute_bytes_sha256(content)
    if actual != source.sha256:
        raise ValueError(
            f"Source file SHA-256 integrity mismatch for '{source.source_id}'."
        )
    return content


class ProjectSourceRegistry:
    """Register immutable, SHA-256-verified project source files."""

    def __init__(self, storage_root: Path) -> None:
        self._storage_root = storage_root.resolve()
        self._sources: dict[tuple[str, str], RegisteredProjectSource] = {}
        self._by_hash: dict[tuple[str, str], RegisteredProjectSource] = {}

    def register_bytes(
        self,
        *,
        project_key: str,
        file_name: str,
        content: bytes,
        source_type: SourceType = SourceType.DOCUMENT,
        title: str | None = None,
        version_override: int | None = None,
    ) -> tuple[RegisteredProjectSource, bool]:
        if (
            not project_key.strip()
            or "/" in project_key
            or "\\" in project_key
            or ".." in project_key
        ):
            raise ValueError("Invalid project_key.")
        safe_name = _sanitize_file_name(file_name)
        if len(content) > MAX_SOURCE_FILE_BYTES:
            raise ValueError("Source file exceeds maximum allowed size.")

        ext = Path(safe_name).suffix.lower()
        media_type = ALLOWED_EXTENSIONS.get(ext)
        if media_type is None:
            raise ValueError(f"Unsupported source file extension: '{ext}'.")

        file_hash = compute_bytes_sha256(content)
        existing = self._by_hash.get((project_key, file_hash))
        if existing is not None:
            verify_source_integrity(existing)
            return existing, False

        version = (
            version_override
            if version_override is not None
            else 1
            + sum(
                1
                for (pk, _), src in self._sources.items()
                if pk == project_key and src.file_name == safe_name
            )
        )
        source_id = f"{project_key}-src-{file_hash[:12]}-v{version}"
        rel_dir = (self._storage_root / project_key / file_hash[:2]).resolve()
        if not str(rel_dir).startswith(str(self._storage_root)):
            raise ValueError("Resolved storage path escapes storage root.")
        rel_dir.mkdir(parents=True, exist_ok=True)
        dest = rel_dir / f"{file_hash}{ext}"
        if not dest.exists():
            dest.write_bytes(content)

        doc = SourceDocument(
            source_id=source_id,
            source_type=source_type,
            file_name=safe_name,
            title=title or Path(safe_name).stem,
            sha256=file_hash,
        )
        registered = RegisteredProjectSource(
            project_key=project_key,
            source_id=source_id,
            source_type=source_type,
            file_name=safe_name,
            media_type=media_type,
            size_bytes=len(content),
            sha256=file_hash,
            version=version,
            storage_ref=str(dest),
            document=doc,
        )
        self._sources[(project_key, source_id)] = registered
        self._by_hash[(project_key, file_hash)] = registered
        return registered, True


def _encode_raw_pixels_png(raw: bytes, width: int, height: int, channels: int) -> bytes | None:
    """Encode raw 8-bit grayscale (1ch) or RGB (3ch) pixels into a valid PNG without Pillow."""
    if width <= 0 or height <= 0 or channels not in (1, 3):
        return None
    row_len = width * channels
    if len(raw) < row_len * height:
        return None
    color_type = 0 if channels == 1 else 2
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # PNG filter type 0 (None)
        rows.extend(raw[y * row_len : (y + 1) * row_len])

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0))
    idat = _chunk(b"IDAT", zlib.compress(bytes(rows)))
    iend = _chunk(b"IEND", b"")
    return b"\x89PNG\r\n\x1a\n" + ihdr + idat + iend


def _extract_pdf_xobject_images(page: Any) -> list[tuple[bytes, str]]:
    """Fallback Pillow-free PDF XObject image extractor for /Subtype /Image streams."""
    results: list[tuple[bytes, str]] = []
    try:
        resources = page.get("/Resources")
        if resources is None:
            return results
        if hasattr(resources, "get_object"):
            resources = resources.get_object()
        xobjects = resources.get("/XObject")
        if xobjects is None:
            return results
        if hasattr(xobjects, "get_object"):
            xobjects = xobjects.get_object()
        for obj_ref in xobjects.values():
            obj = obj_ref.get_object() if hasattr(obj_ref, "get_object") else obj_ref
            if str(obj.get("/Subtype", "")) != "/Image":
                continue
            filt = obj.get("/Filter")
            filt_name = str(filt[0] if isinstance(filt, list) and filt else filt or "")
            raw = obj.get_data()
            if not raw:
                continue
            if filt_name == "/DCTDecode" or raw[:2] == b"\xff\xd8":
                results.append((raw, ".jpg"))
            elif raw[:8] == b"\x89PNG\r\n\x1a\n":
                results.append((raw, ".png"))
            else:
                width = int(obj.get("/Width", 0) or 0)
                height = int(obj.get("/Height", 0) or 0)
                cs = str(obj.get("/ColorSpace", ""))
                channels = 1 if "Gray" in cs else 3
                png = _encode_raw_pixels_png(raw, width, height, channels)
                if png is not None:
                    results.append((png, ".png"))
    except Exception:
        return results
    return results


# A Word file states its words exactly; more than this share missing means a reading error.
_MAX_LOST_SHARE = 0.02


def merge_docling(plain: ParsedDocument, blocks: tuple[Block, ...], path: Path) -> ParsedDocument:
    """Text, lists and tables from Docling; the drawings of a Word file keep their captions."""
    source, is_pdf = plain.source, path.suffix.lower() == ".pdf"
    before = " ".join([*(s.text for s in plain.spans), *{s.section or "" for s in plain.spans}])
    after = " ".join(b.text for b in blocks if b.kind != "picture")
    if is_pdf:
        # Text layers of a PDF often split words, so only the amount of text is compared.
        too_little = len(re.findall(r"\w", after)) < 0.8 * len(re.findall(r"\w", before))
    else:
        too_little = lost_words(before, after) > max(5, _MAX_LOST_SHARE * len(before.split()))
    if not after.strip() or too_little:
        return replace(
            plain, notes=f"{plain.notes} Docling not used: it returned less text.".strip()
        )

    if not is_pdf:
        blocks = _without_cover(blocks, plain)
    spans: list[SourceSpan] = []
    section: str | None = None
    paragraph = 0
    on_page: dict[int, int] = {}
    pictures: list[tuple[Block, int]] = []
    for block in blocks:
        if block.kind == "picture":
            pictures.append((block, paragraph))
            continue
        if block.kind == "heading":
            section = block.text
            if not is_pdf:
                continue
        place: dict[str, int] = {}
        if block.cell is not None:
            table, row, column = block.cell
            place = {"table_index": table, "row_index": row, "cell_index": column}
            loc = f"{'pdf' if is_pdf else 'docx'}:tbl:{table}:r{row}:c{column}"
        elif is_pdf:
            page = block.page or 1
            on_page[page] = on_page.get(page, 0) + 1
            paragraph = on_page[page]
            place = {"paragraph_number": paragraph}
            loc = f"pdf:p{page}:para{paragraph}"
        else:
            paragraph += 1
            place = {"paragraph_number": paragraph}
            loc = f"docx:para:{paragraph}"
        spans.append(
            SourceSpan(
                span_id=f"{source.source_id}:{loc}",
                source_id=source.source_id,
                source_version=source.version,
                page_number=block.page if is_pdf else None,
                section=section,
                original_location=loc,
                text=block.text,
                excerpt_sha256=compute_bytes_sha256(block.text.encode("utf-8")),
                **place,
            )
        )
    visuals = (
        _pdf_figures(plain, blocks, path) if is_pdf else _placed_pictures(plain, pictures)
    )
    read_pages = {b.page for b in blocks if b.kind != "picture"}
    missing = tuple(p for p in plain.missing_text_pages if p not in read_pages)
    return replace(
        plain,
        status="partial_ocr_required" if missing else "parsed",
        spans=tuple(spans),
        missing_text_pages=missing,
        extracted_visuals=visuals,
        notes=f"Read with Docling: {len(spans)} text/table spans, {len(visuals)} figure(s).",
    )


def _without_cover(blocks: tuple[Block, ...], plain: ParsedDocument) -> tuple[Block, ...]:
    """Drop the cover page of a Word report: it names the people who wrote and approved it.

    Word keeps a cover apart from the running text, so the built-in reading does not have it.
    Text that only Docling sees is the cover as long as the first real paragraph has not come.
    """
    known = " ".join(re.sub(r"\W+", " ", s.text) for s in plain.spans)
    first = next((re.sub(r"\W+", " ", s.text) for s in plain.spans if len(s.text) > 60), None)
    if first is None:
        return blocks
    kept: list[Block] = []
    started = False
    for block in blocks:
        text = re.sub(r"\W+", " ", without_marker(block.text))
        started = started or text.strip() == first.strip()
        if started or block.kind == "picture" or (text.strip() and text.strip() in known):
            kept.append(block)
    return tuple(kept)


def _placed_pictures(
    plain: ParsedDocument, pictures: list[tuple[Block, int]]
) -> tuple[ExtractedVisualAsset, ...]:
    """The drawings stored in a Word file, placed in Docling's paragraph count.

    Docling also returns the logo, the cover and text boxes as pictures; only a picture that the
    file stores as a drawing of its text is kept.
    """
    places: dict[bytes, list[int]] = {}
    for block, paragraph in pictures:
        if block.picture is not None:
            places.setdefault(look_of(block.picture), []).append(paragraph)
    placed: list[ExtractedVisualAsset] = []
    last: int | None = None
    for asset in plain.extracted_visuals:
        found = places.get(look_of(Path(asset.storage_ref).read_bytes()))
        last = found.pop(0) if found else last
        placed.append(replace(asset, paragraph_number=last))
    return tuple(placed)


def _pdf_figures(
    plain: ParsedDocument, blocks: tuple[Block, ...], path: Path
) -> tuple[ExtractedVisualAsset, ...]:
    """Figures cut from the page as a reader sees them, line drawings included."""
    source = plain.source
    found: list[ExtractedVisualAsset] = []
    for index, block in enumerate(blocks):
        if block.kind != "picture" or block.picture is None or not is_figure(block.picture):
            continue
        around = [b.text for b in blocks[index + 1 : index + 3] if b.page == block.page]
        caption = block.text or next((t for t in around if _CAPTION_RE.match(t)), "")
        numbered = _CAPTION_RE.match(caption)
        number, page = len(found) + 1, block.page or 1
        sha = compute_bytes_sha256(block.picture)
        folder = path.parent / f"{source.source_id}_figures"
        folder.mkdir(parents=True, exist_ok=True)
        file = folder / f"pdf_p{page}_fig_{number}_{sha[:10]}.png"
        file.write_bytes(block.picture)
        found.append(
            ExtractedVisualAsset(
                asset_id=f"{source.source_id}:pdf:p{page}:fig:{number}",
                parent_source_id=source.source_id,
                parent_source_version=source.version,
                parent_file_sha256=source.sha256,
                figure_number=numbered.group(1) if numbered else str(number),
                file_name=file.name,
                media_type="image/png",
                image_sha256=sha,
                storage_ref=str(file),
                page_number=page,
                document_location=f"pdf:p{page}:docling:{number}",
                caption=caption,
                extraction_kind="pdf_vector_region",
            )
        )
    return tuple(found) or plain.extracted_visuals


class DocumentParserService:
    """Parse registered documents into SHA-256-verified, traceable SourceSpans."""

    def parse(self, source: RegisteredProjectSource) -> ParsedDocument:
        # Always verify file integrity against registered SHA-256 before parsing!
        verify_source_integrity(source)
        path = Path(source.storage_ref)
        ext = path.suffix.lower()

        if ext in (".png", ".jpg", ".jpeg"):
            vis_asset = ExtractedVisualAsset(
                asset_id=f"{source.source_id}:fig:1",
                parent_source_id=source.source_id,
                parent_source_version=source.version,
                parent_file_sha256=source.sha256,
                figure_number="1",
                file_name=source.file_name,
                media_type=_VISION_MEDIA_TYPES.get(ext, "image/png"),
                image_sha256=source.sha256,
                storage_ref=source.storage_ref,
                page_number=1,
                document_location="standalone:fig:1",
                extraction_kind="standalone_image",
            )
            return ParsedDocument(
                source=source,
                status="visual_registered_only",
                spans=(),
                extracted_visuals=(vis_asset,),
                notes=(
                    "Visual/drawing source registered with SHA-256 provenance. "
                    "Run VisualAnalysisService or add VisualRegionAnnotation to extract "
                    "figure references, bounding boxes, and cross-modal findings."
                ),
            )

        if ext in CAD_ASCII_PARSEABLE:
            return self._parse_ascii_cad(source, path, ext)

        if ext in CAD_CONVERSION_REQUIRED:
            return ParsedDocument(
                source=source,
                status="cad_conversion_required",
                spans=(),
                notes=(
                    f"CAD format '{ext}' registered with SHA-256 provenance. "
                    "Export to DXF/STL/SVG or 2D orthographic PNG/PDF views via CAD kernel "
                    "before geometric/visual element extraction."
                ),
            )

        if ext in (".txt", ".md"):
            text = path.read_text(encoding="utf-8")
            return self._parse_plain_text(source, text)

        if ext == ".docx":
            return self._prefer_docling(self._parse_docx(source, path), path)

        if ext == ".pdf":
            return self._prefer_docling(self._parse_pdf(source, path), path)

        return ParsedDocument(
            source=source,
            status="unsupported",
            spans=(),
            notes=f"Unsupported extension: {ext}",
        )

    def _prefer_docling(self, plain: ParsedDocument, path: Path) -> ParsedDocument:
        """Read with Docling and keep ``plain``, the built-in reading, where that is better."""
        if not docling_wanted():
            return plain
        try:
            blocks = read_blocks(path)
        except DoclingError as error:
            return replace(plain, notes=f"{plain.notes} Docling not used: {error}".strip())
        return merge_docling(plain, blocks, path)

    def _parse_plain_text(
        self,
        source: RegisteredProjectSource,
        text: str,
    ) -> ParsedDocument:
        spans: list[SourceSpan] = []
        current_section: str | None = None
        para_idx = 0

        for raw_block in text.replace("\r\n", "\n").split("\n\n"):
            block = raw_block.strip()
            if not block:
                continue
            if block.startswith("#"):
                current_section = block.lstrip("#").strip() or current_section
                continue
            para_idx += 1
            loc = f"para:{para_idx}"
            spans.append(
                SourceSpan(
                    span_id=f"{source.source_id}:{loc}",
                    source_id=source.source_id,
                    source_version=source.version,
                    page_number=None,
                    section=current_section,
                    paragraph_number=para_idx,
                    original_location=loc,
                    text=block,
                    excerpt_sha256=compute_bytes_sha256(block.encode("utf-8")),
                )
            )

        return ParsedDocument(
            source=source,
            status="parsed",
            spans=tuple(spans),
        )

    def _parse_docx(
        self,
        source: RegisteredProjectSource,
        path: Path,
    ) -> ParsedDocument:
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        spans: list[SourceSpan] = []
        current_section: str | None = None
        para_idx = 0
        table_idx = 0

        extracted_visuals: list[ExtractedVisualAsset] = []
        with zipfile.ZipFile(path, "r") as zf:
            # Only these entries are ever unpacked; reports often carry large unused EMF files.
            total_uncompressed = sum(
                info.file_size
                for info in zf.infolist()
                if info.filename.endswith((".xml", ".rels"))
                or info.filename.lower().endswith(_PICTURE_TYPES)
            )
            if total_uncompressed > MAX_DOCX_UNCOMPRESSED_BYTES:
                raise ValueError("DOCX exceeds safe decompression size limit.")
            xml_bytes = zf.read("word/document.xml")
            names = set(zf.namelist())
            links = "word/_rels/document.xml.rels"
            targets = {
                str(rel.get("Id")): member
                for rel in (ET.fromstring(zf.read(links)) if links in names else ())
                if (member := f"word/{str(rel.get('Target')).removeprefix('/word/')}") in names
                and member.lower().endswith(_PICTURE_TYPES)
            }
            document_body = ET.fromstring(xml_bytes).find("w:body", ns)
            pictures = _docx_pictures(document_body, targets) if document_body is not None else []
            fig_dir = path.parent / f"{source.source_id}_figures"
            for member, paragraph_number, caption in pictures:
                img_bytes = zf.read(member)
                img_sha = compute_bytes_sha256(img_bytes)
                if not img_bytes or img_sha in _LOGO_SHA256:
                    continue
                fig_idx = len(extracted_visuals) + 1
                numbered = _CAPTION_RE.match(caption)
                img_ext = Path(member).suffix.lower()
                safe_name = f"docx_fig_{fig_idx}_{img_sha[:10]}{img_ext}"
                fig_dir.mkdir(parents=True, exist_ok=True)
                out_file = fig_dir / safe_name
                out_file.write_bytes(img_bytes)
                extracted_visuals.append(
                    ExtractedVisualAsset(
                        asset_id=f"{source.source_id}:docx:fig:{fig_idx}",
                        parent_source_id=source.source_id,
                        parent_source_version=source.version,
                        parent_file_sha256=source.sha256,
                        figure_number=numbered.group(1) if numbered else str(fig_idx),
                        file_name=safe_name,
                        media_type=_VISION_MEDIA_TYPES.get(img_ext, "image/png"),
                        image_sha256=img_sha,
                        storage_ref=str(out_file),
                        page_number=None,  # DOCX has no reliable physical page number
                        document_location=f"docx:media:{member}",
                        caption=caption,
                        paragraph_number=paragraph_number,
                        extraction_kind="docx_embedded",
                    )
                )

        root = ET.fromstring(xml_bytes)
        body = root.find("w:body", ns)
        if body is None:
            return ParsedDocument(source=source, status="parsed", spans=())

        for child in body:
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                line = _docx_text(child)
                if not line:
                    continue
                p_style = child.find("./w:pPr/w:pStyle", ns)
                style_val = (
                    p_style.attrib.get(f"{{{ns['w']}}}val", "")
                    if p_style is not None
                    else ""
                )
                if style_val.lower().startswith("heading"):
                    current_section = line
                    continue
                para_idx += 1
                loc = f"docx:para:{para_idx}"
                # DOCX has no reliable physical page number -> keep page_number=None!
                spans.append(
                    SourceSpan(
                        span_id=f"{source.source_id}:{loc}",
                        source_id=source.source_id,
                        source_version=source.version,
                        page_number=None,
                        section=current_section,
                        paragraph_number=para_idx,
                        original_location=loc,
                        text=line,
                        excerpt_sha256=compute_bytes_sha256(line.encode("utf-8")),
                    )
                )
            elif tag == "tbl":
                table_idx += 1
                for r_idx, tr in enumerate(child.findall(".//w:tr", ns), start=1):
                    for c_idx, tc in enumerate(tr.findall(".//w:tc", ns), start=1):
                        cell_text = _docx_text(tc)
                        if not cell_text:
                            continue
                        loc = f"docx:tbl:{table_idx}:r{r_idx}:c{c_idx}"
                        spans.append(
                            SourceSpan(
                                span_id=f"{source.source_id}:{loc}",
                                source_id=source.source_id,
                                source_version=source.version,
                                page_number=None,
                                section=current_section,
                                table_index=table_idx,
                                row_index=r_idx,
                                cell_index=c_idx,
                                original_location=loc,
                                text=cell_text,
                                excerpt_sha256=compute_bytes_sha256(
                                    cell_text.encode("utf-8")
                                ),
                            )
                        )

        return ParsedDocument(
            source=source,
            status="parsed",
            spans=tuple(spans),
            extracted_visuals=tuple(extracted_visuals),
            notes=(
                f"Extracted {len(spans)} text/table spans and "
                f"{len(extracted_visuals)} embedded DOCX figure(s)."
                if extracted_visuals
                else ""
            ),
        )

    def _parse_pdf(
        self,
        source: RegisteredProjectSource,
        path: Path,
    ) -> ParsedDocument:
        """Extract real per-page text via pypdf; flag scanned PDFs honestly as ocr_required."""
        try:
            reader = PdfReader(str(path))
        except Exception:
            return ParsedDocument(
                source=source,
                status="unsupported",
                spans=(),
                notes="Malformed or unreadable PDF document.",
            )

        spans: list[SourceSpan] = []
        missing_pages: list[int] = []
        extracted_visuals: list[ExtractedVisualAsset] = []
        vector_pages: list[int] = []
        fig_dir = path.parent / f"{source.source_id}_figures"
        fig_counter = 0

        for page_idx, page in enumerate(reader.pages, start=1):
            raw_text = (page.extract_text() or "").strip()
            if not raw_text:
                missing_pages.append(page_idx)
            else:
                for p_idx, block in enumerate(
                    [b.strip() for b in raw_text.split("\n\n") if b.strip()],
                    start=1,
                ):
                    loc = f"pdf:p{page_idx}:para{p_idx}"
                    spans.append(
                        SourceSpan(
                            span_id=f"{source.source_id}:{loc}",
                            source_id=source.source_id,
                            source_version=source.version,
                            page_number=page_idx,
                            paragraph_number=p_idx,
                            original_location=loc,
                            text=block,
                            excerpt_sha256=compute_bytes_sha256(block.encode("utf-8")),
                        )
                    )

            # Extract embedded raster images on this PDF page (with Pillow-free XObject fallback)
            page_img_count = 0
            extracted_page_imgs: list[tuple[bytes, str]] = []
            try:
                for img_obj in list(page.images):
                    data = getattr(img_obj, "data", b"") or b""
                    if data:
                        raw_name = getattr(img_obj, "name", "") or "img.png"
                        ext = Path(raw_name).suffix.lower()
                        if ext not in (".png", ".jpg", ".jpeg"):
                            ext = ".png"
                        extracted_page_imgs.append((data, ext))
            except Exception:
                extracted_page_imgs = []

            if not extracted_page_imgs:
                extracted_page_imgs = _extract_pdf_xobject_images(page)

            for img_bytes, img_ext in extracted_page_imgs:
                fig_counter += 1
                page_img_count += 1
                fig_dir.mkdir(parents=True, exist_ok=True)
                img_sha = compute_bytes_sha256(img_bytes)
                safe_name = f"pdf_p{page_idx}_fig_{fig_counter}_{img_sha[:10]}{img_ext}"
                out_file = fig_dir / safe_name
                out_file.write_bytes(img_bytes)
                extracted_visuals.append(
                    ExtractedVisualAsset(
                        asset_id=f"{source.source_id}:pdf:p{page_idx}:fig:{fig_counter}",
                        parent_source_id=source.source_id,
                        parent_source_version=source.version,
                        parent_file_sha256=source.sha256,
                        figure_number=str(fig_counter),
                        file_name=safe_name,
                        media_type=_VISION_MEDIA_TYPES.get(img_ext, "image/png"),
                        image_sha256=img_sha,
                        storage_ref=str(out_file),
                        page_number=page_idx,
                        document_location=f"pdf:p{page_idx}:img:{page_img_count}",
                        extraction_kind="pdf_raster",
                    )
                )

            # Detect vector technical drawing operators on pages without raster images
            if page_img_count == 0:
                try:
                    content_stream = page.get_contents()
                    raw_stream = (
                        content_stream.get_data() if content_stream is not None else b""
                    )
                except Exception:
                    raw_stream = b""
                vec_hits = sum(
                    1
                    for op in (b" m\n", b" l\n", b" re\n", b" c\n", b" S\n", b" f\n")
                    if op in raw_stream
                )
                if vec_hits >= 2:
                    vector_pages.append(page_idx)

        has_tesseract = shutil.which("tesseract") is not None
        has_pdftoppm = shutil.which("pdftoppm") is not None
        if missing_pages and has_tesseract and has_pdftoppm:
            remaining_missing: list[int] = []
            with tempfile.TemporaryDirectory(prefix="patent_ocr_") as ocr_dir:
                for page_idx in missing_pages:
                    prefix = str(Path(ocr_dir) / f"page_{page_idx}")
                    render = subprocess.run(
                        [
                            "pdftoppm",
                            "-png",
                            "-f",
                            str(page_idx),
                            "-l",
                            str(page_idx),
                            str(path),
                            prefix,
                        ],
                        capture_output=True,
                        check=False,
                    )
                    imgs = sorted(Path(ocr_dir).glob(f"page_{page_idx}*.png"))
                    if render.returncode != 0 or not imgs:
                        remaining_missing.append(page_idx)
                        continue
                    ocr = subprocess.run(
                        ["tesseract", str(imgs[0]), "stdout", "--psm", "6"],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    ocr_text = (ocr.stdout or "").strip()
                    if ocr.returncode != 0 or not ocr_text:
                        remaining_missing.append(page_idx)
                        continue
                    loc = f"pdf:p{page_idx}:ocr"
                    spans.append(
                        SourceSpan(
                            span_id=f"{source.source_id}:{loc}",
                            source_id=source.source_id,
                            source_version=source.version,
                            page_number=page_idx,
                            paragraph_number=1,
                            original_location=loc,
                            text=ocr_text,
                            excerpt_sha256=compute_bytes_sha256(ocr_text.encode("utf-8")),
                        )
                    )
            missing_pages = remaining_missing

        # Render vector-drawing pages locally via pdftoppm if available
        if vector_pages and has_pdftoppm:
            fig_dir.mkdir(parents=True, exist_ok=True)
            for vp in vector_pages:
                prefix = str(fig_dir / f"pdf_vec_p{vp}")
                rnd = subprocess.run(
                    ["pdftoppm", "-png", "-f", str(vp), "-l", str(vp), str(path), prefix],
                    capture_output=True,
                    check=False,
                )
                rendered = sorted(fig_dir.glob(f"pdf_vec_p{vp}*.png"))
                if rnd.returncode == 0 and rendered:
                    fig_counter += 1
                    rbytes = rendered[0].read_bytes()
                    extracted_visuals.append(
                        ExtractedVisualAsset(
                            asset_id=f"{source.source_id}:pdf:p{vp}:vec:{fig_counter}",
                            parent_source_id=source.source_id,
                            parent_source_version=source.version,
                            parent_file_sha256=source.sha256,
                            figure_number=str(fig_counter),
                            file_name=rendered[0].name,
                            media_type="image/png",
                            image_sha256=compute_bytes_sha256(rbytes),
                            storage_ref=str(rendered[0]),
                            page_number=vp,
                            document_location=f"pdf:p{vp}:vector",
                            extraction_kind="pdf_vector_region",
                        )
                    )

        vec_note = (
            f" Vector drawing page(s) detected: {vector_pages}."
            if vector_pages
            else ""
        )
        vis_note = (
            f" Extracted {len(extracted_visuals)} embedded visual figure(s)."
            if extracted_visuals
            else ""
        )

        if spans and missing_pages:
            return ParsedDocument(
                source=source,
                status="partial_ocr_required",
                spans=tuple(spans),
                missing_text_pages=tuple(missing_pages),
                extracted_visuals=tuple(extracted_visuals),
                vector_drawing_pages=tuple(vector_pages),
                notes=(
                    f"Extracted {len(spans)} spans; pages {missing_pages} have no text layer "
                    f"and require OCR.{vis_note}{vec_note}"
                ),
            )

        if spans:
            return ParsedDocument(
                source=source,
                status="parsed",
                spans=tuple(spans),
                extracted_visuals=tuple(extracted_visuals),
                vector_drawing_pages=tuple(vector_pages),
                notes=(
                    f"Extracted {len(spans)} spans across {len(reader.pages)} PDF pages."
                    f"{vis_note}{vec_note}"
                ),
            )

        return ParsedDocument(
            source=source,
            status="ocr_required",
            spans=(),
            missing_text_pages=tuple(missing_pages),
            extracted_visuals=tuple(extracted_visuals),
            vector_drawing_pages=tuple(vector_pages),
            notes=(
                "PDF contains no extractable text layer (scanned document). "
                + (
                    "Local tesseract binary detected; run OCR pipeline before extraction."
                    if has_tesseract
                    else "No local OCR engine (tesseract) installed; document is NOT marked parsed."
                )
                + vis_note
                + vec_note
            ),
        )

    def _parse_ascii_cad(
        self,
        source: RegisteredProjectSource,
        path: Path,
        ext: str,
    ) -> ParsedDocument:
        """Extract traceable entity/layer/text metadata from ASCII DXF/STL/SVG CAD files."""
        raw = path.read_text(encoding="utf-8", errors="replace")
        spans: list[SourceSpan] = []
        if ext == ".svg":
            labels = re.findall(r"<text[^>]*>([^<]+)</text>", raw, flags=re.IGNORECASE)
            for idx, lbl in enumerate([x.strip() for x in labels if x.strip()], start=1):
                loc = f"svg:text:{idx}"
                spans.append(
                    SourceSpan(
                        span_id=f"{source.source_id}:{loc}",
                        source_id=source.source_id,
                        source_version=source.version,
                        original_location=loc,
                        text=lbl,
                        excerpt_sha256=compute_bytes_sha256(lbl.encode("utf-8")),
                    )
                )
        elif ext == ".stl":
            solids = re.findall(r"^\s*solid\s+(.+)$", raw, flags=re.MULTILINE | re.IGNORECASE)
            facets = len(re.findall(r"^\s*facet\s+normal", raw, flags=re.MULTILINE | re.IGNORECASE))
            summary = (
                f"ASCII STL solid(s): {', '.join(s.strip() for s in solids) or 'unnamed'}; "
                f"facets={facets}"
            )
            spans.append(
                SourceSpan(
                    span_id=f"{source.source_id}:stl:1",
                    source_id=source.source_id,
                    source_version=source.version,
                    original_location="stl:summary",
                    text=summary,
                    excerpt_sha256=compute_bytes_sha256(summary.encode("utf-8")),
                )
            )
        elif ext == ".dxf":
            lines = [ln.strip() for ln in raw.splitlines()]
            entities: list[str] = []
            dxf_types = {"LINE", "CIRCLE", "ARC", "TEXT", "MTEXT", "INSERT"}
            for i, ln in enumerate(lines[:-1]):
                if ln == "0" and lines[i + 1] in dxf_types:
                    entities.append(lines[i + 1])
            text_vals = [
                lines[i + 1]
                for i, ln in enumerate(lines[:-1])
                if ln == "1" and lines[i + 1]
            ]
            summary = (
                f"DXF entities={len(entities)}; annotations={', '.join(text_vals[:20]) or 'none'}"
            )
            spans.append(
                SourceSpan(
                    span_id=f"{source.source_id}:dxf:1",
                    source_id=source.source_id,
                    source_version=source.version,
                    original_location="dxf:summary",
                    text=summary,
                    excerpt_sha256=compute_bytes_sha256(summary.encode("utf-8")),
                )
            )
        return ParsedDocument(
            source=source,
            status="cad_parsed_metadata",
            spans=tuple(spans),
            notes=f"Parsed ASCII CAD metadata ({ext}) with {len(spans)} traceable span(s).",
        )


_VISION_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


def compare_with_text(
    observations: tuple[VisualElementObservation, ...],
    known_elements: tuple[dict[str, Any], ...],
    *,
    figure_number: str,
) -> tuple[tuple[VisualElementObservation, ...], tuple[CrossModalComparisonFinding, ...]]:
    """Match what a drawing shows with the elements of the text, by number and then by name."""
    findings: list[CrossModalComparisonFinding] = []
    text_by_ref: dict[str, dict[str, Any]] = {}
    text_by_name: dict[str, dict[str, Any]] = {}
    own_names = [normalize_search_key(el.get("canonical_name")) or "" for el in known_elements]
    for el in known_elements:
        for name in (el.get("canonical_name"), *(el.get("aliases") or ())):
            if key := normalize_search_key(name):
                text_by_name.setdefault(key, el)
        for r in el.get("reference_numbers") or ():
            text_by_ref[str(r).strip()] = el

    matched_el_ids: set[str] = set()
    reconciled_obs: list[VisualElementObservation] = []
    f_idx = 0
    for obs in observations:
        ref = (obs.reference_number or "").strip()
        matched_el = text_by_ref.get(ref) if ref else None
        if matched_el is None and not ref:
            plain = re.sub(r"\([^)]*\)", " ", obs.label)
            key = normalize_search_key(plain) or ""
            matched_el = text_by_name.get(key)
            # "kanatçık" fits both the rotating and the fixed vane: leave it to the expert.
            if matched_el is not None and key != normalize_search_key(
                matched_el.get("canonical_name")
            ):
                stem = key[:-1] if len(key) > 4 else key
                sharing = [n for n in own_names if stem in n]
                if len(sharing) > 1:
                    matched_el = None
        if matched_el is not None:
            matched_el_ids.add(str(matched_el["element_id"]))
            obs = VisualElementObservation.model_validate(
                {
                    **obs.model_dump(mode="python"),
                    "matched_element_id": matched_el["element_id"],
                }
            )
            f_idx += 1
            findings.append(
                CrossModalComparisonFinding(
                    finding_id=f"cm-{f_idx}",
                    kind="matched",
                    description=(
                        f"Fig. {figure_number} ref ({ref or 'none'}) matches text element "
                        f"'{matched_el['canonical_name']}'."
                    ),
                    related_element_id=str(matched_el["element_id"]),
                    figure_number=figure_number,
                    requires_expert_review=False,
                )
            )
        else:
            f_idx += 1
            findings.append(
                CrossModalComparisonFinding(
                    finding_id=f"cm-{f_idx}",
                    kind="visual_only_unmentioned_in_text",
                    description=(
                        f"Fig. {figure_number} contains visual element '{obs.label}' "
                        f"(ref={ref or 'none'}) not matched in text analysis."
                    ),
                    figure_number=figure_number,
                    requires_expert_review=True,
                )
            )

        if obs.certainty == "uncertain":
            f_idx += 1
            findings.append(
                CrossModalComparisonFinding(
                    finding_id=f"cm-{f_idx}",
                    kind="uncertain_localization",
                    description=(
                        f"Localization of '{obs.label}' in Fig. {figure_number} is uncertain "
                        "and must NOT be treated as a confirmed visual fact."
                    ),
                    related_element_id=obs.matched_element_id,
                    figure_number=figure_number,
                    requires_expert_review=True,
                )
            )
        reconciled_obs.append(obs)

    for el in known_elements:
        eid = str(el["element_id"])
        if eid not in matched_el_ids:
            f_idx += 1
            findings.append(
                CrossModalComparisonFinding(
                    finding_id=f"cm-{f_idx}",
                    kind="text_only_missing_in_figure",
                    description=(
                        f"Text element '{el.get('canonical_name')}' ({eid}) was not "
                        f"localized in Fig. {figure_number}."
                    ),
                    related_element_id=eid,
                    figure_number=figure_number,
                    requires_expert_review=True,
                )
            )
    return tuple(reconciled_obs), tuple(findings)


class VisualAnalysisService:
    """Analyze real image drawings via Vision-capable LLMGateway & reconcile against text."""


    def __init__(self, gateway: LLMGateway, provider_key: str = "mock") -> None:
        self._gateway = gateway
        self._provider_key = provider_key

    def analyze_drawing(
        self,
        *,
        project_key: str,
        actor_id: str,
        classification: DataClassification,
        source_id: str,
        source_sha256: str,
        file_name: str,
        storage_ref: str | None = None,
        image_bytes: bytes | None = None,
        source_version: int = 1,
        figure_number: str = "1",
        known_elements: tuple[dict[str, Any], ...] = (),
        caption_or_hints: str = "",
    ) -> VisualDrawingAnalysis:
        """Load & verify real image bytes, send to Vision LLMGateway, reconcile with text."""
        ext = Path(file_name).suffix.lower()
        media_type = _VISION_MEDIA_TYPES.get(ext)
        if media_type is None:
            raise ValueError(
                f"Visual analysis requires a registered image file (.png, .jpg, .jpeg); "
                f"got '{file_name}'."
            )

        if image_bytes is None:
            if not storage_ref:
                raise ValueError("Visual analysis requires storage_ref or image_bytes.")
            img_path = Path(storage_ref)
            if not img_path.is_file():
                raise ValueError(f"Registered visual file not found: '{source_id}'.")
            image_bytes = img_path.read_bytes()

        if not image_bytes:
            raise ValueError("Image file is empty.")

        actual_sha = compute_bytes_sha256(image_bytes)
        if actual_sha != source_sha256:
            raise ValueError(
                f"Visual source SHA-256 mismatch for '{source_id}'."
            )

        attachment = ImageAttachment(
            media_type=media_type,
            base64_data=base64.b64encode(image_bytes).decode("ascii"),
            sha256=actual_sha,
            label=file_name,
        )

        el_summary = "\n".join(
            f"- {e.get('element_id')}: {e.get('canonical_name')} "
            f"(refs={e.get('reference_numbers', [])})"
            for e in known_elements
        )
        prompt = load_prompt("visual_analysis")
        req = LLMRequest(
            prompt_version=prompt.label,
            system_prompt=prompt.text,
            user_prompt=(
                f"Figure: {figure_number}\nFile: {file_name}\n"
                f"Hints: {caption_or_hints}\nKnown text elements:\n{el_summary}"
            ),
            output_schema_name="VisualAnalysisOutput",
            images=(attachment,),
        )
        # Never swallow provider/vision/security errors into a fake fallback!
        out, resp = self._gateway.invoke_structured(
            provider_key=self._provider_key,
            request=req,
            response_model=VisualAnalysisOutput,
            actor_id=actor_id,
            project_key=project_key,
            classification=classification,
        )
        observations = list(out.observations)
        relations = list(out.relations)
        provider_id = resp.provider_id
        model_id = resp.model_id
        is_mock = resp.is_mock

        reconciled_obs, findings = compare_with_text(
            tuple(observations), known_elements, figure_number=figure_number
        )

        return VisualDrawingAnalysis(
            source_id=source_id,
            source_sha256=actual_sha,
            source_version=source_version,
            figure_number=figure_number,
            observations=reconciled_obs,
            relations=tuple(relations),
            cross_modal_findings=findings,
            provider_id=provider_id,
            model_id=model_id,
            is_mock=is_mock,
        )


# ---------------------------------------------------------------------------
# Meeting-Aligned Research Report Structured Conclusions (Section 3.2)
# ---------------------------------------------------------------------------


class ResearchReportConclusions(RawSourceModel):
    """Structured expert conclusions extracted from an authoritative Research Report."""

    source_id: NonEmptyString
    source_version: PositiveInteger = 1
    technical_problem: str | None = None
    technical_solution: str | None = None
    technical_effect: str | None = None
    prior_art_disclosed_features: tuple[str, ...] = ()
    distinguishing_features: tuple[str, ...] = ()
    protected_features: tuple[str, ...] = ()
    independent_claim_features: tuple[str, ...] = ()
    dependent_claim_features: tuple[str, ...] = ()
    expert_reasoning: tuple[str, ...] = ()
    prior_art_references: tuple[str, ...] = ()
    uncertainties: tuple[str, ...] = ()
    evidence_span_ids: tuple[str, ...] = ()


def suggest_document_role(file_name: str, text_preview: str = "") -> str:
    """Advisory document role classifier (never overrides explicit expert role selection)."""
    fn = file_name.lower()
    txt = text_preview.lower()
    if fn.endswith((".png", ".jpg", ".jpeg", ".svg", ".dxf", ".stl", ".step", ".stp")):
        return "technical_drawing"
    if "araştırma raporu" in txt or "arastirma raporu" in txt or "research_report" in fn:
        return "research_report"
    if "soru" in txt and "cevap" in txt or "qa" in fn:
        return "inventor_qa"
    if "önceki teknik" in txt or "prior art" in txt or "prior_art" in fn or fn.startswith("d1"):
        return "prior_art_reference"
    if "tarifname" in fn or "specification" in fn:
        return "reference_specification"
    return "invention_disclosure"


def extract_research_report_conclusions(
    *,
    spans: tuple[SourceSpan, ...],
    source_id: str,
    source_version: int = 1,
) -> ResearchReportConclusions:
    """Deterministically extract explicitly stated Research Report conclusions without invention."""
    problem: str | None = None
    solution: str | None = None
    effect: str | None = None
    prior_art_feats: list[str] = []
    distinguishing: list[str] = []
    protected: list[str] = []
    ind_feats: list[str] = []
    dep_feats: list[str] = []
    reasoning: list[str] = []
    prior_refs: list[str] = []
    uncertainties: list[str] = []
    ev_spans: list[str] = []

    for sp in spans:
        for raw_line in sp.text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            low = line.replace("İ", "i").replace("I", "ı").lower()
            matched = False
            if any(k in low for k in ("teknik problem:", "technical problem:")):
                problem = line.split(":", 1)[1].strip() or problem
                matched = True
            elif any(k in low for k in ("teknik çözüm:", "teknik cozum:", "technical solution:")):
                solution = line.split(":", 1)[1].strip() or solution
                matched = True
            elif any(k in low for k in ("teknik etki:", "technical effect:")):
                effect = line.split(":", 1)[1].strip() or effect
                matched = True
            elif any(
                k in low
                for k in (
                    "önceki teknikte mevcut:",
                    "onceki teknikte mevcut:",
                    "disclosed in prior art:",
                )
            ):
                val = line.split(":", 1)[1].strip()
                if val:
                    prior_art_feats.append(val)
                matched = True
            elif any(
                k in low
                for k in ("ayırt edici özellik:", "ayirt edici ozellik:", "distinguishing feature:")
            ):
                val = line.split(":", 1)[1].strip()
                if val:
                    distinguishing.append(val)
                matched = True
            elif any(
                k in low
                for k in ("korunacak özellik:", "korunacak ozellik:", "protected feature:")
            ):
                val = line.split(":", 1)[1].strip()
                if val:
                    protected.append(val)
                matched = True
            elif any(
                k in low
                for k in ("bağımsız istem:", "bagimsiz istem:", "independent claim feature:")
            ):
                val = line.split(":", 1)[1].strip()
                if val:
                    ind_feats.append(val)
                matched = True
            elif any(
                k in low
                for k in ("bağımlı istem:", "bagimli istem:", "dependent claim feature:")
            ):
                val = line.split(":", 1)[1].strip()
                if val:
                    dep_feats.append(val)
                matched = True
            elif any(k in low for k in ("uzman gerekçesi:", "expert reasoning:")):
                val = line.split(":", 1)[1].strip()
                if val:
                    reasoning.append(val)
                matched = True
            elif any(
                k in low
                for k in ("referans patent:", "önceki teknik referansı:", "prior art reference:")
            ):
                val = line.split(":", 1)[1].strip()
                if val:
                    prior_refs.append(val)
                matched = True
            elif any(k in low for k in ("belirsizlik:", "açık karar:", "uncertainty:")):
                val = line.split(":", 1)[1].strip()
                if val:
                    uncertainties.append(val)
                matched = True
            if matched and sp.span_id not in ev_spans:
                ev_spans.append(sp.span_id)

    return ResearchReportConclusions(
        source_id=source_id,
        source_version=source_version,
        technical_problem=problem,
        technical_solution=solution,
        technical_effect=effect,
        prior_art_disclosed_features=tuple(prior_art_feats),
        distinguishing_features=tuple(distinguishing),
        protected_features=tuple(protected),
        independent_claim_features=tuple(ind_feats),
        dependent_claim_features=tuple(dep_feats),
        expert_reasoning=tuple(reasoning),
        prior_art_references=tuple(prior_refs),
        uncertainties=tuple(uncertainties),
        evidence_span_ids=tuple(ev_spans),
    )
