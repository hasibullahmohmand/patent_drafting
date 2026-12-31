"""Evaluation case loader with strict anti-leakage guards for P0257, P0485, P0271."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

from packages.domain.unsur import ImageMimeType, SourceDocument, SourceImage
from packages.rag.ingestion.validators import collapse_whitespace, normalize_turkish

DEVELOPMENT_PATENT_IDS: tuple[str, ...] = ("P0257", "P0485", "P0271")
HELDOUT_PATENT_IDS: tuple[str, ...] = ("P0209", "P0262")
SUPPORTED_PATENT_IDS: tuple[str, ...] = DEVELOPMENT_PATENT_IDS
ALL_EVALUATION_PATENT_IDS: tuple[str, ...] = DEVELOPMENT_PATENT_IDS + HELDOUT_PATENT_IDS

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
_TAG_P = f"{{{_W_NS}}}p"
_TAG_T = f"{{{_W_NS}}}t"
_TAG_TXBX = f"{{{_W_NS}}}txbxContent"
_TAG_FALLBACK = f"{{{_MC_NS}}}Fallback"

_ALWAYS_FORBIDDEN_INPUT_MARKERS: tuple[str, ...] = (
    "application_as_filed",
    "tarifname",
    "search_results",
    "consolidated",
    "expert_elements",
    "expert_references",
    "pekill",
    "patent_images",
    "unsurlu",
)

_SEARCH_REPORT_MARKERS: tuple[str, ...] = (
    "araştırma raporu",
    "arastirma raporu",
    "_raporu",
    "_enes_",
)

_FORBIDDEN_INPUT_MARKERS: tuple[str, ...] = (
    _ALWAYS_FORBIDDEN_INPUT_MARKERS + _SEARCH_REPORT_MARKERS
)

_SIGNATURE_STOP_MARKERS: tuple[str, ...] = (
    "başlıklı buluşun sahibi",
    "buluş sahibinin/sahiplerinin adı",
    "buluş sahibinin adı",
)

_BBF_TECH_START_MARKERS: tuple[str, ...] = (
    "buluş’a ilişkin bilgiler",
    "buluş'a ilişkin bilgiler",
    "buluşa ilişkin bilgiler",
    "tekniğin bilinen durumunu ve tekniğin bilinen durumundaki",
)

_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_TC_ID_RE = re.compile(r"\b\d{11}\b")


@dataclass(frozen=True)
class ExpertElement:
    """Single verbatim expert-defined Unsur from a completed patent filing."""

    name: str
    reference_number: str | None = None
    parent_reference_number: str | None = None
    source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_number": self.reference_number,
            "name": self.name,
            "parent_reference_number": self.parent_reference_number,
            "source": self.source,
        }


@dataclass(frozen=True)
class ExpertReference:
    """Independent expert ground-truth Unsur list (never passed to the LLM)."""

    patent_id: str
    title: str | None
    elements: list[ExpertElement]
    source_documents: list[str] = field(default_factory=list)
    has_explicit_hierarchy: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "patent_id": self.patent_id,
            "title": self.title,
            "has_explicit_hierarchy": self.has_explicit_hierarchy,
            "source_documents": list(self.source_documents),
            "elements": [elem.to_dict() for elem in self.elements],
        }


@dataclass(frozen=True)
class PatentEvaluationCase:
    """Strictly separated model input documents and expert reference."""

    patent_id: str
    source_documents: list[SourceDocument]
    expert_reference: ExpertReference
    input_warnings: list[str] = field(default_factory=list)
    image_inventory: list[dict[str, Any]] = field(default_factory=list)


def load_dataset_manifest(manifest_path: Path | str) -> dict[str, Any]:
    """Load and validate a frozen held-out dataset manifest.

    Enforces strict separation between development and held-out patent IDs.
    """
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {path}")

    manifest = json.loads(path.read_text(encoding="utf-8"))
    dev_ids = {str(p).strip().upper() for p in manifest.get("development_patents", DEVELOPMENT_PATENT_IDS)}
    heldout_raw = manifest.get("heldout_patents")
    if not isinstance(heldout_raw, list) or not heldout_raw:
        raise ValueError(f"Manifest {path} must define a non-empty 'heldout_patents' list.")

    heldout_ids = [
        str(item["patent_id"] if isinstance(item, dict) else item).strip().upper()
        for item in heldout_raw
    ]
    if len(set(heldout_ids)) != len(heldout_ids):
        raise ValueError(f"Manifest {path} contains duplicate patent IDs in 'heldout_patents'.")

    overlap = sorted((dev_ids | set(DEVELOPMENT_PATENT_IDS)) & set(heldout_ids))
    if overlap:
        raise ValueError(
            f"Data leakage blocked: development patent(s) listed in heldout_patents: {overlap}"
        )
    return manifest


def assert_allowed_model_input_path(
    path: Path | str,
    *,
    allow_search_reports: bool = False,
) -> None:
    """Raise ``ValueError`` if ``path`` looks like a target/post-drafting file.

    When ``allow_search_reports=True``, pre-drafting patentability search reports
    (``Araştırma Raporu`` / ``_Raporu`` / ``_Enes_araştırma``) are permitted while
    all final-filing, figure, and reference markers remain strictly blocked.
    """
    candidate = str(path)
    normalized_slash = candidate.replace("\\", "/")
    norm_tr = normalize_turkish(normalized_slash)
    norm_ascii = normalized_slash.lower()
    markers = (
        _ALWAYS_FORBIDDEN_INPUT_MARKERS
        if allow_search_reports
        else _FORBIDDEN_INPUT_MARKERS
    )
    for marker in markers:
        if normalize_turkish(marker) in norm_tr or marker.lower() in norm_ascii:
            raise ValueError(
                f"Data leakage blocked: {candidate!r} matches forbidden input marker {marker!r}."
            )


def _extract_paragraph_own_text(p_elem: ET.Element) -> str:
    """Collect text directly inside ``p_elem``, excluding nested textboxes and fallbacks."""
    parts: list[str] = []

    def walk(node: ET.Element) -> None:
        if node.tag == _TAG_FALLBACK or node.tag == _TAG_TXBX:
            return
        if node.tag == _TAG_T and node.text:
            parts.append(node.text)
            return
        for child in node:
            walk(child)

    walk(p_elem)
    return collapse_whitespace("".join(parts))


def extract_docx_paragraphs(path: Path | str) -> list[str]:
    """Extract clean paragraphs from a ``.docx`` file, skipping ``mc:Fallback``.

    Text inside ``w:txbxContent`` boxes is emitted as separate paragraphs rather
    than glued into the enclosing sentence.
    """
    docx_path = Path(path)
    if not docx_path.is_file():
        raise FileNotFoundError(f"DOCX file not found: {docx_path}")

    with zipfile.ZipFile(docx_path) as zf:
        xml_bytes = zf.read("word/document.xml")

    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []

    def visit(node: ET.Element) -> None:
        if node.tag == _TAG_FALLBACK:
            return
        if node.tag == _TAG_P:
            text = _extract_paragraph_own_text(node)
            if text:
                paragraphs.append(text)
            for child in node:
                if child.tag != _TAG_FALLBACK:
                    for txbx in child.iter(_TAG_TXBX):
                        visit_txbx(txbx)
            return
        for child in node:
            visit(child)

    def visit_txbx(txbx_node: ET.Element) -> None:
        for child in txbx_node:
            if child.tag == _TAG_FALLBACK:
                continue
            if child.tag == _TAG_P:
                text = _extract_paragraph_own_text(child)
                if text:
                    paragraphs.append(text)
            else:
                visit_txbx(child)

    visit(root)

    deduped: list[str] = []
    for para in paragraphs:
        if deduped and deduped[-1] == para:
            continue
        deduped.append(para)
    return deduped


def _mask_pii_line(text: str) -> str:
    masked = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    return _TC_ID_RE.sub("[REDACTED_ID]", masked)


def extract_bbf_text(path: Path | str) -> str:
    """Extract technical BBF content while removing inventor PII table and signatures."""
    assert_allowed_model_input_path(path)
    paragraphs = extract_docx_paragraphs(path)

    title_line: str | None = None
    start_idx: int | None = None
    end_idx = len(paragraphs)

    for idx, para in enumerate(paragraphs):
        norm = normalize_turkish(para)
        if title_line is None and norm.startswith("buluş başlığı"):
            title_line = para
        if start_idx is None and any(marker in norm for marker in _BBF_TECH_START_MARKERS):
            start_idx = idx
            continue
        if start_idx is not None and any(marker in norm for marker in _SIGNATURE_STOP_MARKERS):
            end_idx = idx
            break

    selected: list[str] = []
    if title_line:
        selected.append(title_line)
    if start_idx is not None:
        selected.extend(paragraphs[start_idx:end_idx])
    else:
        selected.extend(paragraphs[:end_idx])

    cleaned = [_mask_pii_line(line) for line in selected if line.strip()]
    return "\n\n".join(cleaned)


def _extract_notes_text(path: Path | str) -> str:
    assert_allowed_model_input_path(path)
    paragraphs = extract_docx_paragraphs(path)
    cleaned = [_mask_pii_line(line) for line in paragraphs if line.strip()]
    return "\n\n".join(cleaned)


def extract_search_report_text(path: Path | str) -> str:
    """Extract technical content from a pre-drafting ``Araştırma Raporu`` DOCX.

    Strips the TUSAŞ cover/approval header table (engineer names, titles, dates)
    by starting at the first ``ARAŞTIRMA RAPORU`` or ``YÖNETİCİ ÖZETİ`` heading
    when present, and masks any email / national-ID patterns.
    """
    assert_allowed_model_input_path(path, allow_search_reports=True)
    paragraphs = extract_docx_paragraphs(path)
    start_idx = 0
    for idx, para in enumerate(paragraphs):
        norm = normalize_turkish(para)
        if "araştırma raporu" in norm or "yönetici özeti" in norm:
            start_idx = idx
            break
    selected = [_mask_pii_line(line) for line in paragraphs[start_idx:] if line.strip()]
    return "\n\n".join(selected)


def _find_patent_folder(eval_root: Path, patent_id: str) -> Path:
    matches = sorted(
        d
        for d in eval_root.iterdir()
        if d.is_dir() and re.search(rf"(^|[^A-Za-z0-9]){re.escape(patent_id)}([^A-Za-z0-9]|$)", d.name)
    )
    if not matches:
        raise FileNotFoundError(f"Evaluation folder for {patent_id!r} not found under {eval_root}.")
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous evaluation folders for {patent_id!r}: {[m.name for m in matches]}"
        )
    return matches[0]


def load_expert_reference(
    patent_id: str,
    *,
    eval_root: Path | str = Path("data/evaluation"),
) -> ExpertReference:
    """Load the independent expert reference Unsur list for ``patent_id``."""
    refs_path = Path(eval_root) / "prepared" / "expert_references.json"
    if not refs_path.is_file():
        raise FileNotFoundError(
            f"Prepared expert references file not found: {refs_path}. "
            "Create it locally before running evaluation."
        )

    payload = json.loads(refs_path.read_text(encoding="utf-8"))
    patents_map = payload.get("patents") or {}
    if patent_id not in patents_map:
        available = ", ".join(sorted(patents_map))
        raise KeyError(
            f"Expert reference for {patent_id!r} not found in {refs_path}. Available: {available}"
        )

    entry = patents_map[patent_id]
    elements = [
        ExpertElement(
            name=str(item["name"]),
            reference_number=item.get("reference_number"),
            parent_reference_number=item.get("parent_reference_number"),
            source=item.get("source"),
        )
        for item in entry.get("elements", [])
    ]
    return ExpertReference(
        patent_id=patent_id,
        title=entry.get("title"),
        elements=elements,
        source_documents=[str(s) for s in entry.get("source_documents", [])],
        has_explicit_hierarchy=bool(entry.get("has_explicit_hierarchy", False)),
    )


def _find_matching_file(folder: Path, predicate: Any, description: str) -> Path:
    matches = sorted(p for p in folder.iterdir() if p.is_file() and predicate(p))
    if not matches:
        raise FileNotFoundError(f"Expected {description} not found in {folder}.")
    if len(matches) > 1:
        raise ValueError(
            f"Multiple candidate files for {description} in {folder}: {[m.name for m in matches]}"
        )
    return matches[0]


def _save_image_and_record(
    *,
    patent_id: str,
    document_id: str,
    source_filename: str,
    image_id: str,
    source_location: str,
    figure_label: str | None,
    relevance: str,
    raw_bytes: bytes,
    out_path: Path,
    mime_type: ImageMimeType,
    img_format: str,
    crop_top_ratio: float | None = None,
) -> tuple[SourceImage, dict[str, Any]]:
    from io import BytesIO
    from PIL import Image

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cropped = False
    with Image.open(BytesIO(raw_bytes)) as im:
        orig_w, orig_h = im.size
        if crop_top_ratio is not None:
            crop_h = max(1, int(orig_h * crop_top_ratio))
            im = im.crop((0, 0, orig_w, crop_h))
            cropped = True
            save_fmt = "JPEG" if mime_type == "image/jpeg" else "PNG"
            if save_fmt == "JPEG" and im.mode != "RGB":
                im = im.convert("RGB")
            im.save(out_path, format=save_fmt, quality=92)
            out_bytes = out_path.read_bytes()
            final_w, final_h = im.size
        else:
            out_path.write_bytes(raw_bytes)
            out_bytes = raw_bytes
            final_w, final_h = orig_w, orig_h

    sha = hashlib.sha256(out_bytes).hexdigest()
    local_path_str = str(out_path).replace("\\", "/")
    source_img = SourceImage(
        image_id=image_id,
        document_id=document_id,
        source_location=source_location,
        figure_label=figure_label,
        mime_type=mime_type,
        local_path=local_path_str,
        width=final_w,
        height=final_h,
    )
    inv_item = {
        "patent_id": patent_id,
        "document_id": document_id,
        "source_filename": source_filename,
        "image_id": image_id,
        "source_location": source_location,
        "figure_label": figure_label,
        "format": img_format,
        "mime_type": mime_type,
        "width": final_w,
        "height": final_h,
        "original_width": orig_w,
        "original_height": orig_h,
        "resized": False,
        "cropped": cropped,
        "byte_size": len(out_bytes),
        "sha256": sha,
        "relevance": relevance,
        "local_path": local_path_str,
    }
    return source_img, inv_item


def _prepare_docx_images(
    *,
    patent_id: str,
    document_id: str,
    docx_path: Path,
    specs: list[tuple[str, str, str, str | None, str]],
    out_dir: Path,
    seen_hashes: set[str],
) -> tuple[list[SourceImage], list[dict[str, Any]]]:
    """Extract selected body images from a verified pre-drafting DOCX file.

    ``specs`` items are ``(member_name, image_id, source_location, figure_label, relevance)``.
    """
    assert_allowed_model_input_path(docx_path)
    images: list[SourceImage] = []
    inventory: list[dict[str, Any]] = []
    with zipfile.ZipFile(docx_path) as zf:
        for member_name, image_id, source_loc, fig_label, relevance in specs:
            raw_bytes = zf.read(member_name)
            digest = hashlib.sha256(raw_bytes).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            ext = Path(member_name).suffix.lower()
            mime: ImageMimeType = "image/jpeg" if ext in {".jpg", ".jpeg"} else "image/png"
            out_path = out_dir / f"{image_id}{ext}"
            src_img, inv_item = _save_image_and_record(
                patent_id=patent_id,
                document_id=document_id,
                source_filename=docx_path.name,
                image_id=image_id,
                source_location=source_loc,
                figure_label=fig_label,
                relevance=relevance,
                raw_bytes=raw_bytes,
                out_path=out_path,
                mime_type=mime,
                img_format=ext.lstrip("."),
            )
            images.append(src_img)
            inventory.append(inv_item)
    return images, inventory


def prepare_patent_images(
    patent_id: str,
    *,
    eval_root: Path | str = Path("data/evaluation"),
) -> tuple[dict[str, list[SourceImage]], list[dict[str, Any]]]:
    """Extract verified pre-drafting technical images for ``patent_id``."""
    normalized_id = patent_id.strip().upper()
    root = Path(eval_root)
    folder = _find_patent_folder(root, normalized_id)
    out_dir = root / "prepared" / "images" / normalized_id

    images_by_doc: dict[str, list[SourceImage]] = {}
    inventory: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    if normalized_id == "P0257":
        bbf_path = _find_matching_file(
            folder,
            lambda p: p.suffix.lower() == ".docx" and "bbf" in p.name.lower(),
            "P0257 BBF docx",
        )
        specs = [
            ("word/media/image2.png", "P0257-IMG-01", "BBF / Tekniğin bilinen durumu", "Şekil 1 (A129 güç aktarma kesiti)", "High: gearbox cross-section showing cluster casing, bearings, gear, locknut, pump, main housing."),
            ("word/media/image3.png", "P0257-IMG-02", "BBF / Tekniğin bilinen durumu", "Şekil 2 (Durgun yağ hacmi)", "High: 3D cutaway showing trapped oil region and gearbox housings."),
            ("word/media/image4.png", "P0257-IMG-03", "BBF / Unsur 1", "BUCKETS şeması", "High: standalone bucket vane illustration."),
            ("word/media/image5.png", "P0257-IMG-04", "BBF / Unsur 1", "Kova yerleşimi detay kesiti", "High: detailed cross-section of bucket placement near bearings and gear."),
            ("word/media/image6.png", "P0257-IMG-05", "BBF / Unsur 1", "SECTION A-A (tahliye yolu)", "High: full section showing cluster casing openings, window opening, and sump path."),
            ("word/media/image7.png", "P0257-IMG-06", "BBF / Unsur 1", "Patlatılmış görünüm", "High: exploded assembly of pump, cluster casing, buckets, bearings."),
            ("word/media/image8.png", "P0257-IMG-07", "BBF / Unsur 2", "FLAT PLATES / SEPERATE BLADES", "High: alternative flat plate and curved blade geometries."),
            ("word/media/image9.png", "P0257-IMG-08", "BBF / Unsur 2", "BLADES ON A COMMON PLATE", "High: blades mounted on a common ring plate."),
            ("word/media/image10.png", "P0257-IMG-09", "BBF / Unsur 3", "SECTION G-G (CLUSTER CASING WITH GUIDES)", "High: guide-channel cluster casing plan and side view showing side port."),
        ]
        imgs, inv = _prepare_docx_images(
            patent_id=normalized_id,
            document_id="P0257-BBF",
            docx_path=bbf_path,
            specs=specs,
            out_dir=out_dir,
            seen_hashes=seen_hashes,
        )
        images_by_doc["P0257-BBF"] = imgs
        inventory.extend(inv)

    elif normalized_id == "P0485":
        bbf_pdf = _find_matching_file(
            folder,
            lambda p: p.suffix.lower() == ".pdf" and "bbf-scan" in p.name.lower(),
            "P0485 scanned BBF pdf",
        )
        assert_allowed_model_input_path(bbf_pdf)
        pdf_bytes = bbf_pdf.read_bytes()
        streams = re.findall(rb"stream\r?\n(\xff\xd8\xff.*?\xff\xd9)\r?\nendstream", pdf_bytes, flags=re.DOTALL)
        if len(streams) < 4:
            raise ValueError(f"Expected 4 scanned JPEG pages in {bbf_pdf}, found {len(streams)}.")

        bbf_imgs: list[SourceImage] = []
        img1, inv1 = _save_image_and_record(
            patent_id=normalized_id,
            document_id="P0485-BBF",
            source_filename=bbf_pdf.name,
            image_id="P0485-IMG-01",
            source_location="BBF Sayfa 3/4",
            figure_label="Şekil 1 ve Şekil 2",
            relevance="High: CAD views showing clamp assembly, elastomeric sleeves, flange, and mounting arm.",
            raw_bytes=streams[2],
            out_path=out_dir / "P0485-IMG-01.jpg",
            mime_type="image/jpeg",
            img_format="jpeg",
        )
        img2, inv2 = _save_image_and_record(
            patent_id=normalized_id,
            document_id="P0485-BBF",
            source_filename=bbf_pdf.name,
            image_id="P0485-IMG-02",
            source_location="BBF Sayfa 4/4 (üst teknik çizim kırpılmış)",
            figure_label="Şekil 3 (Üst/Alt Kelepçe Tutucu ve Arayüz)",
            relevance="High: exploded CAD view of three clamp subparts; bottom signature/PII region cropped out.",
            raw_bytes=streams[3],
            out_path=out_dir / "P0485-IMG-02.jpg",
            mime_type="image/jpeg",
            img_format="jpeg",
            crop_top_ratio=0.52,
        )
        bbf_imgs.extend([img1, img2])
        inventory.extend([inv1, inv2])
        images_by_doc["P0485-BBF"] = bbf_imgs

        notes_path = _find_matching_file(
            folder,
            lambda p: p.suffix.lower() == ".docx" and "toplant" in normalize_turkish(p.name),
            "P0485 inventor meeting notes docx",
        )
        notes_specs = [
            ("word/media/image1.png", "P0485-IMG-03", "Toplantı notları / Şekil 1", "Arka bağlayıcılar (kırmızı ok)", "High: CAD orthographics showing flange, extension arm, C-tabs, elastomeric inserts, rear fasteners."),
            ("word/media/image2.png", "P0485-IMG-04", "Toplantı notları / Şekil 2", "Eyleyici doğrultusu bağlayıcısı (mavi ok)", "High: CAD orthographics showing extension-arm fastener and nutplate."),
            ("word/media/image3.png", "P0485-IMG-05", "Toplantı notları / Montaj görünümü 1", "Rudder kaburga/gövde içi yan görünüm", "High: installed actuator, hydraulic pipes, clamp, and surrounding rib/body."),
            ("word/media/image4.png", "P0485-IMG-06", "Toplantı notları / Montaj görünümü 2", "Rudder kaburga/gövde içi izometrik", "High: isometric clearance view around actuator and pipes."),
            ("word/media/image5.png", "P0485-IMG-07", "Toplantı notları / Montaj görünümü 3", "Eksenel görünüm", "Medium: axial view showing hydraulic routing next to rib."),
            ("word/media/image6.png", "P0485-IMG-08", "Toplantı notları / Montaj görünümü 4", "Üstten/izometrik görünüm", "Medium: upper isometric view showing actuator clamp mounting."),
        ]
        n_imgs, n_inv = _prepare_docx_images(
            patent_id=normalized_id,
            document_id="P0485-NOTES",
            docx_path=notes_path,
            specs=notes_specs,
            out_dir=out_dir,
            seen_hashes=seen_hashes,
        )
        images_by_doc["P0485-NOTES"] = n_imgs
        inventory.extend(n_inv)

    elif normalized_id == "P0271":
        bbf_path = _find_matching_file(
            folder,
            lambda p: p.suffix.lower() == ".docx" and "fm.str" in p.name.lower(),
            "P0271 BBF docx",
        )
        bbf_specs = [
            ("word/media/image1.png", "P0271-IMG-01", "BBF / Bölüm D (Görsel 1)", "Optik sistem 3D ışın izleme (yakın)", "High: 3D optical ray trace showing primary mirror with central aperture, secondary mirror, intermediate image plane, rear lens groups, and image plane."),
            ("word/media/image2.png", "P0271-IMG-02", "BBF / Bölüm D (Görsel 2)", "Optik sistem 3D ışın izleme (100 mm)", "High: 3D optical layout with 100 mm scale bar showing multi-group lens stack."),
            ("word/media/image3.png", "P0271-IMG-03", "BBF / Bölüm D (Görsel 3)", "Optik sistem 3D ışın izleme (200 mm)", "High: 3D optical layout with 200 mm scale bar showing alternate zoom configuration."),
        ]
        b_imgs, b_inv = _prepare_docx_images(
            patent_id=normalized_id,
            document_id="P0271-BBF",
            docx_path=bbf_path,
            specs=bbf_specs,
            out_dir=out_dir,
            seen_hashes=seen_hashes,
        )
        images_by_doc["P0271-BBF"] = b_imgs
        inventory.extend(b_inv)

        notes_path = _find_matching_file(
            folder,
            lambda p: p.suffix.lower() == ".docx" and "me notlar" in normalize_turkish(p.name),
            "P0271 inventor interview notes docx",
        )
        notes_specs = [
            ("word/media/image1.png", "P0271-IMG-04", "Görüşme notları / Optik şema", "Referans optik diyagram (M1, M2, G1, G21, G22, G23, FP, GB)", "High: annotated optical schematic distinguishing mirrors, intermediate image plane, lens subgroups, and rear imaging group (exact duplicate image2.png skipped)."),
        ]
        n_imgs, n_inv = _prepare_docx_images(
            patent_id=normalized_id,
            document_id="P0271-NOTES",
            docx_path=notes_path,
            specs=notes_specs,
            out_dir=out_dir,
            seen_hashes=seen_hashes,
        )
        images_by_doc["P0271-NOTES"] = n_imgs
        inventory.extend(n_inv)

    elif normalized_id == "P0209":
        bbf_path = _find_matching_file(
            folder,
            lambda p: p.suffix.lower() == ".docx" and "fm.str" in p.name.lower(),
            "P0209 BBF docx",
        )
        bbf_specs = [
            (
                "word/media/image1.png",
                "P0209-IMG-01",
                "BBF / Bölüm D (Görsel 1)",
                "CATIA 3D CAD perspektif görünümü (ham, numarasız)",
                "High: raw 3D CAD model showing 4-bar sway brace linkage, rotating shaft, clamp, links, threaded pads (logo image2.png excluded).",
            ),
        ]
        b_imgs, b_inv = _prepare_docx_images(
            patent_id=normalized_id,
            document_id="P0209-BBF",
            docx_path=bbf_path,
            specs=bbf_specs,
            out_dir=out_dir,
            seen_hashes=seen_hashes,
        )
        images_by_doc["P0209-BBF"] = b_imgs
        inventory.extend(b_inv)

        qa_path = _find_matching_file(
            folder,
            lambda p: p.suffix.lower() == ".docx" and "soru" in normalize_turkish(p.name),
            "P0209 inventor Q&A docx",
        )
        qa_specs = [
            (
                "word/media/image3.png",
                "P0209-IMG-02",
                "Buluşçuya Sorular / Detay CAD kesiti",
                "Patlatılmış bağlantı detayı (numarasız)",
                "High: unnumbered CAD exploded close-up showing clamp, shaft profile, castle nut/cotter pin, link joint (annotated image4.png and .emf icons excluded to prevent drafting-label leakage).",
            ),
        ]
        q_imgs, q_inv = _prepare_docx_images(
            patent_id=normalized_id,
            document_id="P0209-QA",
            docx_path=qa_path,
            specs=qa_specs,
            out_dir=out_dir,
            seen_hashes=seen_hashes,
        )
        images_by_doc["P0209-QA"] = q_imgs
        inventory.extend(q_inv)

    elif normalized_id == "P0262":
        bbf_pdf = _find_matching_file(
            folder,
            lambda p: p.suffix.lower() == ".pdf" and "bildirim" in normalize_turkish(p.name),
            "P0262 BBF pdf",
        )
        assert_allowed_model_input_path(bbf_pdf)
        pdf_bytes = bbf_pdf.read_bytes()
        streams = re.findall(
            rb"stream\r?\n(\xff\xd8\xff.*?\xff\xd9)\r?\nendstream",
            pdf_bytes,
            flags=re.DOTALL,
        )
        if len(streams) < 4:
            raise ValueError(f"Expected 4 embedded JPEG images in {bbf_pdf}, found {len(streams)}.")

        bbf_specs = [
            (
                streams[0],
                "P0262-IMG-01",
                "BBF Sayfa 3/5 (Üst)",
                "Helikopter burun bölgesinde HADS boru yerleşimi",
                "High: aircraft forward fuselage mount showing fairing interface, L-bent pipe, and upper adjustment region.",
            ),
            (
                streams[1],
                "P0262-IMG-02",
                "BBF Sayfa 3/5 (Alt)",
                "Ayar Bölgesi 1 ve Ayar Bölgesi 2 genel görünüm",
                "High: full assembly showing fairing/interface, bent pipe, and two adjustment regions.",
            ),
            (
                streams[2],
                "P0262-IMG-03",
                "BBF Sayfa 4/5 (Üst)",
                "Ayar Bölgesi 1 yakın CAD görünümü",
                "High: close-up of cylindrical protrusion, pipe slot, and fasteners at adjustment region 1.",
            ),
            (
                streams[3],
                "P0262-IMG-04",
                "BBF Sayfa 4/5 (Alt)",
                "Ayar Bölgesi 2 yakın CAD görünümü",
                "High: close-up of upper adapter sleeve, pipe bend, and circumferential fastener holes at adjustment region 2.",
            ),
        ]
        bbf_imgs: list[SourceImage] = []
        for raw_jpg, image_id, source_loc, fig_label, relevance in bbf_specs:
            digest = hashlib.sha256(raw_jpg).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            s_img, s_inv = _save_image_and_record(
                patent_id=normalized_id,
                document_id="P0262-BBF",
                source_filename=bbf_pdf.name,
                image_id=image_id,
                source_location=source_loc,
                figure_label=fig_label,
                relevance=relevance,
                raw_bytes=raw_jpg,
                out_path=out_dir / f"{image_id}.jpg",
                mime_type="image/jpeg",
                img_format="jpeg",
            )
            bbf_imgs.append(s_img)
            inventory.append(s_inv)
        images_by_doc["P0262-BBF"] = bbf_imgs

        qa_path = _find_matching_file(
            folder,
            lambda p: p.suffix.lower() == ".docx" and "soru" in normalize_turkish(p.name),
            "P0262 inventor Q&A docx",
        )
        qa_specs = [
            (
                "word/media/image1.png",
                "P0262-IMG-05",
                "Buluşçuya Sorular / C1 3 adımlı montaj görseli",
                "1: Takma, 2: Döndürme ayarı, 3: Bağlayıcı sabitleme",
                "High: 3-step CAD montage showing pipe insertion onto protrusion, angular rotation, and fastener locking (duplicate AH-1-F hangar photos and .emf excluded).",
            ),
        ]
        q_imgs, q_inv = _prepare_docx_images(
            patent_id=normalized_id,
            document_id="P0262-QA",
            docx_path=qa_path,
            specs=qa_specs,
            out_dir=out_dir,
            seen_hashes=seen_hashes,
        )
        images_by_doc["P0262-QA"] = q_imgs
        inventory.extend(q_inv)

        ss_dir = folder / "Görseller-SSler"
        ss_specs = [
            (
                "1.jpg",
                "P0262-IMG-06",
                "Görseller-SSler / 1.jpg",
                "Kademeli yatak parçası (CAD izometrik)",
                "High: raw CAD screenshot of stepped cylindrical bearing/sleeve connecting pipe and adapter.",
            ),
            (
                "2.jpg",
                "P0262-IMG-07",
                "Görseller-SSler / 2.jpg",
                "Ayar Bölgesi 2 patlatılmış görünüm ve kelepçe",
                "High: exploded CAD view of pipe, mechanical clamp/support bracket, stepped bearing, adapter, fasteners, and HADS equipment.",
            ),
            (
                "3.jpg",
                "P0262-IMG-08",
                "Görseller-SSler / 3.jpg",
                "Helikopter gövdesi üzerinde önden montaj (HADS)",
                "High: front fuselage CAD view showing inclined pipe axis, support strut, clamp, adapter, and HADS equipment.",
            ),
            (
                "4.jpg",
                "P0262-IMG-09",
                "Görseller-SSler / 4.jpg",
                "Helikopter gövdesi üzerinde yandan montaj (HADS)",
                "High: side fuselage CAD view showing longitudinal pipe tilt, support strut, clamp, and HADS equipment.",
            ),
            (
                "7.jpg",
                "P0262-IMG-10",
                "Görseller-SSler / 7.jpg",
                "Ayar Bölgesi 1 patlatılmış görünüm ve dayanma yüzeyi",
                "High: exploded CAD view showing fairing interface, cylindrical protrusion, stepped stopping shoulder, fasteners, and pipe slot.",
            ),
        ]
        n_imgs: list[SourceImage] = []
        for fname, image_id, source_loc, fig_label, relevance in ss_specs:
            img_path = ss_dir / fname
            assert_allowed_model_input_path(img_path)
            if not img_path.is_file():
                raise FileNotFoundError(f"Expected P0262 CAD image not found: {img_path}")
            raw_bytes = img_path.read_bytes()
            digest = hashlib.sha256(raw_bytes).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            s_img, s_inv = _save_image_and_record(
                patent_id=normalized_id,
                document_id="P0262-NOTES",
                source_filename=f"Görseller-SSler/{fname}",
                image_id=image_id,
                source_location=source_loc,
                figure_label=fig_label,
                relevance=relevance,
                raw_bytes=raw_bytes,
                out_path=out_dir / f"{image_id}.jpg",
                mime_type="image/jpeg",
                img_format="jpeg",
            )
            n_imgs.append(s_img)
            inventory.append(s_inv)
        images_by_doc["P0262-NOTES"] = n_imgs

    return images_by_doc, inventory


def load_patent_evaluation_case(
    patent_id: str,
    *,
    eval_root: Path | str = Path("data/evaluation"),
    include_images: bool = False,
    include_search_report: bool = False,
) -> PatentEvaluationCase:
    """Load strictly separated pre-drafting inputs and expert reference for one patent."""
    normalized_id = patent_id.strip().upper()
    if normalized_id not in ALL_EVALUATION_PATENT_IDS:
        raise ValueError(
            f"Unsupported patent_id {patent_id!r}. Supported: {', '.join(ALL_EVALUATION_PATENT_IDS)}"
        )

    root = Path(eval_root)
    folder = _find_patent_folder(root, normalized_id)
    expert_ref = load_expert_reference(normalized_id, eval_root=root)

    images_by_doc: dict[str, list[SourceImage]] = {}
    image_inventory: list[dict[str, Any]] = []
    if include_images:
        images_by_doc, image_inventory = prepare_patent_images(normalized_id, eval_root=root)

    source_docs: list[SourceDocument] = []
    warnings: list[str] = []

    if normalized_id == "P0257":
        bbf_path = _find_matching_file(
            folder,
            lambda p: p.suffix.lower() == ".docx" and "bbf" in p.name.lower(),
            "P0257 BBF docx",
        )
        qa_path = _find_matching_file(
            folder,
            lambda p: p.suffix.lower() == ".docx" and "soru" in normalize_turkish(p.name),
            "P0257 inventor Q&A docx",
        )
        source_docs.append(
            SourceDocument(
                document_id=f"{normalized_id}-BBF",
                document_type="bbf",
                title="Buluş Bildirim Formu (FM.STR.0024T)",
                text=extract_bbf_text(bbf_path),
                metadata={"file_name": bbf_path.name, "patent_id": normalized_id},
                images=images_by_doc.get(f"{normalized_id}-BBF", []),
            )
        )
        source_docs.append(
            SourceDocument(
                document_id=f"{normalized_id}-QA",
                document_type="inventor_notes",
                title="Buluşçu ile Soru Cevap",
                text=_extract_notes_text(qa_path),
                metadata={"file_name": qa_path.name, "patent_id": normalized_id},
                images=images_by_doc.get(f"{normalized_id}-QA", []),
            )
        )
        warnings.append(
            "P0257 BBF technical images attached (non-body logo and EMF icons excluded)."
            if include_images
            else "P0257 BBF contains embedded diagrams/callouts whose visual layout is not sent as images in this text-only baseline."
        )

    elif normalized_id == "P0485":
        bbf_txt_path = root / "prepared" / "P0485_BBF_scan_verbatim.txt"
        assert_allowed_model_input_path(bbf_txt_path)
        if not bbf_txt_path.is_file():
            raise FileNotFoundError(
                f"Prepared verbatim transcript for scanned P0485 BBF not found: {bbf_txt_path}"
            )
        notes_path = _find_matching_file(
            folder,
            lambda p: p.suffix.lower() == ".docx" and "toplant" in normalize_turkish(p.name),
            "P0485 inventor meeting notes docx",
        )
        source_docs.append(
            SourceDocument(
                document_id=f"{normalized_id}-BBF",
                document_type="bbf",
                title="Buluş Bildirim Formu (Scanned PDF verbatim transcript)",
                text=bbf_txt_path.read_text(encoding="utf-8").strip(),
                metadata={
                    "file_name": "BBF-scan_2023-01-18-16-58-47.pdf",
                    "prepared_transcript": bbf_txt_path.name,
                    "patent_id": normalized_id,
                },
                images=images_by_doc.get(f"{normalized_id}-BBF", []),
            )
        )
        source_docs.append(
            SourceDocument(
                document_id=f"{normalized_id}-NOTES",
                document_type="inventor_notes",
                title="Buluşçu ile Toplantı Notları",
                text=_extract_notes_text(notes_path),
                metadata={"file_name": notes_path.name, "patent_id": normalized_id},
                images=images_by_doc.get(f"{normalized_id}-NOTES", []),
            )
        )
        warnings.append(
            "P0485 BBF scanned PDF pages 3-4 (page 4 signature area cropped out) and meeting notes CAD images attached."
            if include_images
            else "P0485 BBF source is a 4-page scanned PDF loaded from local verbatim text transcription; diagrams are not sent as images."
        )

    elif normalized_id == "P0271":
        bbf_path = _find_matching_file(
            folder,
            lambda p: p.suffix.lower() == ".docx" and "fm.str" in p.name.lower(),
            "P0271 BBF docx",
        )
        notes_path = _find_matching_file(
            folder,
            lambda p: p.suffix.lower() == ".docx" and "me notlar" in normalize_turkish(p.name),
            "P0271 inventor interview notes docx",
        )
        source_docs.append(
            SourceDocument(
                document_id=f"{normalized_id}-BBF",
                document_type="bbf",
                title="Buluş Bildirim Formu (FM.STR.0024T)",
                text=extract_bbf_text(bbf_path),
                metadata={"file_name": bbf_path.name, "patent_id": normalized_id},
                images=images_by_doc.get(f"{normalized_id}-BBF", []),
            )
        )
        source_docs.append(
            SourceDocument(
                document_id=f"{normalized_id}-NOTES",
                document_type="inventor_notes",
                title="Buluşçu ile Görüşme Notları",
                text=_extract_notes_text(notes_path),
                metadata={"file_name": notes_path.name, "patent_id": normalized_id},
                images=images_by_doc.get(f"{normalized_id}-NOTES", []),
            )
        )
        warnings.append(
            "P0271 BBF 3D optical ray traces and unique meeting-notes schematic attached (logo and exact duplicate skipped)."
            if include_images
            else "P0271 BBF/notes reference external optical diagrams and prior-art PDFs; only pre-drafting text documents are included in this baseline."
        )

    elif normalized_id == "P0209":
        bbf_path = _find_matching_file(
            folder,
            lambda p: p.suffix.lower() == ".docx" and "fm.str" in p.name.lower(),
            "P0209 BBF docx",
        )
        qa_path = _find_matching_file(
            folder,
            lambda p: p.suffix.lower() == ".docx" and "soru" in normalize_turkish(p.name),
            "P0209 inventor Q&A docx",
        )
        source_docs.append(
            SourceDocument(
                document_id=f"{normalized_id}-BBF",
                document_type="bbf",
                title="Buluş Bildirim Formu (FM.STR.0024T)",
                text=extract_bbf_text(bbf_path),
                metadata={"file_name": bbf_path.name, "patent_id": normalized_id},
                images=images_by_doc.get(f"{normalized_id}-BBF", []),
            )
        )
        source_docs.append(
            SourceDocument(
                document_id=f"{normalized_id}-QA",
                document_type="inventor_notes",
                title="Buluşçuya Sorular ve Cevaplar",
                text=_extract_notes_text(qa_path),
                metadata={"file_name": qa_path.name, "patent_id": normalized_id},
                images=images_by_doc.get(f"{normalized_id}-QA", []),
            )
        )
        warnings.append(
            "P0209 pre-drafting BBF + Q&A loaded. Note: Q&A contains pre-filing clarification questions referencing provisional draft numbers distinct from final patent numbering; callout-annotated image4.png and .emf icons were excluded."
            if include_images
            else "P0209 pre-drafting text loaded without images."
        )

    elif normalized_id == "P0262":
        bbf_txt_path = root / "prepared" / "P0262_BBF_verbatim.txt"
        assert_allowed_model_input_path(bbf_txt_path)
        if not bbf_txt_path.is_file():
            raise FileNotFoundError(
                f"Prepared verbatim transcript for P0262 BBF PDF not found: {bbf_txt_path}"
            )
        notes_path = _find_matching_file(
            folder,
            lambda p: p.suffix.lower() == ".docx" and "notlar" in normalize_turkish(p.name),
            "P0262 inventor meeting notes docx",
        )
        qa_path = _find_matching_file(
            folder,
            lambda p: p.suffix.lower() == ".docx" and "soru" in normalize_turkish(p.name),
            "P0262 inventor Q&A docx",
        )
        source_docs.append(
            SourceDocument(
                document_id=f"{normalized_id}-BBF",
                document_type="bbf",
                title="Buluş Bildirim Formu (FM.STR.0021T PDF verbatim transcript)",
                text=bbf_txt_path.read_text(encoding="utf-8").strip(),
                metadata={
                    "file_name": "Dış Bölge Ekipmanları için Ayarlanabilir Boru Montaj Tasarımı Buluş Bildirim Formu.pdf",
                    "prepared_transcript": bbf_txt_path.name,
                    "patent_id": normalized_id,
                },
                images=images_by_doc.get(f"{normalized_id}-BBF", []),
            )
        )
        source_docs.append(
            SourceDocument(
                document_id=f"{normalized_id}-NOTES",
                document_type="inventor_notes",
                title="Buluşçu ile Görüşme Notları",
                text=_extract_notes_text(notes_path),
                metadata={"file_name": notes_path.name, "patent_id": normalized_id},
                images=images_by_doc.get(f"{normalized_id}-NOTES", []),
            )
        )
        source_docs.append(
            SourceDocument(
                document_id=f"{normalized_id}-QA",
                document_type="inventor_notes",
                title="Buluşçuya Sorular - Cevap",
                text=_extract_notes_text(qa_path),
                metadata={"file_name": qa_path.name, "patent_id": normalized_id},
                images=images_by_doc.get(f"{normalized_id}-QA", []),
            )
        )
        warnings.append(
            "P0262 BBF PDF JPEGs (4), Q&A 3-step CAD montage (1), and raw unnumbered CATIA screenshots from Görseller-SSler (5) attached; AH-1-F prior-art hangar photos, near-duplicate 5.jpg/6.jpg, generic axis diagram, and .emf icons excluded."
            if include_images
            else "P0262 pre-drafting text loaded without images."
        )

    if include_search_report:
        report_path = _find_matching_file(
            folder,
            lambda p: (
                p.suffix.lower() == ".docx"
                and "rapor" in normalize_turkish(p.name)
                and "enes" not in normalize_turkish(p.name)
            ),
            f"{normalized_id} Araştırma Raporu docx",
        )
        attached_reports = [report_path.name]
        source_docs.append(
            SourceDocument(
                document_id=f"{normalized_id}-SEARCH-REPORT",
                document_type="search_report",
                title="Araştırma Raporu (Pre-drafting patentability report)",
                text=extract_search_report_text(report_path),
                metadata={"file_name": report_path.name, "patent_id": normalized_id},
                images=[],
            )
        )
        if normalized_id == "P0262":
            enes_path = _find_matching_file(
                folder,
                lambda p: p.suffix.lower() == ".docx" and "enes" in normalize_turkish(p.name),
                "P0262 Enes ek araştırma docx",
            )
            attached_reports.append(enes_path.name)
            source_docs.append(
                SourceDocument(
                    document_id=f"{normalized_id}-SEARCH-NOTES",
                    document_type="search_report",
                    title="Ek Araştırma ve Arama Stratejisi",
                    text=extract_search_report_text(enes_path),
                    metadata={"file_name": enes_path.name, "patent_id": normalized_id},
                    images=[],
                )
            )
        warnings.append(
            f"Pre-drafting search report(s) attached (PII cover table stripped): {', '.join(attached_reports)}."
        )

    return PatentEvaluationCase(
        patent_id=normalized_id,
        source_documents=source_docs,
        expert_reference=expert_ref,
        input_warnings=warnings,
        image_inventory=image_inventory,
    )
