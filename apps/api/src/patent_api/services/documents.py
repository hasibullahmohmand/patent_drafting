"""Uploaded invention documents (local only, under ``data/uploads/``): extraction and preview.

Accepted files: PDF, DOCX, TXT, MD, PNG, JPG. Roles: invention disclosure form (BBF), research report,
technical drawings, inventor Q&A, additional technical documents. Final patents are never accepted
(they are never generation inputs).

Extraction reuses the project's document-preparation modules:

* PDF  -> ``rag.documents.pdf_extractor`` (page-positioned text blocks, embedded images, scanned-page
  renders, administrative-page detection, personal-data redaction);
* DOCX -> ``rag.documents.docx_extractor`` (paragraphs, headings, tables, images with captions);
* PNG/JPG -> stored as a figure;
* OCR: scanned PDF pages and images are read with a local OCR engine (RapidOCR, ONNX, runs on this
  machine; nothing is sent anywhere). Its default models target Chinese/English: Turkish diacritics may be
  lost, so OCR text is shown separately and labelled, and it is used for reference labels, not as
  verbatim evidence.

Figure captions ("Şekil 1 ..." / "Figure 1 ...") are linked to the images on the same page (PDF) or
by the extractor's caption look-ahead (DOCX); each figure gets a ``figure_id``.

The uploader states the data classification. The default is ``corporate_confidential``: the OpenRouter
adapter refuses such inputs before any network access, so a corporate document can be previewed and
explored locally but never sent to an external model.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from pathlib import Path

from graphs.drafting import e2e_checks as C
from models.base import DataClassification
from patent_api.config import UPLOAD_DIR

MAX_BYTES = 25_000_000
ALLOWED_EXT = (".pdf", ".docx", ".txt", ".md", ".png", ".jpg", ".jpeg")
UPLOAD_ROLES = {
    "invention_disclosure_form": "BBF (invention disclosure form)",
    "research_report": "Research report",
    "technical_drawings": "Technical drawings",
    "inventor_qa": "Inventor Q&A",
    "other_supporting": "Additional technical documents",
}
PRIMARY_ROLES = ("invention_disclosure_form", "research_report")  # main text source of the invention analysis
SUPPLEMENTARY_ROLES = ("inventor_qa", "other_supporting")       # appended as additional current-invention text
_CAPTION = re.compile(r"^\s*(şekil|sekil|figure|fig\.)\s*(\d+[a-zA-Z]?)\b(.*)", re.IGNORECASE)
_ocr_lock = threading.Lock()
_ocr_engine = None


def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "cp1254", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("cannot decode text")


def ocr_status() -> dict:
    try:
        import rapidocr_onnxruntime  # noqa: F401

        return {"engine": "rapidocr_onnxruntime (local ONNX)", "available": True,
                "note": "default models target Chinese/English; Turkish diacritics may be lost"}
    except Exception as exc:  # noqa: BLE001
        return {"engine": None, "available": False, "note": f"no local OCR engine: {type(exc).__name__}"}


def run_ocr(image_path: Path) -> dict:
    """Local OCR of one image: lines with confidence and boxes (pixel coordinates of that image)."""
    global _ocr_engine
    st = ocr_status()
    if not st["available"]:
        return {"status": "ocr_unavailable", "note": st["note"], "lines": []}
    with _ocr_lock:
        if _ocr_engine is None:
            from rapidocr_onnxruntime import RapidOCR

            _ocr_engine = RapidOCR()
        t = time.perf_counter()
        result, _ = _ocr_engine(str(image_path))
    lines = [{"text": r[1], "confidence": round(float(r[2]), 3), "box": [[round(float(x), 1), round(float(y), 1)] for x, y in r[0]]}
             for r in result or []]
    return {"status": "ocr_done", "engine": st["engine"], "seconds": round(time.perf_counter() - t, 2), "lines": lines, "note": st["note"]}


def _figure_id(caption: str | None, fallback: int) -> str:
    m = _CAPTION.match(caption or "")
    return f"Şekil {m.group(2)}" if m else f"Görsel {fallback}"


def _extract_pdf(path: Path, doc_id: str, role: str, d: Path) -> dict:
    from domain.cases import DocumentRole
    from rag.documents.pdf_extractor import extract_pdf

    drole = DocumentRole(role) if role in DocumentRole._value2member_map_ else DocumentRole.OTHER_SUPPORTING
    res = extract_pdf(path, document_id=doc_id, case_id=f"upload:{doc_id}", role=drole, cases_root=d, image_dir=d / "images")
    blocks = [{"order": b.order, "kind": "caption" if _CAPTION.match(b.text) else b.kind, "text": b.text, "page": b.page_number,
               "administrative": b.administrative, "redactions": b.redaction_count} for b in res.blocks]
    captions_by_page: dict[int, list[str]] = {}
    for b in blocks:
        if b["kind"] == "caption" and not b["administrative"]:
            captions_by_page.setdefault(b["page"], []).append(b["text"])
    images = []
    for i, im in enumerate(res.images):
        caps = captions_by_page.get(im.page_number) or []
        on_page = [x for x in res.images if x.page_number == im.page_number]
        cap = caps[on_page.index(im)] if on_page.index(im) < len(caps) else (caps[0] if len(caps) == 1 else None)
        images.append({"image_id": im.image_id, "path": im.relative_path, "page": im.page_number, "width": im.width, "height": im.height,
                       "origin": im.origin, "caption": cap, "figure_id": _figure_id(cap, i + 1),
                       "caption_link": "same_page_caption" if cap else "no_caption_found"})
    pages = [{"page": p.page_number, "chars": p.char_count, "images": p.image_count, "scanned": p.scanned_suspect, "administrative": p.administrative,
              "ocr_status": p.ocr_status} for p in res.pages]
    return {"blocks": blocks, "images": images, "pages": pages, "tables": [], "warnings": res.warnings}


def _extract_docx(path: Path, doc_id: str, role: str, d: Path) -> dict:
    from domain.cases import DocumentRole
    from rag.documents.docx_extractor import extract_docx

    drole = DocumentRole(role) if role in DocumentRole._value2member_map_ else DocumentRole.OTHER_SUPPORTING
    res = extract_docx(path, document_id=doc_id, case_id=f"upload:{doc_id}", role=drole, cases_root=d, image_dir=d / "images")
    blocks = [{"order": b.order, "kind": b.kind, "text": b.text, "page": None, "heading_path": list(b.heading_path), "administrative": b.administrative,
               "redactions": b.redaction_count} for b in res.blocks]
    images = [{"image_id": im.image_id, "path": im.relative_path, "page": None, "width": im.width, "height": im.height, "origin": im.origin,
               "caption": im.caption, "figure_id": _figure_id(im.caption, i + 1), "caption_link": "docx_caption" if im.caption else "no_caption_found"}
              for i, im in enumerate(res.images)]
    tables = [b for b in blocks if b["kind"] == "table"]
    return {"blocks": blocks, "images": images, "pages": [], "tables": tables, "warnings": res.warnings}


def _blocks_text(blocks: list[dict]) -> str:
    out = []
    for b in blocks:
        if b.get("administrative"):
            continue
        t = b["text"].strip()
        out.append(f"## {t}" if b["kind"] == "heading" else t)
    return "\n".join(out)


def save(filename: str, raw: bytes, role: str, classification: str, title: str | None, case_group: str | None = None) -> dict:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise ValueError(f"accepted files: {', '.join(ALLOWED_EXT)}")
    if len(raw) > MAX_BYTES:
        raise ValueError("file too large")
    if role not in UPLOAD_ROLES:
        raise ValueError(f"role must be one of {tuple(UPLOAD_ROLES)} (final patents are never generation inputs)")
    if role == "technical_drawings" and ext not in (".png", ".jpg", ".jpeg", ".pdf", ".docx"):
        raise ValueError("technical drawings must be an image, PDF or DOCX")
    cls = DataClassification(classification)
    doc_id = "doc_" + uuid.uuid4().hex[:10]
    d = UPLOAD_DIR / doc_id
    d.mkdir(parents=True, exist_ok=False)
    src = d / f"original{ext}"
    src.write_bytes(raw)
    t = time.perf_counter()
    failure = None
    try:
        ex = _extract(ext, src, raw, doc_id, role, d, title)
    except Exception as exc:  # unreadable or corrupt file: nothing is kept
        failure = type(exc).__name__
    if failure:  # cleanup outside the except block: the traceback would otherwise keep a failed PyMuPDF handle open (Windows)
        import gc
        import shutil

        gc.collect()
        shutil.rmtree(d, ignore_errors=True)
        raise ValueError(f"the file cannot be read as {ext}: {failure}")
    return _finish(ex, ext, raw, doc_id, d, filename, role, cls, title, case_group, t)


def _extract(ext, src, raw, doc_id, role, d, title) -> dict:
    if ext == ".pdf":
        ex = _extract_pdf(src, doc_id, role, d)
    elif ext == ".docx":
        ex = _extract_docx(src, doc_id, role, d)
    elif ext in (".png", ".jpg", ".jpeg"):
        (d / "images").mkdir(exist_ok=True)
        target = d / "images" / f"figure_1{ext}"
        target.write_bytes(raw)
        from PIL import Image

        with Image.open(target) as im:
            w, h = im.size
        ex = {"blocks": [], "pages": [], "tables": [], "warnings": [],
              "images": [{"image_id": f"{doc_id}_fig1", "path": target.relative_to(d).as_posix(), "page": None, "width": w, "height": h,
                          "origin": "uploaded_image", "caption": title, "figure_id": "Şekil 1", "caption_link": "upload_title" if title else "no_caption_found"}]}
    else:
        text = _decode(raw)
        ex = {"blocks": [{"order": i, "kind": "heading" if ln.startswith("#") else "paragraph", "text": ln.lstrip("# ").strip(), "page": None,
                          "administrative": False, "redactions": 0} for i, ln in enumerate(text.splitlines()) if ln.strip()],
              "images": [], "pages": [], "tables": [], "warnings": []}
    return ex


_SPACES = re.compile(r"[\u00a0\u2007\u202f\u2009]")


def _finish(ex, ext, raw, doc_id, d, filename, role, cls, title, case_group, t) -> dict:
    for b in ex["blocks"]:  # PDF fonts often encode spaces as non-breaking spaces; evidence matching needs plain spaces
        b["text"] = _SPACES.sub(" ", b["text"])
    for im in ex["images"]:
        if im.get("caption"):
            im["caption"] = _SPACES.sub(" ", im["caption"])
    # OCR (local): scanned PDF pages, uploaded images and embedded figures (reference labels in drawings)
    for im in ex["images"]:
        if Path(im["path"]).suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
            im["ocr"] = run_ocr(d / im["path"])
        else:
            im["ocr"] = {"status": "not_run_unsupported_image_format", "lines": []}
    text = _blocks_text(ex["blocks"]) if ext not in (".txt", ".md") else _decode(raw)
    (d / "text.txt").write_text(text, encoding="utf-8")
    (d / "extraction.json").write_text(json.dumps(ex, ensure_ascii=False, indent=1), encoding="utf-8")
    meta = {"document_id": doc_id, "filename": filename, "file_type": ext.lstrip("."), "role": role, "role_label": UPLOAD_ROLES[role],
            "data_classification": cls.value, "title": title or None, "case_group": case_group or None,
            "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "chars": len(text), "uploaded_at": time.time(),
            "extraction_seconds": round(time.perf_counter() - t, 2),
            "counts": {"blocks": len(ex["blocks"]), "tables": len(ex["tables"]), "images": len(ex["images"]), "pages": len(ex["pages"]),
                       "scanned_pages": sum(1 for p in ex["pages"] if p.get("scanned")), "captions": sum(1 for i in ex["images"] if i.get("caption"))},
            "external_calls_allowed": cls.value in ("synthetic", "public_authorized"),
            "usable_as_primary_text": role in PRIMARY_ROLES and bool(text.strip())}
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def list_documents() -> list[dict]:
    if not UPLOAD_DIR.exists():
        return []
    return [json.loads(m.read_text(encoding="utf-8")) for m in sorted(UPLOAD_DIR.glob("doc_*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True)]


def _dir(doc_id: str) -> Path:
    d = UPLOAD_DIR / doc_id
    if not re.fullmatch(r"doc_[0-9a-f]{10}", doc_id) or not (d / "meta.json").exists():
        raise KeyError(doc_id)
    return d


def load(doc_id: str) -> tuple[dict, str]:
    d = _dir(doc_id)
    return json.loads((d / "meta.json").read_text(encoding="utf-8")), (d / "text.txt").read_text(encoding="utf-8")


def extraction(doc_id: str) -> dict:
    f = _dir(doc_id) / "extraction.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"blocks": [], "images": [], "pages": [], "tables": [], "warnings": []}


def figures(meta: dict) -> list[dict]:
    ex = extraction(meta["document_id"])
    return [{**im, "document_id": meta["document_id"], "abs_path": str(_dir(meta["document_id"]) / im["path"])} for im in ex["images"]]


def image_path(doc_id: str, rel: str) -> Path:
    d = _dir(doc_id)
    p = (d / rel).resolve()
    if d.resolve() not in p.parents or p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bin", ".gif", ".bmp", ".tif", ".tiff", ".emf", ".wmf"):
        raise KeyError(rel)
    return p


def preview(doc_id: str) -> dict:
    meta, text = load(doc_id)
    ex = extraction(doc_id)
    return {**meta, "text": text, "extraction": ex, "ocr_engine": ocr_status(),
            "sections": [{"heading": h, "chars": len(b)} for h, b in C.sections(text)],
            "prior_art_text": C.prior_art_text(text), "invention_text": C.invention_text(text), "advantages_text": C.advantages_text(text)}


def bundle(document_ids: list[str]) -> tuple[list[dict], str, str, str | None]:
    """Documents of one case: (case documents, combined text, data classification, title). The strictest classification wins."""
    order = ["corporate_confidential", "public_authorized", "synthetic"]
    docs, cls_rank, title = [], len(order) - 1, None
    for did in document_ids:
        meta, text = load(did)
        c = meta["data_classification"]
        cls_rank = min(cls_rank, order.index(c) if c in order else 0)
        title = title or meta.get("title")
        docs.append({"document_id": did, "role": meta["role"], "text": text, "images": figures(meta), "filename": meta["filename"]})
    primary = [x for x in docs if x["role"] in PRIMARY_ROLES and x["text"].strip()]
    if not primary:
        raise ValueError("a BBF or research report with extractable text is required as the primary input")
    main = max(primary, key=lambda x: len(x["text"]))
    extra = [x for x in docs if x["role"] in SUPPLEMENTARY_ROLES and x["text"].strip()]
    combined = main["text"] + "".join(f"\n## Ek belge ({UPLOAD_ROLES[x['role']]}): {x['filename']}\n{x['text']}" for x in extra)
    return docs, combined, order[cls_rank], title
