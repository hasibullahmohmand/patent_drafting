"""Visual element evidence for patent drawings.

Two box types are kept apart and never confused:

* ``reference_box`` - where the reference NUMERAL (e.g. "11") is printed, found by local OCR (RapidOCR).
* ``component_box`` - where the COMPONENT itself is, returned only by a grounding-capable vision model.

Coordinate system for both: ``image_pixels_original`` - pixels of the original extracted image, origin at the top-left
corner, x to the right, y downwards, box = [x_min, y_min, x_max, y_max].

Localization status per element:

* ``localized``       - a grounding model returned a component box AND the OCR numeral of that element lies inside or
                        next to it (independent confirmation);
* ``requires review`` - a model box exists but OCR does not confirm it (numeral not found, or found far away);
* ``not localized``   - no model box (no grounding model ran, or it returned nothing for this element).

No coordinates are ever invented: every box comes from OCR output or a parsed model response.

Backends: :class:`QwenVLGroundingBackend` runs Qwen2.5-VL locally (CUDA GPU required, checkpoint must already be in the
local Hugging Face cache - nothing is downloaded here). Remote backends must call :func:`guard_remote` first: confidential
drawings never leave the machine.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Protocol

COORDINATE_SYSTEM = "image_pixels_original, origin top-left, x right, y down, [x_min, y_min, x_max, y_max]"
REMOTE_ALLOWED = ("synthetic", "public_authorized")
QWEN_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
_NUMERAL = re.compile(r"^\(?(\d{1,4}[a-zA-Z]?)\)?$")


class ConfidentialDataError(RuntimeError):
    pass


def guard_remote(data_classification: str, backend: str) -> None:
    """Refuse to send anything but synthetic / authorized public drawings to a remote backend."""
    if data_classification not in REMOTE_ALLOWED:
        raise ConfidentialDataError(f"{backend}: remote visual localization refused for data classification '{data_classification}'")


# ------------------------------------------------------------------ drawings and OCR
def extract_drawings(path: Path) -> list[dict]:
    """Original images of a PDF (PyMuPDF), DOCX (embedded media) or image file, with page number, image id and pixel size."""
    path = Path(path)
    suf = path.suffix.lower()
    out = []
    if suf == ".pdf":
        import fitz

        with fitz.open(path) as doc:
            for pno, page in enumerate(doc, start=1):
                for i, info in enumerate(page.get_images(full=True), start=1):
                    pix = fitz.Pixmap(doc, info[0])
                    out.append({"image_id": f"p{pno}_img{i}", "page_number": pno, "xref": info[0], "width": pix.width, "height": pix.height,
                                "source_document": path.name})
    elif suf == ".docx":
        import zipfile

        from PIL import Image

        with zipfile.ZipFile(path) as z:
            for i, n in enumerate(sorted(x for x in z.namelist() if x.startswith("word/media/")), start=1):
                with z.open(n) as f:
                    w, h = Image.open(f).size
                out.append({"image_id": f"docx_img{i}", "page_number": None, "member": n, "width": w, "height": h, "source_document": path.name})
    elif suf in (".png", ".jpg", ".jpeg"):
        from PIL import Image

        w, h = Image.open(path).size
        out.append({"image_id": "img1", "page_number": None, "width": w, "height": h, "source_document": path.name})
    return out


def _quad_box(points) -> list[float]:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)]


def ocr_reference_boxes(ocr_lines: list[dict]) -> dict[str, list[dict]]:
    """Reference numerals from OCR lines (RapidOCR output: text, confidence, 4-point box) -> {numeral: [boxes]}."""
    out: dict[str, list[dict]] = {}
    for ln in ocr_lines or []:
        m = _NUMERAL.match(str(ln.get("text", "")).strip())
        if m and ln.get("box"):
            out.setdefault(m.group(1), []).append({"box": _quad_box(ln["box"]), "confidence": ln.get("confidence")})
    return out


def run_local_ocr(image_path: Path) -> list[dict]:
    """RapidOCR on one image (local ONNX); [] if the engine is not installed."""
    if not Path(image_path).is_file():
        return []
    try:
        from rapidocr_onnxruntime import RapidOCR

        result, _ = RapidOCR()(str(image_path))
    except Exception:  # noqa: BLE001 - engine missing or unreadable image: no OCR evidence, nothing invented
        return []
    return [{"text": r[1], "confidence": round(float(r[2]), 3), "box": [[float(x), float(y)] for x, y in r[0]]} for r in result or []]


# ------------------------------------------------------------------ localization backends
class LocalizationBackend(Protocol):
    model_id: str
    remote: bool

    def localize(self, image_path: Path, components: list[dict], data_classification: str) -> list[dict]:
        """-> [{"label": "<reference numeral or name>", "box": [x0,y0,x1,y1] in original image pixels}]"""
        ...


GROUNDING_PROMPT = ("Locate each listed component of this patent drawing. Return ONLY JSON: "
                    '[{"label": "<reference numeral>", "bbox_2d": [x1, y1, x2, y2]}] with absolute pixel coordinates of this image. '
                    "Omit a component you cannot see. Components: {components}")


def parse_qwen_boxes(raw: str, input_size: tuple[int, int], original_size: tuple[int, int]) -> list[dict]:
    """Parse Qwen2.5-VL grounding JSON. Qwen2.5-VL returns absolute pixels of the RESIZED model input; rescale to the
    original image. Boxes outside the input or degenerate are dropped (never repaired)."""
    m = re.search(r"\[.*\]", raw or "", re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    (iw, ih), (ow, oh) = input_size, original_size
    sx, sy = ow / iw, oh / ih
    out = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        b = it.get("bbox_2d")
        try:
            x0, y0, x1, y1 = (float(v) for v in b)
        except (TypeError, ValueError):
            continue
        if not (0 <= x0 < x1 <= iw * 1.01 and 0 <= y0 < y1 <= ih * 1.01):
            continue
        out.append({"label": str(it.get("label", "")).strip().strip("()"),
                    "box": [round(x0 * sx, 1), round(y0 * sy, 1), round(min(x1, iw) * sx, 1), round(min(y1, ih) * sy, 1)]})
    return out


def _hf_cache() -> Path:
    return Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub"


def availability(model_id: str = QWEN_MODEL_ID) -> dict:
    """Whether local Qwen-VL grounding can run here. Checks only - never downloads."""
    reasons = []
    try:
        import torch

        if not torch.cuda.is_available():
            reasons.append(f"no CUDA GPU available to torch {torch.__version__}")
    except Exception as exc:  # noqa: BLE001
        reasons.append(f"torch not importable: {type(exc).__name__}")
    snap = _hf_cache() / ("models--" + model_id.replace("/", "--"))
    if not snap.exists():
        reasons.append(f"checkpoint {model_id} not in local Hugging Face cache ({_hf_cache()})")
    return {"backend": "qwen2.5-vl-local", "model_id": model_id, "available": not reasons, "reasons": reasons,
            "supports_grounding": True, "note": "Qwen2.5-VL emits bbox_2d in absolute pixels of the resized input"}


class QwenVLGroundingBackend:
    remote = False

    def __init__(self, generator=None, model_id: str = QWEN_MODEL_ID):
        st = availability(model_id)
        if generator is None and not st["available"]:
            raise RuntimeError("; ".join(st["reasons"]))
        if generator is None:
            from models.qwen_vl import QwenVLGenerator

            generator = QwenVLGenerator(model_id)
        self.generator, self.model_id = generator, model_id

    def localize(self, image_path: Path, components: list[dict], data_classification: str) -> list[dict]:
        from PIL import Image

        original = Image.open(image_path).size
        comps = ", ".join(f"{c.get('ref')}={c.get('name')}" for c in components if c.get("ref"))
        raw, meta = self.generator.generate("You are a precise visual grounding assistant.", GROUNDING_PROMPT.replace("{components}", comps),
                                            [Path(image_path)], 1024)
        input_size = tuple(meta.get("input_size") or original)  # the adapter reports the resized input size when known
        return parse_qwen_boxes(raw, input_size, original)


# ------------------------------------------------------------------ evidence assembly
def _near(inner: list[float], outer: list[float], pad_ratio: float = 0.15) -> bool:
    pw, ph = (outer[2] - outer[0]) * pad_ratio, (outer[3] - outer[1]) * pad_ratio
    return not (inner[2] < outer[0] - pw or inner[0] > outer[2] + pw or inner[3] < outer[1] - ph or inner[1] > outer[3] + ph)


def build_visual_evidence(elements: list[dict], figures: list[dict], model_boxes: dict[str, list[dict]] | None = None,
                          model_source: str | None = None) -> list[dict]:
    """One record per (element, figure where it is evidenced) or one 'not localized' record if no figure shows it.

    ``figures``: [{image_id|figure_id, document_id/source_document, page, ocr: {lines}}];
    ``model_boxes``: {figure key: [{"label", "box"}]} from a grounding model (None if none ran)."""
    out = []
    for e in elements:
        ref = str(e.get("ref") or "").strip("()")
        recs = []
        for f in figures:
            key = f.get("image_id") or f.get("figure_id")
            refs = ocr_reference_boxes((f.get("ocr") or {}).get("lines") or []).get(ref, []) if ref else []
            mboxes = [b["box"] for b in (model_boxes or {}).get(key, []) if ref and b.get("label") == ref]
            if not refs and not mboxes:
                continue
            comp = mboxes[0] if mboxes else None
            if comp is None:
                status = "not localized"
            elif any(_near(r["box"], comp) for r in refs):
                status = "localized"
            else:
                status = "requires review"
            recs.append({"element_id": e.get("id"), "original_name": e.get("name"), "original_reference_number": ref or None,
                         "source_document": f.get("document_id") or f.get("source_document"), "page_number": f.get("page") or f.get("page_number"),
                         "image_id": key, "figure_id": f.get("figure_id"), "coordinate_system": COORDINATE_SYSTEM,
                         "reference_box": refs[0]["box"] if refs else None, "reference_box_source": "rapidocr_local" if refs else None,
                         "component_box": comp, "component_box_source": model_source if comp else None,
                         "textual_evidence": e.get("evidence"), "localization_status": status})
        out += recs or [{"element_id": e.get("id"), "original_name": e.get("name"), "original_reference_number": ref or None,
                         "source_document": None, "page_number": None, "image_id": None, "figure_id": None, "coordinate_system": COORDINATE_SYSTEM,
                         "reference_box": None, "reference_box_source": None, "component_box": None, "component_box_source": None,
                         "textual_evidence": e.get("evidence"), "localization_status": "not localized"}]
    return out
