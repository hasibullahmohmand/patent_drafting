"""Visual evidence from technical drawings: reference labels and the components they point to.

Why this module exists
----------------------
Disclosure forms often name components only through numbered drawings. A vision-capable model reads
each figure and reports the reference labels it sees, the component each label points to, and
optionally a bounding box. Nothing is assumed: ``validate`` keeps a detection's region only when it is
supported, i.e.

* the box lies inside the image and is not degenerate, and
* the local OCR engine found the same label text at an overlapping position (``ocr_confirmed``).

A box that is not confirmed is kept as ``bbox_unvalidated`` and is not highlighted; a label that the
model reports but OCR cannot see is ``model_only``. Labels are linked to extracted elements by reference
numeral; visual evidence never creates elements by itself.
"""

from __future__ import annotations

PROMPT_VERSION = "visual_evidence.v1"
# The boxes this agent asks for are boxes of the printed LABEL TEXT (reference numeral), not of the component. They are
# reference-label detections; component localization comes only from a grounding backend (agents.visual_grounding).
BOX_KIND = "reference_label_text"
REQUIRED_KEYS = ("labels",)

SYSTEM_PROMPT = """You read a patent technical drawing. Output ONLY compact JSON.
List every reference label (numbers such as 1, 2, 10, 12a) that is printed in the drawing. For each label give the component it points to
(short Turkish name if the drawing or the provided text names it, else null) and the label text's bounding box in pixel coordinates
of the image as [x_min, y_min, x_max, y_max] if you can locate it, else null. Only report labels you can actually see. Do not guess.
Schema: {"figure_caption_seen":str|null,"labels":[{"label":str,"component":str|null,"bbox":[number,number,number,number]|null}]}"""


def build_user(figure: dict, element_hints: list[dict]) -> str:
    hints = ", ".join(f"{e.get('ref')}={e.get('name')}" for e in element_hints if e.get("ref"))
    return (f"FIGURE: {figure.get('figure_id')} (page {figure.get('page') or '-'}), size {figure.get('width')}x{figure.get('height')} px.\n"
            f"CAPTION: {figure.get('caption') or '-'}\nREFERENCE NUMERALS NAMED IN THE TEXT: {hints or '-'}")


def _box(b) -> tuple[float, float, float, float] | None:
    try:
        x0, y0, x1, y1 = (float(v) for v in b)
    except (TypeError, ValueError):
        return None
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def _ocr_box(points) -> tuple[float, float, float, float]:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _overlap(a, b, pad: float = 6.0) -> bool:
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])


def validate(parsed: dict, figure: dict) -> list[dict]:
    w, h = figure.get("width") or 0, figure.get("height") or 0
    ocr_lines = (figure.get("ocr") or {}).get("lines") or []
    out = []
    for item in parsed.get("labels") or []:
        if not isinstance(item, dict) or not str(item.get("label") or "").strip():
            continue
        label = str(item["label"]).strip().strip("()")
        box = _box(item.get("bbox"))
        in_image = bool(box) and w > 0 and h > 0 and box[0] >= 0 and box[1] >= 0 and box[2] <= w * 1.01 and box[3] <= h * 1.01
        ocr_hits = [ln for ln in ocr_lines if ln["text"].strip().strip("()") == label]
        ocr_at_box = [ln for ln in ocr_hits if in_image and _overlap(box, _ocr_box(ln["box"]))]
        if ocr_at_box:
            status = "ocr_confirmed"
        elif ocr_hits:
            status = "label_ocr_confirmed_bbox_mismatch"
        else:
            status = "model_only"
        out.append({"label": label, "component": item.get("component"), "figure_id": figure.get("figure_id"), "page": figure.get("page"),
                    "document_id": figure.get("document_id"), "model_bbox": list(box) if box else None, "bbox_in_image": in_image,
                    "validated_bbox": list(_ocr_box(ocr_at_box[0]["box"])) if ocr_at_box else None,
                    "ocr_positions": [list(_ocr_box(ln["box"])) for ln in ocr_hits], "status": status,
                    "highlight": bool(ocr_at_box)})
    return out


def link_to_elements(elements: list[dict], detections: list[dict]) -> dict[str, list[dict]]:
    by_ref: dict[str, list[dict]] = {}
    for d in detections:
        by_ref.setdefault(d["label"], []).append(d)
    return {e["id"]: by_ref.get(str(e.get("ref") or "").strip("()"), []) for e in elements if e.get("ref")}
