"""Synthetic technical drawings (and PDF/DOCX disclosure files) for the authorized multimodal tests.

Why this module exists
----------------------
Vision extraction must be tested on drawings that can be sent to an external model. These drawings are
generated here from the synthetic cases (no corporate content). Because the drawing code places every
reference label, the label positions are *annotated ground truth by construction*: they are written to
``annotations.json`` and used to score detections. No detection is ever taken from this file.

Usage:
    python -m evaluation.benchmarks.synthetic_drawings --out data/synthetic/drawings
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from evaluation.benchmarks import synthetic_cases as SC

W, H = 900, 620

# Schematic layouts per case: (reference label, component name, rectangle) - simple shapes, not engineering drawings.
LAYOUTS = {
    "synthetic:P9102": ("Şekil 1: Katlanabilir kanat kilitleme mekanizmasının şematik görünümü", [
        ("10", "menteşe", (120, 260, 220, 360)),
        ("11", "kilit mandalı", (380, 200, 520, 250)),
        ("12", "yay elemanı", (560, 190, 700, 260)),
        ("13", "serbest bırakma kolu", (420, 400, 700, 440)),
    ], [("gövde", (60, 120, 240, 520)), ("kanat", (240, 280, 860, 340))]),
    "synthetic:P9101": ("Şekil 1: Titreşim sönümleyici montaj sisteminin şematik görünümü", [
        ("1", "taşıyıcı plaka", (200, 200, 700, 240)),
        ("2", "elastomer sönümleyici", (230, 260, 300, 330)),
        ("3", "sınırlayıcı pim", (430, 260, 470, 360)),
        ("4", "ivme sensörü", (600, 150, 670, 200)),
    ], [("gövde", (120, 360, 780, 420))]),
}


def _font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_case(case_id: str, out_dir: Path) -> dict:
    caption, parts, context = LAYOUTS[case_id]
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    small, label_font = _font(14), _font(26)
    for _name, rect in context:  # unlabelled context outlines (dashed look)
        d.rectangle(rect, outline=(150, 150, 150), width=2)
    annotations = []
    for i, (label, name, (x0, y0, x1, y1)) in enumerate(parts):
        d.rectangle((x0, y0, x1, y1), outline="black", width=3)
        # leader line from the part to a label placed outside it
        lx, ly = (x1 + 40, y0 - 50) if i % 2 == 0 else (x0 - 70, y1 + 40)
        lx, ly = max(10, min(W - 60, lx)), max(10, min(H - 50, ly))
        d.line(((x0 + x1) / 2, (y0 + y1) / 2, lx + 10, ly + 14), fill="black", width=2)
        bbox = d.textbbox((lx, ly), label, font=label_font)
        d.rectangle((bbox[0] - 3, bbox[1] - 3, bbox[2] + 3, bbox[3] + 3), fill="white")
        d.text((lx, ly), label, fill="black", font=label_font)
        annotations.append({"label": label, "component": name, "label_bbox": [bbox[0], bbox[1], bbox[2], bbox[3]], "part_bbox": [x0, y0, x1, y1]})
    d.text((20, H - 30), caption, fill="black", font=small)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = case_id.replace(":", "_")
    path = out_dir / f"{stem}_fig1.png"
    img.save(path)
    return {"case_id": case_id, "figure_id": "Şekil 1", "caption": caption, "path": path.as_posix(), "width": W, "height": H,
            "annotations": annotations, "annotation_source": "generated_by_drawing_code (exact label positions)"}


def write_pdf(case_id: str, figure: dict, out: Path) -> Path:
    import pymupdf

    case = next(c for c in SC.CASES if c.case_id == case_id)
    doc = pymupdf.open()
    page = doc.new_page()
    font = pymupdf.Font("helv") if False else None  # noqa: SIM210 - built-in font lacks Turkish glyphs; use a TTF if present
    fontfile = next((p for p in (Path("C:/Windows/Fonts/arial.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")) if p.exists()), None)
    kw = {"fontfile": str(fontfile), "fontname": "F0"} if fontfile else {}
    rect = pymupdf.Rect(50, 50, 545, 800)
    page.insert_textbox(rect, case.text, fontsize=10, **kw)
    page2 = doc.new_page()
    page2.insert_image(pymupdf.Rect(50, 60, 545, 400), filename=figure["path"])
    page2.insert_textbox(pymupdf.Rect(50, 410, 545, 440), figure["caption"], fontsize=10, **kw)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    del font
    return out


def write_docx(case_id: str, figure: dict, out: Path) -> Path:
    from docx import Document
    from docx.shared import Cm

    case = next(c for c in SC.CASES if c.case_id == case_id)
    doc = Document()
    for line in case.text.splitlines():
        if line.startswith("## "):
            doc.add_heading(line[3:], level=2)
        elif line.strip():
            doc.add_paragraph(line)
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Referans", "Unsur"
    for a in figure["annotations"]:
        row = table.add_row().cells
        row[0].text, row[1].text = a["label"], a["component"]
    doc.add_picture(figure["path"], width=Cm(15))
    doc.add_paragraph(figure["caption"])
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("../data/synthetic/drawings"))
    a = ap.parse_args(argv)
    figs = [draw_case(c, a.out) for c in LAYOUTS]
    for f in figs:
        stem = f["case_id"].replace(":", "_")
        f["pdf"] = write_pdf(f["case_id"], f, a.out / f"{stem}_bbf.pdf").as_posix()
        f["docx"] = write_docx(f["case_id"], f, a.out / f"{stem}_bbf.docx").as_posix()
    (a.out / "annotations.json").write_text(json.dumps(figs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps([{k: f[k] for k in ("case_id", "path", "pdf", "docx")} for f in figs], ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
