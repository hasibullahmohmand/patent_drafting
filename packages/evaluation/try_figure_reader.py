"""Which method and which multimodal model finds the parts of a technical drawing best?

    python -m packages.evaluation.try_figure_reader qwen3.5:4b openrouter:google/gemma-4-31b-it:free

The drawings are invented and made here by code, so the right places are known and nothing confidential
is sent to a cloud model. With --best only the best method is tried, about ten requests, which suits the
free cloud models. The model gets only what it gets in the program: the sentences of the
inventor. They must not say how a part looks. An earlier version of this trial did ("zigzag spring")
and its result, 14 of 17, was much better than the result in the program. The report and the pictures are saved in data/:
green is right, red is wrong.

Right: the numeral lies on the part. Box: the proposed box and the true box overlap by at least
half (intersection over union), which is stricter.
"""

import io
import math
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

from packages.agents.figure_reader import find_by_number
from packages.models.llm import get_llm

Box = tuple[int, int, int, int]
METHODS = {  # name -> settings of find_by_number
    "single": {},
    "single + looks": {"looks": True},
    "single + shapes": {"shapes": True},
    "single + looks + shapes": {"looks": True, "shapes": True},
    "together + looks + shapes": {"ask": "together", "looks": True, "shapes": True},
    "both agree + looks + shapes": {"ask": "both", "looks": True, "shapes": True},
}
BEST = "together + looks + shapes"
SIZE = (1400, 800)
GRAY, LIGHT = "#dddddd", "#eeeeee"


@dataclass(frozen=True)
class Drawing:
    name: str
    page: Image.Image
    parts: dict[str, tuple[str, list[Box]]]  # part -> (function, areas where a numeral is right)
    boxes: dict[str, list[Box]]  # part -> true boxes, if there is more than one good answer


def new_page() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    page = Image.new("RGB", SIZE, "white")
    return page, ImageDraw.Draw(page)


def rectangles(pen: ImageDraw.ImageDraw, boxes: list[tuple[Box, str]]) -> None:
    for box, fill in boxes:
        pen.rectangle(box, fill=fill, outline="black", width=4)


def around(center: tuple[int, int], radius: int, half: int) -> list[Box]:
    """Small squares on a circle: the area of a ring."""
    points = [(center[0] + radius * math.cos(i / 10), center[1] + radius * math.sin(i / 10)) for i in range(63)]
    return [(round(x - half), round(y - half), round(x + half), round(y + half)) for x, y in points]


def lock() -> Drawing:
    page, pen = new_page()
    rectangles(pen, [((80, 330, 260, 560), GRAY), ((900, 240, 1320, 640), GRAY), ((290, 380, 880, 500), LIGHT),
                     ((960, 395, 1200, 485), "white"), ((900, 410, 960, 470), "white"), ((790, 410, 880, 470), "white"),
                     ((800, 418, 1060, 462), "white"), ((1040, 402, 1065, 478), "white"), ((985, 240, 1035, 395), "white")])
    pen.ellipse((240, 350, 310, 420), fill="white", outline="black", width=4)
    pen.ellipse((265, 375, 285, 395), fill="black")
    pen.line([(1068 + 130 * i / 9, 405 if i % 2 else 475) for i in range(10)], fill="black", width=4)
    pen.line([(1010, 440), (1010, 250), (1150, 130)], fill="black", width=14)
    return Drawing("kilit", page, {
        "kapak": ("Bakım açıklığını kapatır. Kapak gövdeye bir menteşe ile bağlanır.", [(290, 380, 795, 500)]),
        "gövde": ("Kapağı ve pimi taşır. Gövdenin üzerinde bir kapak var.", [(900, 240, 1320, 640), (80, 330, 240, 560)]),
        "pim": ("Kapağı kilitler. Pim gövdenin içinde durur ve kapaktaki deliğe girer.", [(790, 410, 1070, 480)]),
        "yay": ("Pimi kilitli konuma doğru iter. Yay gövdenin içinde, pimin arkasında durur.", [(1062, 395, 1205, 490)]),
        "kol": ("Çekildiğinde pimi geri çeker ve kapağı serbest bırakır. Kol pime bir mil ile bağlanır.", [(985, 120, 1160, 425)]),
        "menteşe": ("Kapağı gövdeye bağlar.", [(235, 345, 315, 425)]),
    }, {
        "kapak": [(290, 380, 880, 500)], "gövde": [(900, 240, 1320, 640), (80, 330, 260, 560), (80, 240, 1320, 640)],
        "pim": [(800, 402, 1065, 478)], "yay": [(1065, 400, 1200, 480)], "kol": [(1000, 125, 1155, 445)],
        "menteşe": [(240, 350, 310, 420)],
    })


def hatch(page: Image.Image, box: Box) -> None:
    lines = Image.new("L", page.size, 0)
    pen, (left, top, right, bottom) = ImageDraw.Draw(lines), box
    for x in range(left - (bottom - top), right, 26):
        pen.line((x, bottom, x + bottom - top, top), fill=255)
    area = Image.new("L", page.size, 0)
    ImageDraw.Draw(area).rectangle(box, fill=255)
    page.paste((120, 120, 120), mask=ImageChops.multiply(lines, area))


def hatched_lock() -> Drawing:
    """The same mechanism as a section with hatching and a thin lever."""
    page, pen = new_page()
    for box in ((80, 330, 260, 560), (900, 240, 1320, 640), (290, 380, 880, 500)):
        hatch(page, box)
        pen.rectangle(box, outline="black", width=4)
    rectangles(pen, [((960, 395, 1200, 485), "white"), ((900, 410, 960, 470), "white"), ((790, 410, 880, 470), "white"),
                     ((800, 418, 1060, 462), "white"), ((1040, 402, 1065, 478), "white"), ((985, 240, 1035, 395), "white")])
    pen.ellipse((240, 350, 310, 420), fill="white", outline="black", width=4)
    pen.ellipse((265, 375, 285, 395), fill="black")
    pen.line([(1068 + 130 * i / 9, 405 if i % 2 else 475) for i in range(10)], fill="black", width=4)
    for color, width in (("black", 24), ("white", 16)):
        pen.line([(1010, 440), (1010, 250), (1150, 130)], fill=color, width=width, joint="curve")
    pen.line((1142, 121, 1158, 139), fill="black", width=4)
    pen.ellipse((994, 424, 1026, 456), fill="white", outline="black", width=4)
    first = lock()
    return Drawing("taralı kilit", page, first.parts, first.boxes)


def clamp() -> Drawing:
    page, pen = new_page()
    pen.pieslice((400, 100, 1000, 700), 180, 360, fill=GRAY, outline="black", width=4)
    pen.pieslice((400, 100, 1000, 700), 0, 180, fill=LIGHT, outline="black", width=4)
    rectangles(pen, [((980, 340, 1200, 398), GRAY), ((980, 402, 1200, 460), LIGHT)])
    pen.ellipse((530, 230, 870, 570), fill="#777777", outline="black", width=4)
    pen.ellipse((580, 280, 820, 520), fill="white", outline="black", width=10)
    rectangles(pen, [((1085, 290, 1115, 510), "white"), ((1060, 260, 1140, 300), "white"), ((1065, 500, 1135, 535), "white")])
    return Drawing("kelepçe", page, {
        "birinci tutucu": ("İletim hattını tutar. İkinci tutucunun üstünde yer alır.", [(400, 100, 1000, 232)]),
        "ikinci tutucu": ("İletim hattını tutar. Birinci tutucunun altında yer alır.", [(400, 568, 1000, 700)]),
        "iletim hattı": ("İçinden akışkan geçer. Tutucuların arasından geçer.", [(575, 275, 825, 525)]),
        "yatak elemanı": ("Esnek olduğu için hattın çizilmesini önler. Tutucular ile iletim hattının arasında durur.", around((700, 400), 147, 16)),
        "bağlayıcı": ("İki tutucuyu birbirine birleştirir.", [(1060, 260, 1140, 535)]),
    }, {
        "birinci tutucu": [(400, 100, 1000, 400), (400, 100, 1200, 400)], "ikinci tutucu": [(400, 400, 1000, 700), (400, 400, 1200, 700)],
        "iletim hattı": [(575, 275, 825, 525)], "yatak elemanı": [(530, 230, 870, 570)], "bağlayıcı": [(1060, 260, 1140, 535)],
    })


def tank() -> Drawing:
    page, pen = new_page()
    pen.rounded_rectangle((120, 200, 1280, 720), 60, fill=LIGHT, outline="black", width=5)
    rectangles(pen, [((560, 170, 840, 205), GRAY), ((600, 205, 800, 420), "white"), ((650, 260, 750, 350), GRAY)])
    pen.line([(700, 420), (700, 520), (980, 520), (980, 560)], fill="black", width=5)
    pen.ellipse((945, 560, 1015, 630), fill="white", outline="black", width=5)
    pen.arc((620, 90, 780, 250), 180, 360, fill="black", width=10)
    return Drawing("tank", page, {
        "tank": ("Yakıtı depolar.", [(120, 200, 555, 720), (845, 200, 1280, 500), (120, 425, 935, 720)]),
        "kutu": ("Kontrol ünitesini yakıttan korur. Kutu tankın içinde durur.", [(600, 205, 800, 420)]),
        "kontrol ünitesi": ("Algılayıcıdan gelen veriyi işler. Kontrol ünitesi kutunun içinde durur.", [(650, 260, 750, 350)]),
        "algılayıcı": ("Yakıt miktarını ölçer. Algılayıcı tankın içinde durur ve kontrol ünitesine kablo ile bağlanır.", [(940, 555, 1020, 635)]),
        "kapak": ("Tanktaki açıklığı kapatır.", [(560, 165, 840, 210)]),
        "tutamak": ("Kapağın kaldırılmasını sağlar. Tutamak kapağın üzerinde durur.", [(612, 82, 788, 172)]),
    }, {
        "tank": [(120, 200, 1280, 720)], "kutu": [(600, 205, 800, 420)], "kontrol ünitesi": [(650, 260, 750, 350)],
        "algılayıcı": [(945, 560, 1015, 630)], "kapak": [(560, 170, 840, 205)], "tutamak": [(615, 85, 785, 172)],
    })


def label_font() -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", 20)  # the default font has no Turkish letters
    except OSError:
        return ImageFont.load_default(20)


def overlap(first: Box, second: Box) -> float:
    """Intersection over union: 1 is the same box, 0 is a completely different place."""
    width = min(first[2], second[2]) - max(first[0], second[0])
    height = min(first[3], second[3]) - max(first[1], second[1])
    if width <= 0 or height <= 0:
        return 0.0
    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in (first, second)]
    return width * height / (sum(areas) - width * height)


def try_drawing(llm, drawing: Drawing, method: str) -> tuple[Counter, list[str], Image.Image]:
    """(counts, lines, picture with the answers)"""
    output = io.BytesIO()
    drawing.page.save(output, "PNG")
    found = find_by_number(llm, output.getvalue(), {n: text for n, (text, _) in drawing.parts.items()}, **METHODS[method])
    page, count = drawing.page.copy(), Counter()
    pen, lines = ImageDraw.Draw(page), []
    for name, (_, areas) in drawing.parts.items():
        if name not in found:
            count["missing"] += 1
            lines.append(f"{name}: not found")
            continue
        x, y = found[name].point[0] * SIZE[0], found[name].point[1] * SIZE[1]
        good = any(left <= x <= right and top <= y <= bottom for left, top, right, bottom in areas)
        box = tuple(value * SIZE[i % 2] for i, value in enumerate(found[name].box))
        score = max(overlap(box, true) for true in drawing.boxes[name])
        count["right" if good else "wrong"] += 1
        count["box"] += score >= 0.5
        color = "green" if good else "red"
        lines.append(f"{name}: {'right' if good else 'WRONG'}, overlap {score:.2f}")
        pen.rectangle(box, outline=color, width=2)
        pen.ellipse((x - 12, y - 12, x + 12, y + 12), fill=color)
        pen.text((x + 16, y - 8), name, fill=color, font=label_font())
    return count, lines, page


def main(models: list[str], only_best: bool = False) -> None:
    drawings = [lock(), hatched_lock(), clamp(), tank()]
    total = sum(len(d.parts) for d in drawings)
    table, details = ["| Model | Method | Right | Wrong | Not found | Box | Seconds |", "|---|---|---|---|---|---|---|"], []
    for model, method in [(model, method) for model in models for method in ([BEST] if only_best else METHODS)]:
        count, start, pages = Counter(), time.time(), []
        print(f"\n{model}, {method}")
        try:
            llm = get_llm(model, confidential=False)  # invented drawings only
            for drawing in drawings:
                result, lines, page = try_drawing(llm, drawing, method)
                count += result
                pages.append(page)
                print(f"  {drawing.name}: {result['right']} of {len(drawing.parts)} right, {result['wrong']} wrong")
                details += [f"\n### {model}, {method}, {drawing.name}", *(f"- {line}" for line in lines)]
        except Exception as error:  # e.g. the model is not installed, or the free cloud model is busy
            reason = str(error).splitlines()[0][:200] if str(error) else type(error).__name__
            print(f"  STOPPED: {reason}")
            table.append(f"| {model} | {method} | stopped: {reason.replace('|', '/')} | | | | |")
            continue
        table.append(f"| {model} | {method} | {count['right']} of {total} | {count['wrong']} | {count['missing']} | {count['box']} of {total} | {time.time() - start:.0f} |")
        sheet = Image.new("RGB", (SIZE[0], SIZE[1] * len(pages)), "white")
        for number, page in enumerate(pages):
            sheet.paste(page, (0, SIZE[1] * number))
        sheet.save(Path("data") / f"figure_{re.sub(r'[^A-Za-z0-9.-]+', '_', f'{model}_{method}')}.png")
    Path("data/figure_trial.md").write_text("\n".join(["# Parts found in four invented drawings", "", *table, *details]), encoding="utf-8")
    print("\n" + "\n".join(table))


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if a != "--best"] or ["qwen3.5:4b"], only_best="--best" in sys.argv)
