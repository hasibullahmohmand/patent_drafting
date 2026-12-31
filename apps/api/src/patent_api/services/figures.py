"""Drawings: checking an upload and writing the reference numerals on the picture."""

import io
import re

from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from packages.agents.figure_labels import with_labels
from packages.agents.figure_split import separate_drawings
from packages.agents.invention_analysis import mentions
from packages.agents.line_drawing import is_line_drawing, to_line_drawing
from packages.agents.specification import FIGURES
from packages.agents.tidy_parts import capital

MAX_SIDE = 2400  # pixels, enough for a printed page


def clean_image(content: bytes) -> bytes:
    """A new PNG file: this removes hidden data such as the place and the camera."""
    try:
        with Image.open(io.BytesIO(content)) as image:
            image = image.convert("RGBA")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("Bu dosya bir PNG veya JPG görseli değil.") from error
    page = Image.new("RGB", image.size, "white")
    page.paste(image, mask=image.getchannel("A"))
    page.thumbnail((MAX_SIDE, MAX_SIDE))
    output = io.BytesIO()
    page.save(output, "PNG")
    return output.getvalue()


def with_numerals(image: bytes, marks: list[dict], references: dict[str, str]) -> bytes:
    numerals = {name: number for number, name in references.items()}
    with Image.open(io.BytesIO(image)) as opened:
        page = opened.convert("RGB")
    size = max(16, round(max(page.size) / 42))
    draw, font = ImageDraw.Draw(page), ImageFont.load_default(size)
    for mark in marks:
        if mark.get("suggested"):
            continue  # only what the expert accepted goes into the document
        if number := numerals.get(mark["name"]):
            x, y, radius = mark["x"] * page.width, mark["y"] * page.height, size * 0.95
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill="white", outline="black", width=max(2, size // 12))
            draw.text((x, y), number, fill="black", font=font, anchor="mm")
    output = io.BytesIO()
    page.save(output, "PNG")
    return output.getvalue()


def divided(whole: bytes, labels: list[dict], caption: str) -> list[tuple[bytes, list[dict], str]]:
    """Every drawing of a black and white picture as (image, labels, caption)."""
    with Image.open(io.BytesIO(whole)) as opened:
        pieces = separate_drawings(opened.convert("RGB"), labels)
    result = []
    for page, own in pieces:
        output = io.BytesIO()
        page.save(output, "PNG")
        if not is_line_drawing(output.getvalue()):  # a grey page or grey surfaces
            output = io.BytesIO(to_line_drawing(output.getvalue()))
        names = list(dict.fromkeys(label["name"] for label in own if label["name"]))
        seen = f"{' ve '.join([', '.join(names[:-1]), names[-1]] if len(names) > 1 else names)} görünümü"
        result.append((output.getvalue(), own, caption if len(pieces) == 1 or not names else capital(seen)))
    return result


def as_shown(image: bytes, labels: list[dict] | None, references: dict[str, str]) -> bytes:
    """With the numerals of the claims in place of the old ones; without approved claims there are none to write."""
    return with_labels(image, labels or [], references) if references and labels is not None else image


def patent_caption(caption: str, elements: list[dict]) -> str:
    """'Hooks (kancalar) görünümü (14)' -> 'Kanca görünümü': the approved names, without the numerals of the report."""
    caption = re.sub(r"\s*\(\d+\w?(?:\s*(?:,|ve|veya)\s*\d+\w?)*\)", "", caption)
    names = [e["name"] for e in elements]
    for element in elements:
        old = element.get("text_name")
        if not old:
            continue

        def approved(found: re.Match, own: str = element["name"]) -> str:
            named = [name for name in names if found[1] and mentions(found[1], name)]  # 'hook (kanca)' says itself what it is
            return own if own in named or not named else named[0]

        caption = re.sub(rf"\b{re.escape(old)}\w*(?:['’]\w+)?(?:\s*\(([^)]*)\))?", approved, caption, flags=re.IGNORECASE)
    return capital(caption) if caption else caption


def caption_lines(figures: list[dict], elements: list[dict]) -> list[str]:
    return [f"Şekil {f['number']}: {patent_caption(f['caption'], elements) or '[UZMAN: Şeklin ne gösterdiğini yazın.]'}" for f in figures]


def add_figure_list(state: dict, figures: list[dict]) -> dict:
    """Fill the section about the figures with the captions of the expert."""
    if not state.get("specification"):
        return state
    lines = caption_lines(figures, state.get("elements", []))

    def paragraphs(section: dict) -> list[str]:
        if section["title"] != FIGURES:
            return section["paragraphs"]
        if not lines and section["paragraphs"][0].startswith("Şekil 1:"):  # the drawings were deleted
            return ["Çizim bulunmamaktadır."]
        return lines or section["paragraphs"]

    return {**state, "specification": [{**s, "paragraphs": paragraphs(s)} for s in state["specification"]]}
