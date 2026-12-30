"""Drawings: checking an upload and writing the reference numerals on the picture."""

import io

from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from packages.agents.specification import FIGURES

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
        if number := numerals.get(mark["name"]):
            x, y, radius = mark["x"] * page.width, mark["y"] * page.height, size * 0.95
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill="white", outline="black", width=max(2, size // 12))
            draw.text((x, y), number, fill="black", font=font, anchor="mm")
    output = io.BytesIO()
    page.save(output, "PNG")
    return output.getvalue()


def add_figure_list(state: dict, figures: list[dict]) -> dict:
    """Fill the section about the figures with the captions of the expert."""
    if not figures or not state.get("specification"):
        return state
    lines = [f"Şekil {f['number']}: {f['caption'] or '[UZMAN: Şeklin ne gösterdiğini yazın.]'}" for f in figures]
    sections = [{**s, "paragraphs": lines} if s["title"] == FIGURES else s for s in state["specification"]]
    return {**state, "specification": sections}
