import io

import numpy as np
from PIL import Image, ImageDraw

from packages.agents.figure_labels import with_labels
from packages.agents.figure_split import separate_drawings


def label(text, box, name=""):
    return {"text": text, "boxes": [box], "name": name, "text_new": "", "keep": False}


def two_drawings():
    """A framed ring with a blue arrow, and a plate with thick sides."""
    page = Image.new("RGB", (1000, 600), "white")
    draw = ImageDraw.Draw(page)
    draw.rectangle((20, 20, 480, 580), outline="#999999")
    draw.ellipse((120, 150, 380, 410), outline="black", width=4)
    draw.line((60, 540, 200, 390), fill="#5b9bd5", width=3)
    draw.rectangle((600, 200, 900, 400), outline="black", width=4)
    draw.line((600, 300, 900, 300), fill="black", width=3)
    return page


LABELS = [label("5", [0.04, 0.9, 0.06, 0.95], "halka"), label("PLATE", [0.7, 0.75, 0.8, 0.8], "levha")]


def dark(page):
    return np.asarray(page.convert("L")) < 128


def test_two_drawings_become_two_figures_with_their_own_labels():
    pieces = separate_drawings(two_drawings(), LABELS)
    assert [[item["name"] for item in own] for _, own in pieces] == [["halka"], ["levha"]]
    ring, plate = (page for page, _ in pieces)
    assert dark(ring).any() and not dark(ring)[:5].any()
    rgb = np.asarray(ring).astype(int)
    assert (rgb.max(axis=2) - rgb.min(axis=2)).max() < 12  # the blue arrow is gone
    height, width = dark(plate).shape
    assert dark(plate)[:, width // 2].sum() > 6  # top, middle and bottom line of the plate are still there


def test_the_new_line_starts_where_the_arrow_pointed():
    page, own = separate_drawings(two_drawings(), LABELS)[0]
    tip = own[0]["tip"]
    column, row = tip[0] * page.width, tip[1] * page.height
    ys, xs = np.nonzero(dark(page))
    assert np.hypot(xs - column, ys - row).min() < 0.05 * page.width  # at the ring
    output = io.BytesIO()
    page.save(output, "PNG")
    new = Image.open(io.BytesIO(with_labels(output.getvalue(), own, {"4": "halka"})))
    assert dark(new).sum() > dark(page).sum()
    assert dark(Image.open(io.BytesIO(with_labels(output.getvalue(), own, {})))).sum() == dark(page).sum()


def test_an_empty_or_single_drawing_stays_one_figure():
    page = Image.new("RGB", (400, 300), "white")
    assert len(separate_drawings(page, [])) == 1
    ImageDraw.Draw(page).rectangle((50, 50, 350, 250), outline="black", width=3)
    pieces = separate_drawings(page, [])
    assert len(pieces) == 1 and dark(pieces[0][0]).sum() > 1000  # a plain plate is not a frame


def test_which_pictures_can_be_divided():
    from packages.agents.figure_split import can_be_divided

    assert can_be_divided(two_drawings())
    photo = Image.fromarray(np.random.default_rng(1).integers(0, 255, (300, 300, 3), dtype=np.uint8))
    assert not can_be_divided(photo)
    coloured = two_drawings()
    ImageDraw.Draw(coloured).rectangle((600, 200, 900, 400), fill="#5b9bd5")
    assert not can_be_divided(coloured)
