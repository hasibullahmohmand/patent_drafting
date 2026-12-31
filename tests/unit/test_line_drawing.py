import io

import numpy as np
from PIL import Image, ImageDraw

from packages.agents.drawing_regions import find_regions
from packages.agents.line_drawing import is_line_drawing, to_line_drawing


def screenshot():
    """A blue box and an orange disc on a background that gets lighter, like in a CAD program."""
    rows = np.linspace(90, 230, 600)[:, None, None] * np.array([0.8, 0.9, 1.0])
    page = Image.fromarray(np.broadcast_to(rows, (600, 900, 3)).astype(np.uint8).copy())
    pen = ImageDraw.Draw(page)
    pen.rectangle((100, 150, 400, 450), fill=(40, 80, 170))
    pen.ellipse((550, 200, 750, 400), fill=(220, 130, 40))
    output = io.BytesIO()
    page.save(output, "PNG")
    return output.getvalue()


def test_colour_picture_becomes_outlines_of_the_same_shapes():
    drawing = to_line_drawing(screenshot())
    assert not is_line_drawing(screenshot()) and is_line_drawing(drawing)
    regions = sorted(find_regions(drawing), key=lambda r: r.box[0])
    assert len(regions) == 2  # nothing was added, and the background has no lines
    assert abs(regions[0].box[0] - 100 / 900) < 0.01 and abs(regions[1].box[2] - 750 / 900) < 0.01


def test_empty_picture_gives_an_empty_drawing():
    output = io.BytesIO()
    Image.new("RGB", (300, 200), "gray").save(output, "PNG")
    assert find_regions(to_line_drawing(output.getvalue(), 3)) == []
