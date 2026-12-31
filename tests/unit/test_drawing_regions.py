import io

import pytest
from PIL import Image

from packages.agents.drawing_regions import describe, find_regions, with_numbers
from packages.evaluation.try_figure_reader import SIZE, clamp, hatched_lock, lock, tank


def png(page):
    output = io.BytesIO()
    page.save(output, "PNG")
    return output.getvalue()


@pytest.mark.parametrize("drawing", [lock(), hatched_lock(), clamp(), tank()], ids=lambda d: d.name)
def test_every_part_has_an_area_with_a_right_point(drawing):
    points = [(r.point[0] * SIZE[0], r.point[1] * SIZE[1]) for r in find_regions(png(drawing.page))]
    for name, (_, areas) in drawing.parts.items():
        assert any(a[0] <= x <= a[2] and a[1] <= y <= a[3] for a in areas for x, y in points), name


def test_empty_page_has_no_areas():
    assert find_regions(png(Image.new("RGB", (400, 300), "white"))) == []


def test_code_describes_the_areas_in_words():
    regions = find_regions(png(tank().page))
    lines = describe(regions, 1400 / 800)
    sensor = next(i for i, r in enumerate(regions) if r.box[0] > 0.6)
    assert lines[0].startswith("1: large") and "small round" in lines[sensor] and "inside 1" in lines[sensor]
