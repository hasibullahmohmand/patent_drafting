"""Find the separate areas of a line drawing with image processing, without a model.

A small multimodal model recognises a part but points at the wrong place. So code finds the
places and gives them numbers, and the model only chooses a number (set-of-mark prompting).
"""

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

SIDE = 1400  # the drawing is worked on in this size
DARK = 110  # gray value of lines
THICK = 9  # pixels; a line can only be a part, for example a rod, if it is thicker than this and than the other lines
SMALL = 0.0012  # share of the page; smaller areas are only used together with their neighbours
GAP = 9  # pixels between small areas of one part, for example a spring or a hatched body
MAX_REGIONS = 40


@dataclass(frozen=True)
class Region:
    box: tuple[float, float, float, float]  # left, top, right, bottom from 0 to 1
    point: tuple[float, float]  # deep inside the area: a good place for a numeral
    kind: str = "area"  # area, round, comb (zigzag or stripes), line (thick line) or group (many small pieces)


def open_page(image: bytes) -> Image.Image:
    with Image.open(io.BytesIO(image)) as opened:
        page = opened.convert("RGB")
    scale = SIDE / max(page.size)
    return page.resize((round(page.width * scale), round(page.height * scale)), Image.LANCZOS)


def shape_of(mask: np.ndarray) -> str:
    """round, comb (most rows or columns cross it several times, like a spring), or area."""
    filled = ndimage.binary_fill_holes(mask)
    rows, columns = (max(1, side // 10) for side in mask.shape)
    corners = np.concatenate([filled[y, x].ravel() for y in (slice(rows), slice(-rows, None)) for x in (slice(columns), slice(-columns, None))])
    if 0.72 < filled.mean() < 0.85 and corners.mean() < 0.12 and 0.75 < mask.shape[0] / mask.shape[1] < 1.33:
        return "round"
    crossings = [np.median((np.diff(np.pad(mask, 1).astype(int), axis=axis) == 1).sum(axis=axis)[1:-1]) for axis in (0, 1)]
    return "comb" if max(crossings) >= 3 else "area"


def to_region(mask: np.ndarray, offset: tuple[int, int], shape: tuple[int, int], kind: str) -> Region:
    depth = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    rows, columns = np.nonzero(depth >= 0.85 * depth.max())  # of the deep points, the one nearest to the middle
    nearest = np.argmin((rows - mask.shape[0] / 2) ** 2 + (columns - mask.shape[1] / 2) ** 2)
    y, x = int(rows[nearest]), int(columns[nearest])
    top, left = offset
    height, width = shape
    box = (left / width, top / height, (left + mask.shape[1]) / width, (top + mask.shape[0]) / height)
    return Region(box, ((left + x) / width, (top + y) / height), shape_of(mask) if kind == "area" else kind)


def regions_of(mask: np.ndarray, smallest: float, kind: str) -> tuple[list[Region], np.ndarray]:
    """(areas that are large enough, mask of the small ones)"""
    labels, count = ndimage.label(mask)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    large = [i for i in range(1, count + 1) if sizes[i] >= smallest * mask.size]
    boxes = ndimage.find_objects(labels)
    found = [to_region(labels[boxes[i - 1]] == i, (boxes[i - 1][0].start, boxes[i - 1][1].start), mask.shape, kind) for i in large]
    return found, mask & ~np.isin(labels, large)


def usual_line(dark: np.ndarray) -> float:
    """Width of the normal lines in pixels. A small picture that was enlarged has thick outlines everywhere."""
    depth = ndimage.distance_transform_edt(dark)
    middle = dark & (depth == ndimage.maximum_filter(depth, 3))
    return float(2 * np.median(depth[middle])) if middle.any() else 0.0


def find_regions(image: bytes) -> list[Region]:
    """Closed areas, thick lines, and groups of small areas, the largest first."""
    gray = np.asarray(open_page(image).convert("L"))
    dark = gray < DARK
    light = ~dark
    labels, _ = ndimage.label(light)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    light &= ~np.isin(labels, edge[edge > 0])  # the empty page around the drawing

    closed, small = regions_of(light, SMALL, "area")
    width = max(THICK, round(2.2 * usual_line(dark)))
    thick = ndimage.binary_opening(dark, np.ones((width, width)))
    lines, _ = regions_of(thick, SMALL / 2, "line")
    joined = ndimage.binary_closing(np.pad(small, GAP), np.ones((GAP, GAP)))[GAP:-GAP, GAP:-GAP]
    groups, _ = regions_of(joined, SMALL, "group")
    found = closed + lines + groups
    found.sort(key=lambda r: -(r.box[2] - r.box[0]) * (r.box[3] - r.box[1]))
    return found[:MAX_REGIONS]


def describe(regions: list[Region], ratio: float) -> list[str]:
    """What code knows about every area, in words. `ratio` is the width of the page divided by its height."""
    lines = []
    for number, region in enumerate(regions, start=1):
        left, top, right, bottom = region.box
        width, height = (right - left) * ratio, bottom - top
        size = width * height / ratio
        words = ["large" if size > 0.08 else "medium" if size > 0.015 else "small"]
        if width > 2.5 * height:
            words.append("long horizontal")
        elif height > 2.5 * width:
            words.append("long vertical")
        words.append({"area": "shape", "round": "round shape", "comb": "zigzag shape", "line": "thick black line",
                      "group": "zigzag, spiral or hatched shape"}[region.kind])
        x, y = region.point
        place = f"{'top' if y < 0.36 else 'bottom' if y > 0.64 else 'middle'} {'left' if x < 0.36 else 'right' if x > 0.64 else 'center'}"
        around = [i for i, other in enumerate(regions, start=1) if i != number and other.box[0] <= left + 0.005
                  and other.box[1] <= top + 0.005 and other.box[2] >= right - 0.005 and other.box[3] >= bottom - 0.005]
        inside = f", inside {max(around)}" if around else ""  # the smallest one around it
        lines.append(f"{number}: {' '.join(words)}, {place}{inside}")
    return lines


def with_numbers(image: bytes, regions: list[Region]) -> bytes:
    """The drawing with a number on every area."""
    page = open_page(image)
    draw, font, radius = ImageDraw.Draw(page), ImageFont.load_default(22), 15
    for number, region in enumerate(regions, start=1):
        x, y = region.point[0] * page.width, region.point[1] * page.height
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill="#d00000")
        draw.text((x, y), str(number), fill="white", font=font, anchor="mm")
    output = io.BytesIO()
    page.save(output, "PNG")
    return output.getvalue()
