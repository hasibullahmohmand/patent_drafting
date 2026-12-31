"""Make the pictures of a report look like the drawings of an application.

A report puts several drawings in one picture, each in a frame, and points at parts with coloured
arrows. An application shows every drawing as a figure of its own, in black, with thin curved lines
to the numerals. Everything here is image processing on the drawing of the inventor: nothing of the
part itself is drawn, so no detail can be invented.
"""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from packages.agents.line_drawing import is_drawn

COLOUR = 0.12  # difference of the channels; black lines have none
MOST_COLOUR = 0.03  # share of the page; more is a coloured part and not an arrow
GAP = 0.02  # empty strip between two drawings, share of the page
SMALLEST = 0.02  # share of the page; smaller pieces are remains of a text
FRAME = 0.7  # a straight line over so much of a piece is a frame
INK = 200  # grey value
PALE = 90  # grey value; frames are usually paler than the drawing
SMOOTH = 1000  # pixels


def can_be_divided(page: Image.Image) -> bool:
    """Black lines on a light page, with nothing coloured but a few arrows. Others are converted first."""
    pixels = np.asarray(page.convert("RGB")).astype(int)
    colour = pixels.max(axis=2) - pixels.min(axis=2)
    return bool((colour > COLOUR * 255).mean() < MOST_COLOUR and is_drawn(pixels / 255))


def without_arrows(page: Image.Image, labels: list[dict]) -> tuple[Image.Image, list[dict]]:
    """The page without its coloured arrows, and the labels with `tip`: where the arrow pointed."""
    pixels = np.asarray(page.convert("RGB")).copy()
    share = pixels.max(axis=2).astype(int) - pixels.min(axis=2)
    colour = ndimage.binary_dilation(share > COLOUR * 255)
    if not 0 < colour.mean() < MOST_COLOUR:
        return page, labels
    height, width = colour.shape
    arrows, _ = ndimage.label(ndimage.binary_dilation(colour, iterations=2))
    places = [np.nonzero(arrows == number) for number in range(1, arrows.max() + 1)]
    places = [(ys, xs) for ys, xs in places if len(ys) >= 40]
    pointed = []
    for label in labels:
        x0, y0, x1, y1 = (value * size for value, size in zip(label["boxes"][0], (width, height) * 2))
        found = []
        for ys, xs in places:
            away = np.hypot(np.maximum(np.maximum(x0 - xs, xs - x1), 0), np.maximum(np.maximum(y0 - ys, ys - y1), 0)).min()
            far = np.hypot(xs - (x0 + x1) / 2, ys - (y0 + y1) / 2).argmax()
            found.append((away, [round(float(xs[far]) / width, 4), round(float(ys[far]) / height, 4)]))
        nearest = min(found, default=(width, None), key=lambda item: item[0])
        pointed.append({**label, "tip": nearest[1]} if nearest[0] < 0.03 * max(width, height) else label)
    pixels[colour] = 255
    return Image.fromarray(pixels), pointed


def without_frames(ink: np.ndarray, grey: np.ndarray) -> np.ndarray:
    """Remove straight thin lines at the outside, with an empty strip between them and the drawing.

    A line inside the drawing, or one that is as dark as the drawing, belongs to the part.
    """
    ink = ink.copy()
    drawn = np.median(grey[ink]) if ink.any() else 0
    # top, bottom, left, right; all are views, so `ink` itself is changed
    for turned, shade in ((ink, grey), (ink[::-1], grey[::-1]), (ink.T, grey.T), (ink.T[::-1], grey.T[::-1])):
        size, total = len(turned), turned.sum()
        for row in np.nonzero(turned.mean(axis=1) >= FRAME)[0][:1]:
            last = row
            while last + 1 < size and turned[last + 1].mean() >= FRAME / 2:
                last += 1
            strip = turned[last + 2:last + 2 + max(3, round(0.015 * size))]
            line = shade[row:last + 1][turned[row:last + 1]]
            pale = np.median(line) > PALE and np.median(line) >= drawn
            if pale and strip.size and last - row < 5 and turned[:row].sum() < 0.03 * total and strip.mean() < 0.05 and turned[last + 2:].sum() > 0.2 * total:
                turned[max(0, row - 1):last + 2] = False
    return ink


def drawings_in(ink: np.ndarray, grey: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Boxes (left, top, right, bottom) of the separate drawings, in reading order."""
    height, width = ink.shape
    found = []

    def divide(x0: int, y0: int, x1: int, y1: int, depth: int = 0) -> None:
        part = ink[y0:y1, x0:x1]
        ys, xs = np.nonzero(part.any(axis=1))[0], np.nonzero(part.any(axis=0))[0]
        if not len(ys):
            return
        x0, x1, y0, y1 = x0 + xs[0], x0 + xs[-1] + 1, y0 + ys[0], y0 + ys[-1] + 1
        part = without_frames(ink[y0:y1, x0:x1], grey[y0:y1, x0:x1])
        if part.sum() != ink[y0:y1, x0:x1].sum() and depth < 12:
            ink[y0:y1, x0:x1] = part
            return divide(x0, y0, x1, y1, depth + 1)
        for axis, size in ((1, height), (0, width)):
            empty, count = ndimage.label(~part.any(axis=axis))
            gaps = [np.nonzero(empty == number)[0] for number in range(1, count + 1)]
            widest = max(gaps, key=len, default=[])
            if len(widest) >= GAP * size:
                middle = int(widest[len(widest) // 2])
                if axis == 1:
                    divide(x0, y0, x1, y0 + middle, depth), divide(x0, y0 + middle, x1, y1, depth)
                else:
                    divide(x0, y0, x0 + middle, y1, depth), divide(x0 + middle, y0, x1, y1, depth)
                return
        if (x1 - x0) * (y1 - y0) >= SMALLEST * width * height:
            found.append((int(x0), int(y0), int(x1), int(y1)))

    divide(0, 0, width, height)
    return found


def separate_drawings(page: Image.Image, labels: list[dict]) -> list[tuple[Image.Image, list[dict]]]:
    """Every drawing on a page of its own with its labels. The places of the labels are for the new page."""
    clean, labels = without_arrows(page, labels)
    width, height = clean.size
    empty = clean.copy()
    draw = ImageDraw.Draw(empty)
    for label in labels:
        for x0, y0, x1, y1 in label["boxes"]:
            draw.rectangle((x0 * width - 3, y0 * height - 3, x1 * width + 3, y1 * height + 3), fill="white")
    grey = np.asarray(empty.convert("L"))
    ink = grey < INK
    before = ink.copy()
    boxes = drawings_in(ink, grey)
    if not boxes:
        return [(page, labels)]
    pixels = np.asarray(empty).copy()
    pixels[ndimage.binary_dilation(before & ~ink, iterations=2) & ~ink] = 255  # the frames
    empty = Image.fromarray(pixels)

    def distance(box: tuple, point: tuple[float, float]) -> float:
        x, y = point[0] * width, point[1] * height
        return float(np.hypot(max(box[0] - x, 0, x - box[2]), max(box[1] - y, 0, y - box[3])))

    owner = []
    for label in labels:
        x0, y0, x1, y1 = label["boxes"][0]
        point = label.get("tip") or ((x0 + x1) / 2, (y0 + y1) / 2)
        owner.append(min(range(len(boxes)), key=lambda i: distance(boxes[i], point)))
    result = []
    for number, (x0, y0, x1, y1) in enumerate(boxes):
        room = round(0.16 * max(x1 - x0, y1 - y0))  # for the numerals
        page_size = (x1 - x0 + 2 * room, y1 - y0 + 2 * room)
        new = Image.new("RGB", page_size, "white")
        new.paste(empty.crop((x0, y0, x1, y1)), (room, room))

        def moved(x: float, y: float) -> tuple[float, float]:
            return (min(max((x * width - x0 + room) / page_size[0], 0.06), 0.94), min(max((y * height - y0 + room) / page_size[1], 0.06), 0.94))

        own = []
        for label, belongs in zip(labels, owner):
            if belongs != number:
                continue
            place = {"boxes": [[*moved(a, b), *moved(c, d)] for a, b, c, d in label["boxes"]], "painted": True}
            if label.get("tip"):
                tip = moved(*label["tip"])
                place |= {"tip": list(tip), "at": outside(tip, page_size, room)}
            own.append({**label, **place})
        spread(own)
        larger = max(1, -(-SMOOTH // max(page_size)))  # small drawings, so that the new lines are smooth
        new = new.resize((page_size[0] * larger, page_size[1] * larger), Image.LANCZOS)
        result.append((new, own))
    return result


def outside(tip: tuple[float, float], size: tuple[int, int], room: int) -> list[float]:
    """A place for the numeral in the margin next to the nearest side, a little higher or lower than the part."""
    width, height = size
    x, y = tip[0] * width, tip[1] * height
    half = room * 0.45
    choices = [(x, (half, y - room * 0.6)), (width - x, (width - half, y - room * 0.6)), (y, (x + room * 0.6, half)), (height - y, (x + room * 0.6, height - half))]
    _, (px, py) = min(choices, key=lambda choice: choice[0])
    return [min(max(px / width, 0.04), 0.96), min(max(py / height, 0.04), 0.96)]


def spread(labels: list[dict]) -> None:
    """Numerals must not be written on each other."""
    placed: list[list[float]] = []
    for label in labels:
        if "at" in label:
            while any(abs(label["at"][0] - p[0]) < 0.07 and abs(label["at"][1] - p[1]) < 0.07 for p in placed) and label["at"][1] < 0.9:
                label["at"][1] += 0.07
            placed.append(label["at"])


def curve(start: tuple[float, float], end: tuple[float, float], bend: float = 0.18) -> list[tuple[float, float]]:
    """A thin S-shaped line, as in patent drawings."""
    (x0, y0), (x1, y1) = start, end
    dx, dy = x1 - x0, y1 - y0
    steps = np.linspace(0, 1, 40)
    side = np.sin(2 * np.pi * steps) * bend / 2
    return [(x0 + dx * t - dy * s, y0 + dy * t + dx * s) for t, s in zip(steps, side)]
