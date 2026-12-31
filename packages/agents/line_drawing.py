"""Turn a colour picture of an invention (a CAD screenshot or a photo) into a black line drawing.

Patent applications need black and white line drawings, but inventors send screenshots. This is
image processing, not a generative model: every line comes from an edge in the picture of the
inventor, so no part can be invented.
"""

import io

import numpy as np
from PIL import Image
from scipy import ndimage

SIDE = 1600
DETAIL = {1: (0.16, 0.34, 60), 2: (0.09, 0.22, 35), 3: (0.05, 0.13, 20)}  # weak edge, strong edge, shortest line
LINE = 3  # pixels


def load(image: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(image)) as opened:
        page = opened.convert("RGB")
    scale = SIDE / max(page.size)
    page = page.resize((round(page.width * scale), round(page.height * scale)), Image.LANCZOS)
    return np.asarray(page).astype(np.float32) / 255


def is_line_drawing(image: bytes) -> bool:
    """Mostly white without colours: nothing has to be converted."""
    pixels = load(image)
    colour = pixels.max(axis=2) - pixels.min(axis=2)
    middle = (pixels.mean(axis=2) > 0.25) & (pixels.mean(axis=2) < 0.92)
    return bool((colour > 0.16).mean() < 0.01 and middle.mean() < 0.12)


def gradient(pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(strength, x, y) of the strongest colour channel, so that red on green is an edge too."""
    smooth = np.stack([ndimage.gaussian_filter(ndimage.median_filter(pixels[..., c], 5), 1.4) for c in range(3)], axis=2)
    x, y = (ndimage.sobel(smooth, axis=a, mode="nearest") for a in (1, 0))
    strength = np.hypot(x, y)
    best = strength.argmax(axis=2)[..., None]
    return tuple(np.take_along_axis(v, best, axis=2)[..., 0] for v in (strength, x, y))


def thin(strength: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Keep only the middle of every edge (the pixel that is stronger than both sides of the edge)."""
    angle = (np.rad2deg(np.arctan2(y, x)) + 180) % 180
    result = np.zeros(strength.shape, bool)
    for low, high, step in ((0, 22.5, (0, 1)), (22.5, 67.5, (1, 1)), (67.5, 112.5, (1, 0)), (112.5, 157.5, (1, -1)), (157.5, 180.1, (0, 1))):
        ahead = np.roll(strength, (-step[0], -step[1]), axis=(0, 1))
        behind = np.roll(strength, step, axis=(0, 1))
        result |= (angle >= low) & (angle < high) & (strength >= ahead) & (strength > behind)
    result[[0, 1, -2, -1], :] = result[:, [0, 1, -2, -1]] = False  # the frame of the picture is not an edge
    return result


DARKER = {1: 0.30, 2: 0.18, 3: 0.10}  # how much darker than its surroundings a line is


def is_drawn(pixels: np.ndarray) -> bool:
    """A drawing on a grey page, perhaps with a coloured part or arrow: its lines exist already."""
    light = pixels.mean(axis=2)
    page = np.median(light)
    colour = pixels.max(axis=2) - pixels.min(axis=2)
    return bool(page > 0.85 and (np.abs(light - page) < 0.03).mean() > 0.6 and (colour > 0.16).mean() < 0.2)


def drawn_lines(pixels: np.ndarray, detail: int) -> bytes:
    """Keep the lines as they are drawn and make every surface white. Finding edges would draw both sides of each line."""
    light = pixels.min(axis=2) * 0.5 + pixels.mean(axis=2) * 0.5
    surface = ndimage.median_filter(light[::2, ::2], 21)
    surface = np.repeat(np.repeat(surface, 2, axis=0), 2, axis=1)[: light.shape[0], : light.shape[1]]
    gray = 255 * (1 - np.clip((surface - light) / DARKER[detail] - 0.25, 0, 1))
    output = io.BytesIO()
    Image.fromarray(gray.astype(np.uint8)).save(output, "PNG")
    return output.getvalue()


def to_line_drawing(image: bytes, detail: int = 2) -> bytes:
    """`detail` 1 keeps only strong outlines, 3 also weak edges."""
    pixels = load(image)
    if is_drawn(pixels):
        return drawn_lines(pixels, detail)
    weak, strong, shortest = DETAIL[detail]
    strength, x, y = gradient(pixels)
    middle = thin(strength, x, y)
    labels, count = ndimage.label(middle & (strength > weak), np.ones((3, 3)))
    if count:
        numbers = np.arange(1, count + 1)
        strongest = ndimage.maximum(strength, labels, numbers)
        length = ndimage.sum(middle, labels, numbers)
        lines = np.isin(labels, numbers[(strongest > strong) & (length >= shortest)])
    else:
        lines = np.zeros(strength.shape, bool)
    lines = ndimage.binary_closing(np.pad(lines, 9), np.ones((5, 5)))[9:-9, 9:-9]  # close small gaps
    lines = ndimage.binary_dilation(lines, ndimage.generate_binary_structure(2, 1), iterations=(LINE - 1) // 2)
    gray = ndimage.gaussian_filter(np.where(lines, 0.0, 255.0), 0.6)  # softer steps in slanted lines
    output = io.BytesIO()
    Image.fromarray(gray.astype(np.uint8)).save(output, "PNG")
    return output.getvalue()
