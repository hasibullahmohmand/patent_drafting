"""Old numerals and words that are written inside the pictures of the report.

The pictures of a report carry its own numerals ("5" is the gear), but the claims number the parts
anew ("5" is the sump). A reader for printed text finds every label and its exact place, the model
only says which approved part a label means, and code writes the numeral of the claims in its place.
The original picture is never changed: the labels are stored beside it and painted for the document.
"""

import io
import re
import threading

import numpy as np
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from PIL import Image, ImageDraw, ImageFont
from pydantic import Field

from packages.agents.figure_reader import as_message
from packages.agents.figure_split import curve
from packages.agents.line_drawing import is_line_drawing
from packages.domain.schemas import Schema
from packages.rag.corporate_search import normalize

NUMERAL = re.compile(r"[1-9]\d{0,2}[a-z]?")
SECTION = re.compile(r"(?:SECTION|KES[İI]T)\s*([A-Z]\s*[-–]\s*[A-Z])", re.IGNORECASE)
ENLARGE = (2, 3, 1)  # each size finds some small numerals that the others miss

MAX_READ = 4000  # pixels

_engine = None
_lock = threading.Lock()


class LabelMeaning(Schema):
    label: int = Field(description="Number of the label in the list")
    name: str = Field(description="Exact name of the part, or an empty string")


class LabelMeanings(Schema):
    labels: list[LabelMeaning]


def _reader():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR  # loaded only when a picture is read

        _engine = RapidOCR()
    return _engine


def printed_text(image: bytes) -> list[tuple[str, float, tuple[float, float, float, float]]]:
    """(text, certainty, box) with the box as parts of the width and the height."""
    with Image.open(io.BytesIO(image)) as opened:
        page = opened.convert("RGB")
    width, height = page.size
    result: list = []
    for enlarge in ENLARGE:
        if max(page.size) * enlarge > MAX_READ and enlarge > 1:
            continue
        pixels = np.asarray(page.resize((width * enlarge, height * enlarge), Image.LANCZOS))[:, :, ::-1]
        with _lock:
            found, _ = _reader()(pixels, text_score=0.3, box_thresh=0.3)
        for corners, text, score in found or []:
            xs, ys = [c[0] / enlarge / width for c in corners], [c[1] / enlarge / height for c in corners]
            box = (min(xs), min(ys), max(xs), max(ys))
            if is_label(text.strip(), score) and not any(overlap(box, other[2]) for other in result):
                result.append((text.strip(), float(score), box))
    return result


def overlap(a: tuple, b: tuple) -> bool:
    """Lines of text under each other may touch; the same text found twice covers itself."""
    shared = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return shared > 0.3 * min((v[2] - v[0]) * (v[3] - v[1]) for v in (a, b))


def is_label(text: str, score: float) -> bool:
    """Lines of a drawing are sometimes read as letters, so words need more certainty than numerals."""
    return bool(NUMERAL.fullmatch(text)) or score >= 0.7 and len(re.findall(r"[^\W\d_]", text)) >= 3


def join_lines(labels: list[dict]) -> list[dict]:
    """'Rulman' / 'yağlama' / 'nozülü' under each other are one label. It keeps the box of every line."""
    joined: list[dict] = []
    for label in sorted(labels, key=lambda item: item["boxes"][0][1]):
        x0, y0, x1, y1 = label["boxes"][0]
        for other in joined:
            a0, b0, a1, b1 = other["boxes"][-1]
            wordy = not NUMERAL.fullmatch(label["text"]) and not NUMERAL.fullmatch(other["text"])
            if wordy and min(x1, a1) - max(x0, a0) > 0.5 * min(x1 - x0, a1 - a0) and -0.3 * (b1 - b0) < y0 - b1 < 0.7 * (b1 - b0):
                other["text"] += " " + label["text"]
                other["boxes"].append(label["boxes"][0])
                break
        else:
            joined.append(label)
    return joined


def read_labels(image: bytes) -> list[dict]:
    """`name` is the part, `text_new` other words to write, `keep` leaves the label as it is; otherwise it is painted over."""
    found = join_lines([{"text": text, "boxes": [[round(v, 4) for v in box]], "name": "", "text_new": "", "keep": False}
                        for text, score, box in printed_text(image)])
    for label in found:
        if section := SECTION.match(label["text"]):
            label["text_new"] = re.sub(r"[^A-Za-z]+", "-", section[1]).upper()  # "A-A" needs no word
    return found


def label_meanings(llm: BaseChatModel, pictures: list[tuple[int, str, bytes]], texts: list[str], parts: dict[str, str]) -> dict[str, str]:
    """`pictures` are (number, caption, image). All pictures in one question: the same numeral is the same part in all of them."""
    content: list = []
    for number, caption, image in pictures:
        content += [{"type": "text", "text": f"Figure {number}: {caption}"}, as_message(image, "").content[0]]
    listed = "\n".join(f"{i}. {text}" for i, text in enumerate(texts, 1))
    names = "\n".join(f'- "{name}": {text}' for name, text in parts.items())
    content.append({"type": "text", "text": (
        "These technical drawings belong to one invention. Labels are printed in them: numerals with a line to a part, and words. "
        "Say for every label in the list which of the approved parts it means. Follow the line or arrow from the label to its end. "
        "A numeral means the same part in every figure, and words beside a numeral explain it. A letter after the numeral (1a) is a detail of "
        "part 1 and may be a part of its own. Copy the name exactly. Give an empty string if no approved part fits; do not guess.\n\n"
        f"Labels:\n{listed}\n\nApproved parts:\n{names}")})
    answer = llm.with_structured_output(LabelMeanings, include_raw=True).invoke([HumanMessage(content)])["parsed"]
    known = {normalize(name): name for name in parts}
    return {texts[item.label - 1]: known[normalize(item.name)] for item in (answer.labels if answer else [])
            if 1 <= item.label <= len(texts) and normalize(item.name) in known}


def with_meanings(labels: list[dict], meanings: dict[str, str]) -> list[dict]:
    """Words that repeat a numeral of the same picture ('12' beside 'FLAT PLATES') are only painted over."""
    named = [{**label, "name": meanings.get(label["text"], "")} for label in labels]
    numerals = {label["name"] for label in named if NUMERAL.fullmatch(label["text"]) and label["name"]}
    return [{**label, "name": ""} if label["name"] in numerals and not re.search(r"\d", label["text"]) else label for label in named]


def with_labels(image: bytes, labels: list[dict], references: dict[str, str]) -> bytes:
    """Paint over the old labels and write the numerals of the claims in their places."""
    numbers = {name: number for number, name in references.items()}
    with Image.open(io.BytesIO(image)) as opened:
        page = opened.convert("RGB")
    if is_line_drawing(image):
        page = page.convert("L").convert("RGB")  # blue arrows become grey
    draw = ImageDraw.Draw(page)
    pixels = np.asarray(page)
    for label in labels:
        if label.get("keep") and not label.get("painted"):
            continue
        for x0, y0, x1, y1 in [] if label.get("painted") else label["boxes"]:  # painted: already removed, see figure_split
            space = max(2, round((y1 - y0) * page.height * 0.12))
            left, top = max(0, round(x0 * page.width) - space), max(0, round(y0 * page.height) - space)
            right, bottom = min(page.width - 1, round(x1 * page.width) + space), min(page.height - 1, round(y1 * page.height) + space)
            edge = np.concatenate([pixels[top, left:right + 1], pixels[bottom, left:right + 1], pixels[top:bottom + 1, left], pixels[top:bottom + 1, right]])
            draw.rectangle((left, top, right, bottom), fill=tuple(int(v) for v in np.median(edge, axis=0)))
        text = label["text"] if label.get("keep") else numbers.get(label.get("name", ""), "") or label.get("text_new", "")
        if text:
            x0, y0, x1, y1 = label["boxes"][0]
            size = max(12, round(max(page.size) / 45), round((y1 - y0) * page.height))
            x, y = label.get("at") or ((x0 + x1) / 2, (y0 + y1) / 2)
            if tip := label.get("tip"):
                line = curve((tip[0] * page.width, tip[1] * page.height), (x * page.width, y * page.height))
                draw.line(line[:36], fill="black", width=max(1, round(max(page.size) / 700)))
            draw.text((x * page.width, y * page.height), text, fill="black",
                      font=ImageFont.load_default(min(size, round(max(page.size) / 28))), anchor="mm")
    output = io.BytesIO()
    page.save(output, "PNG")
    return output.getvalue()
