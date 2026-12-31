"""Pictures of a document, and whether they show this invention or an earlier patent.

In the research report a drawing of an earlier patent has its number in the caption ("Şekil 7 - US...").
In the disclosure form the first question is about the known technique, the second about the invention.
A picture that these rules do not decide is "unknown"; the expert chooses.
"""

import io
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Literal, TypedDict

import docx
from PIL import Image
from pypdf import PdfReader

from patent_api.services.company_documents import KNOWN_QUESTION, NEW_QUESTION
from patent_api.services.figures import clean_image

MAX_PICTURES = 40
MIN_SIDE = 220  # smaller ones are logos and icons
CAPTION = re.compile(r"^\W*(?:şekil|figür|figure|fig\.|resim|görsel)\s*\.?\s*\d+\s*[-–—:.)]*\s*(.*)", re.IGNORECASE)
PATENT = re.compile(r"\b(?:US|EP|WO|DE|FR|GB|CN|JP|KR|ES|RU|TR|CA|IT)\s?/?\d{4,}")
LIST = re.compile(r"buluşta\s+yer\s+alan\s+unsurlar", re.IGNORECASE)  # the rest of the sentence differs between reports
Role = Literal["current", "prior", "unknown"]
ORDER = {"current": 0, "unknown": 1, "prior": 2}
WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
EMBED = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"


class Picture(TypedDict):
    image: bytes
    role: Role
    caption: str


class Place:
    """Where in the document are we? Both company templates are recognised by their own headings."""

    def __init__(self):
        self.lists = 0  # the report has the list of elements once in the summary and once before the comparison
        self.question = ""

    def read(self, text: str) -> None:
        self.lists += len(LIST.findall(text))
        if KNOWN_QUESTION.search(text):
            self.question = "known"
        if NEW_QUESTION.search(text):
            self.question = "new"

    def role(self, caption: str) -> Role:
        if PATENT.search(caption):
            return "prior"
        if self.question:
            return "current" if self.question == "new" else "prior"
        return "current" if self.lists == 1 and caption else "unknown"


def word_pictures(content: bytes) -> Iterator[tuple[bytes, Role, str]]:
    document = docx.Document(io.BytesIO(content))
    place, waiting = Place(), []  # pictures come before their caption
    for paragraph in document.element.body.iter(f"{WORD}p"):
        text = "".join(node.text or "" for node in paragraph.iter(f"{WORD}t")).strip()
        is_caption = CAPTION.match(text)
        if is_caption:
            yield from ((image, place.role(text), is_caption[1].strip()) for image in waiting)
            waiting = []
        elif text:  # other text: the pictures before it have no caption
            yield from ((image, place.role(""), "") for image in waiting)
            waiting = []
        place.read(text)
        for node in paragraph.iter():
            part = document.part.related_parts.get(node.get(EMBED, "")) if node.tag.endswith("}blip") else None
            if part is not None and part.content_type.startswith("image/"):
                waiting.append(part.blob)
    yield from ((image, place.role(""), "") for image in waiting)


def pdf_pictures(content: bytes) -> Iterator[tuple[bytes, Role, str]]:
    """The place on the page is not known, so a page that contains a border between two parts decides nothing."""
    place = Place()
    for page in PdfReader(io.BytesIO(content)).pages:
        text = page.extract_text() or ""
        before = (place.lists, place.question)
        place.read(text)
        captions = [line.strip() for line in text.splitlines() if CAPTION.match(line)]
        roles = {place.role(caption) for caption in captions or [""]}
        role = roles.pop() if len(roles) == 1 and before == (place.lists, place.question) else "unknown"
        try:
            images = [image.data for image in page.images]
        except Exception:  # some PDF images cannot be decoded; the text is still useful
            continue
        names = [CAPTION.match(c)[1].strip() for c in captions] if len(captions) == len(images) else [""] * len(images)
        yield from ((image, role, name) for image, name in zip(images, names))


def pictures(file_name: str, content: bytes) -> list[Picture]:
    """In the order of the document. Logos and unknown formats are left out."""
    kind = Path(file_name).suffix.lower()
    source = word_pictures(content) if kind == ".docx" else pdf_pictures(content) if kind == ".pdf" else []
    found: dict[bytes, Picture] = {}
    for image_file, role, caption in source:
        try:
            image = clean_image(image_file)
        except ValueError:
            continue
        with Image.open(io.BytesIO(image)) as opened:
            if min(opened.size) < MIN_SIDE:
                continue
        # The report shows the drawings of the invention a second time next to the other patents.
        found.setdefault(image, {"image": image, "role": role, "caption": caption[:300]})
    kept = sorted(found.values(), key=lambda p: ORDER[p["role"]])[:MAX_PICTURES]
    return [picture for picture in found.values() if picture in kept]
