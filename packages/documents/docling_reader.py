"""Read reports with Docling: paragraphs, numbered lists, tables and, in a PDF, the figures.

Docling decides what is a paragraph, a list item, a table or a picture. What a drawing shows is
read later by the vision model. Docling is an optional dependency (group ``documents``); without
it, or when it loses text, the built-in reader stays in use.
"""

import io
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal

READER_VERSION = "docling-1"
# A picture smaller than this in a PDF is a logo, a rule or a bullet.
_SMALLEST_FIGURE = 120
_NUMBER_MARKER_RE = re.compile(r"^\(?(?:\d{1,3}|[a-z]|[ivx]{1,4})[.)]$", re.IGNORECASE)
_WORD_RE = re.compile(r"\w+")


@dataclass(frozen=True, slots=True)
class Block:
    """One piece of the document in reading order."""

    kind: Literal["paragraph", "heading", "cell", "picture"]
    text: str = ""
    page: int | None = None
    # Table, row and column of a cell, counted from one.
    cell: tuple[int, int, int] | None = None
    picture: bytes | None = None


class DoclingError(RuntimeError):
    """Docling could not read the file; the built-in reader takes over."""


def _model_folder() -> Path:
    """Plain files in the project: the shared cache needs links that Windows refuses."""
    root = Path(__file__).resolve().parents[2]
    return Path(os.getenv("PATENT_DOCLING_MODELS", "") or root / "storage/models/docling")


def docling_wanted() -> bool:
    """Installed and not switched off with ``PATENT_DOCUMENT_READER=builtin``."""
    chosen = os.getenv("PATENT_DOCUMENT_READER", "").strip().lower()
    return chosen != "builtin" and find_spec("docling") is not None


@lru_cache(maxsize=1)
def _converter() -> Any:
    """Loading the layout models takes seconds, so one converter serves all documents."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import EasyOcrOptions, PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    if _model_folder().is_dir():
        options.artifacts_path = _model_folder()
    options.generate_picture_images = True
    options.images_scale = 2.0
    # Pages with a text layer keep it; only scanned areas are recognised, as Turkish.
    options.do_ocr = find_spec("easyocr") is not None
    if options.do_ocr:
        options.ocr_options = EasyOcrOptions(lang=["tr", "en"])
    return DocumentConverter(
        allowed_formats=[InputFormat.DOCX, InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)},
    )


def download_pdf_models() -> None:
    """Fetch the layout, table and Turkish OCR models that are not in the project yet."""
    from docling.utils.model_downloader import download_models

    download_models(
        output_dir=_model_folder(),
        progress=True,
        with_picture_classifier=False,
        with_form_field_classifier=False,
        with_code_formula=False,
        with_rapidocr=False,
        with_easyocr=find_spec("easyocr") is not None,
    )
    _converter.cache_clear()


def read_blocks(path: Path) -> tuple[Block, ...]:
    try:
        document = _converter().convert(path).document
        return tuple(blocks_of(document))
    except Exception as exc:  # Docling and its models raise many kinds of errors.
        raise DoclingError(f"{type(exc).__name__}: {exc}"[:300]) from exc


def blocks_of(document: Any) -> Iterator[Block]:
    """Turn a Docling document into blocks without losing or repeating text."""
    from docling_core.types.doc import (
        DocItemLabel,
        ListItem,
        PictureItem,
        TableItem,
        TextItem,
    )
    from docling_core.types.doc.document import InlineGroup

    # Docling splits a paragraph at every change of font; its parts belong together.
    parts_of_inline: dict[str, list[str]] = {}
    tables = 0
    in_table: set[str] = set()
    for item, _level in document.iterate_items(with_groups=True):
        parent = item.parent.cref if item.parent else ""
        if parent in in_table:
            # The cells already carry this text.
            in_table.add(item.self_ref)
            if not isinstance(item, PictureItem):
                continue
        page = item.prov[0].page_no if getattr(item, "prov", None) else None
        if isinstance(item, InlineGroup):
            texts = [child.resolve(document) for child in item.children]
            whole = "".join(getattr(t, "text", "") for t in texts)
            parts_of_inline[item.self_ref] = []
            if whole.strip():
                first = next((t for t in texts if getattr(t, "prov", None)), None)
                yield Block(
                    "paragraph", _tidy(whole), page=first.prov[0].page_no if first else None
                )
        elif isinstance(item, PictureItem):
            image = item.get_image(document)
            if image is not None:
                data = io.BytesIO()
                image.convert("RGB").save(data, format="PNG")
                yield Block(
                    "picture", _tidy(item.caption_text(document)), page, picture=data.getvalue()
                )
        elif isinstance(item, TableItem):
            tables += 1
            in_table.add(item.self_ref)
            for cell in item.data.table_cells:
                if cell.text.strip():
                    place = (tables, cell.start_row_offset_idx + 1, cell.start_col_offset_idx + 1)
                    yield Block("cell", _tidy(cell.text), page, cell=place)
        elif isinstance(item, TextItem) and item.text.strip():
            if parent in parts_of_inline:
                continue
            if item.label in (DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER):
                continue
            text = _tidy(item.text)
            if isinstance(item, ListItem) and _NUMBER_MARKER_RE.match(item.marker or ""):
                # The report says "3 numaralı unsur"; without its number nobody knows which.
                text = f"{item.marker} {text}"
            heading = item.label in (DocItemLabel.TITLE, DocItemLabel.SECTION_HEADER)
            yield Block("heading" if heading else "paragraph", text, page)


def _tidy(text: str) -> str:
    return re.sub(r"[ \t\u00a0]+", " ", text).strip()


def without_marker(text: str) -> str:
    """A list item as it is stored in the file: Word keeps the number apart."""
    head, _, rest = text.partition(" ")
    return rest if rest and _NUMBER_MARKER_RE.match(head) else text


def is_figure(picture: bytes) -> bool:
    from PIL import Image

    with Image.open(io.BytesIO(picture)) as image:
        return min(image.size) >= _SMALLEST_FIGURE


def look_of(picture: bytes) -> bytes:
    """The same picture has the same look, whichever file format carries it."""
    from PIL import Image

    with Image.open(io.BytesIO(picture)) as image:
        return bytes([*image.size[0].to_bytes(3), *image.size[1].to_bytes(3)]) + (
            image.convert("L").resize((24, 24)).tobytes()
        )


def lost_words(before: str, after: str) -> int:
    """How many words of the first text are missing in the second."""
    from collections import Counter

    return sum(
        (
            Counter(_WORD_RE.findall(before.casefold()))
            - Counter(_WORD_RE.findall(after.casefold()))
        ).values()
    )
