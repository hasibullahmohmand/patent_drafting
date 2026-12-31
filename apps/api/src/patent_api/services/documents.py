"""Read the text of uploaded documents. The files themselves are not kept."""

import io
import re
from pathlib import Path

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

PRIVATE = (  # not needed for a claim, so it is never stored
    (re.compile(r"\bTR\d{2}(?:\s?\d{4}){5}\s?\d{2}\b"), "[IBAN]"),
    (re.compile(r"\b[1-9]\d{10}\b"), "[KİMLİK NO]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[E-POSTA]"),
    (re.compile(r"(?<!\d)(?:\+90[\s-]?|0)\(?5\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)"), "[TELEFON]"),
)


def hide_private_data(text: str) -> str:
    for pattern, label in PRIVATE:
        text = pattern.sub(label, text)
    return text


def read_word(content: bytes) -> str:
    document = docx.Document(io.BytesIO(content))
    lines = []
    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            lines.append(block.text)
        elif isinstance(block, Table):
            lines += [" | ".join(dict.fromkeys(cell.text.strip() for cell in row.cells)) for row in block.rows]
    return "\n".join(lines)


def read_pdf(content: bytes) -> str:
    text = "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(content)).pages)
    return re.sub(r"(?<![.!?:\n])\n(?=[a-zçğıöşü])", " ", text)  # join lines that were cut by the page width


def scanned_pages(file_name: str, content: bytes) -> list[bytes]:
    """The picture of every page if the PDF has no text at all, otherwise an empty list."""
    if Path(file_name).suffix.lower() != ".pdf":
        return []
    try:
        pages = PdfReader(io.BytesIO(content)).pages
        if any(len((page.extract_text() or "").strip()) > 30 for page in pages):
            return []
        images = [[image.data for image in page.images] for page in pages]
    except Exception:  # a damaged file raises many kinds of errors
        return []
    return [max(page, key=len) for page in images if page]


def read_document(file_name: str, content: bytes) -> str:
    """Raises ValueError with a message for the user."""
    kind = Path(file_name).suffix.lower()
    try:
        if kind == ".docx":
            text = read_word(content)
        elif kind == ".pdf":
            text = read_pdf(content)
        elif kind in (".txt", ".md"):
            text = content.decode("utf-8")
        else:
            raise ValueError("Yalnızca .docx, .pdf ve .txt dosyaları okunabilir.")
    except ValueError as error:
        if str(error).startswith("Yalnızca"):
            raise
        raise ValueError(f"{file_name} okunamadı.") from error
    except Exception as error:  # a damaged file raises many kinds of errors
        raise ValueError(f"{file_name} okunamadı.") from error
    text = re.sub(r"\n{3,}", "\n\n", hide_private_data(text)).strip()
    if not text:
        raise ValueError(f"{file_name} içinde metin yok. Buluşu metin kutusuna kendiniz yazabilirsiniz.")
    return text
