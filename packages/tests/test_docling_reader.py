"""Reading with Docling: what is taken over, what is left out, and when it is not used."""

import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from packages.documents import parsing
from packages.documents.docling_reader import Block, DoclingError, blocks_of, without_marker
from packages.documents.parsing import DocumentParserService, merge_docling
from packages.documents.research_report import scope_report_spans

LONG = "Buluş, gövde (1) içindeki yağın pim (2) ile dışarı aktarılmasını sağlayan bir düzenektir."


def _png(width: int, height: int, shade: int = 90) -> bytes:
    image = pytest.importorskip("PIL.Image")
    data = io.BytesIO()
    image.new("RGB", (width, height), (shade, 10, 10)).save(data, format="PNG")
    return data.getvalue()


def _word(tmp_path: Path, *paragraphs: str):
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    path = tmp_path / "rapor.docx"
    with zipfile.ZipFile(path, "w") as file:
        file.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            f"<w:body>{body}</w:body></w:document>",
        )
    source = SimpleNamespace(source_id="s", version=1, sha256="0" * 64, storage_ref=str(path))
    return DocumentParserService()._parse_docx(source, path), path


def test_list_numbers_come_in_and_the_names_on_the_cover_stay_out(tmp_path):
    plain, path = _word(tmp_path, "RAPOR", LONG, "Pim gövdeye takılır.")
    blocks = (
        Block("paragraph", "RAPOR"),
        Block("cell", "Ad Soyad: Deneme Kişi", cell=(1, 1, 1)),
        Block("paragraph", "HAZIRLAYAN"),
        Block("paragraph", LONG),
        Block("paragraph", "1. Pim gövdeye takılır."),
        Block("paragraph", "Dipnot metni."),
    )
    read = merge_docling(plain, blocks, path)
    assert [s.text for s in read.spans] == [
        "RAPOR",
        LONG,
        "1. Pim gövdeye takılır.",
        blocks[-1].text,
    ]
    assert [s.paragraph_number for s in read.spans] == [1, 2, 3, 4]
    assert read.notes.startswith("Read with Docling")


def test_a_reading_that_loses_text_is_not_used(tmp_path):
    plain, path = _word(tmp_path, LONG, "Pim, yay ve kapak birlikte gövdeyi kapatır ve yağı tutar.")
    read = merge_docling(plain, (Block("paragraph", LONG),), path)
    assert read.spans == plain.spans and "less text" in read.notes


def test_the_built_in_reader_takes_over_when_docling_fails(tmp_path, monkeypatch):
    plain, path = _word(tmp_path, LONG)

    def broken(_path):
        raise DoclingError("model dosyası yok")

    monkeypatch.setattr(parsing, "docling_wanted", lambda: True)
    monkeypatch.setattr(parsing, "read_blocks", broken)
    read = DocumentParserService()._prefer_docling(plain, path)
    assert read.spans == plain.spans and "model dosyası yok" in read.notes


def test_pdf_figures_get_their_caption_and_small_pictures_are_left_out(tmp_path):
    plain, _ = _word(tmp_path, LONG)
    path = tmp_path / "rapor.pdf"
    blocks = (
        Block("heading", "Buluşun Özeti", page=1),
        Block("paragraph", LONG, page=1),
        Block("picture", page=2, picture=_png(60, 40)),
        Block("picture", page=2, picture=_png(500, 400)),
        Block("paragraph", "Şekil 3: Pimin görünümü", page=2),
    )
    read = merge_docling(plain, blocks, path)
    (figure,) = read.extracted_visuals
    assert (figure.figure_number, figure.page_number) == ("3", 2)
    assert figure.caption == "Şekil 3: Pimin görünümü" and Path(figure.storage_ref).is_file()
    assert read.spans[1].section == "Buluşun Özeti" and read.spans[1].page_number == 1


def test_a_numbered_heading_ends_the_search_section():
    def scope(*texts):
        spans = [
            parsing.SourceSpan(span_id=str(n), source_id="s", text=t, excerpt_sha256="0" * 64)
            for n, t in enumerate(texts)
        ]
        return [kind for _, kind in scope_report_spans(spans)]

    assert scope(
        "2. ANAHTAR KELİMELER",
        "pin AND housing",
        "3.BULUŞTA YER ALAN UNSURLARIN MEVCUT PATENTLER İLE İLİŞKİSİ",
        "1. Pim gövdeye takılır.",
    ) == ["heading", "search", "heading", "invention"]


def test_marker_of_a_list_item():
    assert without_marker("3. Pim") == "Pim"
    assert without_marker("Pim 3. konumda") == "Pim 3. konumda"


def test_paragraph_parts_and_tables_of_a_docling_document():
    doc = pytest.importorskip("docling_core.types.doc")
    document = doc.DoclingDocument(name="rapor")
    group = document.add_inline_group()
    document.add_text(doc.DocItemLabel.TEXT, "Şekil 1: ", parent=group)
    document.add_text(doc.DocItemLabel.TEXT, "Gövde", parent=group)
    listing = document.add_list_group()
    document.add_list_item("Pim gövdededir.", enumerated=True, marker="2.", parent=listing)
    document.add_list_item("Yay pimi iter.", marker="-", parent=listing)
    cell = doc.TableCell(
        text="Malzeme",
        start_row_offset_idx=0,
        end_row_offset_idx=1,
        start_col_offset_idx=1,
        end_col_offset_idx=2,
    )
    document.add_table(doc.TableData(table_cells=[cell], num_rows=1, num_cols=2))
    assert [(b.kind, b.text, b.cell) for b in blocks_of(document)] == [
        ("paragraph", "Şekil 1: Gövde", None),
        ("paragraph", "2. Pim gövdededir.", None),
        ("paragraph", "Yay pimi iter.", None),
        ("cell", "Malzeme", (1, 1, 2)),
    ]
