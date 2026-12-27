"""Phase 2 document preparation tests on synthetic documents (no real case data)."""

import zipfile

import pymupdf
import pytest
from docx import Document

from domain.cases import ContentLabel, DocumentRole
from rag.documents.archives import UnsafeArchiveError, extract_archive, is_safe_member
from rag.documents.classification import caption_label, classify_document, repair_legacy_filename
from rag.documents.docx_extractor import extract_docx
from rag.documents.patent_reference_list import parse_reference_list
from rag.documents.pdf_extractor import extract_pdf
from rag.documents.privacy import extract_person_names, redact, redact_names


def _png(path, size=40):
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, size, size), False)
    pix.clear_with(200)
    pix.save(str(path))
    return path


@pytest.fixture
def synthetic_bbf(tmp_path):
    doc = Document()
    table = doc.add_table(rows=2, cols=3)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text, table.rows[0].cells[2].text = "Buluş Başlığı: Örnek Düzenek", "TC Kimlik No", "E-posta"
    table.rows[1].cells[0].text, table.rows[1].cells[1].text, table.rows[1].cells[2].text = "Adı Soyadı | Deneme Kişi", "12345678901", "deneme@example.com"
    doc.add_paragraph("Tekniğin bilinen durumunu ve problemleri açıklayınız.", style="List Paragraph")
    doc.add_paragraph("Bilinen sistemlerde sızdırmazlık sorunu vardır.")
    doc.add_paragraph().add_run().add_picture(str(_png(tmp_path / "a.png")))
    doc.add_paragraph("Şekil 1: US1234567 - Bilinen sızdırmazlık cihazı", style="Caption")
    doc.add_paragraph("Buluşunuzun, tekniğin bilinen durumundan farklı olan unsurlarını açıklayınız.", style="List Paragraph")
    doc.add_paragraph("Unsur 1 – Gövdeye (10) bağlı bir conta (12) kullanılır. Deneme Kişi tarafından önerilmiştir.", style="List Paragraph")
    doc.add_paragraph().add_run().add_picture(str(_png(tmp_path / "b.png")))
    doc.add_paragraph("Şekil 2: Buluşun perspektif görünümü", style="Caption")
    path = tmp_path / "bbf.docx"
    doc.save(str(path))
    return path


def test_docx_structure_labels_images_and_privacy(synthetic_bbf, tmp_path):
    out = tmp_path / "cases"
    res = extract_docx(synthetic_bbf, document_id="cdoc_x", case_id="synthetic:P9999",
                       role=DocumentRole.INVENTION_DISCLOSURE_FORM, cases_root=out, image_dir=out / "img")
    table = res.blocks[0]
    assert table.kind == "table" and table.administrative
    assert "12345678901" not in table.text and "deneme@example.com" not in table.text
    headings = [b for b in res.blocks if b.kind == "heading"]
    assert [h.label.label for h in headings] == [ContentLabel.PRIOR_ART, ContentLabel.CURRENT_INVENTION]
    assert [b.order for b in res.blocks] == list(range(len(res.blocks)))
    assert len(res.images) == 2
    assert res.images[0].label.label is ContentLabel.PRIOR_ART and res.images[0].caption.startswith("Şekil 1")
    assert res.images[1].label.label is ContentLabel.CURRENT_INVENTION
    assert all(i.label.source.value == "heuristic" for i in res.images)
    assert (out / res.images[0].relative_path).exists()
    names = extract_person_names([table.text])
    assert names == {"Deneme Kişi"}
    unsur = next(b for b in res.blocks if b.text.startswith("Unsur 1"))
    assert redact_names(unsur.text, names)[0].endswith("[REDACTED_PERSON] tarafından önerilmiştir.")


def test_pdf_admin_scanned_and_text_pages(tmp_path):
    pdf = pymupdf.open()
    p1 = pdf.new_page()
    p1.insert_text((50, 72), "PATENT BAŞVURUSU\nTahakkuk No 1\nTC Kimlik No 12345678901\nIBAN TR12 0001 0002 0003 0004 0005 00\nDekont Numarası 5")
    p2 = pdf.new_page()
    p2.insert_text((50, 72), "Description of the device (Latin-1 font in synthetic PDF)")
    p3 = pdf.new_page()
    p3.insert_image(pymupdf.Rect(50, 50, 300, 300), filename=str(_png(tmp_path / "scan.png", 200)))
    path = tmp_path / "final.pdf"
    pdf.save(str(path))
    out = tmp_path / "cases"
    res = extract_pdf(path, document_id="cdoc_p", case_id="synthetic:P9999", role=DocumentRole.FINAL_PATENT,
                      cases_root=out, image_dir=out / "img")
    pages = {p.page_number: p for p in res.pages}
    assert pages[1].administrative and not pages[2].administrative
    assert pages[3].scanned_suspect and pages[3].ocr_status == "deferred" and pages[3].render_path
    assert all("12345678901" not in b.text for b in res.blocks)
    assert any("Description" in b.text for b in res.blocks if not b.administrative)


def test_reference_list_parser_skips_margin_numbers_and_headers():
    text = (
        "Şekillerdeki parçalar tek tek numaralandırılmış olup bu numaraların karşılıkları aşağıda\nverilmiştir.\n10\n"
        "1. Gövde\n2. Conta\n9999/TR\n     201. Birinci yuva\n15\nA. Ana şaft\n"
        "Buluşun detaylı açıklaması aşağıda verilmiştir ve bu cümle uzun bir düzyazı satırıdır ki liste burada biter."
    )
    entries = parse_reference_list(text)
    assert [(e.reference, e.name) for e in entries] == [("1", "Gövde"), ("2", "Conta"), ("201", "Birinci yuva"), ("A", "Ana şaft")]
    assert parse_reference_list("Bu metinde liste yok.") == []


def test_reference_list_parser_name_first_layout():
    text = (
        "Şekillerdeki parçalar tek tek numaralandırılmış olup bu numaraların karşılıkları aşağıda\n5\nverilmiştir:\n"
        "Taşıyıcı sistem \n \n \n(S)\nBirinci kol  \n \n(1) \n10\nİkinci kol (2)\nAlt modül\n \n(H1)\n"
        "Buluşun Açıklaması\n"
        "Bu buluş, hava araçlarında kullanılan taşıyıcı sistemlerle ilgilidir ve uzun bir düzyazı satırıdır burada."
    )
    entries = parse_reference_list(text)
    assert [(e.reference, e.name) for e in entries] == [
        ("S", "Taşıyıcı sistem"), ("1", "Birinci kol"), ("2", "İkinci kol"), ("H1", "Alt modül")]


def test_redaction_keeps_publication_numbers():
    text, n = redact("İletişim: a.b@example.com, 0312 555 44 33, 12345678901; bkz. US2099123456A1 ve EP9876543B1")
    assert n == 3 and "US2099123456A1" in text and "EP9876543B1" in text


@pytest.mark.parametrize(
    ("path", "role"),
    [
        ("Case/application_as_filed.pdf", DocumentRole.FINAL_PATENT),
        ("Case/FM.STR.0024T.docx", DocumentRole.INVENTION_DISCLOSURE_FORM),
        ("Case/Örnek Buluş Bildirim Formu.pdf", DocumentRole.INVENTION_DISCLOSURE_FORM),
        ("Case/X_Araştırma Raporu.docx", DocumentRole.RESEARCH_REPORT),
        ("Case/US1234567-Some device.pdf", DocumentRole.PRIOR_ART),
        ("Case/Buluşçu ile Soru Cevap.docx", DocumentRole.INVENTOR_QA),
        ("Case/P9999_search_results_x.xlsx", DocumentRole.OTHER_SUPPORTING),
        ("Case/Mail.msg", DocumentRole.OTHER_SUPPORTING),
    ],
)
def test_document_roles(path, role):
    assert classify_document(path)[0] is role


def test_legacy_filename_repair_per_component():
    assert repair_legacy_filename("Örnek İçin/Buluƒçu ile Görüƒme Notlarì.docx") == "Örnek İçin/Buluşçu ile Görüşme Notları.docx"


def test_caption_rules_are_conservative():
    assert caption_label("Şekil 3: US1234567 - Clamp", None).label is ContentLabel.PRIOR_ART
    assert caption_label("Şekil 1: Buluşun perspektif görünümü", None).label is ContentLabel.CURRENT_INVENTION
    assert caption_label("Şekil 2: Mevcut helikopter güç aktarma sistemi", None).label is ContentLabel.UNKNOWN


def test_safe_archive_extraction(tmp_path):
    assert is_safe_member("a/b.txt") and not is_safe_member("../x") and not is_safe_member("C:/x") and not is_safe_member("/x")
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as zf:
        zf.writestr("klasör/dosya.txt", "içerik")
    before = good.read_bytes()
    manifest = extract_archive(good, tmp_path / "out")
    assert [m.relative_path for m in manifest] == ["klasör/dosya.txt"] and good.read_bytes() == before
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../evil.txt", "x")
    with pytest.raises(UnsafeArchiveError):
        extract_archive(bad, tmp_path / "out2")
    assert not (tmp_path / "evil.txt").exists()
