import io

import docx
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from PIL import Image

from packages.agents.scan_reader import read_scan
from patent_api.services.document_pictures import pictures


def picture(color):
    output = io.BytesIO()
    Image.new("RGB", (400, 300), color).save(output, "PNG")
    return output.getvalue()


def word(*blocks):
    document = docx.Document()
    for block in blocks:
        document.add_picture(io.BytesIO(block)) if isinstance(block, bytes) else document.add_paragraph(block)
    output = io.BytesIO()
    document.save(output)
    return output.getvalue()


def test_report_drawings_of_earlier_patents_are_separated():
    own, other, open_question = picture("red"), picture("green"), picture("blue")
    report = word(picture("black"), "Buluşta yer alan unsurlar aşağıdaki gibidir:", "1. kapak", own, "Şekil 1 - Kapağın görünümü",
                  "US1234567", "Buluşta yer alan unsurlar ile karşılaştırma", own, "Şekil 1 - Kapağın görünümü",
                  other, "Şekil 2 - US1234567 numaralı patent", open_question, "Şekil 3 - Yandan görünüm")
    found = pictures("rapor.docx", report)
    assert [(p["role"], p["caption"]) for p in found] == [
        ("unknown", ""), ("current", "Kapağın görünümü"), ("prior", "US1234567 numaralı patent"), ("unknown", "Yandan görünüm")]


def test_form_drawings_follow_the_two_questions():
    form = word("Tekniğin bilinen durumunu ve sorunlarını açıklayınız.", picture("red"), "Şekil 1: Bilinen kapak",
                "Buluşunuzun, tekniğin bilinen durumundan farklı olan unsurlarını açıklayınız.", picture("green"))
    assert [p["role"] for p in pictures("form.docx", form)] == ["prior", "current"]


def test_drawings_of_the_invention_are_kept_first_when_there_are_too_many(monkeypatch):
    monkeypatch.setattr("patent_api.services.document_pictures.MAX_PICTURES", 1)
    form = word("Tekniğin bilinen durumunu ve sorunlarını açıklayınız.", picture("red"),
                "Buluşunuzun, tekniğin bilinen durumundan farklı olan unsurlarını açıklayınız.", picture("green"))
    assert [p["role"] for p in pictures("form.docx", form)] == ["current"]


def test_empty_scanned_page_gives_no_text():
    assert read_scan(RunnableLambda(lambda messages: AIMessage("[boş]")), picture("white")) == ""
