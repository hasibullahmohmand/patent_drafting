"""Word file with the specification and the claims."""

import io

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

from packages.agents.claims import TITLE_NUMERAL, mentioned
from patent_api.services.figures import add_figure_list, as_shown, patent_caption, with_numerals


def add_text(document, text: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = paragraph.add_run(text)
    if "[UZMAN" in text:  # must be noticed before the application is sent
        run.bold = True
        run.font.color.rgb = RGBColor(0xC0, 0x28, 0x28)


def question_file(title: str, questions: list[dict]) -> bytes:
    """The questions with room for the answers, to be sent to the inventor."""
    document = docx.Document()
    document.styles["Normal"].font.name, document.styles["Normal"].font.size = "Calibri", Pt(11)
    document.add_heading(f"Buluşçuya sorular: {title}", 1)
    document.add_paragraph("Lütfen her sorunun altına kısa ve açık bir cevap yazın. Bilmediğiniz veya karar verilmemiş olanlara “bilinmiyor” yazabilirsiniz.")
    for number, item in enumerate(questions, start=1):
        table = document.add_table(2, 1, style="Table Grid")
        table.cell(0, 0).paragraphs[0].add_run(f"{number}. {item['question']}").bold = True
        table.rows[1].height = Cm(2)
        document.add_paragraph()
    output = io.BytesIO()
    document.save(output)
    return output.getvalue()


def read_answers(content: bytes, questions: list[dict]) -> list[dict]:
    """The answers from a filled question file, matched with the text of the question; empty for another document."""
    try:
        tables = docx.Document(io.BytesIO(content)).tables
    except Exception as error:  # a damaged file raises many kinds of errors
        raise ValueError("Bu dosya okunamadı. Doldurulmuş Word dosyasını seçin.") from error
    written = {t.cell(0, 0).text.partition(". ")[2].strip(): t.cell(1, 0).text.strip() for t in tables if len(t.rows) == 2}
    if not any(item["question"] in written for item in questions):
        return []  # some other document, see `statements`
    return [{**item, "answer": written.get(item["question"], "")} for item in questions]


def abstract(state: dict) -> list[str]:
    """Put together from the approved text only, so that it cannot say anything new."""
    if not state.get("specification") or not state.get("claims"):
        return []
    parts = {s["title"]: s["paragraphs"] for s in state["specification"]}
    names = mentioned(state["claims"][0]["text"], [name for number, name in state["references"].items() if number != TITLE_NUMERAL])
    numerals = {name: number for number, name in state["references"].items()}
    listed = [f"{name} ({numerals[name]})" for name in names]
    contents = " ve ".join([", ".join(listed[:-1]), listed[-1]] if len(listed) > 1 else listed)
    field = [p.replace(" ile ilgilidir", f" ({TITLE_NUMERAL}) ile ilgilidir") for p in parts.get("TEKNİK ALAN", [])[:1]]
    purpose = parts.get("BULUŞUN KISA AÇIKLAMASI", [])[:1]
    return [" ".join([*field, *purpose, *([f"Buluş; {contents} içermektedir."] if contents else [])])]


def figure_key(figure: dict, references: dict[str, str]) -> str:
    """'(2) gövde, (3) mil': what the numerals in one drawing mean."""
    shown = {label["name"] for label in figure.get("labels") or [] if not label.get("keep")}
    shown |= {mark["name"] for mark in figure["marks"] if not mark.get("suggested")}
    return ", ".join(f"({number}) {name}" for number, name in references.items() if name in shown)


def word_file(title: str, state: dict, figures: list[dict]) -> bytes:
    state = add_figure_list(state, figures)  # the drawings can change after the approval
    document = docx.Document()
    normal = document.styles["Normal"]
    normal.font.name, normal.font.size = "Times New Roman", Pt(12)
    normal.paragraph_format.line_spacing = 1.5
    for section in document.sections:
        section.left_margin = section.right_margin = section.top_margin = section.bottom_margin = Cm(2.5)

    def heading(text: str) -> None:
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.keep_with_next = True
        paragraph.add_run(text).bold = True

    document.sections[0].header.paragraphs[0].text = (
        "TASLAK – patent uzmanı incelemelidir" if state.get("specification_approved")
        else "TASLAK – denetim ve uzman onayı tamamlanmadı")
    if state.get("specification"):
        heading("TARİFNAME")
        heading(title.replace("i", "İ").upper())
        for section in state["specification"]:
            heading(section["title"])
            for text in section["paragraphs"]:
                add_text(document, text)
        document.add_page_break()
    heading("İSTEMLER")
    for claim in state.get("claims", []):
        add_text(document, f"{claim['number']}. {claim['text']}")
    if summary := abstract(state):
        document.add_page_break()
        heading("ÖZET")
        heading(title.replace("i", "İ").upper())
        for text in summary:
            add_text(document, text)
    for figure in figures:
        document.add_page_break()
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        picture = with_numerals(as_shown(bytes(figure["image"]), figure.get("labels"), state.get("references", {})), figure["marks"], state.get("references", {}))
        shape = paragraph.add_run().add_picture(io.BytesIO(picture), width=Cm(16))
        if shape.height > Cm(19):  # a tall drawing must fit on the page with its caption
            shape.width, shape.height = int(shape.width * Cm(19) / shape.height), Cm(19)
        paragraph.paragraph_format.keep_with_next = True
        label = document.add_paragraph()
        label.alignment = WD_ALIGN_PARAGRAPH.CENTER
        label.add_run(f"Şekil {figure['number']}").bold = True
        if caption := patent_caption(figure["caption"], state.get("elements", [])):
            label.add_run(f": {caption}")
        if key := figure_key(figure, state.get("references", {})):
            label.paragraph_format.keep_with_next = True
            meaning = document.add_paragraph()
            meaning.alignment = WD_ALIGN_PARAGRAPH.CENTER
            meaning.add_run(key).font.size = Pt(10)
    if state.get("problems"):
        document.add_page_break()
        heading("KONTROL NOTLARI (başvurudan önce silin)")
        for problem in state["problems"]:
            document.add_paragraph(problem, style="List Bullet")
    output = io.BytesIO()
    document.save(output)
    return output.getvalue()
