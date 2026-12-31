"""The patent text as a Word file in the layout of the corporation's filed applications.

Running text without section headings, the claims and the abstract on pages of their own, and
one page per drawing at the end.
"""

import struct
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

from packages.drafting.specification import PatentSpecificationDraft

_EMU_PER_PIXEL = 9525
_MAX_WIDTH = 5_760_000  # 16 cm
_MAX_HEIGHT = 7_920_000  # 22 cm
_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PACKAGE = "http://schemas.openxmlformats.org/package/2006"
_IN_ORDER = (
    "technical_field",
    "background",
    "technical_problem_and_objective",
    "summary_of_invention",
)
_AFTER_LISTS = ("detailed_description", "operating_principle", "embodiments_and_alternatives")


@dataclass(frozen=True, slots=True)
class Drawing:
    """A drawing of the invention; its place in the list is its figure number."""

    data: bytes
    extension: str


def image_size(data: bytes) -> tuple[int, int] | None:
    """Width and height of a PNG or JPEG in pixels."""
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        width, height = struct.unpack(">II", data[16:24])
        return width, height
    if data[:2] != b"\xff\xd8":
        return None
    at = 2
    while at + 9 < len(data) and data[at] == 0xFF:
        marker = data[at + 1]
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            height, width = struct.unpack(">HH", data[at + 5 : at + 9])
            return width, height
        at += 2 + struct.unpack(">H", data[at + 2 : at + 4])[0]
    return None


def _p(text: str = "", style: str = "", *, new_page: bool = False) -> str:
    properties = f'<w:pStyle w:val="{style}"/>' if style else ""
    if new_page:
        properties += "<w:pageBreakBefore/>"
    head = f"<w:pPr>{properties}</w:pPr>" if properties else ""
    run = f'<w:r><w:t xml:space="preserve">{escape(text)}</w:t></w:r>' if text else ""
    return f"<w:p>{head}{run}</w:p>"


def _picture(number: int, drawing: Drawing) -> str:
    width, height = image_size(drawing.data) or (800, 600)
    cx, cy = max(width, 1) * _EMU_PER_PIXEL, max(height, 1) * _EMU_PER_PIXEL
    scale = min(_MAX_WIDTH / cx, _MAX_HEIGHT / cy, 1.0)
    size = f'cx="{int(cx * scale)}" cy="{int(cy * scale)}"'
    name = f"Şekil {number}"
    main = "http://schemas.openxmlformats.org/drawingml/2006"
    return (
        '<w:p><w:pPr><w:pStyle w:val="Sekil"/><w:pageBreakBefore/></w:pPr><w:r><w:drawing>'
        f'<wp:inline xmlns:wp="{main}/wordprocessingDrawing" distT="0" distB="0" distL="0" '
        f'distR="0"><wp:extent {size}/><wp:docPr id="{number}" name="{name}" descr="{name}"/>'
        f'<a:graphic xmlns:a="{main}/main"><a:graphicData uri="{main}/picture">'
        f'<pic:pic xmlns:pic="{main}/picture"><pic:nvPicPr><pic:cNvPr id="{number}" '
        f'name="{name}"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill>'
        f'<a:blip r:embed="rIdImg{number}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext {size}/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
        "</a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"
    )


def _numeral_lines(content: str) -> list[str]:
    """ "8: kova" becomes "8. Kova"; a letter is written "(M) Mühimmat"."""
    lines = []
    for line in content.splitlines():
        number, _, label = line.partition(":")
        number, label = number.strip(), label.strip()
        if not label:
            lines.append(line.strip())
        elif number != "-":
            label = {"i": "İ", "ı": "I"}.get(label[0], label[0].upper()) + label[1:]
            mark = f"{number}." if number[:1].isdigit() else f"({number})"
            lines.append(f"{mark} {label}")
    return [line for line in lines if line]


def _style(name: str, paragraph: str, run: str = "", *, default: bool = False) -> str:
    kind = ' w:default="1"' if default else ""
    return (
        f'<w:style w:type="paragraph"{kind} w:styleId="{name}"><w:name w:val="{name}"/>'
        f"<w:pPr>{paragraph}</w:pPr><w:rPr>{run}</w:rPr></w:style>"
    )


_STYLES = (
    f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:styles xmlns:w="{_W}">'
    '<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" '
    'w:cs="Arial"/><w:sz w:val="22"/><w:lang w:val="tr-TR"/></w:rPr></w:rPrDefault>'
    "</w:docDefaults>"
    + _style(
        "Normal",
        '<w:spacing w:after="200" w:line="360" w:lineRule="auto"/><w:jc w:val="both"/>',
        default=True,
    )
    + _style("Baslik", '<w:keepNext/><w:spacing w:after="240"/><w:jc w:val="center"/>', "<w:b/>")
    + _style("Liste", '<w:spacing w:after="60"/><w:ind w:left="567"/>')
    + _style("Sekil", '<w:spacing w:after="120" w:line="240"/><w:jc w:val="center"/>')
    + _style("Durum", '<w:spacing w:after="240"/>', '<w:color w:val="7F7F7F"/><w:sz w:val="16"/>')
    + "</w:styles>"
)
_FOOTER = (
    f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:ftr xmlns:w="{_W}"><w:p><w:pPr>'
    '<w:jc w:val="center"/></w:pPr><w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r>'
    '<w:instrText xml:space="preserve"> PAGE </w:instrText></w:r><w:r>'
    '<w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>'
)


def _body(
    spec: PatentSpecificationDraft, status: Sequence[str], drawings: Sequence[Drawing]
) -> str:
    content = {s.section_key: s.content for s in spec.sections}

    def _lines(key: str) -> list[str]:
        return [line.strip() for line in content.get(key, "").splitlines() if line.strip()]

    title = content.get("title", "").replace("i", "İ").upper()
    parts = [_p(line, "Durum") for line in status]
    parts += [_p("TARİFNAME", "Baslik"), _p(title, "Baslik")]
    parts += [_p(line) for key in _IN_ORDER for line in _lines(key)]
    parts.append(
        _p(
            "Bu buluşun amacına ulaşmak için gerçekleştirilen düzenleme ekli şekillerde "
            "gösterilmiş olup, bu şekillerden;"
        )
        if drawings
        else ""
    )
    parts += [_p(line, "Liste") for line in _lines("brief_description_of_drawings")]
    numerals = _numeral_lines(content.get("reference_numerals", ""))
    if numerals:
        parts.append(
            _p(
                "Şekillerdeki parçalar tek tek numaralandırılmış olup bu numaraların "
                "karşılıkları aşağıda verilmiştir."
            )
        )
        parts += [_p(line, "Liste") for line in numerals]
    parts += [_p(line) for key in _AFTER_LISTS for line in _lines(key)]
    parts.append(_p("İSTEMLER", "Baslik", new_page=True))
    parts += [_p(line) for line in _lines("claims")]
    parts += [_p("ÖZET", "Baslik", new_page=True), _p(title, "Baslik")]
    parts += [_p(line) for line in _lines("abstract")]
    for number, drawing in enumerate(drawings, start=1):
        parts += [_picture(number, drawing), _p(f"Şekil {number}", "Sekil")]
    return "".join(parts)


def write_docx(
    spec: PatentSpecificationDraft,
    output_path: str | Path,
    *,
    status: Sequence[str] = (),
    drawings: Sequence[Drawing] = (),
) -> None:
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{_W}" xmlns:r="{_R}"><w:body>{_body(spec, status, drawings)}'
        '<w:sectPr><w:footerReference w:type="default" r:id="rIdFooter"/>'
        '<w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1417" w:right="1417" w:bottom="1417" '
        'w:left="1417" w:header="708" w:footer="708" w:gutter="0"/></w:sectPr>'
        "</w:body></w:document>"
    )
    word = "application/vnd.openxmlformats-officedocument.wordprocessingml"
    extensions = sorted({d.extension for d in drawings})
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Types xmlns="{_PACKAGE}/content-types"><Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        + "".join(
            f'<Default Extension="{e}" ContentType="image/{"png" if e == "png" else "jpeg"}"/>'
            for e in extensions
        )
        + f'<Override PartName="/word/document.xml" ContentType="{word}.document.main+xml"/>'
        f'<Override PartName="/word/styles.xml" ContentType="{word}.styles+xml"/>'
        f'<Override PartName="/word/footer1.xml" ContentType="{word}.footer+xml"/></Types>'
    )
    package_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{_PACKAGE}/relationships"><Relationship Id="rId1" '
        f'Type="{_R}/officeDocument" Target="word/document.xml"/></Relationships>'
    )
    document_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="{_PACKAGE}/relationships">'
        f'<Relationship Id="rIdStyles" Type="{_R}/styles" Target="styles.xml"/>'
        f'<Relationship Id="rIdFooter" Type="{_R}/footer" Target="footer1.xml"/>'
        + "".join(
            f'<Relationship Id="rIdImg{n}" Type="{_R}/image" '
            f'Target="media/image{n}.{d.extension}"/>'
            for n, d in enumerate(drawings, start=1)
        )
        + "</Relationships>"
    )
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", package_rels)
        zf.writestr("word/document.xml", document)
        zf.writestr("word/_rels/document.xml.rels", document_rels)
        zf.writestr("word/styles.xml", _STYLES)
        zf.writestr("word/footer1.xml", _FOOTER)
        for n, d in enumerate(drawings, start=1):
            zf.writestr(f"word/media/image{n}.{d.extension}", d.data)


def export_full_patent_docx(
    spec: PatentSpecificationDraft,
    output_path: str | Path,
    *,
    drawings: Sequence[Drawing] = (),
    allow_unapproved_preview: bool = False,
) -> None:
    """Write the whole patent text; only an approved one leaves without the preview mark."""
    is_approved = spec.status == "approved" and spec.approved_by is not None
    if not is_approved and not allow_unapproved_preview:
        raise ValueError("Final full-patent DOCX export requires an expert-approved specification.")
    version = f"Proje: {spec.project_key} (v{spec.version_number})"
    status = (
        f"TAM PATENT TASLAĞI (ONAYLI — {spec.jurisdiction} v{spec.rule_version}) — {version}. "
        f"Onaylayan: {spec.approved_by}"
        if is_approved
        else f"ONAYSIZ TAM PATENT ÖNİZLEMESİ — NİHAİ BAŞVURU DEĞİLDİR — {version}"
    )
    write_docx(spec, output_path, status=(status,), drawings=drawings)
