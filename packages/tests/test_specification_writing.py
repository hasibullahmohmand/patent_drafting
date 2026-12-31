"""The specification the model writes, what the program checks, and the Word file."""

import struct
import zipfile
import zlib
from xml.etree import ElementTree

import pytest

from packages.agents.claim_planning import ClaimMaterial
from packages.agents.extraction import FigureInput
from packages.agents.specification_writing import (
    SpecificationBodyLLMOutput,
    SpecificationIntroLLMOutput,
    SpecificationWriter,
    source_text,
)
from packages.documents.parsing import SourceSpan
from packages.drafting.specification import (
    PatentSpecificationGenerator,
    SpecificationConsistencyValidator,
    preserve_section_edits,
)
from packages.drafting.specification_docx import (
    Drawing,
    export_full_patent_docx,
    image_size,
)
from packages.models.llm_gateway import ImageAttachment
from packages.tests.test_claim_planning import (
    FIRST,
    SPANS,
    TERMS,
    _claim,
    _draft,
    _plan,
    _snapshot,
    _strategy,
)

PRIOR = SourceSpan(
    span_id="r:9",
    source_id="r",
    text="US1234567 sayılı patentte kapak vidayla kapatılır.",
    excerpt_sha256="0" * 64,
)
INTRO = {
    "technical_field": "Bu buluş, kapak düzeneği ile ilgilidir",
    "background": [
        {"text": "US1234567 sayılı dokümanda vidalı kapak anlatılmaktadır", "span_ids": ["P4"]},
        {"text": "Bu çözümler pahalıdır", "span_ids": ["P44"]},
        {"text": "Kapaklar 75 kez açılmaktadır", "span_ids": ["P4"]},
    ],
    "objectives": [{"text": "Bu buluşla kapak [P1] kapalı tutulmaktadır", "span_ids": ["P1"]}],
    "figures": ["Şekil 3 - Bir kapak düzeneğinin kesit görünümüdür"],
    "abstract": "Bu buluş, kapağı [E02] kapalı tutan yay [E03] ile ilgilidir",
}
PARTS = {
    1: "Kapak düzeneği, gövde [E01], kapak [E02] ve yay [E03] içermektedir. Yay kapağı tutmaktadır",
    2: "Buluşun bir uygulamasında, kapak düzeneği, pim [E04] içermektedir",
}


def _png(width: int = 2, height: int = 1) -> bytes:
    def _chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    rows = b"".join(b"\0" + b"\xff\xff\xff" * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(rows))
        + _chunk(b"IEND", b"")
    )


FIGURE = FigureInput(
    attachment=ImageAttachment(media_type="image/png", base64_data="", sha256="0" * 64),
    file_name="a.png",
    source_id="2",
    source_version=1,
    figure_number="7",
)


class _Model:
    def __init__(self, parts: dict[int, str] | None = None, intro: dict | None = INTRO) -> None:
        self.parts, self.intro, self.asked = parts or PARTS, intro, []

    def __call__(self, part, question, model, _figures):
        self.asked.append((part, question))
        if part == "intro":
            return self.intro and SpecificationIntroLLMOutput.model_validate(
                self.intro, strict=False
            )
        return SpecificationBodyLLMOutput.model_validate(
            {
                "claims": [
                    {
                        "claim_number": n,
                        "summary": "Kapak düzeneği yay içermektedir",
                        "detail": text,
                        "figure_numbers": [1, 5],
                    }
                    for n, text in self.parts.items()
                ],
                "operating_principle": [
                    {"text": "Yay [E03] kapağı [E02] kapalı tutmaktadır", "span_ids": ["P1"]}
                ],
            },
            strict=False,
        )


def _written(model: _Model):
    claims = _draft(_strategy(_plan(FIRST, _claim("C2", "E04"))))
    snapshot = _snapshot()
    base = PatentSpecificationGenerator().generate(
        snapshot=snapshot, claim_draft=claims, terminology_map=TERMS
    )
    material = ClaimMaterial(snapshot, terms=TERMS, documents=(*SPANS, PRIOR))
    writer = SpecificationWriter(material, claims, prior_spans=(PRIOR,), figures=(FIGURE,))
    return claims, base, writer.write(model, base)


def _content(spec) -> dict[str, str]:
    return {s.section_key: s.content for s in spec.sections}


def _issues(spec, claims) -> dict[str, str]:
    report = SpecificationConsistencyValidator().validate(
        spec=spec,
        claim_draft=claims,
        snapshot=_snapshot(),
        approved_terms=TERMS,
        source_text=source_text((*SPANS, PRIOR)),
    )
    return {i.rule_id: i.severity for i in report.issues}


def _edited(spec, key: str, text: str):
    return spec.model_copy(
        update={
            "sections": tuple(
                s.model_copy(update={"content": text}) if s.section_key == key else s
                for s in spec.sections
            )
        }
    )


def test_every_claim_is_described_and_numbers_come_from_the_program():
    claims, _base, spec = _written(model := _Model())
    text = _content(spec)
    assert text["detailed_description"] == (
        "Kapak düzeneği, gövde (2), kapak (3) ve yay (4) içermektedir. Yay kapağı tutmaktadır "
        "(Şekil 1)."
    )
    assert text["embodiments_and_alternatives"].endswith("pim içermektedir (Şekil 1).")
    assert text["operating_principle"] == "Yay (4) kapağı (3) kapalı tutmaktadır."
    assert text["brief_description_of_drawings"] == (
        "Şekil 1 – Bir kapak düzeneğinin kesit görünümüdür."
    )
    assert text["technical_problem_and_objective"] == "Bu buluşla kapak kapalı tutulmaktadır."
    assert text["abstract"] == "Bu buluş, kapağı (3) kapalı tutan yay (4) ile ilgilidir."
    assert [part for part, _ in model.asked] == ["intro", "body"]
    assert '"önceki_teknik_cümleleri": ["P4"]' in model.asked[0][1]
    assert "vidayla" in model.asked[0][1]
    assert _issues(spec, claims) == {"SPEC_ELEMENT_WITHOUT_NUMERAL": "warning"}


def test_paragraphs_without_a_source_or_with_a_new_number_are_left_out_and_named():
    _claims, _base, spec = _written(_Model())
    background = next(s for s in spec.sections if s.section_key == "background")
    assert background.content == "US1234567 sayılı dokümanda vidalı kapak anlatılmaktadır."
    assert background.quotes == (PRIOR.text,)
    assert len(background.notes) == 2 and "75" in background.notes[1]


def test_a_claim_the_model_describes_wrongly_keeps_its_own_words():
    model = _Model({1: PARTS[1], 2: "Buluşun bir uygulamasında 9 mm pim [E04] bulunmaktadır"})
    claims, _base, spec = _written(model)
    assert [part for part, _ in model.asked] == ["intro", "body", "body"]
    assert "olmayan sayı: 9" in model.asked[-1][1]
    section = next(s for s in spec.sections if s.section_key == "embodiments_and_alternatives")
    assert section.content == (
        "Buluşun bir uygulamasında, kapak düzeneği, yayı (4) gövdeye (2) bağlayan en az bir pim "
        "içermektedir."
    )
    assert "İstem 2" in section.notes[0]
    assert "error" not in _issues(spec, claims).values()


def test_an_introduction_that_failed_is_not_passed_off_as_written():
    _claims, base, spec = _written(_Model(intro=None))
    background = next(s for s in spec.sections if s.section_key == "background")
    assert background.content == _content(base)["background"]
    assert background.generated_text is None and "yazılamadı" in background.notes[0]


def test_new_words_warn_and_new_numbers_stop_the_approval():
    claims, _base, spec = _written(_Model())
    old = _content(spec)["operating_principle"]
    worded = _edited(spec, "operating_principle", f"{old} Bu sırada titanyum parça ısınmaktadır.")
    report = SpecificationConsistencyValidator().validate(
        spec=worded, claim_draft=claims, snapshot=_snapshot(), approved_terms=TERMS,
        source_text=source_text((*SPANS, PRIOR)),
    )  # fmt: skip
    told = [i.message for i in report.issues if i.section_key == "operating_principle"]
    assert len(told) == 1 and "['titanyum', 'parça']" in told[0]
    assert report.passed
    measured = _edited(spec, "operating_principle", f"{old} Yay 12 mm uzamaktadır.")
    assert _issues(measured, claims)["SPEC_UNSUPPORTED_NUMERIC_VALUE_OR_UNIT"] == "error"


def test_writing_again_replaces_the_model_but_not_the_expert():
    _claims, _base, spec = _written(_Model())
    edited = _edited(spec, "technical_field", "Bu buluş, kapaklarla ilgilidir.")
    fresh = tuple(
        s.model_copy(update={"content": f"yeni {s.content}"}) if s.generated_text else s
        for s in spec.sections
    )
    sections, kept = preserve_section_edits(fresh, edited.sections)
    assert kept == ("technical_field",)
    assert sections[1].content == "Bu buluş, kapaklarla ilgilidir."
    assert sections[2].content.startswith("yeni ")


def test_word_file_has_the_layout_of_a_filed_application(tmp_path):
    claims, _base, spec = _written(_Model())
    path = tmp_path / "a.docx"
    with pytest.raises(ValueError, match="approved"):
        export_full_patent_docx(spec, path)
    export_full_patent_docx(
        spec.approve(expert_id="uzman"), path, drawings=(Drawing(_png(), "png"),)
    )
    with zipfile.ZipFile(path) as zf:
        parts = {n: zf.read(n) for n in zf.namelist()}
    for name, data in parts.items():
        if name.endswith((".xml", ".rels")):
            ElementTree.fromstring(data)
    root = ElementTree.fromstring(parts["word/document.xml"])
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    lines = ["".join(t.text or "" for t in p.iter(f"{w}t")) for p in root.iter(f"{w}p")]
    order = [lines.index(x) for x in ("TARİFNAME", "4. Yay", "İSTEMLER", "ÖZET", "Şekil 1")]
    assert order == sorted(order)
    assert "KAPAK DÜZENEĞİ" in lines and claims.claims[0].assembled_text in lines
    assert not any(line.startswith("===") for line in lines)
    assert parts["word/media/image1.png"] == _png()


def test_image_size_of_png_and_jpeg():
    assert image_size(_png(3, 5)) == (3, 5)
    size = struct.pack(">HH", 40, 60)
    jpeg = b"\xff\xd8\xff\xe0\x00\x04ab\xff\xc0\x00\x11\x08" + size + b"\0" * 9
    assert image_size(jpeg) == (60, 40)
    assert image_size(b"GIF89a") is None
