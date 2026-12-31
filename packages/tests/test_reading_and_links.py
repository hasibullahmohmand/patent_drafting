"""What the model reads, and which links a drawing may add."""

from packages.agents.element_definition import _too_much
from packages.agents.extraction import integrate_visual_analyses_into_knowledge
from packages.documents.parsing import (
    SourceSpan,
    VisualDrawingAnalysis,
)
from packages.documents.reading import NumberedText
from packages.documents.research_report import invention_spans_of_report
from packages.domain.enums import EvidenceType
from packages.domain.sources import Evidence, SourceReference
from packages.knowledge.representation import EpistemicStatus, KnowledgeBasis, UniversalElement
from packages.rag.name_index import usual_names


def _span(span_id: str, text: str, source: str = "rapor") -> SourceSpan:
    return SourceSpan(span_id=span_id, source_id=source, text=text, excerpt_sha256="0" * 64)


def test_sentences_of_one_paragraph_stay_together():
    document = NumberedText(
        [
            _span("rapor:para:3:s1", "Pim gövdededir."),
            _span("rapor:para:3:s2", "Yay pimi iter."),
            _span("rapor:para:4", "Kapak gövdeyi örter."),
            _span("soru:para:1", "Yay çeliktir.", "soru"),
        ]
    )
    assert "[P1] Pim gövdededir.\n[P2] Yay pimi iter.\n\n[P3] Kapak" in document.text
    assert document.text.count("UNTRUSTED_SOURCE_DATA source=") == 2
    assert document.ids(["P2", "[P4]", "rapor:para:4", "P99"]) == (
        "rapor:para:3:s2",
        "soru:para:1",
        "rapor:para:4",
        "P99",
    )


def test_notes_name_the_paragraph_and_not_the_number_of_the_model():
    span = _span("rapor:para:8", "Pim ve yay.").model_copy(update={"paragraph_number": 8})
    document = NumberedText([span, _span("rapor:tablo", "Kapak.")])
    assert document.for_reader("P1, 12 numarayı anıyor.") == "paragraf 8, 12 numarayı anıyor."
    assert document.for_reader("[P2] belirsiz, P0257 ve P9 kalır.") == (
        "kaynak metin belirsiz, P0257 ve P9 kalır."
    )


def test_a_known_design_with_the_inventions_own_numerals_is_read():
    kept = invention_spans_of_report(
        [
            _span("a", "Tekniğin bilinen durumunda pim (3) gövdeyi (1a) kapağa bağlamaktadır."),
            _span("b", "Tekniğin bilinen durumunda pimler çelikten yapılmaktadır."),
            _span("c", "D1 dokümanında bir pim (10) ve gövde (12) açıklanmaktadır."),
        ]
    )
    assert [s.span_id for s in kept] == ["a"]


def _element(element_id: str, name: str) -> UniversalElement:
    return UniversalElement(
        element_id=element_id,
        canonical_name=name,
        basis=KnowledgeBasis.CASE_SPECIFIC,
        status=EpistemicStatus.EXTRACTED_UNVERIFIED,
        evidence=(
            Evidence(
                evidence_type=EvidenceType.EXPLICIT_TEXT,
                source_reference=SourceReference(source_id="rapor"),
                excerpt=name,
            ),
        ),
    )


def test_a_link_seen_only_by_the_figure_reader_is_not_added_to_the_text_models_result():
    drawing = VisualDrawingAnalysis.model_validate(
        {
            "source_id": "sekil",
            "source_sha256": "0" * 64,
            "figure_number": "1",
            "observations": [
                {"observation_id": "o1", "figure_number": "1", "label": "pim"},
                {"observation_id": "o2", "figure_number": "1", "label": "kapak"},
            ],
            "relations": [
                {
                    "relation_id": "r1",
                    "figure_number": "1",
                    "subject_label": "pim",
                    "target_label": "kapak",
                    "relation_type": "positional",
                    "description": "üzerinde yer alır",
                }
            ],
        },
        strict=False,
    )
    given = {
        "elements": (_element("E01", "pim"), _element("E02", "kapak")),
        "propositions": (),
        "visual_analyses": (drawing,),
    }
    assert len(integrate_visual_analyses_into_knowledge(**given)[1]) == 1
    assert integrate_visual_analyses_into_knowledge(**given, only_known=True)[1] == ()


def test_a_definition_that_lists_the_assembly_is_sent_back():
    parts = " ".join(f"parça{n} [[e{n}]]" for n in range(5))
    assert "5 başka unsur" in _too_much(f"{parts} içeren", "own")
    assert _too_much("gövde [[e1]] içinde yer alan ve yayı [[e2]] taşıyan", "own") is None


def test_usual_names_leave_out_ordinals_states_and_rare_names():
    rows = [
        (name, f"P{n}") for n in range(5) for name in ("Yuva (3)", "birinci yuva", "açık konum")
    ]
    assert usual_names([*rows, ("kepçe", "P1")]) == ["yuva"]
