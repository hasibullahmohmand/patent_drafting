"""Quotes, parts of a whole, nearest patents, prompt versions: small rules with one job each."""

import pytest

from packages.agents.extraction import (
    _drawn_predicate,
    integrate_visual_analyses_into_knowledge,
    locate_quotes,
)
from packages.documents.parsing import (
    SourceSpan,
    VisualDrawingAnalysis,
    VisualElementObservation,
    VisualRelationObservation,
)
from packages.domain.enums import EvidenceType
from packages.domain.sources import Evidence, SourceReference
from packages.drafting.claims import generate_strategy_alternatives
from packages.knowledge.reconciliation import reconcile_knowledge
from packages.knowledge.representation import (
    EpistemicStatus,
    ExpertDecisionStatus,
    QualifiedProposition,
    TechnicalKnowledgeSnapshot,
    UniversalElement,
    clean_hierarchy,
)
from packages.prompts import load_prompt, prompt_versions
from packages.rag.patent_selection import PatentIndex


def _span(span_id: str, text: str) -> SourceSpan:
    return SourceSpan(span_id=span_id, source_id="s", text=text, excerpt_sha256="0" * 64)


def _element(element_id: str, parent: str | None = None) -> UniversalElement:
    return UniversalElement(
        element_id=element_id,
        canonical_name=element_id.capitalize(),
        parent_element_id=parent,
        status=EpistemicStatus.VERIFIED,
        expert_decision=ExpertDecisionStatus.APPROVED,
        evidence=(
            Evidence(
                source_reference=SourceReference(source_id="s"),
                evidence_type=EvidenceType.EXPLICIT_TEXT,
                excerpt="metin",
            ),
        ),
    )


def test_a_quote_counts_only_where_it_really_stands():
    spans = (_span("a", "Valf (30)  debiyi\nsınırlar."), _span("b", "SENSÖR ısıyı ölçer."))
    assert locate_quotes(("valf (30) debiyi sınırlar",), ("a",), spans) == (("a",), ())
    assert locate_quotes(("Sensör ısıyı ölçer",), ("a",), spans) == (("b",), ())
    assert locate_quotes(("Valf basıncı ölçer",), ("a",), spans) == ((), ("Valf basıncı ölçer",))


def test_impossible_parents_are_removed():
    cleaned = clean_hierarchy(
        (_element("a", "b"), _element("b", "a"), _element("c", "yok"), _element("d", "a"))
    )
    parents = {e.element_id: e.parent_element_id for e in cleaned}
    assert parents["c"] is None and parents["d"] == "a"
    assert None in (parents["a"], parents["b"])


def test_claim_of_a_part_depends_on_the_claim_of_its_whole():
    snapshot = TechnicalKnowledgeSnapshot(
        project_key="p",
        version_number=1,
        title="t",
        approved_by="x",
        elements=(_element("ana"), _element("disli", "kutu"), _element("kutu")),
    )
    broad = generate_strategy_alternatives(snapshot)[0].targets
    by_element = {t.element_ids[0]: t for t in broad if not t.is_independent_target}
    assert by_element["disli"].depends_on_target_ids == (by_element["kutu"].target_id,)
    assert [t.element_ids[0] for t in broad].index("kutu") < [
        t.element_ids[0] for t in broad
    ].index("disli")


def _rows(file_name: str, title: str, *elements: tuple[str, str]) -> list[dict]:
    return [
        {
            "source_file_name": file_name,
            "patent_title": title,
            "element_name": name,
            "definition": definition,
        }
        for name, definition in elements
    ]


def test_nearest_patents_and_hidden_copies():
    valve = (("valf", "debiyi sınırlayan valf"), ("sensör", "basıncı ölçen sensör"))
    index = PatentIndex(
        [
            *_rows("P0001_Valf.xlsx", "Valf sistemi", *valve),
            *_rows("4072.xlsx", "Başka ad", *valve),
            *_rows("P0003_Sensör.xlsx", "Ölçüm sistemi", ("sensör", "ısıyı ölçen sensör")),
            *_rows("P0004_Kanat.xlsx", "Kanat yapısı", ("kiriş", "yükü taşıyan kiriş")),
        ]
    )
    first = index.select("valf, sensör", count=2)
    assert {p.file_name for p in first} == {"P0001_Valf.xlsx", "4072.xlsx"}
    assert first[0].element_names == ("valf", "sensör")
    # Only the element lists are compared; a word of the title does not count.
    assert index.select("ölçüm") == ()
    hidden = index.same_invention(title="Yeni", references=("P0001 raporu.docx",))
    assert hidden == {"P0001_Valf.xlsx", "4072.xlsx"}
    assert [p.file_name for p in index.select("valf ve sensör", exclude=hidden)] == [
        "P0003_Sensör.xlsx"
    ]
    # A short, common title alone never hides a patent of another invention.
    assert index.same_invention(title="Ölçüm sistemi") == frozenset()
    assert index.same_invention(title="Yeni", known_patent="4072") == hidden


def test_an_older_prompt_can_be_chosen_for_comparison(monkeypatch):
    assert prompt_versions("technical_extraction") == ("1", "2", "3", "4", "5")
    assert load_prompt("technical_extraction").version == "5"
    monkeypatch.setenv("PATENT_PROMPT_TECHNICAL_EXTRACTION", "v1")
    assert load_prompt("technical_extraction").label == "technical_extraction.v1"
    monkeypatch.setenv("PATENT_PROMPT_TECHNICAL_EXTRACTION", "9")
    with pytest.raises(ValueError, match="no version '9'"):
        load_prompt("technical_extraction")


@pytest.mark.parametrize(
    ("description", "predicate"),
    [
        ("Sensör (12), kontrolöre (20) bir çizgiyle bağlıdır.", "bağlıdır"),
        ("Valf (30), gövdeyi (40) temsil eden dikdörtgenin içindedir.", "içinde yer alır"),
        ("üzerinde yer alır", "üzerinde yer alır"),
        ("Kutu, sağdaki kutunun hemen yanında 2. sırada durur.", "ile ilişkilidir"),
    ],
)
def test_a_sentence_about_the_drawing_becomes_a_short_verb(description, predicate):
    assert _drawn_predicate(description) == predicate


def test_a_drawing_repeats_neither_the_hierarchy_nor_itself():
    def seen(figure: str) -> VisualDrawingAnalysis:
        return VisualDrawingAnalysis(
            source_id="7",
            source_sha256="0" * 64,
            source_version=1,
            figure_number=figure,
            relations=tuple(
                VisualRelationObservation(
                    relation_id=f"{figure}-{target}",
                    figure_number=figure,
                    subject_label="A",
                    target_label=target,
                    description=text,
                )
                for target, text in (("B", "içinde yer alır"), ("C", "bağlıdır"))
            ),
        )

    _, links = integrate_visual_analyses_into_knowledge(
        elements=(_element("a", "b"), _element("b"), _element("c")),
        propositions=(),
        visual_analyses=(seen("1"), seen("2")),
    )
    assert [(p.predicate, p.target_element_id, len(p.evidence)) for p in links] == [
        ("bağlıdır", "c", 2)
    ]


def test_drawings_read_with_the_text_add_no_elements():
    drawing = VisualDrawingAnalysis(
        source_id="7",
        source_sha256="0" * 64,
        source_version=1,
        figure_number="1",
        observations=(
            VisualElementObservation(observation_id="1", figure_number="1", label="A"),
            VisualElementObservation(observation_id="2", figure_number="1", label="üst çubuk"),
        ),
        relations=(
            VisualRelationObservation(
                relation_id="r",
                figure_number="1",
                subject_label="A",
                target_label="üst çubuk",
                description="bağlıdır",
            ),
        ),
    )
    elements, links = integrate_visual_analyses_into_knowledge(
        elements=(_element("a"),), propositions=(), visual_analyses=(drawing,), only_known=True
    )
    assert [(e.element_id, len(e.evidence)) for e in elements] == [("a", 2)] and not links


def _link(name: str, value: str, target: str | None) -> QualifiedProposition:
    return QualifiedProposition(
        proposition_id=name,
        subject_element_id="a",
        predicate="taşır",
        object_value=value,
        target_element_id=target,
        status=EpistemicStatus.VERIFIED,
        evidence=_element("a").evidence,
    )


def test_carrying_two_parts_is_no_contradiction_but_two_values_are():
    elements = tuple(
        _element(i).model_copy(update={"technical_function": "taşır"}) for i in ("a", "b", "c")
    )
    parts = (_link("1", "B", "b"), _link("2", "C", "c"))
    assert not reconcile_knowledge(elements, parts)
    values = (_link("1", "5 kg", None), _link("2", "7 kg", None))
    assert [i.kind for i in reconcile_knowledge(elements, values)] == ["contradictory_property"]


def test_drawing_matches_the_final_elements_by_number_and_by_name() -> None:
    from packages.documents.parsing import VisualElementObservation, compare_with_text

    seen = tuple(
        VisualElementObservation(
            observation_id=f"o{i}", figure_number="1", reference_number=number, label=label
        )
        for i, (number, label) in enumerate(
            [("1", "Yatak taşıyıcı gövde"), (None, "KOVA (bucket)"), ("7", "Mavi blok")]
        )
    )
    elements = (
        {"element_id": "E1", "canonical_name": "hazne mahfazası", "reference_numbers": ["1"]},
        {"element_id": "E2", "canonical_name": "kova", "reference_numbers": []},
    )
    matched, findings = compare_with_text(seen, elements, figure_number="1")
    assert [o.matched_element_id for o in matched] == ["E1", "E2", None]
    only_drawn = [f for f in findings if f.kind == "visual_only_unmentioned_in_text"]
    assert len(only_drawn) == 1 and "Mavi blok" in only_drawn[0].description


def test_part_number_needs_brackets_in_the_text() -> None:
    from types import SimpleNamespace

    from packages.agents.analysis_agents import PartName, _supported_numbers

    text = SimpleNamespace(text="Açıklıklar (9 veya 14) ile düz levha (12, 13); toplam 77 parça.")
    parts = tuple(PartName(name=n, reference_number=n) for n in ("9", "14", "13", "77"))
    kept = _supported_numbers(parts, (text,))  # type: ignore[arg-type]
    assert [p.reference_number for p in kept] == ["9", "14", "13", None]


def test_a_name_that_fits_two_elements_is_not_matched() -> None:
    from packages.documents.parsing import VisualElementObservation, compare_with_text

    seen = (VisualElementObservation(observation_id="o", figure_number="11", label="kanatçık"),)
    elements = (
        {"element_id": "E1", "canonical_name": "döner kanatçık", "aliases": ["kanatçık"]},
        {"element_id": "E2", "canonical_name": "sabit yönlendirme kanatçığı"},
    )
    assert compare_with_text(seen, elements, figure_number="11")[0][0].matched_element_id is None
    only_one = compare_with_text(seen, elements[:1], figure_number="11")[0][0]
    assert only_one.matched_element_id == "E1"


def test_general_definition_learns_from_different_patents() -> None:
    from types import SimpleNamespace

    from packages.agents.element_definition import varied_examples

    def _record(number: int, patent: str, name: str, text: str) -> SimpleNamespace:
        return SimpleNamespace(
            definition_id=number,
            source_file_name=patent,
            element_name=name,
            definition_text=text,
            suitability_label="suitable",
        )

    records = (
        _record(1, "P1", "dişli", "gücü aktaran dişli (3)"),
        _record(2, "P1", "dişli", "Gücü aktaran dişli"),
        _record(3, "P1", "kremayer dişli", "doğrusal hareket veren dişli"),
        _record(4, "P1", "dişli", "mile bağlı dişli"),
        _record(5, "P2", "dişli", "hareketi ileten dişli"),
    )
    # 2 repeats 1; 5 brings another patent; 3 another element; 4 is left out.
    assert [r.definition_id for r in varied_examples(records)] == [1, 3, 5]
