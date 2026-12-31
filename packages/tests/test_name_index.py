"""Search of corporate records by element name."""

from packages.domain.enums import RetrievalMethod
from packages.drafting.terminology import ContextAwareQueryBuilder
from packages.rag.name_index import NameIndex, same_kind
from packages.rag.suitability import (
    CandidateDefinitionContext,
    SuitabilityRerankingService,
    TargetElementContext,
)


def _index(*records):
    return NameIndex(
        {
            "definition_id": n,
            "representation_id": n,
            "element_name": name,
            "source_file_name": file_name,
        }
        for n, (name, file_name) in enumerate(records, start=1)
    )


def test_names_are_compared_by_stem_and_last_noun():
    assert same_kind("döner kanatçık", "Kanatçıklar (12)")
    assert same_kind("hazne mahfazası", "mahfaza")
    assert not same_kind("döner kanatçık", "döner pul")
    assert same_kind("akış açıklığı", "açıklık")
    assert not same_kind("transmisyon", "birinci transistör")
    assert not same_kind("", "")


def test_the_part_itself_beats_a_shared_adjective():
    index = _index(("döner tabla", "a"), ("kanatçık", "b"), ("pul", "c"), ("döner kanatçık", "d"))
    names = [r.element_name for r, _ in index.search("döner kanatçık", limit=5)]
    assert names[0] == "döner kanatçık"
    assert "pul" not in names


def test_hidden_and_unticked_patents_use_no_place():
    index = _index(("somun", "a"), ("somun", "b"), ("somun", "c"))
    assert [r.file_name for r, _ in index.search("somun", limit=1, exclude={"a"})] == ["b"]
    assert [r.file_name for r, _ in index.search("somun", limit=5, only={"c"})] == ["c"]
    assert NameIndex([]).search("somun", limit=5) == []


def test_label_keeps_the_order_and_same_kind_goes_to_the_expert():
    def _candidate(n, name, text):
        return CandidateDefinitionContext(
            representation_id=n,
            definition_id=n,
            source_file_name="p",
            element_name=name,
            definition_text=text,
            retrieval_rank=n,
            retrieval_method=RetrievalMethod.HYBRID,
        )

    ranked = SuitabilityRerankingService().rerank(
        TargetElementContext(
            element_name="döner kanatçık",
            technical_function="yağı dışarı savuran parça",
            invention_context="x",
        ),
        [
            _candidate(1, "kanatçık", "Havayı yönlendiren yüzey."),
            _candidate(2, "pul", "Vidayı sıkan ince halka."),
        ],
    )
    assert [a.candidate.definition_id for a in ranked] == [1, 2]
    assert [a.verdict for a in ranked] == ["needs_expert_review", "unsuitable"]


def test_query_policy_changed_with_the_query():
    assert ContextAwareQueryBuilder.POLICY_VERSION == "3"
