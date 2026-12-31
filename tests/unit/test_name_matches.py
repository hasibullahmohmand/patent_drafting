from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from packages.agents.name_matches import other_names_of
from packages.domain.schemas import TechnicalElement
from packages.rag.corporate_search import name_distance


def test_kind_of_part_is_the_last_word_of_the_name():
    assert name_distance("ana muhafaza", "ana mahfaza") == 0
    assert name_distance("ana muhafaza", "birinci mahfaza") == name_distance("dişli grubu muhafazası", "mahfaza") == 1
    assert name_distance("kilit somunu", "somun") == name_distance("muhafaza kanatçığı", "kanatçık") == 1
    for one, other in [("ana muhafaza", "pencere"), ("kanat", "kanal"), ("kanat flanşı", "kanat"), ("kanatçık", "kanat"), ("kova", "kol")]:
        assert name_distance(one, other) == 2


def test_model_can_only_choose_names_that_were_found():
    class Model:
        def with_structured_output(self, schema, include_raw):
            rows = [dict(number=1, names=["Eyleyici", "motor"]), dict(number=7, names=["pim"])]
            return RunnableLambda(lambda messages: {"raw": AIMessage(""), "parsed": schema(rows=rows)})

    part = TechnicalElement(name="aktüatör", function="kanadı hareket ettirir", evidence="x")
    assert other_names_of(Model(), [part], {"aktüatör": ["eyleyici", "kanat"]}) == {"aktüatör": {"eyleyici"}}
    assert other_names_of(None, [part], {}) == {}
