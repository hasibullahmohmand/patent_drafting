from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from packages.agents.tidy_parts import renamed_again, tidy_new_parts, tidy_parts, with_new_names, without_old_names
from packages.domain.schemas import TechnicalElement
from packages.rag.corporate_search import CorporateRecord


class Model:
    def __init__(self, rows):
        self.rows, self.request = rows, ""

    def with_structured_output(self, schema, include_raw):
        def answer(messages):
            self.request = messages[1].content
            return {"raw": AIMessage(""), "parsed": schema(rows=self.rows) if self.rows else None}
        return RunnableLambda(answer)


class Search:
    used = {"dişli", "hazne", "somun", "kanat"}

    def names_in_use(self, names, min_patents):
        return self.used & set(names)

    def search(self, name, title, others, **question):
        return [CorporateRecord("P1-R2", "P1", "", "hazne", "yağ toplayan hazne", False, 1.0)] if name == "sump" else []


def part(name, numbers=(), role=""):
    return TechnicalElement(name=name, function="bir iş yapar", evidence=f"Burada {name} var.", report_numbers=list(numbers), role=role)


PARTS = [part("dişli"), part("sump"), part("bucket", [1]), part("blade", [2], "new"), part("dişli tabanı"), part("bucket tabanı", [3])]
ROWS = [dict(number=1, name="çark"), dict(number=2, name="Hazne"), dict(number=3, name="kova"), dict(number=4, name="kova", status="same", other=3),
        dict(number=5, name="dişli tabanı", status="region", other=1), dict(number=6, name="kova tabanı", status="region", other=3)]


def test_names_become_turkish_and_rows_that_are_not_needed_are_not_ticked():
    model = Model(ROWS)
    parts, left_out = tidy_parts(model, "Yağ tahliyesi", PARTS, Search(), set(), large_model=True)
    assert [(p.name, p.text_name) for p in parts] == [
        ("dişli", ""),  # the earlier patents use this name, so it stays
        ("hazne", "sump"), ("kova", "bucket"), ("blade", ""), ("dişli tabanı", ""), ("kova tabanı", "bucket tabanı")]
    assert left_out == {"blade": "“kova” ile aynı parça", "dişli tabanı": "“dişli” parçasının bir bölgesi"}  # the report names row 6
    assert (parts[2].report_numbers, parts[2].role) == ([1, 2], "new")
    assert "KURUMSAL ADLAR: hazne" in model.request


def test_small_model_may_only_choose_names_of_earlier_patents():
    parts, left_out = tidy_parts(Model(ROWS), "Yağ tahliyesi", PARTS, Search(), set(), large_model=False)
    assert [p.name for p in parts] == ["dişli", "hazne", "bucket", "blade", "dişli tabanı", "bucket tabanı"] and left_out == {}


def test_two_parts_never_get_the_same_name_and_an_error_changes_nothing():
    rows = [dict(number=1, name="dişli"), dict(number=2, name="kova"), dict(number=3, name="kova")]
    assert [p.name for p in tidy_parts(Model(rows), "", PARTS[:3], Search(), set(), large_model=True)[0]] == ["dişli", "kova", "bucket"]
    assert tidy_parts(Model([]), "", PARTS, Search(), set(), large_model=True) == (PARTS, {})


def test_text_gets_the_new_names_and_the_patent_does_not_get_the_old_ones():
    elements = [{"name": "hazne", "text_name": "sump"}, {"name": "ana mahfaza", "text_name": "ana muhafaza"}, {"name": "sump kapağı", "text_name": ""}]
    text = "Yağ sump’a akar. Ana muhafazanın altında durur.\nSump kapağı açılır. Hazne (sump) boştur."
    new = with_new_names(text, elements)
    assert new == "Yağ hazne (sump)’a akar. Ana mahfaza (Ana muhafazanın) altında durur.\nSump kapağı açılır. Hazne (sump) boştur."
    assert with_new_names(new, elements) == new
    assert without_old_names("yağın hazneye (sump) aktığı hazne (sump)’a bağlı ana mahfaza (ana muhafazanın) (3)", elements) == "yağın hazneye aktığı hazne bağlı ana mahfaza (3)"


def test_function_uses_the_new_names_and_the_other_name_in_the_document_is_shown():
    pump = TechnicalElement(name="dişli", function="Yağı sump'a iletir.", evidence="x")
    rows = [dict(number=1, name="dişli", function="Yağı hazneye iletir."), dict(number=2, name="hazne"), dict(number=3, name="kova", function="Bambaşka bir iş yapar.")]
    model = Model(rows)
    parts, _ = tidy_parts(model, "", [pump, part("sump"), part("bucket")], Search(), set(), large_model=True, text="Dönen bucket (kova) yağı atar.")
    assert parts[0].function == "Yağı hazneye iletir." and parts[2].function == "bir iş yapar"  # nothing to rename there
    assert "BELGEDEKİ DİĞER ADI: kova" in model.request


def test_parts_from_the_answers_are_tidied_too():
    known = [part("dişli"), part("hazne").model_copy(update={"text_name": "sump"}), part("flanş")]
    unknown = [TechnicalElement(name=n, function="belirtilmemiş", evidence="x") for n in ("rod", "sistem", "helikopter")]
    new = [*unknown, part("hazne sump"), part("flanş yapısı"), part("filtre")]
    rows = [dict(number=1, name="çark", status="same", other=2), dict(number=5, name="süzgeç")]
    parts, left_out = tidy_new_parts(Model(rows), "Yağ tahliyesi", known, new, Search(), set(), large_model=True, text="")
    assert [p.name for p in parts] == ["rod", "süzgeç"] and left_out == {"rod": "Cevapta ne işe yaradığı yazmıyor"}


def test_a_name_that_is_changed_later_replaces_the_first_proposal():
    before = [{"name": "kapak", "text_name": "cluster casing"}]
    after = [{"name": "hazne mahfazası", "text_name": "cluster casing"}]
    text = "Yağ kapak (cluster casing)'teki açıklıktan geçer. Kapak (Cluster casing) döner."
    text = renamed_again(text, before, after)
    assert text == "Yağ hazne mahfazası (cluster casing)'teki açıklıktan geçer. Hazne mahfazası (Cluster casing) döner."
    assert with_new_names(text, after) == text
