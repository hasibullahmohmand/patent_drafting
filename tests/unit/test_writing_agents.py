import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from packages.agents.claims import ApprovedDefinition, ClaimPlan, write_claims
from packages.agents.paraphrase import changed_scope, rewrite_definition
from packages.agents.specification import keep_supported, write_specification

OLD = "gövde üzerinde yer alan en az bir kilit pimi"


class Model:
    """Gives the prepared answers of each kind in turn; None means an unreadable answer."""

    def __init__(self, **answers):
        self.answers = answers

    def with_structured_output(self, schema, include_raw):
        def answer(_):
            data = self.answers[schema.__name__].pop(0)
            return {"raw": AIMessage(""), "parsed": None if data is None else schema(**data), "parsing_error": None}

        return RunnableLambda(answer)


def test_good_rewrite_has_no_warning():
    model = Model(Rewrite=[{"text": "gövdenin üzerine yerleştirilen en az bir kilit pimi"}], SupportCheck=[{"unsupported": []}])
    result = rewrite_definition(model, "kilit pimi", OLD, ["gövde", "kapak"])
    assert result.warnings == [] and result.text.startswith("gövdenin")


@pytest.mark.parametrize("new, word", [
    ("üzerinde yer alan en az bir kilit pimi", "gövde"), ("gövde ve kapak üzerinde yer alan en az bir kilit pimi", "kapak"),
    ("gövde üzerinde duran kilit pimi", "en az bir"), ("gövde üzerinde 5 mm uzanan en az bir kilit pimi", "Sayılar"),
    ("en az bir kilit pimi gövde üzerindedir", "bitmiyor"), (OLD, "farklı bir metin")])
def test_changed_scope_is_noticed(new, word):
    assert any(word in problem for problem in changed_scope(OLD, new, "kilit pimi", ["gövde", "kapak"]))


def test_mistake_is_sent_back_and_the_better_answer_is_used():
    answers = [{"text": "kapak üzerindeki kilit pimi"}, {"text": "gövdeye yerleştirilen en az bir kilit pimi"}]
    model = Model(Rewrite=answers, SupportCheck=[{"unsupported": []}])
    assert rewrite_definition(model, "kilit pimi", OLD, ["gövde", "kapak"]).warnings == []


def claims_of(style):
    definitions = [ApprovedDefinition("gövde", "taşıyan gövde"), ApprovedDefinition("pim", "gövdeye takılan pim")]
    return write_claims("Kilit Sistemi", definitions, ClaimPlan(independent=["gövde"], new=["gövde"]), style)


@pytest.mark.parametrize("style", ["characterized", "two_part"])
def test_specification_supports_every_claim(style):
    result = claims_of(style)
    model = Model(Background=[{"problem": "Kapı açılıyor.", "purpose": "Bu buluşun amacı kapıyı kilitlemektir."}],
                  SupportCheck=[{"unsupported": [{"quote": "Kapı", "explanation": "yok"}]}])
    sections = {s.title: s for s in write_specification(model, "Kilit Sistemi", "metin", result.claims, result.references)}
    assert sections["BULUŞUN DETAYLI AÇIKLAMASI"].paragraphs[1] == (
        "Buluşun bir uygulamasında, kilit sistemi (1), gövdeye (2) takılan pim (3) içermektedir.")
    assert sections["PARÇA REFERANSLARI"].paragraphs == ["1. kilit sistemi", "2. gövde", "3. pim"]
    assert sections["ÖNCEKİ TEKNİK"].warnings


def test_specification_is_still_written_if_the_model_fails():
    result = claims_of("characterized")
    sections = write_specification(Model(Background=[None, None]), "Kilit", "metin", result.claims, result.references)
    assert len(sections) == 6 and any("[UZMAN" in p for s in sections for p in s.paragraphs)


def test_invented_sentence_about_earlier_products_is_removed():
    source = "Uçağın dar bölgelerinde hidrolik hattı sabitlemek zor oluyor. Yatak elemanı esnek olduğu için hattı çizmiyor. Tırnak montajda kaymayı önlüyor."
    invented = "Mevcut düzenlemede kullanılan tek parçalı tutucular, esnek olmayan yapıları nedeniyle hattı çizme riskini taşımaktadır."
    kept, removed = keep_supported(f"Uçağın dar bölgelerinde hidrolik hattını sabitlemek zorlaşmaktadır. {invented}", source)
    assert kept.startswith("Uçağın dar") and removed == [invented]


def test_unsafe_rewrite_is_marked():
    bad = {"text": "itme hattını koruyan en az bir kilit pimi"}
    result = rewrite_definition(Model(Rewrite=[bad, bad], SupportCheck=[{"unsupported": []}]), "kilit pimi", OLD, ["gövde"])
    assert not result.is_safe and any("gövde" in warning for warning in result.warnings)
