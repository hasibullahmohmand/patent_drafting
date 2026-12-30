import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from packages.agents.claims import (
    ApprovedDefinition, ClaimPlan, add_numerals, add_used_parts, like_claim, suggest_plan, write_claims)
from packages.agents.critic import check_one_sentence, check_references

DEFINITIONS = [
    ApprovedDefinition("menteşe", "gövde ile kanat arasında yer alan en az bir menteşe"),
    ApprovedDefinition("gövde", "Hava aracında yer alan en az bir gövde (7)."),
    ApprovedDefinition("kanat", "gövdeye bağlanan en az bir kanat"),
    ApprovedDefinition("sensör", "yuvanın içinde yer alan en az bir sensör"),
    ApprovedDefinition("yuva", "kanadın üzerinde yer alan en az bir yuva"),
]
PLAN = ClaimPlan(independent=["gövde", "kanat", "menteşe"], new=["menteşe"])


def test_claims_have_the_form_that_experts_use():
    result = write_claims("Katlanır Kanat Mekanizması", DEFINITIONS, PLAN)
    assert [c.text for c in result.claims] == [
        "Hava aracında yer alan en az bir gövde (2), gövdeye (2) bağlanan en az bir kanat (3) içeren, "
        "gövde (2) ile kanat (3) arasında yer alan en az bir menteşe (4) ile karakterize edilen "
        "bir katlanır kanat mekanizması (1).",
        "Kanadın (3) üzerinde yer alan en az bir yuva (5) ile karakterize edilen "
        "İstem 1'deki gibi bir katlanır kanat mekanizması (1).",
        "Yuvanın (5) içinde yer alan en az bir sensör (6) ile karakterize edilen "
        "İstem 2'deki gibi bir katlanır kanat mekanizması (1).",
    ]
    assert [c.depends_on for c in result.claims] == [None, 1, 2] and result.problems == []


def test_critic_finds_no_formal_mistake_in_the_claims():
    result = write_claims("katlanır kanat mekanizması", DEFINITIONS, PLAN)
    for claim in result.claims:
        assert check_one_sentence(claim) == [] and check_references(claim.text, result.references) == []


def test_part_missing_from_the_independent_claim_is_reported():
    result = write_claims("mekanizma", DEFINITIONS, ClaimPlan(independent=["menteşe", "gövde"], new=["menteşe"]))
    assert any("'kanat'" in p and "1. istemde" in p for p in result.problems)


def test_second_definition_becomes_a_dependent_claim_with_the_same_numeral():
    more = [*DEFINITIONS[:3], ApprovedDefinition("menteşe", "yay içeren menteşe")]
    result = write_claims("mekanizma", more, PLAN)
    assert len(result.claims) == 2 and "menteşe (4)" in result.claims[1].text and result.claims[1].depends_on == 1


def test_part_from_another_branch_is_reported():
    more = [*DEFINITIONS, ApprovedDefinition("kapak", "sensör ile kilit arasında yer alan kapak"),
            ApprovedDefinition("kilit", "gövde üzerindeki kilit")]
    assert any("bağlı olduğu" in p for p in write_claims("mekanizma", more, PLAN).problems)


@pytest.mark.parametrize("text, expected", [
    ("kanat flanşına bağlı kanat", "kanat flanşına (3) bağlı kanat (2)"),
    ("kanatçık ve kanadın ucu", "kanatçık ve kanadın (2) ucu"),
    ("kontrol yüzeylerini tutan", "kontrol yüzeylerini (4) tutan"),
    ("kanat (2) üzerinde", "kanat (2) üzerinde"),
])
def test_numerals_are_added_to_the_right_words(text, expected):
    assert add_numerals(text, {"2": "kanat", "3": "kanat flanşı", "4": "kontrol yüzeyi"}) == expected


@pytest.mark.parametrize("number, text", [(1, "İstem 1'deki"), (3, "İstem 3'teki"), (6, "İstem 6'daki"), (10, "İstem 10'daki"), (13, "İstem 13'teki"), (20, "İstem 20'deki")])
def test_number_endings(number, text):
    assert like_claim(number) == text


def test_plan_ignores_unknown_parts_and_always_has_a_new_one():
    class Model:
        def with_structured_output(self, schema, include_raw):
            plan = ClaimPlan(independent=["Gövde", "motor", "kanadın"], new=["roket"])
            return RunnableLambda(lambda _: {"raw": AIMessage(""), "parsed": plan, "parsing_error": None})

    plan = suggest_plan(Model(), "mekanizma", "metin", ["gövde", "kanat", "yuva"])
    assert plan.independent == ["gövde", "kanat"] and plan.new == ["kanat"]


def test_claims_without_definitions_are_refused():
    with pytest.raises(ValueError):
        write_claims("mekanizma", [], PLAN)
    with pytest.raises(ValueError):
        write_claims("mekanizma", DEFINITIONS, ClaimPlan(independent=["motor"]))


def test_two_part_form():
    result = write_claims("Mekanizma", DEFINITIONS, PLAN, style="two_part")
    assert result.claims[0].text == (
        "Hava aracında yer alan en az bir gövde (2), gövdeye (2) bağlanan en az bir kanat (3) içeren "
        "bir mekanizma (1) olup, özelliği; gövde (2) ile kanat (3) arasında yer alan en az bir menteşe (4) içermesidir.")
    assert result.claims[1].text.startswith("İstem 1'e göre bir mekanizma (1) olup, özelliği; kanadın (3)")
    assert result.claims[2].text.startswith("İstem 2'ye göre")


def test_note_in_parentheses_is_not_a_numeral():
    assert add_numerals("en az bir somun (locknut)", {"2": "somun"}) == "en az bir somun (2) (locknut)"


def test_parts_used_by_claim_1_are_added_to_it():
    plan = add_used_parts(ClaimPlan(independent=["sensör"], new=["sensör"]), DEFINITIONS)
    assert set(plan.independent) == {"sensör", "yuva", "kanat", "gövde"}  # sensör -> yuva -> kanat -> gövde
    assert write_claims("mekanizma", DEFINITIONS, plan).problems == []


CLAMP = [
    ApprovedDefinition("gövde", "eyleyici ve iletim hattı bulunan en az bir gövde"),
    ApprovedDefinition("eyleyici", "gövdenin üzerinde bulunan, bir iletim hattı ile bağlantılı en az bir eyleyici"),
    ApprovedDefinition("iletim hattı", "birinci tutucu ile ikinci tutucu arasından geçen en az bir iletim hattı"),
    ApprovedDefinition("birinci tutucu", "iletim hattını tutan ve eyleyiciye bağlanan en az bir birinci tutucu"),
    ApprovedDefinition("ikinci tutucu", "birinci tutucunun karşısına gelen en az bir ikinci tutucu"),
    ApprovedDefinition("bağlayıcı", "iki tutucuyu birbirine bağlayan en az bir bağlayıcı"),
]


def test_parts_that_describe_each_other_keep_the_order_of_the_expert():
    names = [d.name for d in CLAMP]
    result = write_claims("kelepçe", CLAMP, ClaimPlan(independent=names, new=["bağlayıcı"]))
    assert list(result.references.values())[1:] == names


def test_name_without_a_numeral_is_reported():
    names = [d.name for d in CLAMP]
    result = write_claims("kelepçe", CLAMP, ClaimPlan(independent=names, new=["bağlayıcı"]))
    assert [p for p in result.problems if "'tutucu' numara alamadı" in p and "'bağlayıcı'" in p] == result.problems
