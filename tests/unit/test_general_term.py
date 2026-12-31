import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from packages.agents.claims import ApprovedDefinition, ClaimPlan, write_claims
from packages.agents.general_term import checked_general_term, suggest_general_term
from packages.graphs.drafting import validate_plan_answer
from patent_api.services.export import abstract

TEXT = "Kanca kapağı tutar. Kancaya alternatif olarak vida kullanılabilir."
FUNCTIONS = {"mil": "döner", "kanca": "kapağı tutar", "vida": "kapağı tutar", "somun": "kancayı taşır"}
GOOD = {"name": "tutma elemanı", "definition": "mile bağlanan ve kapağı tutan en az bir tutma elemanı", "members": ["Kanca", "vida"]}
GENERAL = {"name": "tutma elemanı", "text": GOOD["definition"], "members": ["kanca", "vida"]}
DEFINITIONS = [ApprovedDefinition("mil", "dönen en az bir mil"), ApprovedDefinition("kanca", "mile bağlanan en az bir kanca"),
               ApprovedDefinition("vida", "düz yapıda olan en az bir vida"), ApprovedDefinition("somun", "kancayı taşıyan en az bir somun")]


def model(*answers):
    waiting = list(answers)

    class Model:
        asked = 0

        def with_structured_output(self, schema, include_raw):
            def answer(messages):
                self.asked += 1
                return {"raw": AIMessage(""), "parsed": schema(**waiting.pop(0)), "parsing_error": None}
            return RunnableLambda(answer)
    return Model()


def test_a_common_name_is_proposed_only_if_the_text_names_an_alternative():
    assert suggest_general_term(model(GOOD), TEXT, FUNCTIONS) == GENERAL
    silent = model()
    assert suggest_general_term(silent, "Kanca kapağı tutar. Vida mili taşır.", FUNCTIONS) == {} and silent.asked == 0
    assert suggest_general_term(model({**GOOD, "members": ["kanca", "pervane"]}), TEXT, FUNCTIONS) == {}


def test_a_wrong_form_goes_back_once():
    wrong = {**GOOD, "definition": "kanca veya vida olan en az bir tutma elemanı"}
    assert suggest_general_term(model(wrong, GOOD), TEXT, FUNCTIONS) == GENERAL
    assert suggest_general_term(model(wrong, wrong), TEXT, FUNCTIONS) == {}


def test_every_alternative_gets_its_own_claim():
    plan = ClaimPlan(independent=["mil", "tutma elemanı"], new=["tutma elemanı"])
    result = write_claims("pompa", DEFINITIONS, plan, general=GENERAL)
    texts = [claim.text for claim in result.claims]
    assert not result.problems and "kanca" not in texts[0] and "tutan en az bir tutma elemanı (3) ile karakterize" in texts[0]
    assert texts[1] == "Mile (2) bağlanan en az bir kanca (4) şeklinde olan tutma elemanı (3) ile karakterize edilen İstem 1'deki gibi bir pompa (1)."
    assert "vida (5) şeklinde olan tutma elemanı (3)" in texts[2]
    assert result.claims[3].depends_on == 2  # the nut carries the hook


def test_the_answer_of_the_expert_is_checked():
    names = list(FUNCTIONS)
    assert checked_general_term(None, names) == {}
    with pytest.raises(ValueError, match="bitmeli"):
        checked_general_term({**GENERAL, "text": "kapağı tutan parça"}, names)
    state = {"definitions": [{"name": n} for n in names]}
    validate_plan_answer({"independent": ["mil"], "new": [], "general": GENERAL}, state)
    with pytest.raises(ValueError, match="bağımlı"):
        validate_plan_answer({"independent": ["mil", "kanca"], "new": [], "general": GENERAL}, state)
    with pytest.raises(ValueError):
        validate_plan_answer({"independent": ["mil"], "new": []}, state)


def test_the_abstract_uses_only_the_approved_text():
    state = {"references": {"1": "pompa", "2": "mil", "3": "kanca"}, "claims": [{"text": "Dönen bir mil (2) içeren, bir kanca (3) ile karakterize edilen bir pompa (1)."}],
             "specification": [{"title": "TEKNİK ALAN", "paragraphs": ["Bu buluş, bir pompa ile ilgilidir."]},
                               {"title": "BULUŞUN KISA AÇIKLAMASI", "paragraphs": ["Bu buluşun amacı suyu taşımaktır.", "uzun"]}]}
    assert abstract(state) == ["Bu buluş, bir pompa (1) ile ilgilidir. Bu buluşun amacı suyu taşımaktır. Buluş; mil (2) ve kanca (3) içermektedir."]
    assert abstract({"claims": []}) == []


def test_an_older_project_gets_the_proposal_when_the_plan_is_opened_again(tmp_path):
    from langgraph.types import Command
    from packages.graphs.drafting import build_drafting_graph, reopen, waiting_for
    from tests.unit.test_drafting import CONFIG, Model, approve_parts

    class Search:
        def search(self, *args, **options): return []
        def names_in_use(self, names, min_patents): return set()

    class WithTerm(Model):
        def with_structured_output(self, schema, include_raw):
            if schema.__name__ != "GeneralTerm":
                return super().with_structured_output(schema, include_raw)
            return RunnableLambda(lambda messages: {"parsed": schema(name="taşıma yüzeyi", definition="katlanan en az bir taşıma yüzeyi", members=["kanat", "menteşe"])})

    graph = build_drafting_graph(WithTerm(), Search(), large_model=True)
    stop = waiting_for(graph.invoke({"title": "mekanizma", "text": "Gövdeye menteşe takılır. Kanat yerine menteşe katlanabilir."}, CONFIG))
    stop = approve_parts(graph, stop["candidates"])
    stop = waiting_for(graph.invoke(Command(resume=[{"name": s["name"], "text": s["options"][-1]["text"]} for s in stop["suggestions"]]), CONFIG))
    assert stop["step"] == "plan" and stop["general"]["members"] == ["kanat", "menteşe"]
    graph.invoke(Command(resume={"independent": ["gövde"], "new": [], "general": stop["general"]}), CONFIG)
    state = graph.get_state(CONFIG).values
    assert "taşıma yüzeyi (3)" in state["claims"][0]["text"] and state["plan"]["new"] == ["taşıma yüzeyi"] and len(state["claims"]) == 3
    reopen(graph, CONFIG, "plan")
    assert waiting_for(graph.invoke(None, CONFIG))["general"]["name"] == "taşıma yüzeyi"
