from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from packages.agents.claims import ApprovedDefinition, ClaimPlan, write_claims
from packages.agents.report_roles import link_to_report, subjects_of
from packages.agents.validation import claim_review
from packages.domain.schemas import TechnicalElement


class Model:
    def __init__(self, rows=()):
        self.rows, self.requests = list(rows), []

    def with_structured_output(self, schema, include_raw):
        def answer(messages):
            self.requests.append(messages[1].content)
            return {"raw": AIMessage(""), "parsed": schema(rows=self.rows) if schema.__name__ == "Subjects" else schema(unsupported=[])}
        return RunnableLambda(answer)


def test_parts_that_describe_each_other_share_a_claim_and_the_critic_sees_no_numerals():
    texts = {"dişli": "kendi ekseni etrafında dönen en az bir dişli", "kanatçık": "ortak halkayla birlikte dişliye bağlanan en az bir kanatçık",
             "halka": "kanatçıkların bağlandığı en az bir halka", "filtre": "yağı süzen en az bir filtre"}
    result = write_claims("tahliye mekanizması", [ApprovedDefinition(n, t) for n, t in texts.items()], ClaimPlan(independent=["dişli"], new=["dişli"]))
    assert len(result.claims) == 3 and result.problems == []
    assert "kanatçık (3)" in result.claims[1].text and "bir halka (4) ile karakterize" in result.claims[1].text
    model = Model()
    state = {"text": "\n".join(texts.values()), "references": result.references, "plan": {"independent": ["dişli"]}}
    review = claim_review(model, state, [c.model_dump() for c in result.claims])
    assert review["passed"], review["issues"]
    assert all("(" not in request.split("TASLAK")[1] for request in model.requests)


def test_large_model_says_which_part_brings_the_feature():
    parts = [TechnicalElement(name=n, function="iş yapar", evidence="x") for n in ("dişli", "kova", "hazne")]
    report = [{"number": 1, "text": "Dişli dip noktasında yer alan en az bir kova", "novelty": True, "inventive_step": True, "is_new": True}]
    subjects = subjects_of(Model([dict(number=1, names=["kova", "uydurma"])]), parts, report)
    assert subjects == {1: ["kova"]}
    report[0]["text"] += " bulunması"
    roles = {p.name: p.role for p in link_to_report(parts, report, subjects)[0]}
    assert roles["dişli"] == "" and roles["kova"] == {p.name: p.role for p in link_to_report(parts, report)[0]}["dişli"] != ""
