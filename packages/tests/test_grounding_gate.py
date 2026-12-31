"""Source-grounding gate, built from the observed synthetic:P9102 failure of the live run on 2026-12-31.

There, the AI-recommended combined definition D3 of "kilit mandalı" copied "yuvaya geçen ve geri çekilebilen" from the
retrieved historical definition sdef_015, and claim 1 then claimed a slot ("yuvaya geçen") the invention never mentions.
The texts below are the observed model outputs (synthetic case, no corporate content). A scripted model replays them
so the gate is tested on the real failure; this is an infrastructure test, not a model-quality result.
"""

from __future__ import annotations

import json

from langgraph.types import Command

from agents import claims as CL
from agents import critic as CR
from agents import definition_alternatives as DA
from agents import element_extraction as EX
from agents import element_naming as NM
from agents import specification as SP
from evaluation.experiments.agent_experiment import synthetic_environment
from graphs.drafting import grounding as G
from graphs.drafting.e2e import GATE_LABEL, E2EConfig, E2EDeps, build_e2e_graph
from models.cache import ResponseCache
from models.fake import DeterministicFakeChatModel
from rag.retrieval.langchain_retriever import KnowledgeBaseIndex

CASE = "synthetic:P9102"
INVENTION = ("Mekanizma; kanadı gövdeye döner şekilde bağlayan bir menteşe (10), açık konumda kanadı tutan bir kilit mandalı (11), "
             "mandalı kilitli konuma iten bir yay elemanı (12) ve mandalı serbest bırakan bir serbest bırakma kolu (13) içermektedir.\n"
             "Serbest bırakma kolu (13) çekildiğinde kilit mandalı (11) geri çekilir ve kanat menteşe (10) etrafında katlanır.")
TITLE = "İnsansız hava aracı için katlanabilir kanat kilitleme mekanizması"
SDEF_015 = "Bir parçayı belirli bir konumda tutmak için yuvaya geçen ve geri çekilebilen mandal."
OBSERVED_E2 = {"D1": SDEF_015, "D2": "Açık konumda kanadı tutan kilit mandalı.",
               "D3": "Açık konumda kanadı tutmak üzere yuvaya geçen ve geri çekilebilen kilit mandalı."}
OBSERVED_CLAIM1 = ("İnsansız hava aracı için katlanabilir kanat kilitleme mekanizması olup, özelliği; kanadı gövdeye döner şekilde bağlayan bir "
                   "menteşe (10), açık konumda kanadı tutmak üzere yuvaya geçen ve geri çekilebilen bir kilit mandalı (11), kilit mandalını (11) "
                   "kilitli konuma iten bir yay elemanı (12) ve kilit mandalını (11) serbest bırakan bir serbest bırakma kolu (13) içermesidir.")
CLEAN_CLAIM1 = ("İnsansız hava aracı için katlanabilir kanat kilitleme mekanizması olup, özelliği; kanadı gövdeye döner şekilde bağlayan bir "
                "menteşe (10), açık konumda kanadı tutan bir kilit mandalı (11), kilit mandalını (11) kilitli konuma iten bir yay elemanı (12) ve "
                "kilit mandalını (11) serbest bırakan bir serbest bırakma kolu (13) içermesidir.")
ELEMENTS = [("E1", "menteşe", "10", "kanadı gövdeye döner şekilde bağlayan bir menteşe (10)"),
            ("E2", "kilit mandalı", "11", "açık konumda kanadı tutan bir kilit mandalı (11)"),
            ("E3", "yay elemanı", "12", "mandalı kilitli konuma iten bir yay elemanı (12)"),
            ("E4", "serbest bırakma kolu", "13", "mandalı serbest bırakan bir serbest bırakma kolu (13)")]
CASE_DEFS = {"E1": "Kanadı gövdeye döner şekilde bağlayan menteşe.", "E3": "Mandalı kilitli konuma iten yay elemanı.",
             "E4": "Mandalı serbest bırakan serbest bırakma kolu."}

NAMING_RESPONSE = json.dumps({"names": [{"element_id": i, "alternatives": [{"name": n, "basis": "original", "sources": [], "reason": "kaynak adı"}]}
                                        for i, n, _, _ in ELEMENTS], "additional_suggestions": []}, ensure_ascii=False)


def _hist():
    return G.vocabulary(SDEF_015, "İki parçayı birbirine göre bir eksen etrafında dönebilecek şekilde bağlayan eleman.")


def _support():
    return G.support_vocabulary(INVENTION, TITLE, [{"term": n, "name": n} for _, n, _, _ in ELEMENTS])


def test_observed_definition_leak_is_classified_historical_only():
    r = G.classify(OBSERVED_E2["D3"], _support(), _hist())
    assert not r["passed"] and set(r["historical_only"]) == {"yuvaya", "geçen"}
    assert G.classify(OBSERVED_E2["D2"], _support(), _hist())["passed"]  # "tutmak"/"tutan" and "geri çekil" are in the invention


def test_observed_claim_leak_fails_and_clean_claim_passes():
    rows = G.check_claims([{"no": 1, "text": OBSERVED_CLAIM1}, {"no": 2, "text": CLEAN_CLAIM1}], _support(), _hist())
    assert [r["passed"] for r in rows] == [False, True] and set(rows[0]["historical_only"]) == {"yuvaya", "geçen"}
    issue = G.as_issues(rows)[0]
    assert issue["target"] == "claim:1" and issue["severity"] == "high" and "yuvaya" in issue["problem"]


def test_most_grounded_prefers_supported_alternative():
    row = {"alternatives": {k: G.classify(v, _support(), _hist()) for k, v in OBSERVED_E2.items()}}
    assert G.most_grounded(row) == "D2"


def responder(revised_claim: str):
    def respond(messages, meta):
        pv = meta.get("prompt_version", "")
        if pv == EX.PROMPT_VERSION:
            return json.dumps({"summary": "Kanat kilitleme.", "elements": [{"id": i, "kind": "physical", "name": n, "ref": r, "term": n, "evidence": ev}
                                                                          for i, n, r, ev in ELEMENTS],
                               "technical_features": [], "relationships": [{"source": "E3", "relation": "iter", "target": "E2"}],
                               "excluded_prior_art": ["hidrolik piston", "sabit kanat bağlantısı"]}, ensure_ascii=False)
        if pv == NM.PROMPT_VERSION:
            return NAMING_RESPONSE
        if pv == DA.PROMPT_VERSION:
            defs = []
            for i, *_ in ELEMENTS:
                alts = OBSERVED_E2 if i == "E2" else {"D1": CASE_DEFS[i], "D2": CASE_DEFS[i], "D3": CASE_DEFS[i]}
                defs.append({"element_id": i, "general_knowledge": [], "case_facts": [], "recommended": "D3", "reason": "observed",
                             "alternatives": [{"id": k, "style": s, "text": alts[k]} for k, s in (("D1", "general"), ("D2", "case"), ("D3", "combined"))]})
            return json.dumps({"definitions": defs}, ensure_ascii=False)
        if pv == CL.PROMPT_VERSION:  # first draft reproduces the observed leak
            return json.dumps({"claims": [{"no": 1, "type": "independent", "depends_on": None, "text": OBSERVED_CLAIM1}]}, ensure_ascii=False)
        if pv == CL.PROMPT_VERSION + "+rev1":
            return json.dumps({"claims": [{"no": 1, "type": "independent", "depends_on": None, "text": revised_claim}]}, ensure_ascii=False)
        if pv.startswith(SP.PROMPT_VERSION):
            return json.dumps({"teknik_alan": "Buluş, kanat kilitleme mekanizması ile ilgilidir.", "teknigin_bilinen_durumu": "Hidrolik piston kullanılır.",
                               "bulusun_amaci": ["Buluşun bir amacı, hızlı katlamadır."], "kisa_aciklama": "Mekanizma.", "sekillerin_aciklamasi": [],
                               "referans_numaralari": [{"ref": r, "term": n} for _, n, r, _ in ELEMENTS],
                               "detayli_aciklama": "Menteşe (10), kilit mandalı (11), yay elemanı (12) ve serbest bırakma kolu (13).",
                               "sanayiye_uygulanabilirlik": "Uygulanabilir."}, ensure_ascii=False)
        if pv == CR.PROMPT_VERSION:  # the observed critic did not report the leak
            return json.dumps({"issues": [], "overall": "pass"})
        raise AssertionError(pv)
    return respond


def make(tmp_path, revised_claim=CLEAN_CLAIM1, selection_policy="ai_recommendation"):
    corpus, source = synthetic_environment()
    llm = DeterministicFakeChatModel(responder=responder(revised_claim), calls=[])
    cfg = E2EConfig(model_id="fake/deterministic-v1", retrieval_method="R5_lexical_fusion", selection_policy=selection_policy)
    return build_e2e_graph(cfg, E2EDeps(llm=llm, kb_index=KnowledgeBaseIndex(corpus), case_source=source,
                                        cache=ResponseCache(tmp_path / "c", enabled=False)))


def test_gate_substitutes_leaking_definition_and_forces_claim_revision(tmp_path):
    state = make(tmp_path).invoke({"case_id": CASE}, {"configurable": {"thread_id": "p9102"}})
    retrieved = {h["definition_id"] for h in state["retrieval"]["by_element"]["E2"]}
    assert "sdef_015" in retrieved  # the historical source of the leak was in context
    dg = state["definition_grounding"]
    assert dg["actions"]["E2"] == {"action": "auto_substitution", "definition_id": "D2"} and dg["reviewer"] == GATE_LABEL
    assert {s["id"]: s["definition"] for s in state["selected_definitions"]}["E2"] == OBSERVED_E2["D2"] and dg["passed"]
    before = state["claims_grounding"]["before_revision"]
    assert not before["passed"] and set(before["rows"][0]["historical_only"]) == {"yuvaya", "geçen"}
    assert state["critique"]["overall"] == "pass"  # revision ran because of the gate, not the critic
    assert any(i["evidence"] == "source_grounding_gate" for i in state["revision"]["claim_issues"])
    assert state["claims_grounding"]["passed"] and state["final"]["status"] == "draft_for_review"


def test_persisting_leak_marks_draft_needs_review(tmp_path):
    state = make(tmp_path, revised_claim=OBSERVED_CLAIM1).invoke({"case_id": CASE}, {"configurable": {"thread_id": "p"}})
    assert not state["claims_grounding"]["passed"] and state["final"]["status"] == "needs_review" and not state["final"]["grounding_passed"]


def test_human_gate_requires_justification_to_accept_historical_content(tmp_path):
    graph = make(tmp_path, revised_claim=OBSERVED_CLAIM1, selection_policy="interrupt")
    conf = {"configurable": {"thread_id": "h"}}
    graph.invoke({"case_id": CASE}, conf)
    graph.invoke(Command(resume={"choices": {"E2": "D3"}, "reviewer": "test_user"}), conf)  # human picks the leaking D3
    pending = graph.get_state(conf).tasks[0].interrupts[0].value
    assert pending["stage"] == "definition_grounding" and [f["element_id"] for f in pending["findings"]] == ["E2"]
    state = graph.invoke(Command(resume={"resolutions": {"E2": {"action": "accept", "justification": "Yuva, çizimde gösterilmektedir."}},
                                         "reviewer": "test_user"}), conf)
    dg = state["definition_grounding"]
    assert dg["actions"]["E2"]["action"] == "accept" and dg["reviewer"] == "test_user" and dg["passed"]
    assert state["claims_grounding"]["passed"]  # explicitly accepted content is supported from then on


def test_human_accept_without_justification_stays_unresolved(tmp_path):
    graph = make(tmp_path, selection_policy="interrupt")
    conf = {"configurable": {"thread_id": "u"}}
    graph.invoke({"case_id": CASE}, conf)
    graph.invoke(Command(resume={"choices": {"E2": "D3"}, "reviewer": "test_user"}), conf)
    state = graph.invoke(Command(resume={"resolutions": {"E2": {"action": "accept"}}, "reviewer": "test_user"}), conf)
    assert state["definition_grounding"]["unresolved"] == ["E2"] and state["final"]["status"] == "needs_review"
