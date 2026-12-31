"""Offline tests of the end-to-end drafting workflow (scripted fake model: infrastructure checks, not model quality)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.types import Command

from agents import claims as CL
from agents import critic as CR
from agents import definition_alternatives as DA
from agents import element_extraction as EX
from agents import element_naming as NM
from agents import grounding_verifier as GV
from agents import knowledge_research as KR
from agents import specification as SP
from evaluation.experiments.agent_experiment import synthetic_environment
from graphs.drafting import e2e_checks as C
from graphs.drafting.e2e import AI_LABEL, AUTO_LABEL, E2EConfig, E2EDeps, build_e2e_graph, call_agent
from models.cache import ResponseCache
from models.fake import DeterministicFakeChatModel
from rag.retrieval.langchain_retriever import KnowledgeBaseIndex

CASE = "synthetic:P9101"
ELEMENTS = [("E1", "taşıyıcı plaka", "1", "ekipmanın oturduğu bir taşıyıcı plaka (1)"),
            ("E2", "elastomer sönümleyici", "2", "taşıyıcı plakayı gövdeye bağlayan elastomer sönümleyici (2)"),
            ("E3", "sınırlayıcı pim", "3", "sönümleyicinin hareketini sınırlayan bir sınırlayıcı pim (3)"),
            ("E4", "ivme sensörü", "4", "titreşimi ölçen bir ivme sensörü (4)")]
CLAIMS = [{"no": 1, "type": "independent", "depends_on": None,
           "text": "Hava aracı ekipmanları için bir montaj sistemi olup, özelliği; bir taşıyıcı plaka (1), taşıyıcı plakayı (1) gövdeye bağlayan bir "
                   "elastomer sönümleyici (2), hareketi sınırlayan bir sınırlayıcı pim (3) ve titreşimi ölçen bir ivme sensörü (4) içermesidir."},
          {"no": 2, "type": "dependent", "depends_on": 1, "text": "İstem 1'e göre montaj sistemi olup, özelliği; ivme sensörünün (4) taşıyıcı plaka (1) üzerinde olmasıdır."}]
SPEC = {"teknik_alan": "Buluş, hava aracı ekipmanları için montaj sistemi ile ilgilidir.", "teknigin_bilinen_durumu": "Metal braket ve kauçuk takoz kullanılır.",
        "bulusun_amaci": ["Buluşun bir amacı, titreşimi azaltmaktır."], "kisa_aciklama": "Montaj sistemi.", "sekillerin_aciklamasi": [],
        "referans_numaralari": [{"ref": r, "term": n} for _, n, r, _ in ELEMENTS],
        "detayli_aciklama": "Taşıyıcı plaka (1), elastomer sönümleyici (2), sınırlayıcı pim (3) ve ivme sensörü (4) açıklanır.",
        "sanayiye_uygulanabilirlik": "Havacılıkta uygulanabilir."}

def _eq(cur, cobj, hist, hobj, relation="synonym", same=True):
    return {"current_action": cur, "current_object": cobj, "historical_action": hist, "historical_object": hobj, "relation": relation, "same_function": same}


NAMING_RESPONSE = json.dumps({"names": [
    {"element_id": "E1", "alternatives": [{"name": "taşıyıcı plaka", "basis": "historical", "sources": ["sdef_001"], "reason": "aynı terim",
                                           "equivalence": _eq("oturduğu", "ekipmanın", "yerleştirilen", "ekipman", "same_component")},
                                          {"name": "montaj plakası", "basis": "historical", "sources": ["sdef_003"], "reason": "eş anlamlı",
                                           "equivalence": _eq("ekipmanın oturduğu taşıyıcı", "ekipman", "cihazı taşıyan monte edildiği", "cihaz")},
                                          {"name": "yüzer plaka", "basis": "historical", "sources": ["sdef_999"], "reason": "uydurma kaynak"},
                                          {"name": "fazla isim", "basis": "original", "sources": [], "reason": "dördüncü"}]},
    {"element_id": "E2", "alternatives": [{"name": "elastomer sönümleyici", "basis": "historical", "sources": ["sdef_006"], "reason": "aynı terim",
                                           "equivalence": _eq("bağlayan sönümleyici", "taşıyıcı plakayı gövdeye", "titreşimi sönümleyerek", "iki yapı arasında",
                                                              "same_component")},
                                          {"name": "titreşim yalıtıcı", "basis": "historical", "sources": ["sdef_007"], "reason": "eş anlamlı"},
                                          {"name": "metal braket", "basis": "historical", "sources": ["sdef_028"], "reason": "gövdeye bağlar",
                                           "equivalence": _eq("bağlayan", "plakayı gövdeye", "sabitleyen", "ekipmanı gövdeye")}]},
    {"element_id": "E3", "alternatives": [{"name": "hareket sınırlayıcı pim", "basis": "original", "sources": [], "reason": "işlev"},
                                          {"name": "sınırlayıcı pim", "basis": "historical", "sources": ["sdef_009"], "reason": "aynı terim",
                                           "equivalence": _eq("hareketini sınırlayan", "sönümleyicinin", "hareket aralığını sınırlayan", "parçanın",
                                                              "same_component")}]},
    {"element_id": "E4", "alternatives": [{"name": "ivme sensörü", "basis": "historical", "sources": ["sdef_012"], "reason": "aynı",
                                           "equivalence": _eq("ölçen", "titreşimi", "yerleştirilen", "kanat ucuna", "same_component")}]}],
    "additional_suggestions": [{"name": "sönümleyici muhafazası", "reason": "metinde yok", "evidence": None}]}, ensure_ascii=False)


def responder(critic_overall="pass"):
    def respond(messages, meta):
        pv = meta.get("prompt_version", "")
        if pv == EX.PROMPT_VERSION:
            els = [{"id": i, "kind": "physical", "name": n, "ref": r, "term": n, "evidence": ev} for i, n, r, ev in ELEMENTS]
            els.append({"id": "E5", "kind": "functional", "name": "titreşim sönümleme", "ref": None, "term": "titreşim sönümleme", "evidence": ""})
            return json.dumps({"summary": "Titreşim sönümleyici montaj sistemi.", "elements": els,
                               "technical_features": [{"id": "T1", "text": "Plaka sönümleyiciler üzerinde yüzer.", "elements": ["E1", "E2"]}],
                               "relationships": [{"source": "E2", "relation": "bağlar", "target": "E1"}],
                               "excluded_prior_art": ["metal braket", "kauçuk takoz", "yay paketi", "sabitleme cıvatası"]}, ensure_ascii=False)
        if pv == NM.PROMPT_VERSION:
            return NAMING_RESPONSE
        if pv == KR.PROMPT_VERSION:
            user = messages[-1].content
            ids = [i for i, *_ in ELEMENTS if f'"element_id":"{i}"' in user]
            return json.dumps({"elements": [{"element_id": i, "general_principles": [
                {"principle": "Genel işlev.", "sources": ["sdef_001"], "applies": True, "applicability_evidence": "ekipmanın oturduğu", "reason": "x"}],
                "historical_specific": [{"detail": "3 mm alüminyum", "source": "sdef_002"}], "case_facts": []} for i in ids]}, ensure_ascii=False)
        if pv == GV.PROMPT_VERSION:
            user = messages[-1].content
            items = json.loads(user.split("ITEMS:\n", 1)[1])
            return json.dumps({"items": [{"item_id": it["item_id"], "statements": [
                {"statement": "montaj", "status": "supported", "source_quote": "taşıyıcı plaka", "historical_quote": None, "reason": "x"}]}
                for it in items]}, ensure_ascii=False)
        if pv == DA.PROMPT_VERSION:
            user = messages[-1].content
            ids = [i for i, *_ in ELEMENTS if f'"element_id":"{i}"' in user]
            return json.dumps({"definitions": [{"element_id": i, "general_knowledge": [], "case_facts": [],
                                                "alternatives": [{"id": "D1", "style": "general", "text": "Genel tanım."},
                                                                 {"id": "D2", "style": "case", "text": "Buluşa özgü tanım."},
                                                                 {"id": "D3", "style": "combined", "text": "Birleşik tanım."}],
                                                "recommended": "D3", "reason": "dengeli"} for i in ids]}, ensure_ascii=False)
        if pv.startswith(CL.PROMPT_VERSION):
            return json.dumps({"claims": CLAIMS}, ensure_ascii=False)
        if pv.startswith(SP.PROMPT_VERSION):
            return json.dumps(SPEC, ensure_ascii=False)
        if pv == CR.PROMPT_VERSION:
            issues = [{"severity": "medium", "category": "clarity", "target": "claim:1", "problem": "x", "suggestion": "y", "evidence": ""}] if critic_overall == "revise" else []
            return json.dumps({"issues": issues, "overall": critic_overall})
        raise AssertionError(pv)
    return respond


def make(tmp_path, *, critic="pass", element_policy="auto", selection_policy="ai_recommendation", cache=True):
    corpus, source = synthetic_environment()
    llm = DeterministicFakeChatModel(responder=responder(critic), calls=[])
    cfg = E2EConfig(model_id="fake/deterministic-v1", retrieval_method="R5_lexical_fusion", element_policy=element_policy, selection_policy=selection_policy)
    deps = E2EDeps(llm=llm, kb_index=KnowledgeBaseIndex(corpus), case_source=source, cache=ResponseCache(tmp_path / "cache", enabled=cache))
    return build_e2e_graph(cfg, deps), llm


def test_full_workflow_auto_policies(tmp_path):
    graph, llm = make(tmp_path)
    state = graph.invoke({"case_id": CASE}, {"configurable": {"thread_id": "t"}})
    assert [c["agent"] for c in state["calls"]] == ["element_extraction", "element_naming", "knowledge_research", "definition_alternatives", "grounding_verifier_definitions",
                                                    "claims_generation", "grounding_verifier_claims", "specification_generation", "critic"]
    assert state["element_review"]["reviewer"] == AUTO_LABEL and state["element_review"]["rejected"] == ["E5"]  # functional, no evidence
    assert [d["element_id"] for d in state["definitions"]["definitions"]] == ["E1", "E2", "E3", "E4"]  # definitions only for approved
    assert state["definition_selection"]["reviewer"] == AI_LABEL and {s["definition_id"] for s in state["selected_definitions"]} == {"D3"}
    assert state["final"]["checks"]["failed"] == [] and "İSTEMLER" in state["final"]["document_text"]
    assert "revision" not in state
    assert state["analysis"]["prior_art_text"].startswith("Mevcut sistemlerde")


def test_retrieval_excludes_own_family(tmp_path):
    graph, _ = make(tmp_path)
    state = graph.invoke({"case_id": CASE}, {"configurable": {"thread_id": "t"}})
    ids = {h["definition_id"] for hits in state["retrieval"]["by_element"].values() for h in hits}
    assert "sdef_005" not in ids and state["retrieval"]["family_excluded"] == "P9101"
    assert "sdef_001" in {h["definition_id"] for h in state["retrieval"]["by_element"]["E1"]}


def test_cache_reuses_model_outputs(tmp_path):
    graph, llm = make(tmp_path)
    graph.invoke({"case_id": CASE}, {"configurable": {"thread_id": "a"}})
    n = len(llm.calls)
    graph2, llm2 = make(tmp_path)
    state = graph2.invoke({"case_id": CASE}, {"configurable": {"thread_id": "b"}})
    assert n == 9 and len(llm2.calls) == 0 and all(c["cache_hit"] for c in state["calls"])


def test_critic_revision_runs_once(tmp_path):
    graph, llm = make(tmp_path, critic="revise")
    state = graph.invoke({"case_id": CASE}, {"configurable": {"thread_id": "t"}})
    agents = [c["agent"] for c in state["calls"]]
    assert agents[-3:] == ["claims_revision", "specification_revision", "grounding_verifier_claims"] and agents.count("critic") == 1
    assert state["revision"]["iteration"] == 1 and state["final"]["revised"]


def test_human_checkpoints_interrupt_and_resume(tmp_path):
    graph, _ = make(tmp_path, element_policy="interrupt", selection_policy="interrupt")
    conf = {"configurable": {"thread_id": "h"}}
    graph.invoke({"case_id": CASE}, conf)
    pending = graph.get_state(conf).tasks[0].interrupts[0].value
    assert pending["stage"] == "element_approval" and len(pending["elements"]) == 5 and "historical_terms" in pending["elements"][0]
    graph.invoke(Command(resume={"approved": ["E1", "E2"], "terms": {"E2": "titreşim sönümleyici eleman"}, "reviewer": "test_user"}), conf)
    pending = graph.get_state(conf).tasks[0].interrupts[0].value
    assert pending["stage"] == "definition_selection" and [d["element_id"] for d in pending["definitions"]] == ["E1", "E2"]
    state = graph.invoke(Command(resume={"choices": {"E1": "D1"}, "edits": {"E2": "Düzenlenmiş tanım."}, "reviewer": "test_user"}), conf)
    sel = {s["id"]: s for s in state["selected_definitions"]}
    assert sel["E1"]["definition_id"] == "D1" and sel["E2"]["definition"] == "Düzenlenmiş tanım." and sel["E2"]["term"] == "titreşim sönümleyici eleman"
    assert state["element_review"]["reviewer"] == "test_user" and state["final"]


class _BudgetFake(BaseChatModel):
    model_id: str = "fake/budget"
    max_tokens: int = 100
    seen: list = []

    @property
    def _llm_type(self) -> str:
        return "budget-fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        self.seen.append(self.max_tokens)
        short = self.max_tokens < 200
        text = '{"claims": [{"no": 1' if short else '{"claims": []}'
        msg = AIMessage(content=text, response_metadata={"finish_reason": "length" if short else "stop", "model_name": self.model_id},
                        usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})
        return ChatResult(generations=[ChatGeneration(message=msg)])


def test_truncated_output_retried_once_with_larger_budget(tmp_path):
    llm = _BudgetFake(max_tokens=100, seen=[])
    parsed, rec = call_agent(llm, agent="claims_generation", prompt_version="t", system="s", user="u", budget=150, required=("claims",),
                             classification="synthetic", cache=ResponseCache(tmp_path), config=None)
    assert parsed == {"claims": []} and rec["budget_retry"] and [a["status"] for a in rec["attempts"]] == ["truncated", "ok"]
    assert llm.seen == [150, 300]


def test_claim_checks_flag_problems():
    approved = [{"term": "taşıyıcı plaka", "ref": "1", "kind": "physical"}, {"term": "ivme sensörü", "ref": "4", "kind": "physical"}]
    bad = [{"no": 1, "type": "independent", "depends_on": None, "text": "Bir sistem olup, özelliği; bir taşıyıcı plaka (1), bir metal braket (9) içermesidir."},
           {"no": 2, "type": "dependent", "depends_on": 3, "text": "İstem 3'e göre sistem; taşıyıcı plaka (1)'nın konumu."}]
    failed = C.summary(C.check_claims(bad, approved, ["metal braket"]))["failed"]
    assert set(failed) == {"dependent_claims_refer_backwards", "approved_physical_elements_claimed", "claim_reference_numerals_known",
                           "approved_reference_numerals_used", "prior_art_absent_from_claims", "dependent_claims_turkish_form",
                           "no_suffix_after_reference_numeral"}


def test_phrase_and_sentence_checks():
    assert not C.phrase_in("sabit kanat bağlantısı", "kanadı gövdeye bağlayan menteşe; mandal kanadı ekseninde sabitler.")
    assert C.phrase_in("mekanik gösterge", "hareketli mekanik göstergeye ihtiyaç duyulmadan")
    claims = [{"no": 1, "type": "independent", "depends_on": None, "text": "Kanal olup, özelliği; bir kanal (30) içerir. Ayrıca bir kapak (31) içermesidir."}]
    assert "each_claim_single_sentence" in C.summary(C.check_claims(claims, [], []))["failed"]


def test_retrieval_query_drops_other_elements_and_numerals():
    from graphs.drafting.e2e import retrieval_query
    els = [{"id": "E1", "name": "taşıyıcı plaka", "term": "taşıyıcı plaka"},
           {"id": "E4", "name": "İvme sensörü", "term": "ivme sensörü", "evidence": "İvme sensörü (4), taşıyıcı plaka (1) üzerine yerleştirilmiştir."}]
    assert retrieval_query(els[1], els) == "ivme sensörü İvme sensörü , üzerine yerleştirilmiştir."


def test_invention_text_excludes_prior_art_and_advantages():
    from evaluation.benchmarks.synthetic_cases import case_by_id
    inv = C.invention_text(case_by_id(CASE).text)
    assert "taşıyıcı plaka (1)" in inv and "metal braket" not in inv and "bakım aralıkları" not in inv


def test_definition_structural_issues():
    parsed = {"definitions": [{"element_id": "E1", "general_knowledge": [{"fact": "f", "sources": ["sdef_999"]}], "case_facts": [{"fact": "f", "evidence": "yok"}],
                               "alternatives": [{"id": "D1", "text": "Plaka (1) tanımı."}, {"id": "D2", "text": "b"}], "recommended": "D4"}]}
    issues = DA.structural_issues(parsed, ["E1", "E2"], {"E1": [{"definition_id": "sdef_001"}]}, "metin")
    assert {"E2:missing", "E1:not_three_alternatives", "E1:bad_recommendation", "E1:general_fact_unsourced",
            "E1:case_evidence_not_verbatim", "E1:D1:reference_numeral_in_definition"} <= set(issues)


def test_dense_search_cache_avoids_reloading_encoder(tmp_path):
    from rag.retrieval.dense import ENCODER_SPECS
    from rag.retrieval.dense_cache import LazyEncoder, build_dense_search

    class Enc:
        device, fp16 = "cpu", False

        def encode(self, texts, *, is_query):
            v = np.array([[len(t) % 7 + 1.0, 1.0] for t in texts], dtype=np.float32)
            return v / np.linalg.norm(v, axis=1, keepdims=True)

    corpus, _ = synthetic_environment()
    enc1 = LazyEncoder(ENCODER_SPECS["BAAI/bge-m3"], factory=Enc)
    search, _ = build_dense_search(corpus, cache_dir=tmp_path, encoder=enc1)
    first = search("ivme sensörü", 3, None)
    enc2 = LazyEncoder(ENCODER_SPECS["BAAI/bge-m3"], factory=Enc)
    search2, meta = build_dense_search(corpus, cache_dir=tmp_path, encoder=enc2)
    assert search2("ivme sensörü", 3, None) == first and enc1.loads == 1 and enc2.loads == 0 and meta["cache_hit"]


def test_element_naming_keeps_entities_separate(tmp_path):
    graph, _ = make(tmp_path)
    state = graph.invoke({"case_id": CASE}, {"configurable": {"thread_id": "n"}})
    names = state["naming"]["names"]
    e1 = names["E1"]
    assert e1["original_name"] == "taşıyıcı plaka" and e1["ref"] == "1" and len(e1["alternatives"]) == 3  # capped at three
    assert e1["alternatives"][2] == {"name": "yüzer plaka", "basis": "original", "sources": [], "source_terms": [], "reason": "uydurma kaynak"}
    assert e1["alternatives"][1]["equivalence"]["relation"] == "synonym"  # equivalence evidence kept with the name
    # "oturduğu" vs "yerleştirilen": the lexical guard cannot confirm the paraphrase -> no historical provenance claimed,
    # but the document's own name stays available as source_name
    assert e1["alternatives"][0]["basis"] == "source_name" and "E1:historical_name_rejected:taşıyıcı plaka:actions_differ" in state["naming_issues"]
    assert "E1:historical_name_without_valid_source:yüzer plaka" in state["naming_issues"]  # invented provenance is not accepted
    assert names["E3"]["alternatives"][0]["basis"] == "original"  # AI-formed name allowed
    extra = state["naming"]["additional_suggestions"]
    assert extra[0]["status"] == "requires_evidence_not_approved"
    approved_terms = [a["term"] for a in state["approved_elements"]]
    assert "sönümleyici muhafazası" not in approved_terms and "sönümleyici muhafazası" not in json.dumps(state["claims"], ensure_ascii=False)
    e2 = next(a for a in state["approved_elements"] if a["id"] == "E2")
    assert e2["original_name"] == "elastomer sönümleyici" and e2["term"] == "elastomer sönümleyici" and e2["name_source"] == "suggestion:historical"
    assert "E2:historical_name_without_valid_source:titreşim yalıtıcı" in state["naming_issues"]  # sdef_007 was not retrieved for E2
    # a prior-art component is never offered as a name, even when the model claims equivalence (rejection kept for the reviewer)
    assert all(a["name"] != "metal braket" for a in names["E2"]["alternatives"])
    assert any(r["name"] == "metal braket" for r in names["E2"]["rejected"]) or "sdef_028" not in json.dumps(state["retrieval"]["by_element"]["E2"])
    # E4: the cited historical action ("yerleştirilen") is a placement, not the measuring function -> rejected
    assert any(i.startswith("E4:historical_name_rejected:ivme sensörü:") for i in state["naming_issues"])
    e1a = next(a for a in state["approved_elements"] if a["id"] == "E1")
    assert e1a["term"] == "taşıyıcı plaka" and e1a["name_source"] == "suggestion:source_name" and "sdef_001" in e1a["retrieval_provenance"]  # AI keeps source terminology when suggested


def test_human_name_selection_records_source(tmp_path):
    graph, _ = make(tmp_path, element_policy="interrupt")
    conf = {"configurable": {"thread_id": "hn"}}
    graph.invoke({"case_id": CASE}, conf)
    pending = graph.get_state(conf).tasks[0].interrupts[0].value
    assert pending["additional_suggestions"][0]["name"] == "sönümleyici muhafazası"
    assert pending["elements"][0]["name_suggestions"][1]["name"] == "montaj plakası"
    graph.invoke(Command(resume={"approved": ["E1", "E2", "E3"], "names": {"E1": "montaj plakası", "E2": "elastomer sönümleyici",
                                                                           "E3": "durdurma pimi"}, "reviewer": "test_user"}), conf)
    st = graph.get_state(conf).values
    names = st["element_review"]["names"]
    assert names["E1"]["name_source"] == "suggestion:historical" and names["E2"]["name_source"] == "source_name"
    assert names["E3"] == {"approved_name": "durdurma pimi", "name_source": "reviewer_custom"} and st["element_review"]["reviewer"] == "test_user"


def test_sqlite_checkpoint_survives_process_restart(tmp_path):
    """Interrupted approval session: the graph object and DB connection are discarded (as in a backend restart) and rebuilt
    from the SQLite file; the pending checkpoint is found and resuming completes the run."""
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver

    db = tmp_path / "checkpoints.sqlite"

    def build():
        corpus, source = synthetic_environment()
        llm = DeterministicFakeChatModel(responder=responder("pass"), calls=[])
        cfg = E2EConfig(model_id="fake/deterministic-v1", retrieval_method="R5_lexical_fusion", element_policy="interrupt", selection_policy="interrupt")
        conn = sqlite3.connect(str(db), check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        deps = E2EDeps(llm=llm, kb_index=KnowledgeBaseIndex(corpus), case_source=source, cache=ResponseCache(tmp_path / "cache", enabled=False))
        return build_e2e_graph(cfg, deps, checkpointer=saver), conn, llm

    conf = {"configurable": {"thread_id": "restart"}}
    g1, conn1, _ = build()
    g1.invoke({"case_id": CASE}, conf)
    assert g1.get_state(conf).tasks[0].interrupts[0].value["stage"] == "element_approval"
    conn1.close()
    del g1

    g2, conn2, llm2 = build()
    snap = g2.get_state(conf)
    assert snap.values["extraction"]["elements"] and snap.tasks[0].interrupts[0].value["stage"] == "element_approval"
    g2.invoke(Command(resume={"approved": ["E1", "E2", "E3", "E4"], "reviewer": "test_user"}), conf)
    assert g2.get_state(conf).tasks[0].interrupts[0].value["stage"] == "definition_selection"
    assert not any((c["metadata"] or {}).get("prompt_version") == EX.PROMPT_VERSION for c in llm2.calls)  # extraction was not repeated
    state = g2.invoke(Command(resume={"choices": {}, "reviewer": "test_user"}), conf)
    assert state["final"]["status"] in ("draft_for_review", "needs_review") and state["element_review"]["reviewer"] == "test_user"
    conn2.close()
