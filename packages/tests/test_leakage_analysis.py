"""Leakage policy (held-out families, near-duplicates), splits and invention-analysis scoring (synthetic only)."""

from __future__ import annotations

import json

import pytest

from agents.invention_analysis import structural_issues
from evaluation.benchmarks.synthetic_cases import CASES, synthetic_corpus
from evaluation.experiments.agent_experiment import synthetic_environment
from evaluation.invention_analysis_eval import consistency, prior_art_section, score, stem_match
from graphs.drafting.splits import case_ids, load_split, partition_of, policy_for
from rag.retrieval.corpus import CorpusEntry
from rag.retrieval.langchain_retriever import CaseBoundRetriever, KnowledgeBaseIndex
from rag.retrieval.leakage import build_policy, near_duplicate_ids


def _entry(did, fam, text):
    return CorpusEntry(definition_id=did, element_id="e_" + did, document_id="doc_" + did, parent_project_code=fam, element_name="yay",
                       element_name_normalized="yay", family_key=fam, definition_text=text,
                       definition_text_normalized=text, patent_title=None, cooccurring_elements=())


def _corpus():
    base = "yay elemanı mandalı kilitli konuma iten ve kuvvet uygulayan esnek bir parçadır"
    return [_entry("a", "P9101", base), _entry("b", "P9201", base),  # exact duplicate in another family
            _entry("c", "P9202", base + " ve geri döner"),  # near-duplicate
            _entry("d", "P9203", "taşıyıcı plaka ekipmanın oturduğu düz bir yüzeydir"),
            _entry("e", "P9300", "held out family text about a pin"), _entry("f", "P9204", "tamamen farklı bir tanım metni burada yer alır")]


def test_near_duplicates_and_policy_audit():
    corpus = _corpus()
    near = near_duplicate_ids(corpus, [corpus[0].definition_text_normalized], threshold=0.6, skip_families=frozenset({"P9101"}))
    assert set(near) == {"b", "c"}
    review = build_policy(corpus, "P9101", ["P9300"], threshold=0.6)  # default: near-duplicates are review candidates only
    assert {e.definition_id for e in corpus if review.allows(e)} == {"c", "d", "f"}
    assert review.audit["near_duplicate_candidates"] == {"c": near["c"]} and review.audit["excluded_near_duplicates"] == 0
    pol = build_policy(corpus, "P9101", ["P9300"], threshold=0.6, confirmed_near_duplicates=["c", "unknown"])
    allowed = {e.definition_id for e in corpus if pol.allows(e)}
    assert allowed == {"d", "f"}
    assert pol.audit["excluded_active_family"] == 1 and pol.audit["excluded_held_out_families"] == 1
    assert pol.audit["excluded_exact_duplicates"] == 1 and pol.audit["excluded_near_duplicates"] == 1


def test_retriever_respects_held_out_families_and_near_duplicates():
    corpus = _corpus()
    pol = build_policy(corpus, "P9101", ["P9300"], threshold=0.6, confirmed_near_duplicates=["c"])
    r = CaseBoundRetriever(index=KnowledgeBaseIndex(corpus), method="R2_bm25", k=10, family_key="P9101", held_out_texts=pol.protected_texts,
                           element_name="yay", excluded_families=pol.held_out_families, excluded_definition_ids=pol.near_duplicate_ids)
    ids = {d.metadata["definition_id"] for d in r.invoke("yay elemanı kuvvet pin")}
    assert ids <= {"d", "f"}


def test_split_policy(tmp_path):
    p = tmp_path / "split.json"
    p.write_text(json.dumps({"split_id": "s", "collection": "synthetic", "development": ["P9101", "P9102"], "held_out_test": ["P9103", "P9104"]}),
                 encoding="utf-8")
    split = load_split(p)
    assert case_ids(split, "test") == ["synthetic:P9103", "synthetic:P9104"] and partition_of(split, "synthetic:P9101") == "development"
    corpus = synthetic_corpus()
    dev = policy_for("synthetic:P9101", split, corpus)
    test = policy_for("synthetic:P9103", split, corpus)
    assert dev.held_out_families == {"P9103", "P9104"} and test.held_out_families == {"P9104"} and test.active_family == "P9103"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"split_id": "b", "collection": "x", "development": ["P9101"], "held_out_test": ["P9101"]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_split(bad)


def test_graph_state_carries_policy_into_retrieval():
    from graphs.drafting.config import DraftingConfig
    from graphs.drafting.graph import build_drafting_graph
    from graphs.drafting.nodes import DraftingDeps
    from evaluation.benchmarks.synthetic_responders import make_responder
    from models.base import ModelSpec
    from models.factory import build_chat_model

    corpus, source = synthetic_environment()
    held = {e.family_key for e in corpus if e.family_key and e.family_key != "P9101"}
    target = sorted(held)[0]
    case = source.load("synthetic:P9101")
    case.leakage = {"held_out_families": [target], "near_duplicate_ids": []}
    spec = ModelSpec("fake", "fake/oracle-v1")
    llm = build_chat_model(spec, responder=make_responder("oracle"))
    cfg = DraftingConfig(extraction_model=spec, definition_model=spec, element_review_policy="auto_approve", definition_review_policy="auto_approve")
    r = build_drafting_graph(cfg, DraftingDeps(llm, llm, KnowledgeBaseIndex(corpus), source)).invoke({"case_id": "synthetic:P9101"},
                                                                                                     {"configurable": {"thread_id": "1"}})
    fams = {c["family_key"] for e in r["retrieval"]["by_element"].values() for c in e["candidates"]}
    assert target not in fams and "P9101" not in fams


def _analysis(case, extra=()):
    els = [{"element_id": f"E{i}", "original_name": g.name, "reference": g.reference, "suggested_patent_term": g.aliases[0] if g.aliases else g.name,
            "evidence": g.name, "alternative_definitions": [{"definition_id": d, "text": f"{g.name} için genel tanım"} for d in ("D1", "D2", "D3")],
            "recommended_definition_id": "D2", "selection_justification": "en genel"} for i, g in enumerate(case.elements)]
    return {"physical_elements": els + list(extra), "functional_elements": [], "technical_features": [], "technical_relationships":
            [{"source": "E0", "relation": "bağlı", "target": "E1", "evidence": case.elements[0].name}]}


def test_invention_analysis_scoring():
    case = CASES[0]
    good = score(case, _analysis(case))
    assert good["element_f1"] == 1.0 and good["structurally_valid"] and good["hallucination_count"] == 0 and good["relationship_validity"] == 1.0
    bad_el = {"element_id": "E9", "original_name": "kauçuk takoz", "reference": None, "suggested_patent_term": "takoz", "evidence": "kauçuk takoz",
              "alternative_definitions": [{"definition_id": "D1", "text": "3 mm alüminyum (5) takoz"}], "recommended_definition_id": "D4",
              "selection_justification": "x"}
    bad = score(case, _analysis(case, [bad_el]))
    assert bad["prior_art_leaks"] == ["kauçuk takoz"] and bad["element_precision"] < 1.0 and not bad["structurally_valid"]
    assert bad["definition_violations"] and "reference_numeral" in bad["definition_violations"][0]["issues"]
    assert stem_match("elastomer sönümleyiciler", "elastomer sönümleyici") and "metal braket" in prior_art_section(case.text)
    c = consistency([good, good, bad])
    assert c["repetitions"] == 3 and 0 < c["element_name_jaccard"] < 1


def test_structural_issues_detects_missing_keys():
    assert "missing key technical_features" in structural_issues({"physical_elements": [], "functional_elements": [], "technical_relationships": []})


def test_model_comparison_graph_end_to_end_with_injected_transport(tmp_path):
    """Offline: real OpenRouter adapter code path with an injected transport returning a gold-like answer."""
    from evaluation.experiments.model_comparison import final_status, make_graph
    from evaluation.tracing import TraceRecorder
    from evaluation.tracing.events import stream_with_events
    from models.openrouter import OpenRouterChatModel

    case = CASES[0]
    answer = json.dumps(_analysis(case), ensure_ascii=False)

    def transport(url, headers, payload, timeout):
        return {"id": "g", "model": payload["model"], "choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "cost": 0}}
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=sk-test-placeholder\n", encoding="utf-8")
    model = OpenRouterChatModel(model_id="google/gemma-4-31b-it:free", allow_network=True, transport=transport, env_file=tmp_path / ".env")
    rec = TraceRecorder(tmp_path)
    rec.start_trace("t", data_classification="synthetic")
    state = stream_with_events(make_graph(model, None, ()), {"case_id": case.case_id},
                               {"configurable": {"thread_id": "1"}, "callbacks": [rec.handler()]}, tmp_path / "events.jsonl")
    rec.end_trace()
    assert final_status(state) == "success" and state["metrics"]["element_f1"] == 1.0
    assert (tmp_path / "events.jsonl").read_text(encoding="utf-8").strip()
