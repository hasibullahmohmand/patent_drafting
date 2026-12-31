"""Call records carry their generation span id; post-hoc matching and evaluation linkage never invent ids."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps" / "api" / "src"))

from evaluation import stage_judge as SJ  # noqa: E402
from evaluation.tracing.recorder import TraceRecorder  # noqa: E402
from graphs.drafting.e2e import call_agent  # noqa: E402
from models.fake import DeterministicFakeChatModel  # noqa: E402
from patent_api.services import inspector  # noqa: E402


def test_call_record_span_id_is_the_recorded_generation_span(tmp_path):
    rec = TraceRecorder(tmp_path)
    rec.start_trace("t", case_id="synthetic:P9101")
    llm = DeterministicFakeChatModel(responder=lambda *_a: '{"a": 1}')
    _parsed, call = call_agent(llm, agent="element_extraction", prompt_version="v1", system="sys", user="user", budget=500, required=("a",),
                               classification="synthetic", cache=None,
                               config={"callbacks": [rec.handler()]})
    rec.end_trace()
    spans = inspector.read_spans(tmp_path)
    assert call["span_id"] and call["span_id"] in {s["span_id"] for s in spans}
    linked = inspector.link_calls([call], spans)[0]
    assert linked["span_link"] == "exact" and linked["trace_id"] == spans[0]["trace_id"]


def test_post_hoc_match_requires_same_agent_and_token_counts_and_cache_hits_stay_unlinked():
    spans = [{"span_id": "s1", "trace_id": "t", "kind": "llm", "name": "critic.llm", "status": "ok", "start_time": 1,
              "token_usage": {"input_tokens": 10, "output_tokens": 5}}]
    calls = [{"agent": "critic", "input_tokens": 10, "output_tokens": 5}, {"agent": "critic", "input_tokens": 10, "output_tokens": 5},
             {"agent": "critic", "cache_hit": True}, {"agent": "claims_generation", "input_tokens": 10, "output_tokens": 5}]
    out = inspector.link_calls(calls, spans)
    assert [c["span_link"] for c in out] == ["matched", "unlinked", "unlinked", "unlinked"]  # each span used once
    assert out[0]["span_id"] == "s1" and all(c["span_id"] is None for c in out[1:])


def test_evaluation_links_to_evaluated_call_and_unevaluated_stages_stay_absent():
    state = {"calls": [{"agent": "claims_generation", "status": "ok", "span_id": "g1"},
                       {"agent": "claims_revision", "status": "ok", "span_id": "g2"}],
             "revision": {"claim_issues": [{"x": 1}]}}
    assert SJ.stage_agents("claims", state) == ["claims_revision"] and SJ.evaluated_calls("claims", state) == [1]
    ev = {"judge_model_id": "j", "stages": {"claims": {"status": "evaluated", "criteria": [{"criterion_id": "c1", "question": "q"}],
                                                       "scores": {"c1": {"score": 2, "valid": True, "evidence": ["e"], "explanation": "ok"}},
                                                       "user_prompt": "p", "raw_response": "{}", "verdict": "acceptable"}}}
    out = inspector.normalize_evaluation(ev, state, [])
    r = out["stages"]["claims"]
    assert r["generation_span_ids"] == ["g2"] and r["criteria"][0] == {**r["criteria"][0], "name": "c1", "score": 2, "max": 2}
    assert r["evaluated_output_sha256"] is None and r["judge_span_id"] is None  # not stored -> null, never invented
    assert "specification" not in out["stages"]


def test_judge_records_output_hash_and_traced_span(tmp_path):
    rec = TraceRecorder(tmp_path)
    rec.start_trace("j")
    state = {"claims": [{"no": 1, "text": "Bir menteşe (10) içermesidir."}], "analysis": {"invention_text": "menteşe (10)"},
             "calls": [{"agent": "claims_generation", "status": "ok"}]}
    resp = json.dumps({"criteria": [], "errors": [], "verdict": "acceptable", "uncertainty": "low"})
    r = SJ.evaluate_stage(DeterministicFakeChatModel(responder=lambda *_a: resp), "judge", "claims", state, data_classification="synthetic",
                          callbacks=[rec.handler()])
    rec.end_trace()
    assert r["evaluated_output_sha256"] and r["evaluated_call_ids"] == [0]
    assert r["judge_span_id"] in {s["span_id"] for s in inspector.read_spans(tmp_path)}
