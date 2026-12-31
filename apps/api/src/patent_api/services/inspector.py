"""Inspector data: agent responsibilities, the prompt registry and sanitized model-call records.

The inspector shows what was actually sent and received. For calls recorded from graph version e2e.v3
on, the exact system prompt and user input are stored with the call. Older saved runs did not store
them: the system prompt is then shown from the agent module only when the module still has the same
prompt version (labelled as such), and the user input is marked "not recorded" (the trace keeps a
truncated preview). Inputs and outputs pass through the project's personal-data redaction before
display; credentials are never part of call records.
"""

from __future__ import annotations

import copy

from agents import claims as CL
from agents import critic as CR
from agents import definition_alternatives as DA
from agents import element_extraction as EX
from agents import element_naming as NM
from agents import grounding_verifier as GV
from agents import knowledge_research as KR
from agents import specification as SP
from agents import visual_evidence as VE
from evaluation import stage_judge as SJ
from rag.documents.privacy import redact

AGENTS = {
    "element_extraction": (EX, "Extracts physical and functional elements of the current invention, technical features, relationships and "
                               "excluded prior-art components, each with verbatim evidence."),
    "visual_evidence": (VE, "Reads technical drawings: reference labels, components and label boxes; boxes are kept only when local OCR confirms them."),
    "element_naming": (NM, "Proposes up to three patent names per element; historical terms only with a stated and validated functional equivalence."),
    "knowledge_research": (KR, "Separates reusable general principles from historical invention-specific details and checks applicability to the current invention."),
    "definition_alternatives": (DA, "Writes three alternative definitions per approved element (general, case-specific, combined) and recommends one."),
    "grounding_verifier_definitions": (GV, "Semantic source-grounding check of all definition alternatives (lexical stem check kept as warning)."),
    "claims_generation": (CL, "Drafts the independent and dependent claims from approved elements, definitions and the source text."),
    "grounding_verifier_claims": (GV, "Semantic source-grounding check of every claim against the current invention text."),
    "specification_generation": (SP, "Writes the description sections consistent with the claims."),
    "critic": (CR, "Reviews claims and description against the source text and automatic checks; decides whether one revision is needed."),
    "claims_revision": (CL, "Revises the claims once, addressing critic and grounding-gate issues."),
    "specification_revision": (SP, "Revises the description once to match revised claims or critic issues."),
}
RETRIEVAL = {"contextual_rag": "Leakage-filtered retrieval of historical definitions per element (own family, held-out families and duplicates excluded)."}
DETERMINISTIC = {"invention_analysis": "Deterministic: splits the input into sections (prior art, invention, advantages); no model.",
                 "element_approval": "Human checkpoint (LangGraph interrupt) or a labelled automatic policy.",
                 "definition_selection": "Human checkpoint or the labelled AI recommendation.",
                 "definition_grounding_gate": "Gate: semantic verifier decision; lexical warnings; human resolution under the interrupt policy.",
                 "claims_grounding_gate": "Gate: semantic verifier decision on claims; failing claims go to the single revision.",
                 "finalize": "Deterministic: assembles the draft and its status."}


def registry() -> dict:
    out = {name: {"agent": name, "responsibility": desc, "prompt_version": mod.PROMPT_VERSION, "system_prompt": mod.SYSTEM_PROMPT}
           for name, (mod, desc) in AGENTS.items()}
    out["stage_judge"] = {"agent": "stage_judge", "responsibility": "Independent evaluation of saved outputs per stage rubric (never modifies them).",
                          "prompt_version": SJ.PROMPT_VERSION, "system_prompt": SJ.SYSTEM_PROMPT,
                          "rubrics": {k: {"rubric_id": r.rubric_id, "title": r.title, "criteria": [{"criterion_id": c, "question": q} for c, q in r.criteria]}
                                      for k, r in SJ.RUBRICS.items()}}
    return {"agents": out, "retrieval": RETRIEVAL, "deterministic": DETERMINISTIC}


def _base_version(v: str) -> str:
    return (v or "").split("+", 1)[0]


def sanitize_calls(calls: list[dict]) -> list[dict]:
    reg = {name: mod for name, (mod, _d) in AGENTS.items()}
    out = []
    for c in calls or []:
        c = copy.deepcopy(c)
        mod = reg.get(c.get("agent"))
        if c.get("system_prompt"):
            c["system_prompt_source"] = "recorded_with_call"
        elif mod is not None and _base_version(c.get("prompt_version")) == mod.PROMPT_VERSION:
            c["system_prompt"] = mod.SYSTEM_PROMPT + (getattr(mod, "REVISION_SUFFIX", "") if "+rev" in (c.get("prompt_version") or "") else "")
            c["system_prompt_source"] = "agent_module_same_version_not_recorded_with_call"
        else:
            c["system_prompt_source"] = "unavailable_prompt_version_no_longer_in_code"
        if c.get("user_input"):
            c["user_input"], n1 = redact(c["user_input"])
            c["user_input_source"] = "recorded_with_call"
        else:
            n1, c["user_input_source"] = 0, "not_recorded_in_this_run"
        if c.get("raw_output"):
            c["raw_output"], n2 = redact(c["raw_output"])
        else:
            n2 = 0
        c["redactions"] = n1 + n2
        c["responsibility"] = (AGENTS.get(c.get("agent")) or (None, ""))[1]
        out.append(c)
    return out


def sanitize_state(st: dict) -> dict:
    st = dict(st)
    st["calls"] = sanitize_calls(st.get("calls") or [])
    return st


# ------------------------------------------------------------------ trace/span links
SPAN_FIELDS = ("span_id", "parent_span_id", "trace_id", "name", "kind", "start_time", "end_time", "latency_ms", "status", "model_id",
               "node_name", "prompt_version", "attempt", "token_usage", "error_class", "error_message")


def read_spans(run_dir, trace_ids: list[str] | None = None) -> list[dict]:
    """Compact span list of a run directory's spans.jsonl (empty when the run has no trace)."""
    import json
    from pathlib import Path

    path = Path(run_dir) / "spans.jsonl"
    if not path.exists():
        return []
    keep = set(trace_ids or [])
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if keep and r.get("trace_id") not in keep:
            continue
        row = {k: r.get(k) for k in SPAN_FIELDS}
        row["agent"] = (r.get("metadata") or {}).get("agent")
        out.append(row)
    out.sort(key=lambda r: r["start_time"] or 0)
    return out


def link_calls(calls: list[dict], spans: list[dict]) -> list[dict]:
    """Adds span_id / trace_id / span_link to each call record.

    exact: the span id was recorded with the call (graph runs from this version on).
    matched: older saved runs; the call is matched post hoc to the generation span of the same agent with identical
    input and output token counts (each span used once). unlinked: cache hits (no model call, no span) or no match.
    """
    by_id = {s["span_id"]: s for s in spans}
    llm = [s for s in spans if s["kind"] == "llm"]
    used = {c.get("span_id") for c in calls if c.get("span_id") in by_id}
    out = []
    for c in calls:
        c = dict(c)
        sid = c.get("span_id")
        if sid and sid in by_id:
            c.update(trace_id=by_id[sid]["trace_id"], span_link="exact")
        elif c.get("cache_hit"):
            c.update(span_id=None, trace_id=None, span_link="unlinked", span_note="cache hit: no model call, so no generation span")
        else:
            tu = lambda s: s.get("token_usage") or {}
            cand = [s for s in llm if s["span_id"] not in used and s["name"] == f"{c.get('agent')}.llm" and s.get("status") == "ok"
                    and tu(s).get("input_tokens") == c.get("input_tokens") and tu(s).get("output_tokens") == c.get("output_tokens")]
            if cand:
                used.add(cand[0]["span_id"])
                c.update(span_id=cand[0]["span_id"], trace_id=cand[0]["trace_id"], span_link="matched",
                         span_note="matched after the run by agent name and identical token counts (span id not recorded with the call)")
            else:
                c.update(span_id=None, trace_id=None, span_link="unlinked", span_note="no generation span with matching agent and token counts")
        out.append(c)
    return out


def normalize_evaluation(ev: dict, state: dict, judge_spans: list[dict]) -> dict:
    """Adds the normalized judgement fields used by the inspector next to the stored ones (nothing is invented:
    fields missing from a stored evaluation stay null)."""
    import copy

    from evaluation import stage_judge as SJ

    ev = copy.deepcopy(ev or {})
    calls = state.get("calls") or []
    judge_by_stage = {s["name"].split(":", 1)[1]: s for s in judge_spans if (s.get("name") or "").startswith("judge:")}
    for stage, r in list((ev.get("stages") or {}).items()):
        if r.get("status") in ("queued", "running") and "system_prompt" not in r:
            continue
        rubric = r.get("criteria") if isinstance(r.get("criteria"), list) and r.get("criteria") and "question" in (r["criteria"][0] or {}) else None
        if rubric is not None:
            r["rubric_criteria"] = rubric
        scores = r.get("scores") or {}
        crit_list = rubric or [{"criterion_id": k, "question": None} for k in scores]
        r["criteria"] = [{"name": c["criterion_id"], "question": c.get("question"), "score": (scores.get(c["criterion_id"]) or {}).get("score"),
                          "max": 2, "valid": (scores.get(c["criterion_id"]) or {}).get("valid"),
                          "evidence": (scores.get(c["criterion_id"]) or {}).get("evidence") or [],
                          "evidence_verbatim": (scores.get(c["criterion_id"]) or {}).get("evidence_verbatim") or [],
                          "explanation": (scores.get(c["criterion_id"]) or {}).get("explanation"),
                          "invalid_reason": (scores.get(c["criterion_id"]) or {}).get("invalid_reason")} for c in crit_list] if scores else []
        ids = r.get("evaluated_call_ids")
        if ids is None and r.get("status") not in ("not_evaluated",):
            r["evaluated_call_ids_source"] = "derived_after_evaluation_from_stage_rubric_mapping"
            ids = [i for a in SJ.stage_agents(stage, state) for i in
                   [max([j for j, c in enumerate(calls) if c.get("agent") == a and c.get("status") == "ok"], default=None)] if i is not None]
        r["evaluated_call_ids"] = ids
        r["generation_span_ids"] = [calls[i].get("span_id") for i in ids or [] if i < len(calls)]
        r.setdefault("evaluated_output_sha256", None)
        r.setdefault("judge_system_prompt", r.get("system_prompt"))
        if r.get("user_prompt") is not None:
            r["judge_user_input"], _n = redact(r["user_prompt"])
        else:
            r.setdefault("judge_user_input", None)
        r.setdefault("raw_response", None)
        r.setdefault("errors", [])
        r.setdefault("uncertainty", None)
        r.setdefault("verdict", None)
        if not r.get("judge_span_id"):
            r["judge_span_id"] = (judge_by_stage.get(stage) or {}).get("span_id")
        r.setdefault("judge_model_id", ev.get("judge_model_id"))
    return ev


def link_view(view: dict, run_dir, evaluation_trace_dir=None) -> dict:
    """Sanitized state with linked calls, compact spans and the normalized evaluation."""
    spans = read_spans(run_dir, view.get("trace_ids") or ([view["trace_id"]] if view.get("trace_id") else None))
    st = sanitize_state(view.get("state") or {})
    st["calls"] = link_calls(st["calls"], spans)
    judge_spans = read_spans(evaluation_trace_dir) if evaluation_trace_dir else []
    out = {**view, "state": st, "spans": spans, "judge_spans": judge_spans}
    if "evaluation" in view:
        out["evaluation"] = normalize_evaluation(view["evaluation"], st, judge_spans)
    return out
