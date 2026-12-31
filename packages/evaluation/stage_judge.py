"""Independent per-stage LLM-as-a-judge evaluation of saved workflow artifacts (judge.v2).

Why this module exists
----------------------
The production workflow (``graphs.drafting.e2e``) has no judge. Evaluation runs afterwards, on the saved
state of a finished (or partly finished) run, with a *different* model. The judge reads artifacts and
writes its own record; it never modifies workflow outputs.

For each evaluated stage the record keeps everything needed to audit the judgement:

* judge model identity, prompt version, the actual system prompt and user prompt sent;
* the rubric (criteria and scale), the reference evidence and the candidate output supplied;
* the raw judge response and the parsed structure;
* per-criterion scores with quoted evidence; a score whose evidence is not verbatim in the reference or
  candidate is marked invalid and excluded from aggregates;
* detected errors, uncertainty and the final verdict;
* the critic's before/after texts when a revision ran.

Scores are labelled ``llm_judge_provisional_not_ground_truth`` until calibrated against human review.
Stages that were not run, or whose judge call failed, are recorded as such: no score is filled in.
"""

from __future__ import annotations

import hashlib
import json
import uuid
import time
from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from agents.json_output import ParseError, parse_json_object

PROMPT_VERSION = "stage_judge.v2"
LABEL = "llm_judge_provisional_not_ground_truth"
SCALE = "0 = not met, 1 = partly met, 2 = fully met"
VERDICTS = ("acceptable", "needs_revision", "unacceptable")
MAX_REF = 9000
MAX_CAND = 7000


@dataclass(frozen=True)
class StageRubric:
    rubric_id: str
    stage: str
    title: str
    criteria: tuple[tuple[str, str], ...]


RUBRICS: dict[str, StageRubric] = {r.stage: r for r in (
    StageRubric("element_extraction.v2", "element_extraction", "Element extraction", (
        ("faithful", "Every listed element is described as part of the current invention in the REFERENCE (no invented components)."),
        ("complete", "All physical components of the current invention described in the REFERENCE are listed."),
        ("prior_art_excluded", "Prior-art components and mere advantages are not listed as elements."),
        ("references_correct", "Reference numerals and evidence quotes match the REFERENCE."),
    )),
    StageRubric("technical_features.v2", "technical_features", "Technical feature extraction", (
        ("features_supported", "Each technical feature is stated or directly implied by the REFERENCE."),
        ("relationships_correct", "Relationships between elements are correct (right direction and relation)."),
        ("features_complete", "The essential technical features of the invention are covered."),
    )),
    StageRubric("retrieval_relevance.v2", "retrieval_relevance", "Retrieval relevance", (
        ("relevant", "Top retrieved historical definitions describe the same kind of component as the queried element."),
        ("reusable_knowledge", "Retrieved definitions contain reusable general knowledge rather than only invention-specific details."),
        ("no_misleading_hits", "Hits that denote a different component (same words, different function) are not ranked first."),
    )),
    StageRubric("general_knowledge.v2", "general_knowledge", "General knowledge quality", (
        ("principles_general", "General principles are reusable and free of historical-invention specifics (positions, counts, dimensions, materials)."),
        ("applicability_justified", "Applicability to the current invention is supported by the current evidence."),
        ("specifics_separated", "Historical invention-specific details are identified and kept apart."),
    )),
    StageRubric("definition_quality.v2", "definition_quality", "Definition quality", (
        ("technically_correct", "The definitions are technically correct for the component."),
        ("grounded", "Case-specific content is supported by the current invention; nothing comes only from historical patents."),
        ("alternatives_distinct", "The three alternatives differ meaningfully (general / case / combined)."),
        ("selection_sensible", "The selected definition is a sensible choice for claims."),
    )),
    StageRubric("claims.v2", "claims", "Claims", (
        ("supported", "Every claimed feature is supported by the current invention text (paraphrase is acceptable)."),
        ("no_prior_art_or_historical", "No prior-art component and no historical-patent detail is claimed."),
        ("claim_relationships", "Dependencies are valid: each dependent claim refers to an earlier claim and narrows it consistently."),
        ("form", "Turkish claim form: preamble, 'olup, özelliği;', one sentence per claim, antecedent basis, reference numerals."),
    )),
    StageRubric("specification.v2", "specification", "Specification", (
        ("sections_complete", "All required description sections are present and filled meaningfully."),
        ("consistent_with_claims", "The description supports every claim and uses the same terms and reference numerals."),
        ("grounded", "No technical content beyond the current invention text (prior art only in the background section)."),
    )),
    StageRubric("critic_effectiveness.v2", "critic_effectiveness", "Critic effectiveness", (
        ("issues_valid", "Issues raised by the critic are real problems of the draft (not false alarms)."),
        ("issues_complete", "Serious problems visible in the draft and the automatic checks were raised."),
        ("revision_improved", "If a revision ran, it fixed the raised issues without introducing new ones (N/A -> score 1)."),
    )),
)}

STAGE_ORDER = tuple(RUBRICS)

SYSTEM_PROMPT = """You are an independent evaluator of patent drafting outputs. You did not produce the CANDIDATE.
Evaluate the CANDIDATE against the RUBRIC using only the REFERENCE EVIDENCE and the CANDIDATE.
For every criterion give an integer score on the scale, 1-2 SHORT exact quotes (verbatim substrings of the REFERENCE or the CANDIDATE,
at most 20 words each) as evidence, and a short explanation (at most 40 words) based on that evidence. Accept paraphrases and different terminology when the meaning matches.
List concrete errors you detect (type, description, evidence quote). State your uncertainty (low|medium|high) with a reason.
Do not rewrite or correct the CANDIDATE. Do not include hidden reasoning; give only the JSON.
Return ONLY valid JSON:
{"criteria":[{"criterion_id":str,"score":0|1|2,"evidence":[str],"explanation":str}],
 "errors":[{"type":str,"description":str,"evidence":str}],
 "uncertainty":"low"|"medium"|"high","uncertainty_reason":str,"verdict":"acceptable"|"needs_revision"|"unacceptable","summary":str}"""


def _j(x) -> str:
    return json.dumps(x, ensure_ascii=False, indent=1)


def _source(st: dict) -> str:
    a = st.get("analysis") or {}
    return a.get("invention_text") or (st.get("input_document") or {}).get("text") or ""


def _claims_text(claims: list[dict]) -> str:
    return "\n".join(f"{c.get('no')}. [{c.get('type')}, depends_on={c.get('depends_on')}] {c.get('text')}" for c in claims or [])


def _spec_text(spec: dict) -> str:
    from agents.specification import to_text

    return to_text(spec or {}, None)


def stage_inputs(stage: str, st: dict) -> tuple[str, str] | None:
    """(reference evidence, candidate output) for a stage from saved workflow state; None when the stage did not run."""
    src = _source(st)
    ex = st.get("extraction") or {}
    prior = ex.get("excluded_prior_art") or []
    if stage == "element_extraction" and ex:
        cand = {"elements": ex.get("elements"), "excluded_prior_art": prior}
        return f"CURRENT INVENTION TEXT:\n{(st.get('input_document') or {}).get('text') or src}", _j(cand)
    if stage == "technical_features" and ex:
        return f"CURRENT INVENTION TEXT:\n{src}", _j({"technical_features": ex.get("technical_features"), "relationships": ex.get("relationships")})
    if stage == "retrieval_relevance" and st.get("retrieval"):
        els = {e["id"]: e for e in ex.get("elements") or []}
        ref = _j([{"element_id": k, "name": els.get(k, {}).get("name"), "evidence": els.get(k, {}).get("evidence")} for k in st["retrieval"]["by_element"]])
        cand = _j({k: [{"rank": h["rank"], "id": h["definition_id"], "name": h["element_name"], "text": h["text"]} for h in v[:3]]
                   for k, v in st["retrieval"]["by_element"].items()})
        return f"QUERIED ELEMENTS (current invention):\n{ref}", f"RETRIEVED HISTORICAL DEFINITIONS (top 3, method {st['retrieval'].get('method')}):\n{cand}"
    if stage == "general_knowledge" and st.get("research"):
        hist = _j({k: [{"id": h["definition_id"], "text": h["text"]} for h in v[:3]] for k, v in st["retrieval"]["by_element"].items()})
        return f"CURRENT INVENTION TEXT:\n{src}\n\nHISTORICAL DEFINITIONS:\n{hist}", _j(st["research"])
    if stage == "definition_quality" and st.get("selected_definitions"):
        hist = _j({k: [h["text"] for h in v[:3]] for k, v in st["retrieval"]["by_element"].items()})
        cand = {"alternatives": [{"element_id": d.get("element_id"), "alternatives": d.get("alternatives"), "recommended": d.get("recommended")}
                                 for d in (st.get("definitions") or {}).get("definitions") or []],
                "selected": [{"element_id": s["id"], "term": s.get("term"), "definition_id": s.get("definition_id"), "definition": s.get("definition")}
                             for s in st["selected_definitions"]]}
        return f"CURRENT INVENTION TEXT:\n{src}\n\nHISTORICAL DEFINITIONS (general knowledge only):\n{hist}", _j(cand)
    if stage == "claims" and st.get("claims"):
        defs = "\n".join(f"- {s.get('term')} ({s.get('ref')}): {s.get('definition')}" for s in st.get("selected_definitions") or [])
        return (f"CURRENT INVENTION TEXT:\n{src}\n\nAPPROVED ELEMENTS AND DEFINITIONS:\n{defs}\n\nPRIOR-ART COMPONENTS (must not be claimed): "
                f"{', '.join(prior) or '-'}"), _claims_text(st["claims"])
    if stage == "specification" and st.get("specification"):
        return f"CURRENT INVENTION TEXT:\n{src}\n\nCLAIMS:\n{_claims_text(st.get('claims'))}", _spec_text(st["specification"])
    if stage == "critic_effectiveness" and st.get("critique"):
        rev = st.get("revision") or {}
        checks = [c for c in (st.get("claims_checks") or []) + (st.get("specification_checks") or []) if not c.get("passed", True)]
        draft_claims = rev.get("claims_before") or st.get("claims")
        ref = (f"CURRENT INVENTION TEXT:\n{src}\n\nDRAFT CLAIMS REVIEWED BY THE CRITIC:\n{_claims_text(draft_claims)}\n\n"
               f"FAILED AUTOMATIC CHECKS:\n{_j(checks)}")
        cand = {"critique": st["critique"]}
        if rev:
            cand["revised_claims"] = _claims_text(st.get("claims"))
        return ref, _j(cand)
    return None


def build_user(rubric: StageRubric, reference: str, candidate: str) -> str:
    crit = "\n".join(f"- criterion_id={cid} | {q} | scale: {SCALE}" for cid, q in rubric.criteria)
    return (f"RUBRIC {rubric.rubric_id} ({rubric.title}):\n{crit}\n\nREFERENCE EVIDENCE:\n{reference[:MAX_REF]}\n\n"
            f"CANDIDATE OUTPUT TO EVALUATE:\n{candidate[:MAX_CAND]}")


def _norm(t: str) -> str:
    return " ".join((t or "").split()).casefold()


def validate(parsed: dict, rubric: StageRubric, reference: str, candidate: str) -> dict:
    hay = _norm(reference[:MAX_REF] + "\n" + candidate[:MAX_CAND])
    expected = [cid for cid, _ in rubric.criteria]
    scores = {}
    for item in parsed.get("criteria") or []:
        if not isinstance(item, dict) or item.get("criterion_id") not in expected:
            continue
        ev = [str(e) for e in item.get("evidence") or [] if str(e).strip()]
        ev_ok = [e for e in ev if _norm(e) in hay]
        score = item.get("score")
        valid = isinstance(score, int) and 0 <= score <= 2 and bool(ev) and len(ev_ok) == len(ev)
        scores[item["criterion_id"]] = {"score": score, "valid": valid, "evidence": ev[:4], "evidence_verbatim": [e in ev_ok for e in ev[:4]],
                                        "explanation": str(item.get("explanation") or "")[:600],
                                        "invalid_reason": None if valid else ("no_evidence" if not ev else "evidence_not_verbatim" if len(ev_ok) < len(ev) else "bad_score")}
    for cid in expected:
        scores.setdefault(cid, {"score": None, "valid": False, "evidence": [], "evidence_verbatim": [], "explanation": "", "invalid_reason": "missing"})
    valid = [s["score"] for s in scores.values() if s["valid"]]
    errors = [{"type": str(e.get("type") or ""), "description": str(e.get("description") or "")[:400], "evidence": e.get("evidence"),
               "evidence_verbatim": bool(e.get("evidence")) and _norm(str(e.get("evidence"))) in hay}
              for e in parsed.get("errors") or [] if isinstance(e, dict)]
    verdict = parsed.get("verdict") if parsed.get("verdict") in VERDICTS else None
    unc = parsed.get("uncertainty") if parsed.get("uncertainty") in ("low", "medium", "high") else None
    return {"scores": scores, "mean_valid_score": round(sum(valid) / len(valid), 3) if valid else None,
            "normalized_score": round(sum(valid) / (2 * len(valid)), 3) if valid else None,
            "valid_criteria": len(valid), "total_criteria": len(expected), "errors": errors, "verdict": verdict, "uncertainty": unc,
            "uncertainty_reason": str(parsed.get("uncertainty_reason") or "")[:400], "summary": str(parsed.get("summary") or "")[:600]}


# Agents whose recorded call produced the output a stage rubric evaluates (the generation span(s) of that output).
def stage_agents(stage: str, st: dict) -> list[str]:
    rev = st.get("revision") or {}
    claims_revised = bool(rev.get("claim_issues"))
    spec_revised = any(c.get("agent") == "specification_revision" for c in st.get("calls") or [])
    return {"element_extraction": ["element_extraction"], "technical_features": ["element_extraction"], "retrieval_relevance": [],
            "general_knowledge": ["knowledge_research"], "definition_quality": ["definition_alternatives"],
            "claims": ["claims_revision" if claims_revised else "claims_generation"],
            "specification": ["specification_revision" if spec_revised else "specification_generation"],
            "critic_effectiveness": ["critic"] + (["claims_revision"] if claims_revised else [])}.get(stage, [])


def evaluated_calls(stage: str, st: dict) -> list[int]:
    """Indexes in state.calls of the last successful call of each producing agent."""
    calls = st.get("calls") or []
    out = []
    for agent in stage_agents(stage, st):
        idx = [i for i, c in enumerate(calls) if c.get("agent") == agent and c.get("status") == "ok"]
        if idx:
            out.append(idx[-1])
    return out


def evaluate_stage(llm: BaseChatModel, judge_model_id: str, stage: str, state: dict, *, data_classification: str,
                   invoke: Callable | None = None, callbacks: list | None = None) -> dict:
    rubric = RUBRICS[stage]
    base = {"stage": stage, "rubric_id": rubric.rubric_id, "rubric_title": rubric.title, "criteria": [{"criterion_id": c, "question": q} for c, q in rubric.criteria],
            "scale": SCALE, "judge_model_id": judge_model_id, "prompt_version": PROMPT_VERSION, "label": LABEL}
    inputs = stage_inputs(stage, state)
    if inputs is None:
        return {**base, "status": "not_evaluated", "reason": "stage output not present in this run"}
    reference, candidate = inputs
    user = build_user(rubric, reference, candidate)
    judge_span_id = str(uuid.uuid4()) if callbacks else None
    rec = {**base, "system_prompt": SYSTEM_PROMPT, "user_prompt": user, "reference_evidence": reference[:MAX_REF], "candidate_output": candidate[:MAX_CAND],
           "evaluated_output_sha256": hashlib.sha256(candidate[:MAX_CAND].encode("utf-8")).hexdigest(),
           "evaluated_call_ids": evaluated_calls(stage, state), "judge_span_id": judge_span_id}
    if stage == "critic_effectiveness" and state.get("revision"):
        rec["before_after"] = {"claims_before": _claims_text(state["revision"].get("claims_before")), "claims_after": _claims_text(state.get("claims")),
                               "issues": state["revision"].get("claim_issues", []) + state["revision"].get("spec_issues", [])}
    t = time.perf_counter()
    try:
        msg = (invoke or llm.invoke)([SystemMessage(SYSTEM_PROMPT), HumanMessage(user)],
                                     config={"metadata": {"agent": "stage_judge", "prompt_version": PROMPT_VERSION, "rubric": rubric.rubric_id},
                                             "run_name": f"judge:{stage}", **({"callbacks": callbacks, "run_id": judge_span_id} if callbacks else {})},
                                     data_classification=data_classification)
    except Exception as exc:  # recorded; never retried with another model
        return {**rec, "status": "judge_call_failed", "error": f"{type(exc).__name__}: {exc}"[:600], "latency_s": round(time.perf_counter() - t, 3)}
    raw = msg.content if isinstance(msg.content, str) else str(msg.content)
    rm, usage = msg.response_metadata or {}, msg.usage_metadata or {}
    rec.update(raw_response=raw, latency_s=round(time.perf_counter() - t, 3), served_model=rm.get("model_name"), finish_reason=rm.get("finish_reason"),
               input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"))
    try:
        parsed = parse_json_object(raw, ("criteria",))
    except ParseError as exc:
        return {**rec, "status": "judge_parse_error", "error": str(exc)[:400]}
    return {**rec, "status": "evaluated", "parsed": parsed, **validate(parsed, rubric, reference, candidate)}
