"""End-to-end drafting workflow (production path) as a LangGraph ``StateGraph``:

invention_analysis -> element_extraction -> contextual_rag -> element_naming -> element_approval (names)
-> definition_alternatives -> definition_selection -> definition_grounding_gate -> claims_generation -> claims_grounding_gate
-> specification_generation -> critic -> [revision] -> finalize

Why this module exists
----------------------
This is the token-lean production workflow, kept apart from evaluation: it has no judge and writes no
scores. Its outputs (and local traces) can be evaluated afterwards from saved files.

* Extraction is separated from definitions. Three definitions are generated only for approved elements.
* Each agent receives only the context it needs and answers in compact JSON. Every step has its own
  output budget (``DEFAULT_BUDGETS``); a truncated answer (``finish_reason == "length"`` or
  unparseable JSON) is retried once with a doubled budget and the retry is recorded.
* Reasoning effort is set to ``low`` when the provider supports it.
* Model outputs are cached on disk (``models.cache``); retrieval embeddings are cached by
  ``rag.retrieval.dense.load_or_build_embeddings`` and query vectors in ``DenseQueryCache``.
* Critic-driven revision runs at most once.
* Human checkpoints use LangGraph ``interrupt`` (element approval and definition selection); the
  ``auto`` / ``ai_recommendation`` policies are labelled as not human-reviewed.
"""

from __future__ import annotations

import json
import operator
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from agents import claims as CL
from agents import critic as CR
from agents import definition_alternatives as DA
from agents import element_extraction as EX
from agents import element_naming as NM
from agents import specification as SP
from agents.json_output import ParseError, parse_json_object
from evaluation.tracing.guard import ensure_no_hosted_tracing
from graphs.drafting import e2e_checks as C
from graphs.drafting import grounding as G
from graphs.drafting.sources import ALLOWED_INPUT_ROLES, CaseSource
from models.cache import ResponseCache
from rag.retrieval.langchain_retriever import CaseBoundRetriever, KnowledgeBaseIndex

# Output budgets include provider reasoning tokens. Set from the first live run (Nemotron 3 Ultra, effort=low, synthetic:P9101:
# extraction 2,653 / definitions 5,418 for 4 elements / claims 2,433 / specification 1,845 / critic 3,740 output tokens) plus margin,
# so a normal call does not need the doubled-budget retry.
DEFAULT_BUDGETS = {"element_naming": 2500, "element_extraction": 4000, "definition_alternatives": 2500, "definition_per_element": 1100,
                   "claims_generation": 4000, "specification_generation": 5000, "critic": 5500}
MAX_BUDGET = 16000
ELEMENT_POLICIES = ("interrupt", "auto", "oracle")
SELECTION_POLICIES = ("interrupt", "ai_recommendation")
AI_LABEL = "ai_recommendation:not_expert_reviewed"
AUTO_LABEL = "auto_policy:not_human_reviewed"
GATE_LABEL = "grounding_gate_policy:not_human_reviewed"


class AgentFailed(RuntimeError):
    pass


@dataclass
class E2EConfig:
    model_id: str
    reasoning_effort: str | None = "low"  # default for every agent (provider must support reasoning)
    # Per-agent override. Extraction and definitions are close to copying/structuring; a reasoning-off extraction probe on
    # synthetic:P9101 gave the same elements with 683 instead of 2,653 output tokens (data/demo/reasoning_probe_20261231).
    reasoning_by_agent: dict = field(default_factory=lambda: {"element_extraction": "off", "element_naming": "off", "definition_alternatives": "off"})
    budgets: dict = field(default_factory=lambda: dict(DEFAULT_BUDGETS))
    element_policy: str = "auto"
    selection_policy: str = "ai_recommendation"
    retrieval_method: str = "R5_context_fusion"
    retrieval_k: int = 5
    definition_context_k: int = 3  # retrieved definitions passed to the definition agent per element
    max_revisions: int = 1
    max_input_chars: int = 12000

    def __post_init__(self):
        if self.element_policy not in ELEMENT_POLICIES or self.selection_policy not in SELECTION_POLICIES:
            raise ValueError("unknown review policy")
        if self.max_revisions > 1:
            raise ValueError("critic revision is limited to one iteration")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class E2EDeps:
    llm: BaseChatModel
    kb_index: KnowledgeBaseIndex
    case_source: CaseSource
    cache: ResponseCache | None = None
    oracle: dict = field(default_factory=dict)  # case_id -> [approved element names] (synthetic gold, tests/ablations only)


class E2EState(TypedDict, total=False):
    case_id: str
    data_classification: str
    family_key: str | None
    leakage_policy: dict
    held_out_texts: list[str]
    title: str | None
    input_document: dict
    analysis: dict  # deterministic invention analysis: sections, prior art, advantages
    extraction: dict
    extraction_issues: list[str]
    retrieval: dict  # element id -> retrieved historical definitions (general knowledge candidates)
    naming: dict  # name suggestions per extracted element + separate additional-element suggestions (never auto-approved)
    naming_issues: list[str]
    element_review: dict
    approved_elements: list[dict]
    definitions: dict
    definition_issues: list[str]
    definition_selection: dict
    selected_definitions: list[dict]
    claims: list[dict]
    claims_checks: list[dict]
    specification: dict
    specification_checks: list[dict]
    critique: dict
    revision: dict
    definition_grounding: dict
    claims_grounding: dict
    final: dict
    calls: Annotated[list[dict], operator.add]
    errors: Annotated[list[dict], operator.add]


# ------------------------------------------------------------------ model calls
def _model_params(llm: BaseChatModel) -> dict:
    return {k: getattr(llm, k, None) for k in ("model_id", "temperature", "seed", "json_mode", "reasoning_effort")}


def call_agent(llm: BaseChatModel, *, agent: str, prompt_version: str, system: str, user: str, budget: int, required: tuple,
               classification: str, cache: ResponseCache | None, config: dict | None, reasoning: str | None = None) -> tuple[dict, dict]:
    """One agent call with cache, truncation check and a single doubled-budget retry. Returns (parsed, call record)."""
    if reasoning is not None and hasattr(llm, "reasoning_effort") and reasoning != llm.reasoning_effort:
        llm = llm.model_copy(update={"reasoning_effort": reasoning})
    params = _model_params(llm)
    # The exact prompts sent are kept with the call (shown in the inspector); the key is never part of them.
    record: dict[str, Any] = {"agent": agent, "prompt_version": prompt_version, "model_id": params["model_id"],
                              "reasoning_effort": params["reasoning_effort"], "attempts": [], "system_prompt": system, "user_input": user,
                              "generation_settings": {k: v for k, v in params.items() if k != "model_id"}}
    for attempt, cur_budget in enumerate((budget, min(budget * 2, MAX_BUDGET)), start=1):
        # max_tokens is not part of the key: only complete (non-truncated) outputs are cached, and those are valid at any budget.
        key = ResponseCache.key(params=params, prompt_version=prompt_version, system=system, user=user)
        cached = cache.get(key) if cache else None
        if cached is not None:
            raw, meta, latency = cached["raw"], cached["meta"], 0.0
        else:
            model = llm.model_copy(update={"max_tokens": cur_budget}) if hasattr(llm, "max_tokens") else llm
            start = time.perf_counter()
            message = model.invoke([SystemMessage(system), HumanMessage(user)],
                                   config={"metadata": {"agent": agent, "prompt_version": prompt_version, "attempt": attempt},
                                           "run_name": f"{agent}.llm", "callbacks": (config or {}).get("callbacks")},
                                   data_classification=classification)
            latency = round(time.perf_counter() - start, 3)
            raw = message.content if isinstance(message.content, str) else str(message.content)
            rm, usage = message.response_metadata or {}, message.usage_metadata or {}
            meta = {"model_name": rm.get("model_name"), "provider": rm.get("provider"), "finish_reason": rm.get("finish_reason"),
                    "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
                    "reasoning_tokens": rm.get("reasoning_tokens"), "cost_usd": rm.get("cost_usd"), "provider_latency_s": rm.get("latency_s")}
        att = {"attempt": attempt, "max_tokens": cur_budget, "cache_hit": cached is not None, "latency_s": latency, **meta}
        truncated = meta.get("finish_reason") == "length"
        try:
            parsed = parse_json_object(raw, required)
            att["status"] = "truncated_but_parsed" if truncated else "ok"
        except ParseError as exc:
            parsed, att["status"], att["error"] = None, "truncated" if truncated else "parse_error", str(exc)
        record["attempts"].append(att)
        if parsed is not None and (not truncated or attempt == 2):
            if cache and cached is None:
                cache.put(key, {"raw": raw, "meta": meta, "agent": agent, "prompt_version": prompt_version})
            record.update(status="ok", raw_output=raw, budget_retry=attempt > 1, **{k: att.get(k) for k in
                          ("max_tokens", "cache_hit", "finish_reason", "input_tokens", "output_tokens", "reasoning_tokens", "cost_usd")})
            record["latency_s"] = round(sum(a["latency_s"] for a in record["attempts"]), 3)
            return parsed, record
    record.update(status="failed", raw_output=raw)
    raise AgentFailed(json.dumps({"agent": agent, "attempts": record["attempts"]}, ensure_ascii=False)[:800])


def retrieval_query(element: dict, elements: list[dict]) -> str:
    """Term + its evidence, with reference numerals and the names of *other* elements removed (they pull in unrelated definitions)."""
    evidence = element.get("evidence") or ""
    for other in elements:
        if other.get("id") != element.get("id"):
            for name in {other.get("name") or "", other.get("term") or ""}:
                if name:
                    evidence = re.sub(re.escape(name) + r"\w*", " ", evidence, flags=re.IGNORECASE)
    evidence = re.sub(r"\(\d+[a-zA-Z]?\)", " ", evidence)
    return " ".join(f"{element.get('term') or element['name']} {evidence}".split())


# ------------------------------------------------------------------ nodes
def make_nodes(cfg: E2EConfig, deps: E2EDeps) -> dict[str, Callable]:
    def run(state: dict, config: dict | None, agent: str, version: str, system: str, user: str, budget: int, required: tuple):
        reasoning = cfg.reasoning_by_agent.get(agent.replace("_revision", "_generation"), cfg.reasoning_effort) if cfg.reasoning_effort else None
        return call_agent(deps.llm, agent=agent, prompt_version=version, system=system, user=user, budget=budget, required=required,
                          classification=state["data_classification"], cache=deps.cache, config=config, reasoning=reasoning)

    def invention_analysis(state: dict, config: RunnableConfig = None) -> dict:
        case = deps.case_source.load(state["case_id"])
        docs = [d for d in case.documents if d.get("role") in ALLOWED_INPUT_ROLES]
        if not docs:
            raise AgentFailed("no invention disclosure form or research report among the inputs")
        doc = max(docs, key=lambda d: len(d.get("text", "")))
        text = doc["text"][: cfg.max_input_chars]
        return {"data_classification": case.data_classification.value, "family_key": case.family_key, "title": case.invention_title,
                "leakage_policy": dict(case.leakage), "held_out_texts": sorted(case.held_out_texts),
                "input_document": {"document_id": doc.get("document_id"), "role": doc["role"], "text": text,
                                   "truncated": len(doc["text"]) > cfg.max_input_chars,
                                   "rejected_roles": sorted({d.get("role") for d in case.documents if d.get("role") not in ALLOWED_INPUT_ROLES})},
                "analysis": {"sections": [h for h, _ in C.sections(text)], "prior_art_text": C.prior_art_text(text),
                             "invention_text": C.invention_text(text),
                             "advantages_text": C.advantages_text(text), "chars": len(text)}}

    def element_extraction(state: dict, config: RunnableConfig = None) -> dict:
        text = state["input_document"]["text"]
        parsed, call = run(state, config, "element_extraction", EX.PROMPT_VERSION, EX.SYSTEM_PROMPT, EX.build_user(text, state.get("title")),
                           cfg.budgets["element_extraction"], EX.REQUIRED_KEYS)
        return {"extraction": parsed, "extraction_issues": EX.structural_issues(parsed, text), "calls": [call]}

    def contextual_rag(state: dict, config: RunnableConfig = None) -> dict:
        lp = state.get("leakage_policy") or {}
        out = {}
        elements = state["extraction"].get("elements") or []
        for e in elements:
            retriever = CaseBoundRetriever(index=deps.kb_index, method=cfg.retrieval_method, k=cfg.retrieval_k, family_key=state.get("family_key"),
                                           held_out_texts=frozenset(state.get("held_out_texts") or []), element_name=e.get("term") or e["name"],
                                           excluded_families=frozenset(lp.get("held_out_families") or []),
                                           excluded_definition_ids=frozenset(lp.get("near_duplicate_ids") or []))
            query = retrieval_query(e, elements)
            docs = retriever.invoke(query, config={"callbacks": (config or {}).get("callbacks"), "run_name": "contextual_rag.retriever",
                                                   "metadata": {"element_id": e["id"]}})
            out[e["id"]] = [{"definition_id": d.metadata["definition_id"], "element_name": d.metadata["element_name"], "text": d.page_content,
                             "score": d.metadata["score"], "rank": d.metadata["rank"], "family_key": d.metadata["family_key"],
                             "specificity_markers": d.metadata["specificity_markers"]} for d in docs]
        return {"retrieval": {"method": cfg.retrieval_method, "k": cfg.retrieval_k, "family_excluded": state.get("family_key"), "by_element": out}}

    def element_naming(state: dict, config: RunnableConfig = None) -> dict:
        elements = state["extraction"].get("elements") or []
        retrieved = state["retrieval"]["by_element"]
        prior = state["extraction"].get("excluded_prior_art") or []
        parsed, call = run(state, config, "element_naming", NM.PROMPT_VERSION, NM.SYSTEM_PROMPT,
                           NM.build_user(state.get("title"), elements, retrieved, prior_art=prior), cfg.budgets["element_naming"], NM.REQUIRED_KEYS)
        naming, issues = NM.normalize(parsed, elements, retrieved, state["input_document"]["text"], prior_art=prior)
        return {"naming": naming, "naming_issues": issues, "calls": [call]}

    def _ai_name(e: dict, naming: dict) -> tuple[str, str]:
        """AI name selection: keep the source terminology when it is among the suggestions, else the first suggestion."""
        alts = ((naming.get("names") or {}).get(e["id"]) or {}).get("alternatives") or []
        for a in alts:
            if C.tr_lower(a["name"]) in (C.tr_lower(e["name"]), C.tr_lower(e.get("term") or "")):
                return a["name"], f"suggestion:{a['basis']}"
        if alts:
            return alts[0]["name"], f"suggestion:{alts[0]['basis']}"
        return e.get("term") or e["name"], "extraction_term"

    def element_approval(state: dict, config: RunnableConfig = None) -> dict:
        elements = state["extraction"].get("elements") or []
        text = state["input_document"]["text"]
        prior = {C.tr_lower(p) for p in state["extraction"].get("excluded_prior_art") or []}
        naming = state.get("naming") or {}
        if cfg.element_policy == "interrupt":
            view = [{**e, "name_suggestions": ((naming.get("names") or {}).get(e["id"]) or {}).get("alternatives") or [],
                     "historical_terms": [{"term": h["element_name"], "definition_id": h["definition_id"]}
                                          for h in state["retrieval"]["by_element"].get(e["id"], [])[:3]]} for e in elements]
            decision = interrupt({"stage": "element_approval", "elements": view, "issues": state.get("extraction_issues", []),
                                  "additional_suggestions": naming.get("additional_suggestions") or [],
                                  "note": "additional suggestions are informational and cannot be approved here",
                                  "expected": {"approved": ["E1"], "names": {"E1": "approved name"}}})
            approved_ids, reviewer = list(decision.get("approved") or []), decision.get("reviewer", "human")
            terms = dict(decision.get("names") or decision.get("terms") or {})
        elif cfg.element_policy == "oracle":
            gold = [C.tr_lower(n) for n in deps.oracle.get(state["case_id"], [])]
            approved_ids = [e["id"] for e in elements if C.tr_lower(e["name"]) in gold]
            terms, reviewer = {}, "oracle:synthetic_gold"
        else:  # auto: physical elements whose name and evidence are verbatim and which are not prior art
            approved_ids = [e["id"] for e in elements if e.get("kind") == "physical" and C.tr_lower(e["name"]) in C.tr_lower(text)
                            and (not e.get("evidence") or e["evidence"] in text) and C.tr_lower(e["name"]) not in prior]
            terms, reviewer = {}, AUTO_LABEL
        approved, name_choices = [], {}
        valid_ids = {e["id"] for e in elements}  # additional suggestions have no element id and can never be approved here
        for e in elements:
            if e["id"] not in approved_ids or e["id"] not in valid_ids:
                continue
            if terms.get(e["id"]):
                name = terms[e["id"]].strip()
                alts = {C.tr_lower(a["name"]): a for a in ((naming.get("names") or {}).get(e["id"]) or {}).get("alternatives") or []}
                src = ("source_name" if C.tr_lower(name) == C.tr_lower(e["name"]) else
                       f"suggestion:{alts[C.tr_lower(name)]['basis']}" if C.tr_lower(name) in alts else "reviewer_custom")
            elif naming and cfg.element_policy == "auto":
                name, src = _ai_name(e, naming)
            else:
                name, src = e.get("term") or e["name"], "extraction_term"
            name_choices[e["id"]] = {"approved_name": name, "name_source": src}
            approved.append({**e, "term": name, "original_name": e["name"], "name_source": src,
                             "retrieval_provenance": [h["definition_id"] for h in state["retrieval"]["by_element"].get(e["id"], [])]})
        rejected = [e["id"] for e in elements if e["id"] not in approved_ids]
        return {"approved_elements": approved, "element_review": {"policy": cfg.element_policy, "reviewer": reviewer,
                                                                 "approved": [a["id"] for a in approved], "rejected": rejected,
                                                                 "names": name_choices}}

    def definition_alternatives(state: dict, config: RunnableConfig = None) -> dict:
        approved = state["approved_elements"]
        retrieved = {eid: hits[: cfg.definition_context_k] for eid, hits in state["retrieval"]["by_element"].items()}
        budget = cfg.budgets["definition_alternatives"] + cfg.budgets["definition_per_element"] * len(approved)
        user = DA.build_user(state.get("title"), approved, retrieved, cfg.definition_context_k)
        parsed, call = run(state, config, "definition_alternatives", DA.PROMPT_VERSION, DA.SYSTEM_PROMPT, user, budget, DA.REQUIRED_KEYS)
        issues = DA.structural_issues(parsed, [e["id"] for e in approved], retrieved, state["input_document"]["text"])
        return {"definitions": parsed, "definition_issues": issues, "calls": [call]}

    def definition_selection(state: dict, config: RunnableConfig = None) -> dict:
        by_id = {d.get("element_id"): d for d in state["definitions"].get("definitions") or []}
        if cfg.selection_policy == "interrupt":
            decision = interrupt({"stage": "definition_selection", "definitions": list(by_id.values()),
                                  "expected": {"choices": {"E1": "D2"}, "edits": {"E1": "edited definition text"}}})
            choices, edits, reviewer = dict(decision.get("choices") or {}), dict(decision.get("edits") or {}), decision.get("reviewer", "human")
        else:
            choices, edits, reviewer = {}, {}, AI_LABEL
        selected = []
        for e in state["approved_elements"]:
            d = by_id.get(e["id"])
            if d is None:
                continue
            choice = choices.get(e["id"]) or d.get("recommended") or "D1"
            alt = next((a for a in d.get("alternatives") or [] if a.get("id") == choice), None) or (d.get("alternatives") or [{}])[0]
            selected.append({"id": e["id"], "kind": e.get("kind"), "name": e["name"], "term": e["term"], "ref": e.get("ref"),
                             "evidence": e.get("evidence"), "definition_id": alt.get("id"), "style": alt.get("style"),
                             "definition": edits.get(e["id"]) or alt.get("text", ""), "edited": e["id"] in edits})
        return {"selected_definitions": selected, "definition_selection": {"policy": cfg.selection_policy, "reviewer": reviewer,
                                                                         "choices": {s["id"]: s["definition_id"] for s in selected}}}

    def _claims_user(state):
        approved_ids = {e["id"] for e in state["selected_definitions"]}
        ex = state["extraction"]
        rels = [r for r in ex.get("relationships") or [] if r.get("source") in approved_ids and r.get("target") in approved_ids]
        feats = [f for f in ex.get("technical_features") or [] if set(f.get("elements") or []) & approved_ids]
        return CL.build_user(state.get("title"), state["selected_definitions"], rels, feats, ex.get("excluded_prior_art") or [],
                             source_text=state["analysis"]["invention_text"]), rels

    def claims_generation(state: dict, config: RunnableConfig = None) -> dict:
        user, _ = _claims_user(state)
        parsed, call = run(state, config, "claims_generation", CL.PROMPT_VERSION, CL.SYSTEM_PROMPT, user,
                           cfg.budgets["claims_generation"], CL.REQUIRED_KEYS)
        claims = parsed["claims"]
        return {"claims": claims, "claims_checks": C.check_claims(claims, state["selected_definitions"], state["extraction"].get("excluded_prior_art") or []),
                "calls": [call]}

    def _spec_user(state, claims):
        _, rels = _claims_user(state)
        a = state["analysis"]
        return SP.build_user(state.get("title"), a["prior_art_text"], a["advantages_text"], state["selected_definitions"], rels, claims,
                             source_text=a["invention_text"])

    def specification_generation(state: dict, config: RunnableConfig = None) -> dict:
        parsed, call = run(state, config, "specification_generation", SP.PROMPT_VERSION, SP.SYSTEM_PROMPT, _spec_user(state, state["claims"]),
                           cfg.budgets["specification_generation"], SP.REQUIRED_KEYS)
        return {"specification": parsed, "specification_checks": C.check_specification(parsed, state["claims"], state["selected_definitions"],
                                                                                        state["extraction"].get("excluded_prior_art") or []),
                "calls": [call]}

    def _vocab(state):
        accepted = (state.get("definition_grounding") or {}).get("accepted_texts") or []
        support = G.support_vocabulary(state["analysis"]["invention_text"], state.get("title"), state["approved_elements"], accepted)
        return support, G.historical_vocabulary(state["retrieval"])

    def definition_grounding_gate(state: dict, config: RunnableConfig = None) -> dict:
        support, hist = _vocab({**state, "definition_grounding": {}})
        rows = G.check_definitions(state["selected_definitions"], state["definitions"], support, hist)
        failed = [r for r in rows if not r["passed"]]
        alts = {d.get("element_id"): {a.get("id"): a for a in d.get("alternatives") or []} for d in state["definitions"].get("definitions") or []}
        actions, accepted, reviewer = {}, [], None
        if failed and cfg.selection_policy == "interrupt":
            decision = interrupt({"stage": "definition_grounding", "findings": failed,
                                  "expected": {"resolutions": {"E1": {"action": "choose|edit|accept", "definition_id": "D2", "text": "...",
                                                                      "justification": "required for accept"}}}})
            reviewer = decision.get("reviewer", "human")
            for r in failed:
                res = (decision.get("resolutions") or {}).get(r["element_id"]) or {"action": "unresolved"}
                if res.get("action") == "accept" and not (res.get("justification") or "").strip():
                    res = {**res, "action": "unresolved", "note": "accept requires a justification"}
                actions[r["element_id"]] = res
        elif failed:
            reviewer = GATE_LABEL
            for r in failed:
                best = G.most_grounded(r)
                actions[r["element_id"]] = {"action": "auto_substitution", "definition_id": best} if best else {"action": "unresolved"}
        selected = []
        for sdef in state["selected_definitions"]:
            act = actions.get(sdef["id"])
            if act and act["action"] in ("choose", "auto_substitution") and act.get("definition_id") in alts.get(sdef["id"], {}):
                alt = alts[sdef["id"]][act["definition_id"]]
                sdef = {**sdef, "definition_id": alt["id"], "style": alt.get("style"), "definition": alt.get("text", ""), "edited": False}
            elif act and act["action"] == "edit" and (act.get("text") or "").strip():
                sdef = {**sdef, "definition": act["text"].strip(), "edited": True}
            elif act and act["action"] == "accept":
                accepted.append(sdef["definition"])
            selected.append(sdef)
        after = G.check_definitions(selected, state["definitions"], support, hist)
        unresolved = [r["element_id"] for r in after if not r["passed"] and (actions.get(r["element_id"]) or {}).get("action") != "accept"]
        return {"selected_definitions": selected,
                "definition_grounding": {"before": rows, "after": after, "actions": actions, "reviewer": reviewer, "accepted_texts": accepted,
                                         "unresolved": unresolved, "passed": not unresolved}}

    def claims_grounding_gate(state: dict, config: RunnableConfig = None) -> dict:
        support, hist = _vocab(state)
        rows = G.check_claims(state["claims"], support, hist)
        return {"claims_grounding": {"rows": rows, "passed": all(r["passed"] for r in rows), "stage": "after_claims_generation"}}

    def _gate_check(state) -> list[dict]:
        cg = state.get("claims_grounding") or {}
        return [{"name": "source_grounding_claims", "passed": cg.get("passed", True), "details": [r for r in cg.get("rows", []) if not r["passed"]]}]

    def critic(state: dict, config: RunnableConfig = None) -> dict:
        user = CR.build_user(state["selected_definitions"], state["extraction"].get("excluded_prior_art") or [], state["claims"],
                             SP.to_text(state["specification"], state.get("title")),
                             state["claims_checks"] + state["specification_checks"] + _gate_check(state),
                             source_text=state["analysis"]["invention_text"])
        parsed, call = run(state, config, "critic", CR.PROMPT_VERSION, CR.SYSTEM_PROMPT, user, cfg.budgets["critic"], CR.REQUIRED_KEYS)
        return {"critique": parsed, "calls": [call]}

    def revision(state: dict, config: RunnableConfig = None) -> dict:
        crit = state["critique"]
        claim_issues, spec_issues = CR.issues_for(crit, "claim"), CR.issues_for(crit, "spec")
        claim_issues += G.as_issues((state.get("claims_grounding") or {}).get("rows") or [])
        claims, spec, calls = state["claims"], state["specification"], []
        if claim_issues:
            base, _ = _claims_user(state)
            parsed, call = run(state, config, "claims_revision", CL.PROMPT_VERSION + "+rev1", CL.SYSTEM_PROMPT + CL.REVISION_SUFFIX,
                               CL.build_revision_user(base, claims, claim_issues), cfg.budgets["claims_generation"], CL.REQUIRED_KEYS)
            claims, calls = parsed["claims"], calls + [call]
        if spec_issues or claim_issues:  # revised claims need a consistent description
            issues = spec_issues + ([{"severity": "medium", "category": "consistency", "target": "spec:detayli_aciklama",
                                      "problem": "Claims were revised.", "suggestion": "Align the description with the CLAIMS."}] if claim_issues else [])
            parsed, call = run(state, config, "specification_revision", SP.PROMPT_VERSION + "+rev1", SP.SYSTEM_PROMPT + SP.REVISION_SUFFIX,
                               SP.build_revision_user(_spec_user(state, claims), spec, issues), cfg.budgets["specification_generation"], SP.REQUIRED_KEYS)
            spec, calls = parsed, calls + [call]
        support, hist = _vocab(state)
        rows = G.check_claims(claims, support, hist)
        return {"claims_grounding": {"rows": rows, "passed": all(r["passed"] for r in rows), "stage": "after_revision",
                                     "before_revision": state.get("claims_grounding")},
                "revision": {"iteration": 1, "claim_issues": claim_issues, "spec_issues": spec_issues,
                             "claims_before": state["claims"], "specification_before": state["specification"]},
                "claims": claims, "specification": spec, "calls": calls,
                "claims_checks": C.check_claims(claims, state["selected_definitions"], state["extraction"].get("excluded_prior_art") or []),
                "specification_checks": C.check_specification(spec, claims, state["selected_definitions"],
                                                              state["extraction"].get("excluded_prior_art") or [])}

    def finalize(state: dict, config: RunnableConfig = None) -> dict:
        checks = state["claims_checks"] + state["specification_checks"]
        claims_text = "İSTEMLER\n" + "\n".join(f"{c['no']}. {c['text']}" for c in state["claims"])
        gates_ok = (state.get("claims_grounding") or {}).get("passed", True) and (state.get("definition_grounding") or {}).get("passed", True)
        return {"final": {"revised": bool(state.get("revision")), "checks": C.summary(checks),
                          "grounding_passed": gates_ok, "status": "draft_for_review" if gates_ok else "needs_review",
                          "document_text": SP.to_text(state["specification"], state.get("title")) + "\n\n" + claims_text}}

    return {"invention_analysis": invention_analysis, "element_extraction": element_extraction, "contextual_rag": contextual_rag,
            "element_naming": element_naming, "element_approval": element_approval, "definition_alternatives": definition_alternatives,
            "definition_selection": definition_selection, "definition_grounding_gate": definition_grounding_gate,
            "claims_generation": claims_generation, "claims_grounding_gate": claims_grounding_gate,
            "specification_generation": specification_generation, "critic": critic, "revision": revision, "finalize": finalize}


NODE_ORDER = ("invention_analysis", "element_extraction", "contextual_rag", "element_naming", "element_approval", "definition_alternatives",
              "definition_selection", "definition_grounding_gate", "claims_generation", "claims_grounding_gate",
              "specification_generation", "critic")


def build_e2e_graph(cfg: E2EConfig, deps: E2EDeps, *, checkpointer=None):
    ensure_no_hosted_tracing()
    nodes = make_nodes(cfg, deps)
    g = StateGraph(E2EState)
    for name, fn in nodes.items():
        g.add_node(name, fn)
    g.add_edge(START, NODE_ORDER[0])
    for a, b in zip(NODE_ORDER[:4], NODE_ORDER[1:5]):
        g.add_edge(a, b)
    g.add_conditional_edges("element_approval", lambda s: "definition_alternatives" if s.get("approved_elements") else "finalize_empty",
                            {"definition_alternatives": "definition_alternatives", "finalize_empty": END})
    for a, b in zip(NODE_ORDER[5:-1], NODE_ORDER[6:]):
        g.add_edge(a, b)
    def _after_critic(s):
        gate_failed = not (s.get("claims_grounding") or {}).get("passed", True)
        return "revision" if cfg.max_revisions and (CR.needs_revision(s.get("critique") or {}) or gate_failed) else "finalize"

    g.add_conditional_edges("critic", _after_critic,
                            ["revision", "finalize"])
    g.add_edge("revision", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())
