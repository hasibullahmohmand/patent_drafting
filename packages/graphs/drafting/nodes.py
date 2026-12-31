"""Nodes of the element-definition slice:

document_intake -> suggest_elements -> review_elements -> contextual_rag -> element_definitions -> review_definitions

Each node is a plain function ``(state, config) -> partial state`` created by ``make_nodes`` with
explicit dependencies, so the same code runs inside the full graph (end-to-end evaluation) and in a
single-node graph fed with oracle inputs (independent agent evaluation). Model calls go through
LangChain chat models with ``prompt_version``/``attempt`` metadata (picked up by the local trace
handler); deterministic validators run after every agent and are emitted as trace events.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.callbacks.manager import dispatch_custom_event
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from agents import element_definitions as defs
from agents.element_suggestions import CONDITIONS, ExtractionRequest, build_messages_for_variant, parse_model_json, to_extracted_elements
from agents.json_output import ParseError, parse_json_object
from domain.elements import ApprovedElement
from domain.identifiers import stable_id
from evaluation import validators as V
from graphs.drafting.config import DraftingConfig
from graphs.drafting.sources import ALLOWED_INPUT_ROLES, CaseSource
from rag.retrieval.langchain_retriever import CaseBoundRetriever, KnowledgeBaseIndex
from rag.retrieval.queries import RetrievalQuery, build_query_text


@dataclass
class DraftingDeps:
    extraction_llm: BaseChatModel
    definition_llm: BaseChatModel
    kb_index: KnowledgeBaseIndex
    case_source: CaseSource
    oracle: dict = field(default_factory=dict)  # case_id -> {"approved_elements": [...], "approved_definitions": [...], "source": str}


def _emit(results: list[V.ValidationResult], config: dict | None) -> list[dict]:
    rows = [r.to_dict() for r in results]
    for r in rows:
        try:
            dispatch_custom_event("validator_result", {"name": r["name"], "passed": r["passed"], "outputs": r,
                                                       "message": r["message"] or str(r["details"])[:300]}, config=config)
        except RuntimeError:
            pass  # not inside a runnable (direct unit call): results are still returned in state
    return rows


def _call_json(llm: BaseChatModel, system: str, user: Any, required: tuple[str, ...], *, agent: str, prompt_version: str,
               classification: str, max_attempts: int, config: dict | None, parser=None) -> tuple[dict | None, list[dict]]:
    """Invoke the model with parse-error retries; returns (parsed or None, attempt records)."""
    attempts = []
    for attempt in range(1, max_attempts + 1):
        meta = {"agent": agent, "prompt_version": prompt_version, "attempt": attempt}
        start = time.perf_counter()
        try:
            message = llm.invoke([SystemMessage(system), HumanMessage(user)],
                                 config={"metadata": meta, "run_name": f"{agent}.llm", "callbacks": (config or {}).get("callbacks")},
                                 data_classification=classification)
        except Exception as exc:  # provider/policy failure: recorded, not retried silently with another model
            attempts.append({"attempt": attempt, "status": "model_error", "error": f"{type(exc).__name__}: {exc}"[:400],
                             "latency_s": round(time.perf_counter() - start, 3)})
            raise
        raw = message.content if isinstance(message.content, str) else str(message.content)
        usage = getattr(message, "usage_metadata", None) or {}
        record = {"attempt": attempt, "latency_s": round(time.perf_counter() - start, 3), "model_id": (message.response_metadata or {}).get("model_name"),
                  "usage": dict(usage), "raw_output": raw}
        try:
            parsed = parser(raw) if parser else parse_json_object(raw, required)
            record["status"] = "ok"
            attempts.append(record)
            return parsed, attempts
        except ParseError as exc:
            record.update(status="parse_error", error=str(exc))
            attempts.append(record)
    return None, attempts


def make_nodes(cfg: DraftingConfig, deps: DraftingDeps) -> dict:
    def document_intake(state: dict, config: RunnableConfig = None) -> dict:
        case = deps.case_source.load(state["case_id"])
        role = CONDITIONS[cfg.condition]["role"]
        rejected = [{"document_id": d.get("document_id"), "role": d.get("role"), "reason": "role_not_allowed_as_input"}
                    for d in case.documents if d.get("role") not in ALLOWED_INPUT_ROLES]
        candidates = [d for d in case.documents if d.get("role") == role]
        if not candidates:
            return {"data_classification": case.data_classification.value, "family_key": case.family_key,
                    "intake": {"status": "no_input_document", "required_role": role, "rejected": rejected},
                    "errors": [{"node": "document_intake", "error_class": "missing_input", "message": f"no {role} document"}]}
        doc = max(candidates, key=lambda d: len(d.get("text", "")))
        text = doc["text"][: cfg.max_input_chars]
        images = []
        if CONDITIONS[cfg.condition]["images"]:
            for img in doc.get("images", []):
                if img.get("label") == "current_invention" and case.image_root is not None and len(images) < cfg.max_images:
                    images.append({"image_id": img["image_id"], "path": str(case.image_root / img["relative_path"])})
        results = V.validate_intake(text, doc.get("role", ""), ALLOWED_INPUT_ROLES)
        blocked = not all(r.passed for r in results)
        return {
            "data_classification": case.data_classification.value, "family_key": case.family_key, "invention_title": case.invention_title,
            "held_out_texts": sorted(case.held_out_texts),
            "leakage_policy": dict(case.leakage),
            "input_document": {"document_id": doc.get("document_id"), "role": doc.get("role"), "text": text, "images": images,
                               "text_truncated": len(doc["text"]) > cfg.max_input_chars},
            "intake": {"status": "blocked" if blocked else "ok", "required_role": role, "rejected": rejected,
                       "alternative_documents_not_used": len(candidates) - 1},
            "validations": _emit(results, config),
        }

    def suggest_elements(state: dict, config: RunnableConfig = None) -> dict:
        doc = state["input_document"]
        request = ExtractionRequest(case_id=state["case_id"], condition=cfg.condition, document_id=doc["document_id"] or "",
                                    document_role=doc["role"], text=doc["text"], images=tuple(i["path"] for i in doc["images"]))
        system, user = build_messages_for_variant(request, cfg.extraction_prompt_version)
        content: Any = user
        if doc["images"]:
            content = [{"type": "text", "text": user}] + [{"type": "local_image", "path": i["path"]} for i in doc["images"]]

        def parser(raw):
            parsed, error = parse_model_json(raw)
            if error:
                raise ParseError(error)
            return parsed

        parsed, attempts = _call_json(deps.extraction_llm, system, content, (), agent="suggest_elements", prompt_version=cfg.extraction_prompt_version,
                                      classification=state["data_classification"], max_attempts=cfg.max_attempts, config=config, parser=parser)
        extraction = {"prompt_version": cfg.extraction_prompt_version, "model_id": cfg.extraction_model.model_id, "condition": cfg.condition,
                      "attempts": attempts, "status": "ok" if parsed else "parse_failed"}
        if parsed is None:
            return {"extraction": extraction, "extracted_elements": [], "research_features": [], "excluded_prior_art": [],
                    "errors": [{"node": "suggest_elements", "error_class": "parse_error", "message": attempts[-1].get("error")}]}
        elements = [e.model_dump(mode="json") for e in to_extracted_elements(parsed, request, cfg.run_id)]
        features = [f for f in parsed.get("research_features", []) if isinstance(f, dict)]
        prior = [p for p in parsed.get("excluded_prior_art_elements", []) if isinstance(p, dict)]
        return {"extraction": extraction, "extracted_elements": elements, "research_features": features, "excluded_prior_art": prior,
                "validations": _emit(V.validate_extraction(elements, prior, doc["text"]), config)}

    def review_elements(state: dict, config: RunnableConfig = None) -> dict:
        extracted = state.get("extracted_elements", [])
        policy = cfg.element_review_policy
        if policy == "oracle":
            oracle = deps.oracle[state["case_id"]]
            names, approver = oracle["approved_elements"], f"oracle:{oracle.get('source', 'unspecified')}"
            decision = {"approved": [], "added": [{"name": n} for n in names], "reviewer": approver}
        elif policy == "auto_approve":
            decision = {"approved": [{"extracted_element_id": e["extracted_element_id"]} for e in extracted], "added": [],
                        "reviewer": "auto_policy:not_expert_reviewed"}
        else:
            decision = interrupt({"type": "review_elements", "case_id": state["case_id"],
                                  "extracted_elements": [{k: e[k] for k in ("extracted_element_id", "name", "source_local_reference", "evidence_quote")} for e in extracted],
                                  "research_features": state.get("research_features", []),
                                  "instructions": "Return {'approved': [{'extracted_element_id', 'name'?}], 'added': [{'name'}], 'reviewer': str}"})
        by_id = {e["extracted_element_id"]: e for e in extracted}
        approved = []
        for item in decision.get("approved", []):
            src = by_id.get(item.get("extracted_element_id"))
            if src is None:
                continue
            name = item.get("name") or src["name"]
            approved.append(ApprovedElement(approved_element_id=stable_id("appr", [state["case_id"], name]), case_id=state["case_id"], name=name,
                                            source_local_reference=src.get("source_local_reference"), derived_from=(src["extracted_element_id"],),
                                            approved_by=decision.get("reviewer", "unknown"), note="edited" if item.get("name") else None))
        for item in decision.get("added", []):
            approved.append(ApprovedElement(approved_element_id=stable_id("appr", [state["case_id"], item["name"]]), case_id=state["case_id"],
                                            name=item["name"], approved_by=decision.get("reviewer", "unknown"), note="added_by_reviewer"))
        rows = []
        for a in approved:
            row = a.model_dump(mode="json")
            row["evidence_quote"] = next((by_id[d]["evidence_quote"] for d in a.derived_from if d in by_id), None)
            rows.append(row)
        return {"approved_elements": rows, "element_review": {"policy": policy, "reviewer": decision.get("reviewer"), "approved": len(rows),
                                                              "rejected": len(extracted) - len(decision.get("approved", []))}}

    def contextual_rag(state: dict, config: RunnableConfig = None) -> dict:
        if not cfg.use_retrieval:
            return {"retrieval": {"status": "disabled_by_configuration"}}
        held = frozenset(state.get("held_out_texts", []))
        names = [a["name"] for a in state.get("approved_elements", [])]
        text = state.get("input_document", {}).get("text", "")
        out, results = {}, []
        for a in state.get("approved_elements", []):
            explanation = defs.select_evidence_passages(text, a["name"], 1200) or (a.get("evidence_quote") or "")
            query = RetrievalQuery(query_id=a["approved_element_id"], benchmark="graph", family_key=state.get("family_key"), element_name=a["name"],
                                   invention_title=state.get("invention_title"), technical_explanation=explanation,
                                   related_elements=tuple(n for n in names if n != a["name"]))
            query_text = build_query_text(query, cfg.query_variant)
            policy = state.get("leakage_policy") or {}
            retriever = CaseBoundRetriever(index=deps.kb_index, method=cfg.retrieval_method, k=cfg.retrieval_k, family_key=state.get("family_key"),
                                           held_out_texts=held, element_name=a["name"],
                                           excluded_families=frozenset(policy.get("held_out_families") or ()),
                                           excluded_definition_ids=frozenset(policy.get("near_duplicate_ids") or ()))
            docs = retriever.invoke(query_text, config={"metadata": {"agent": "contextual_rag", "approved_element_id": a["approved_element_id"]},
                                                        "run_name": "contextual_rag.retriever", "callbacks": (config or {}).get("callbacks")})
            candidates = [{"definition_id": d.metadata["definition_id"], "element_name": d.metadata["element_name"], "text": d.page_content,
                           "family_key": d.metadata["family_key"], "score": d.metadata["score"], "rank": d.metadata["rank"],
                           "specificity_markers": d.metadata["specificity_markers"], "potentially_reusable_general": d.metadata["potentially_reusable_general"]}
                          for d in docs]
            out[a["approved_element_id"]] = {"name": a["name"], "method": cfg.retrieval_method, "variant": cfg.query_variant,
                                             "query_text": query_text, "candidates": candidates}
            results += V.validate_retrieval(candidates, state.get("family_key"), {V._norm(t) for t in held}, cfg.retrieval_k)
        return {"retrieval": {"status": "ok", "by_element": out}, "validations": _emit(results, config)}

    def element_definitions(state: dict, config: RunnableConfig = None) -> dict:
        text = state.get("input_document", {}).get("text", "")
        retrieval = (state.get("retrieval") or {}).get("by_element", {})
        cls = state["data_classification"]
        general, specific, single, results, errors = {}, {}, {}, [], []
        for a in state.get("approved_elements", []):
            eid, name = a["approved_element_id"], a["name"]
            cands = [defs.DefinitionCandidate(c["definition_id"], c["element_name"], c["text"], tuple(c["specificity_markers"]))
                     for c in retrieval.get(eid, {}).get("candidates", [])[: cfg.definition_candidates]]
            passages = defs.select_evidence_passages(text, name)
            evidence = a.get("evidence_quote") or ""
            common = dict(agent="element_definitions", classification=cls, max_attempts=cfg.max_attempts, config=config)
            if cfg.architecture == "single_branch":
                system, user, req = defs.build_prompt(defs.SINGLE_BRANCH_PROMPT_VERSION, name=name, candidates=defs.format_candidates(cands),
                                                      passages=passages or evidence)
                parsed, attempts = _call_json(deps.definition_llm, system, user, req, prompt_version=defs.SINGLE_BRANCH_PROMPT_VERSION, **common)
                single[eid] = {"name": name, "result": parsed, "attempts": attempts, "candidate_ids": [c.definition_id for c in cands]}
                if parsed:
                    results += V.validate_general_definition({"general_definition": parsed.get("definition"), "source_definition_ids": parsed.get("source_definition_ids")},
                                                             [c.definition_id for c in cands], passages)
                continue
            # --- branch 1: general technical knowledge (historical patents only)
            if cfg.use_retrieval and not cands:
                general[eid] = {"name": name, "result": {"general_definition": None, "source_definition_ids": [], "no_suitable_candidate": True},
                                "attempts": [], "status": "no_candidates_no_call", "candidate_ids": []}
            else:
                version = cfg.general_prompt_version if cfg.use_retrieval else defs.PARAMETRIC_PROMPT_VERSION
                system, user, req = defs.build_prompt(version, name=name, element_type="physical", candidates=defs.format_candidates(cands))
                parsed, attempts = _call_json(deps.definition_llm, system, user, req, prompt_version=version, **common)
                general[eid] = {"name": name, "result": parsed, "attempts": attempts, "status": "ok" if parsed else "parse_failed",
                                "candidate_ids": [c.definition_id for c in cands], "prompt_version": version,
                                "knowledge_source": "historical_patents" if cfg.use_retrieval else "model_parametric_ablation"}
                if parsed:
                    results += V.validate_general_definition(parsed, [c.definition_id for c in cands], passages + "\n" + evidence)
                else:
                    errors.append({"node": "element_definitions", "branch": "general", "element": name, "error_class": "parse_error"})
            # --- branch 2: case-specific knowledge (current invention evidence only)
            if not passages and not evidence:
                specific[eid] = {"name": name, "result": {"case_specific_description": None, "evidence_quotes": [], "insufficient_evidence": True},
                                 "attempts": [], "status": "no_evidence_no_call"}
            else:
                system, user, req = defs.build_prompt(cfg.case_specific_prompt_version, name=name, extraction_evidence=evidence or "(none)",
                                                      passages=passages or evidence)
                parsed, attempts = _call_json(deps.definition_llm, system, user, req, prompt_version=cfg.case_specific_prompt_version, **common)
                specific[eid] = {"name": name, "result": parsed, "attempts": attempts, "status": "ok" if parsed else "parse_failed",
                                 "prompt_version": cfg.case_specific_prompt_version}
                if parsed:
                    results += V.validate_case_specific(parsed, passages, evidence, [c.text for c in cands])
                else:
                    errors.append({"node": "element_definitions", "branch": "case_specific", "element": name, "error_class": "parse_error"})
        update = {"general_definitions": general, "case_specific_definitions": specific, "validations": _emit(results, config), "errors": errors}
        if single:
            update["single_branch_definitions"] = single
        return update

    def review_definitions(state: dict, config: RunnableConfig = None) -> dict:
        policy = cfg.definition_review_policy
        drafts = [{"approved_element_id": a["approved_element_id"], "name": a["name"],
                   "general": (state.get("general_definitions") or {}).get(a["approved_element_id"], {}).get("result"),
                   "case_specific": (state.get("case_specific_definitions") or {}).get(a["approved_element_id"], {}).get("result"),
                   "single_branch": (state.get("single_branch_definitions") or {}).get(a["approved_element_id"], {}).get("result")}
                  for a in state.get("approved_elements", [])]
        if policy == "auto_approve":
            decision = {"approved": [d["approved_element_id"] for d in drafts], "edits": {}, "reviewer": "auto_policy:not_expert_reviewed"}
        elif policy == "oracle":
            oracle = deps.oracle.get(state["case_id"], {})
            decision = {"approved": [d["approved_element_id"] for d in drafts], "edits": oracle.get("definition_edits", {}),
                        "reviewer": f"oracle:{oracle.get('source', 'unspecified')}"}
        else:
            decision = interrupt({"type": "review_definitions", "case_id": state["case_id"], "drafts": drafts,
                                  "instructions": "Return {'approved': [approved_element_id], 'edits': {id: {'general': str, 'case_specific': str}}, 'reviewer': str}"})
        edits = decision.get("edits", {})
        approved = []
        for d in drafts:
            if d["approved_element_id"] not in decision.get("approved", []):
                continue
            e = edits.get(d["approved_element_id"], {})
            approved.append({
                "approved_element_id": d["approved_element_id"], "name": d["name"],
                "general_definition": e.get("general", (d["general"] or {}).get("general_definition")),
                "general_sources": (d["general"] or {}).get("source_definition_ids", []),
                "case_specific_description": e.get("case_specific", (d["case_specific"] or {}).get("case_specific_description")),
                "case_specific_evidence": (d["case_specific"] or {}).get("evidence_quotes", []),
                "approved_by": decision.get("reviewer", "unknown"), "edited": bool(e),
            })
        return {"approved_definitions": approved, "definition_review": {"policy": policy, "reviewer": decision.get("reviewer"),
                                                                        "approved": len(approved), "drafts": len(drafts)}}

    return {"document_intake": document_intake, "suggest_elements": suggest_elements, "review_elements": review_elements,
            "contextual_rag": contextual_rag, "element_definitions": element_definitions, "review_definitions": review_definitions}
