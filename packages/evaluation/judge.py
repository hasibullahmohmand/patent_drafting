"""Configurable LLM-as-a-judge with evidence-based rubrics (development-time evaluation only).

Why this module exists
----------------------
Some qualities (is a definition technically correct, is it general rather than invention-specific)
are not fully checkable by rules. A judge model scores them per rubric criterion, but every score
must cite verbatim evidence from the material it was shown; a criterion whose evidence cannot be
found in that material is marked ``invalid_evidence`` and excluded from aggregates. Judge scores are
labelled ``llm_judge`` with the judge model ID and prompt version; they are a diagnostic signal, never
human ground truth, and the judge model should differ from the model being judged.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from langchain_core.callbacks.manager import dispatch_custom_event
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from agents.json_output import ParseError, parse_json_object

JUDGE_PROMPT_VERSION = "judge.v1"


@dataclass(frozen=True)
class Criterion:
    criterion_id: str
    question: str
    scale: str = "0 = not met, 1 = partly met, 2 = fully met"


@dataclass(frozen=True)
class Rubric:
    rubric_id: str
    target: str
    criteria: tuple[Criterion, ...]


RUBRICS = {
    "element_extraction.v1": Rubric("element_extraction.v1", "suggest_elements", (
        Criterion("faithful_to_document", "Are all listed elements actually described in the document (no invented components)?"),
        Criterion("current_invention_only", "Are prior-art components and abstract advantages kept out of the element list?"),
    )),
    "definition_general.v1": Rubric("definition_general.v1", "element_definitions.general", (
        Criterion("grounded_in_sources", "Is every statement supported by the cited historical definitions?"),
        Criterion("general_not_specific", "Is the definition free of geometry, placement, dimensions, materials and reference numbers of the old patents?"),
        Criterion("technically_correct", "Is the definition technically correct for this kind of element?"),
    )),
    "definition_case_specific.v1": Rubric("definition_case_specific.v1", "element_definitions.case_specific", (
        Criterion("supported_by_evidence", "Is every statement supported by the current-invention evidence?"),
        Criterion("no_external_content", "Is the description free of prior-art or historical-patent content?"),
    )),
    "invention_analysis.v1": Rubric("invention_analysis.v1", "invention_analysis", (
        Criterion("elements_supported", "Are all physical and functional elements actually described as part of the current invention in the MATERIAL?"),
        Criterion("prior_art_excluded", "Are components from the prior-art section and mere advantages kept out of the element lists?"),
        Criterion("features_correct", "Are the technical features and relationships correct and supported by the MATERIAL?"),
        Criterion("terminology_appropriate", "Are the suggested patent terms precise, generic and semantically equivalent to the original names?"),
        Criterion("definitions_faithful", "Are the alternative definitions technically correct and free of details not in the MATERIAL?"),
        Criterion("recommendation_justified", "Is each recommended definition a sensible choice with a valid justification?"),
    )),
    "retrieval_relevance.v1": Rubric("retrieval_relevance.v1", "contextual_rag", (
        Criterion("reusability", "Can the historical definition be reused for the queried element?",
                  "0 = irrelevant, 1 = partially reusable, 2 = directly reusable"),
    )),
}

JUDGE_SYSTEM = """You are a strict evaluator of patent drafting outputs. Score each criterion on its scale.
For every criterion you MUST quote verbatim evidence (exact substrings) from the MATERIAL or the OUTPUT shown.
Do not reward fluent text without evidence. Return ONLY valid JSON:
{"criteria": [{"criterion_id": str, "score": int, "evidence": [str], "rationale": str}]}"""


@dataclass
class JudgeResult:
    rubric_id: str
    judge_model_id: str
    prompt_version: str
    scores: dict = field(default_factory=dict)  # criterion_id -> {"score", "valid", "evidence", "rationale"}
    parse_error: str | None = None
    latency_s: float = 0.0
    label_type: str = "llm_judge_not_ground_truth"

    def mean_valid_score(self) -> float | None:
        valid = [s["score"] for s in self.scores.values() if s["valid"]]
        return round(sum(valid) / len(valid), 4) if valid else None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["mean_valid_score"] = self.mean_valid_score()
        return d


def _norm(text: str) -> str:
    return " ".join((text or "").lower().split())


class LLMJudge:
    def __init__(self, llm: BaseChatModel, judge_model_id: str, *, data_classification: str):
        self.llm, self.judge_model_id, self.data_classification = llm, judge_model_id, data_classification

    def evaluate(self, rubric: Rubric, material: str, output: str, *, config: dict | None = None) -> JudgeResult:
        criteria = "\n".join(f"- criterion_id={c.criterion_id} | {c.question} | scale: {c.scale}" for c in rubric.criteria)
        user = f"RUBRIC {rubric.rubric_id}:\n{criteria}\n\nMATERIAL:\n{material}\n\nOUTPUT TO EVALUATE:\n{output}"
        start = time.perf_counter()
        message = self.llm.invoke([SystemMessage(JUDGE_SYSTEM), HumanMessage(user)],
                                  config={"metadata": {"agent": "judge", "prompt_version": JUDGE_PROMPT_VERSION, "rubric": rubric.rubric_id},
                                          "run_name": "judge.llm", **({"callbacks": config.get("callbacks")} if config else {})},
                                  data_classification=self.data_classification)
        result = JudgeResult(rubric.rubric_id, self.judge_model_id, JUDGE_PROMPT_VERSION, latency_s=round(time.perf_counter() - start, 3))
        try:
            parsed = parse_json_object(message.content if isinstance(message.content, str) else str(message.content), ("criteria",))
        except ParseError as exc:
            result.parse_error = str(exc)
            return result
        haystack = _norm(material + "\n" + output)
        expected = {c.criterion_id for c in rubric.criteria}
        for item in parsed.get("criteria", []):
            cid = item.get("criterion_id")
            if cid not in expected:
                continue
            evidence = [str(e) for e in (item.get("evidence") or []) if str(e).strip()]
            valid = bool(evidence) and all(_norm(e) in haystack for e in evidence) and isinstance(item.get("score"), int)
            result.scores[cid] = {"score": item.get("score"), "valid": valid, "evidence": evidence[:3], "rationale": str(item.get("rationale", ""))[:500]}
        for cid in expected - set(result.scores):
            result.scores[cid] = {"score": None, "valid": False, "evidence": [], "rationale": "missing"}
        try:
            dispatch_custom_event("judge_result", {"name": f"judge:{rubric.rubric_id}", "passed": result.parse_error is None,
                                                   "outputs": result.to_dict(), "model_id": self.judge_model_id}, config=config)
        except RuntimeError:
            pass
        return result
