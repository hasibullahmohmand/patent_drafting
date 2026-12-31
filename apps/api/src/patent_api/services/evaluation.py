"""Independent judge runs over saved or live workflow artifacts (read-only; results stored separately).

The judge model must differ from the generator model of the run. Results are written to
``data/runs/evaluations/<run_id>__<case>.json`` (the run's own files are never modified) after every
stage, so a partly finished evaluation is visible. Nothing is scored for stages that did not run.
"""

from __future__ import annotations

import json
import threading
import time

from evaluation import stage_judge as SJ
from patent_api.config import DATA

EVAL_DIR = DATA / "runs" / "evaluations"
_jobs: dict[str, dict] = {}
_lock = threading.Lock()


def _path(run_id: str, case_id: str):
    return EVAL_DIR / f"{run_id}__{case_id.replace(':', '_')}.json"


def trace_dir(run_id: str, case_id: str):
    """Local trace of the judge calls (spans.jsonl / traces.jsonl), next to the evaluation file."""
    return EVAL_DIR / f"{run_id}__{case_id.replace(':', '_')}_trace"


def get(run_id: str, case_id: str) -> dict:
    key = f"{run_id}|{case_id}"
    if key in _jobs:
        return _jobs[key]
    p = _path(run_id, case_id)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"status": "not_evaluated", "run_id": run_id, "case_id": case_id, "stages": {}}


def start(run_id: str, case_id: str, state: dict, generator_model: str | None, judge_model: str, stages: list[str] | None = None) -> dict:
    from patent_api.services.sessions import _verify_free, build_llm

    if generator_model and judge_model == generator_model:
        raise ValueError("the judge must be a different model from the generator (independent evaluation)")
    classification = state.get("data_classification")
    if classification not in ("synthetic", "public_authorized"):
        raise ValueError(f"data classification {classification!r}: evaluation with an external judge is not allowed")
    entry = _verify_free(judge_model)
    llm = build_llm(judge_model, entry)
    llm = llm.model_copy(update={"reasoning_effort": None, "max_tokens": 6000,
                                 "accepts_images": "image" in ((entry.get("architecture") or {}).get("input_modalities") or [])})
    stages = [s for s in (stages or SJ.STAGE_ORDER) if s in SJ.RUBRICS]
    key = f"{run_id}|{case_id}"
    with _lock:
        if _jobs.get(key, {}).get("status") == "running":
            raise ValueError("an evaluation of this case is already running")
        job = {"status": "running", "run_id": run_id, "case_id": case_id, "judge_model_id": judge_model, "generator_model_id": generator_model,
               "independent": generator_model != judge_model, "prompt_version": SJ.PROMPT_VERSION, "label": SJ.LABEL, "started": time.time(),
               "stages": {s: {"stage": s, "status": "queued"} for s in stages},
               "note": "LLM-as-a-judge scores are provisional until calibrated against human review; the judge reads outputs and never modifies them."}
        _jobs[key] = job

    def work():
        from evaluation.tracing.recorder import TraceRecorder

        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        recorder = TraceRecorder(trace_dir(run_id, case_id), experiment_id=f"stage_judge:{run_id}")
        recorder.start_trace(f"judge|{run_id}|{case_id}", case_id=case_id)
        job["judge_trace_dir"] = str(trace_dir(run_id, case_id).relative_to(DATA))
        try:
            _work(recorder)
        finally:
            job["judge_trace_id"] = recorder.end_trace().trace_id
            _path(run_id, case_id).write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")

    def _work(recorder):
        for s in stages:
            job["stages"][s] = {"stage": s, "status": "running"}
            rec = None
            for wait in (0, 30, 90):  # transient provider errors: same judge model only
                time.sleep(wait)
                rec = SJ.evaluate_stage(llm, judge_model, s, state, data_classification=classification, callbacks=[recorder.handler()])
                if rec["status"] != "judge_call_failed" or "429" not in rec.get("error", "") and "503" not in rec.get("error", ""):
                    break
            job["stages"][s] = rec
            _path(run_id, case_id).write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
        job["status"] = "completed"
        job["finished"] = time.time()
        _path(run_id, case_id).write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")

    threading.Thread(target=work, daemon=True).start()
    return job
