"""Multimodal ablation planner: configuration only, refuses unauthorized execution."""
from __future__ import annotations

import json

from evaluation.experiments import multimodal_ablation as MA

CASES = [{"case_id": "synthetic:P9101", "data_classification": "synthetic", "figures": [{"figure_id": "F1", "path": "x.png", "annotated_components": 4}]},
         {"case_id": "synthetic:P9102", "data_classification": "synthetic", "figures": [{"figure_id": "F1", "path": "y.png", "annotated_components": 4}]}]


def test_plan_has_four_arms_varying_only_the_evidence_channels():
    plan = MA.build_plan(MA.LOCAL_VISION, cases=CASES)
    assert [a["arm_id"] for a in plan.arms] == ["V1_text_only", "V2_text_ocr", "V3_text_vision", "V4_text_ocr_vision"]
    assert {(a["use_ocr"], a["use_vision"]) for a in plan.arms} == {(False, False), (True, False), (False, True), (True, True)}
    assert all(a["use_text"] for a in plan.arms) and plan.generator == MA.GENERATOR and plan.status == "planned_not_executed"
    by = {a["arm_id"]: a for a in plan.arms}
    assert by["V1_text_only"]["estimated_vision_calls"] == 0 and by["V4_text_ocr_vision"]["estimated_vision_calls"] == 2
    assert by["V2_text_ocr"]["estimated_local_ocr_runs"] == 2 and all(a["estimated_generator_calls"] == 2 for a in plan.arms)


def test_execute_refused_without_external_call_switch():
    plan = MA.build_plan(MA.REMOTE_VISION_SYNTHETIC_ONLY, cases=CASES)
    assert "ARIES_ALLOW_EXTERNAL_CALLS" in MA.execution_refusal(plan, env={})
    assert MA.execution_refusal(plan, env={"ARIES_ALLOW_EXTERNAL_CALLS": "1"}) is None


def test_execute_refused_for_confidential_cases_even_with_switch():
    plan = MA.build_plan(MA.REMOTE_VISION_SYNTHETIC_ONLY, cases=[{**CASES[0], "data_classification": "confidential"}])
    assert "unauthorized" in MA.execution_refusal(plan, env={"ARIES_ALLOW_EXTERNAL_CALLS": "1"})


def test_local_backend_refused_when_checkpoint_or_cuda_missing(monkeypatch):
    monkeypatch.setattr(MA, "local_backend_available", lambda b: False)
    assert "not available" in MA.execution_refusal(MA.build_plan(MA.LOCAL_VISION, cases=CASES), env={})


def test_plan_cli_writes_only_plan_json(tmp_path):
    assert MA.main(["--plan", "--out", str(tmp_path)]) == 0
    files = list(tmp_path.rglob("*"))
    plan = json.loads(next(f for f in files if f.name == "plan.json").read_text(encoding="utf-8"))
    assert plan["label"] == "configuration_only_no_results" and [f.name for f in files if f.is_file()] == ["plan.json"]
