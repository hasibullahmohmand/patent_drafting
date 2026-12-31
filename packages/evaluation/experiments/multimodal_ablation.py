"""Multimodal ablation plan: V1 text-only, V2 text+OCR, V3 text+vision, V4 text+OCR+vision.

Configuration and dry-run planner only. Nothing is executed by default:

* ``--plan`` writes ``plan.json`` (arms, cases, metrics, estimated call counts) and makes no model call;
* ``--execute`` is refused unless (a) external calls are explicitly enabled (``ARIES_ALLOW_EXTERNAL_CALLS=1``)
  and every case is classified ``synthetic`` or ``public_authorized``, or (b) the vision backend is local and its
  checkpoint is available. Execution itself is not implemented here yet; the plan is the deliverable.

Only one factor varies between arms (the evidence channels given to extraction); the generator, the vision backend,
the prompts, the cases and the decoding settings are fixed. Results must come from executed runs only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GENERATOR = "nvidia/nemotron-3-ultra-550b-a55b:free"
LOCAL_VISION = "local:Qwen/Qwen2.5-VL-3B-Instruct"
REMOTE_VISION_SYNTHETIC_ONLY = "particle-ai/particle-1:free"
ANNOTATIONS = ROOT / "data/synthetic/drawings/annotations.json"
OUT = ROOT / "data/experiments/multimodal_ablation"
ALLOWED_CLASSES = ("synthetic", "public_authorized")
METRICS = ("label_precision", "label_recall", "component_exact_match", "bbox_iou_mean", "element_f1", "reference_accuracy")


@dataclass(frozen=True)
class Arm:
    arm_id: str
    use_text: bool
    use_ocr: bool
    use_vision: bool

    @property
    def calls_per_figure(self) -> int:
        """Text extraction call per case plus one vision call per figure when vision is used (OCR is local)."""
        return 1 if self.use_vision else 0


ARMS = (Arm("V1_text_only", True, False, False), Arm("V2_text_ocr", True, True, False),
        Arm("V3_text_vision", True, False, True), Arm("V4_text_ocr_vision", True, True, True))


@dataclass
class Plan:
    generator: str
    vision_backend: str
    cases: list[dict]
    arms: list[dict]
    metrics: list[str] = field(default_factory=lambda: list(METRICS))
    fixed: dict = field(default_factory=lambda: {"temperature": 0.0, "seed": 42, "prompts": ["element_extraction.v1", "visual_evidence.v1"],
                                                 "allow_fallbacks": False})
    reps: int = 1
    status: str = "planned_not_executed"
    label: str = "configuration_only_no_results"


def load_cases(path: Path = ANNOTATIONS) -> list[dict]:
    if not path.exists():
        return []
    figs = json.loads(path.read_text(encoding="utf-8"))
    cases: dict[str, dict] = {}
    for f in figs:
        c = cases.setdefault(f["case_id"], {"case_id": f["case_id"], "data_classification": "synthetic", "figures": []})
        c["figures"].append({"figure_id": f["figure_id"], "path": f["path"], "annotated_components": len(f.get("annotations") or [])})
    return list(cases.values())


def build_plan(vision_backend: str = LOCAL_VISION, cases: list[dict] | None = None, reps: int = 1) -> Plan:
    cases = load_cases() if cases is None else cases
    n_cases, n_figs = len(cases), sum(len(c["figures"]) for c in cases)
    arms = []
    for a in ARMS:
        gen_calls = n_cases * reps
        vis_calls = a.calls_per_figure * n_figs * reps
        arms.append({**asdict(a), "estimated_generator_calls": gen_calls, "estimated_vision_calls": vis_calls,
                     "estimated_local_ocr_runs": (n_figs * reps) if a.use_ocr else 0})
    return Plan(GENERATOR, vision_backend, cases, arms, reps=reps)


def local_backend_available(backend: str) -> bool:
    if not backend.startswith("local:"):
        return False
    try:
        import torch
    except ImportError:
        return False
    if not torch.cuda.is_available():
        return False
    hub = Path(os.environ.get("HF_HOME", ROOT / "data/models/hf_cache")) / "hub"
    return (hub / ("models--" + backend.split(":", 1)[1].replace("/", "--"))).exists()


def execution_refusal(plan: Plan, env: dict | None = None) -> str | None:
    """None if execution would be allowed, else the reason it is refused."""
    env = os.environ if env is None else env
    bad = [c["case_id"] for c in plan.cases if c.get("data_classification") not in ALLOWED_CLASSES]
    if bad:
        return f"non-synthetic/unauthorized cases: {bad}"
    if not plan.cases:
        return "no cases (annotations missing)"
    if plan.vision_backend.startswith("local:"):
        return None if local_backend_available(plan.vision_backend) else f"local backend {plan.vision_backend} not available (needs CUDA + cached checkpoint)"
    if not plan.vision_backend.endswith(":free"):
        return "remote vision backend must be an explicit :free model id"
    if env.get("ARIES_ALLOW_EXTERNAL_CALLS") != "1":
        return "ARIES_ALLOW_EXTERNAL_CALLS=1 not set"
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--execute", action="store_true")
    ap.add_argument("--vision-backend", default=LOCAL_VISION, choices=[LOCAL_VISION, REMOTE_VISION_SYNTHETIC_ONLY])
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    plan = build_plan(a.vision_backend, reps=a.reps)
    if a.execute:
        why = execution_refusal(plan)
        if why:
            print(f"refused: {why}", file=sys.stderr)
            return 2
        print("execution is not implemented in this planner; run the plan with the experiment runner once approved", file=sys.stderr)
        return 3
    out = a.out / f"plan_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    (out / "plan.json").write_text(json.dumps(asdict(plan), ensure_ascii=False, indent=1), encoding="utf-8")
    print(out / "plan.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
