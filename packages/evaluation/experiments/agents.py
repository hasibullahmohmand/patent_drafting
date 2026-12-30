"""CLI: controlled agent experiments on the synthetic pilot (local traces, JSONL + Excel reports).

    python -m evaluation.experiments.agents --list
    python -m evaluation.experiments.agents --preset fake_model_comparison
    python -m evaluation.experiments.agents --preset openrouter_model_comparison --estimate-only

Outputs go to ``<output-root>/<experiment_type>/<preset>_<timestamp>/`` (default root
``data/experiments/agents``, ignored by Git). OpenRouter presets need ``--allow-external`` and, in
the adapter, ``ARIES_ALLOW_EXTERNAL_CALLS=1`` plus ``OPENROUTER_API_KEY`` in the ignored ``.env``.
Only the synthetic dataset is wired here, so no corporate text can reach an external model.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from agents.element_suggestions import MINIMAL_PROMPT_VERSION
from evaluation.experiments.agent_experiment import AgentExperiment, Arm, run_agent_experiment
from graphs.drafting.config import DraftingConfig
from models.base import ModelSpec
from models.catalog import CANDIDATES, candidate_spec
from models.env import REPO_ROOT

FAKE_ORACLE = ModelSpec("fake", "fake/oracle-v1")
FAKE_NOISY = ModelSpec("fake", "fake/noisy-v1")


def _cfg(spec: ModelSpec = FAKE_ORACLE, **kw) -> DraftingConfig:
    return DraftingConfig(extraction_model=spec, definition_model=spec, **kw)


def _presets() -> dict:
    base = _cfg()
    return {
        "fake_model_comparison": AgentExperiment("model_comparison", "fake_model_comparison", [
            Arm("oracle_fake", base, "oracle"), Arm("noisy_fake", _cfg(FAKE_NOISY), "noisy")],
            notes="Infrastructure check: the noisy responder injects known errors; metrics and validators must detect them."),
        "fake_prompt_ablation": AgentExperiment("prompt_ablation", "fake_prompt_ablation", [
            Arm("extraction_v1", base, "oracle"), Arm("extraction_v1_minimal", replace(base, extraction_prompt_version=MINIMAL_PROMPT_VERSION), "oracle")],
            notes="Infrastructure check of prompt-version plumbing; a fake model cannot show real prompt effects."),
        "fake_retrieval_ablation": AgentExperiment("retrieval_ablation", "fake_retrieval_ablation", [
            Arm("R1_exact_name", replace(base, retrieval_method="R1_exact_name"), "oracle"),
            Arm("R2_bm25_A", replace(base, retrieval_method="R2_bm25"), "oracle"),
            Arm("R5_lexical_A", base, "oracle"),
            Arm("R5_lexical_E", replace(base, query_variant="E"), "oracle")],
            notes="Retrieval is deterministic and real here (lexical over the synthetic KB); definitions use the oracle fake."),
        "fake_architecture_ablation": AgentExperiment("architecture_ablation", "fake_architecture_ablation", [
            Arm("two_branch_rag", base, "oracle"),
            Arm("single_branch_rag", replace(base, architecture="single_branch"), "oracle"),
            Arm("two_branch_parametric", replace(base, use_retrieval=False), "oracle")],
            notes="Infrastructure check of the architecture arms; the fake model cannot show real architecture effects."),
        "openrouter_model_comparison": AgentExperiment("model_comparison", "openrouter_model_comparison", [
            Arm(c.model_id.split("/")[-1], _cfg(candidate_spec(c.model_id))) for c in CANDIDATES],
            notes="Five verified OpenRouter candidates, identical config, synthetic inputs only, condition A (text)."),
    }


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    presets = _presets()
    p = argparse.ArgumentParser(prog="python -m evaluation.experiments.agents")
    p.add_argument("--preset", choices=sorted(presets))
    p.add_argument("--list", action="store_true")
    p.add_argument("--output-root", type=Path, default=REPO_ROOT / "data" / "experiments" / "agents")
    p.add_argument("--cases", default=None, help="comma-separated synthetic case ids (default: all)")
    p.add_argument("--modes", default="end_to_end,oracle_input")
    p.add_argument("--estimate-only", action="store_true", help="price the run from replayed prompt sizes; no network")
    p.add_argument("--allow-external", action="store_true", help="permit OpenRouter arms (adapter kill switch still applies)")
    args = p.parse_args(argv)
    if args.list or not args.preset:
        for name, exp in presets.items():
            print(f"{name:32s} {exp.experiment_type:22s} arms={[a.name for a in exp.arms]}")
        return 0
    exp = presets[args.preset]
    exp.modes = tuple(m for m in args.modes.split(",") if m)
    if args.cases:
        exp.case_ids = args.cases.split(",")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = "_estimate" if args.estimate_only else ""
    out = args.output_root / exp.experiment_type / f"{args.preset}{suffix}_{stamp}"
    summary = run_agent_experiment(exp, out, allow_external=args.allow_external, estimate_only=args.estimate_only)
    print(json.dumps({"output_dir": str(out), "rows": len(summary["by_arm_mode_node"]), "cost_estimate": summary.get("cost_estimate")},
                     ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
