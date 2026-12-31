"""Experiment results read from saved files (never re-run here): model comparisons, token optimisation,
reasoning probe, judge validation. Judge scores are labelled provisional."""

from __future__ import annotations

import json

from patent_api.config import DEMO_DIR, EXPERIMENTS
from patent_api.services.workflow_view import token_summary

COMPARE = EXPERIMENTS / "model_comparison"
JUDGE = EXPERIMENTS / "judge_validation"


def model_comparisons() -> list[dict]:
    out = []
    for d in sorted(COMPARE.glob("*")):
        if not d.is_dir():
            continue
        m = d / "metrics_by_model.json"
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8")) if (d / "config.json").exists() else {}
        row = {"run": d.name, "invalid": "INVALID" in d.name, "config": cfg}
        if m.exists():
            data = json.loads(m.read_text(encoding="utf-8"))
            row.update(status="finished", by_model=data.get("by_model") or [], consistency=data.get("consistency"),
                       config=data.get("config") or cfg)
        else:
            done = sorted(p.relative_to(d / "responses").as_posix() for p in (d / "responses").glob("*/*.json")) if (d / "responses").exists() else []
            row.update(status="in_progress_or_incomplete", completed_responses=len(done))
        row["judge_label"] = "provisional LLM judge (not ground truth, not human-calibrated)"
        out.append(row)
    return out


def token_optimisation() -> dict:
    runs = []
    for d in sorted(DEMO_DIR.glob("e2e_*")):
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8")) if (d / "config.json").exists() else {}
        for f in sorted(d.glob("workflow_*.json")):
            v = json.loads(f.read_text(encoding="utf-8"))
            st = v.get("state") or {}
            per_agent = [{"agent": c["agent"], "prompt_version": c.get("prompt_version"), "reasoning_effort": c.get("reasoning_effort"),
                          "attempts": [{k: a.get(k) for k in ("max_tokens", "status", "output_tokens", "reasoning_tokens", "latency_s", "cache_hit")}
                                       for a in c.get("attempts") or []]} for c in st.get("calls") or []]
            runs.append({"run": d.name, "case_id": v["case_id"], "wall_seconds": v.get("wall_seconds"),
                         "prompts": sorted({c.get("prompt_version") for c in st.get("calls") or []}),
                         "reasoning_default": (cfg.get("e2e_config") or {}).get("reasoning_effort"),
                         "reasoning_by_agent": (cfg.get("e2e_config") or {}).get("reasoning_by_agent", {}),
                         "totals": token_summary(st), "per_agent": per_agent})
    probe = []
    for f in sorted((DEMO_DIR).glob("reasoning_probe_*/*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        probe.append({k: r.get(k) for k in ("effort", "status", "latency_s", "usage", "finish_reason", "reasoning_tokens")})
    return {"runs": runs, "reasoning_probe": probe,
            "note": "Measured on synthetic cases with nvidia/nemotron-3-ultra-550b-a55b:free; token counts include truncated attempts."}


def judge_validation() -> list[dict]:
    out = []
    for d in sorted(JUDGE.glob("*")):
        rows = [json.loads(line) for line in (d / "results.jsonl").read_text(encoding="utf-8").splitlines()] if (d / "results.jsonl").exists() else []
        summary = json.loads((d / "summary.json").read_text(encoding="utf-8")) if (d / "summary.json").exists() else None
        out.append({"run": d.name, "status": "finished" if summary else ("stopped" if "STOPPED" in d.name else "incomplete"),
                    "summary": summary, "results": [{k: r.get(k) for k in ("source_model", "variant", "rep", "status", "mean_valid_score", "error")}
                                                    for r in rows],
                    "label": "llm_judge_not_ground_truth"})
    return out


def latest(folder: str, pattern: str) -> dict | None:
    """Most recent saved result of a small experiment (results.json / summary.json), read only."""
    d = EXPERIMENTS / folder
    runs = sorted((p for p in d.glob(pattern) if p.is_dir()), reverse=True) if d.exists() else []
    for r in runs:
        for name in ("summary.json", "results.json"):
            f = r / name
            if f.exists():
                return {"run": r.name, "file": f"data/experiments/{folder}/{r.name}/{name}", "data": json.loads(f.read_text(encoding="utf-8"))}
    return None
