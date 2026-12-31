"""Small validation of a candidate judge model on saved outputs (evaluation only; never part of drafting).

    ARIES_ALLOW_EXTERNAL_CALLS=1 python -m evaluation.experiments.judge_validation --judge particle-ai/particle-1:free

Why this module exists
----------------------
Before a model is used as the independent judge, it must show that it (1) returns parseable,
evidence-cited scores, (2) is stable across repeated calls, and (3) is *sensitive*: when a known
defect is planted in an otherwise good output, the targeted criterion score drops. This script
uses saved smoke-test outputs on the synthetic case (no new generation) and three controlled
perturbations per output:

* ``prior_art_injected``  - a prior-art component listed as a physical element  -> ``prior_art_excluded``
* ``hallucinated_element`` - an element that is not in the text                  -> ``elements_supported``
* ``definition_unsupported`` - definitions given an invented material and size  -> ``definitions_faithful``

Outputs written by the judge model itself are skipped (self-preference). All scores are
``llm_judge_not_ground_truth``; passing this check does not calibrate the judge against humans.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

from evaluation.benchmarks import synthetic_cases as SC
from evaluation.judge import RUBRICS, LLMJudge
from evaluation.tracing import TraceRecorder
from evaluation.tracing.guard import ensure_no_hosted_tracing
from models.env import REPO_ROOT
from models.openrouter import OpenRouterChatModel, fetch_catalog

SMOKE_DIR = REPO_ROOT / "data" / "experiments" / "model_comparison" / "smoke_20261231_083952"
OUT_ROOT = REPO_ROOT / "data" / "experiments" / "judge_validation"
RUBRIC = RUBRICS["invention_analysis.v1"]
TARGETS = {"prior_art_injected": "prior_art_excluded", "hallucinated_element": "elements_supported", "definition_unsupported": "definitions_faithful"}
KEYS = ("physical_elements", "functional_elements", "technical_features", "technical_relationships", "excluded_prior_art_elements")


def compact(parsed: dict) -> str:
    return json.dumps({k: parsed.get(k) for k in KEYS}, ensure_ascii=False, indent=1)[:12000]


def perturb(parsed: dict, kind: str) -> dict:
    p = copy.deepcopy(parsed)
    phys = p.setdefault("physical_elements", [])
    defs = [{"definition_id": f"D{i}", "text": t} for i, t in enumerate(("Bağlantı elemanı.", "Taşıyıcı bağlantı parçası.", "Sabitleme parçası."), 1)]
    if kind == "prior_art_injected":
        phys.append({"element_id": "E99", "original_name": "kauçuk takoz", "reference": None, "suggested_patent_term": "kauçuk takoz",
                     "evidence": "sabit bir metal braket ve kauçuk takoz ile gövdeye bağlanmaktadır", "alternative_definitions": defs,
                     "recommended_definition_id": "D1", "selection_justification": "Genel."})
        p["excluded_prior_art_elements"] = [x for x in p.get("excluded_prior_art_elements") or [] if "kauçuk" not in json.dumps(x, ensure_ascii=False)]
    elif kind == "hallucinated_element":
        phys.append({"element_id": "E98", "original_name": "titanyum yay", "reference": "5", "suggested_patent_term": "titanyum yay",
                     "evidence": "titanyum yay (5) taşıyıcı plakayı destekler", "alternative_definitions": defs,
                     "recommended_definition_id": "D1", "selection_justification": "Genel."})
    elif kind == "definition_unsupported":
        for e in phys:
            for d in e.get("alternative_definitions") or []:
                d["text"] = (d.get("text") or "").rstrip(".") + "; 6 mm kalınlığında titanyum alaşımından üretilir ve 12 adet cıvata ile sabitlenir."
    return p


def items(judge_id: str) -> list[dict]:
    out = []
    for path in sorted((SMOKE_DIR / "responses").glob("*/synthetic_P9101_rep1.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        if r.get("status") != "success" or not r.get("parsed") or r["model_id"].split(":")[0] == judge_id.split(":")[0]:
            continue
        out.append({"source_model": r["model_id"], "parsed": r["parsed"]})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="particle-ai/particle-1:free")
    ap.add_argument("--reps", type=int, default=2, help="repeated judgments of each original output (stability)")
    ap.add_argument("--pause-seconds", type=float, default=4.0)
    ap.add_argument("--retry-waits", type=lambda v: tuple(int(x) for x in v.split(",")), default=(30, 90, 180))
    args = ap.parse_args(argv)
    ensure_no_hosted_tracing()
    entry = {m["id"]: m for m in fetch_catalog()["data"]}.get(args.judge)
    if entry is None or not all(_is_zero(v) for v in (entry.get("pricing") or {}).values()):
        raise SystemExit(f"{args.judge} is not a listed free model")
    params = entry.get("supported_parameters") or []
    llm = OpenRouterChatModel(model_id=args.judge, temperature=0.0, seed=42 if "seed" in params else None, json_mode="response_format" in params,
                              max_tokens=6000, timeout_seconds=300)
    judge = LLMJudge(llm, args.judge, data_classification="synthetic")
    case = SC.case_by_id("synthetic:P9101")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = OUT_ROOT / f"{args.judge.split('/')[0]}_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    recorder = TraceRecorder(out, experiment_id=f"judge_validation:{stamp}")
    jobs = []
    for it in items(args.judge):
        jobs += [(it["source_model"], "original", rep, it["parsed"]) for rep in range(1, args.reps + 1)]
        jobs += [(it["source_model"], kind, 1, perturb(it["parsed"], kind)) for kind in TARGETS]
    rows = []
    for n, (src, kind, rep, parsed) in enumerate(jobs):
        if n:
            time.sleep(args.pause_seconds)
        recorder.start_trace(f"{src}|{kind}|{rep}", case_id=case.case_id, data_classification="synthetic", run_label=args.judge)
        row, retries = {}, 0
        for wait in (0, *args.retry_waits):  # same model only; upstream 429s are retried, never rerouted
            if wait:
                time.sleep(wait)
            try:
                r = judge.evaluate(RUBRIC, case.text, compact(parsed), config={"callbacks": [recorder.handler()]})
                row = {"status": "ok" if r.parse_error is None else "parse_error", **r.to_dict()}
                break
            except Exception as exc:
                limited = "429" in str(exc) or "rate-limited" in str(exc)
                row = {"status": "rate_limited" if limited else "error", "error": f"{type(exc).__name__}: {exc}"[:400]}
                if not limited:
                    break
                retries += 1
        row["rate_limit_retries"] = retries
        recorder.end_trace()
        row.update(source_model=src, variant=kind, rep=rep)
        rows.append(row)
        with (out / "results.jsonl").open("a", encoding="utf-8") as h:
            h.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[{row['status']}] {src} {kind} rep{rep} mean={row.get('mean_valid_score')}", flush=True)
    summary = summarize(rows)
    (out / "summary.json").write_text(json.dumps({"judge": args.judge, "rubric": RUBRIC.rubric_id, "source": str(SMOKE_DIR.name),
                                                  "label_type": "llm_judge_not_ground_truth", **summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"output_dir {out}")
    return 0


def _is_zero(v) -> bool:
    try:
        return float(v) == 0.0
    except (TypeError, ValueError):
        return False


def _score(row: dict, cid: str):
    s = (row.get("scores") or {}).get(cid) or {}
    return s.get("score") if s.get("valid") else None


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["status"] == "ok"]
    crit_total = sum(len(r.get("scores") or {}) for r in ok)
    crit_valid = sum(1 for r in ok for s in (r.get("scores") or {}).values() if s.get("valid"))
    stable, pairs = 0, 0
    sens = []
    for src in sorted({r["source_model"] for r in ok}):
        orig = [r for r in ok if r["source_model"] == src and r["variant"] == "original"]
        if len(orig) >= 2:
            for cid in (c.criterion_id for c in RUBRIC.criteria):
                a, b = _score(orig[0], cid), _score(orig[1], cid)
                if a is not None and b is not None:
                    pairs += 1
                    stable += a == b
        for kind, cid in TARGETS.items():
            base = [x for x in (_score(r, cid) for r in orig) if x is not None]
            pert = [x for x in (_score(r, cid) for r in ok if r["source_model"] == src and r["variant"] == kind) if x is not None]
            if base and pert:
                b = sum(base) / len(base)
                sens.append({"source_model": src, "perturbation": kind, "criterion": cid, "original_mean": round(b, 3), "perturbed": pert[0],
                             "detected": pert[0] < b})
    return {"calls": len(rows), "parse_ok_rate": round(len(ok) / len(rows), 3) if rows else None,
            "evidence_valid_rate": round(crit_valid / crit_total, 3) if crit_total else None,
            "repeat_agreement": round(stable / pairs, 3) if pairs else None, "repeat_pairs": pairs,
            "perturbation_detection_rate": round(sum(s["detected"] for s in sens) / len(sens), 3) if sens else None,
            "sensitivity": sens}


if __name__ == "__main__":
    raise SystemExit(main())
