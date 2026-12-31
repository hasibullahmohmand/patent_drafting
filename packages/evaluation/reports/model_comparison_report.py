"""Offline report over saved experiment artifacts (no model calls, no network).

Reads the completed model comparison, the stage-judge validation (partial), the cross-lingual retrieval run and
the vision runs, and writes tables/plots/report.md into <comparison run>/report/. Every number comes from the
saved files; missing evaluations are reported as "not evaluated".

Usage: python -m evaluation.reports.model_comparison_report [--root data/experiments]
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from collections import Counter
from pathlib import Path

RUN = "model_comparison/compare_20261231_090941"
JUDGE_PARTIAL = "judge_validation/stage_judge_20261231_110736_PARTIAL_stopped_for_shutdown"
CROSSLINGUAL = "crosslingual/crosslingual_20261231_105820"
VISION_OK = "vision/vision_20261231_110550"
VISION_FAILED = "vision/vision_20261231_105652"


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    v = sorted(vals)
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 2)


def _mean(vals):
    return round(st.mean(vals), 4) if vals else None


def _score(v):
    """Criterion value: {"score": n, "valid": true} (judge.v1) or a bare number; invalid scores are excluded."""
    if isinstance(v, dict):
        return v.get("score") if v.get("valid") and isinstance(v.get("score"), (int, float)) else None
    return v if isinstance(v, (int, float)) else None


def model_rows(results: list[dict], metrics_by_model: dict) -> list[dict]:
    agg = {m["model_id"]: m for m in metrics_by_model.get("by_model", [])}
    out = []
    for model in dict.fromkeys(r["model_id"] for r in results):
        rs = [r for r in results if r["model_id"] == model]
        ok = [r for r in rs if r["status"] == "success"]
        f1 = [r["metrics"]["element_f1"] for r in ok if "element_f1" in (r.get("metrics") or {})]
        lat = [r["latency_s"] for r in ok if r.get("latency_s") is not None]
        judged = [r["judge"] for r in ok if (r.get("judge") or {}).get("status") == "ok" and (r["judge"].get("scores") or {})]
        jstat = Counter(((r.get("judge") or {}).get("status") or "not_run") if r["status"] == "success" else "no_output" for r in rs)
        invalid = sum(1 for r in ok if (r.get("judge") or {}).get("parse_error"))
        crit = sorted({k for j in judged for k in j["scores"]})
        a = agg.get(model, {})
        out.append({
            "model_id": model, "runs": len(rs), "success": len(ok),
            "rate_limited": sum(r["status"] == "rate_limited" for r in rs),
            "quality_failure": sum(r["status"] == "quality_failure" for r in rs),
            "other_failure": sum(r["status"] not in ("success", "rate_limited", "quality_failure") for r in rs),
            "element_f1_mean": _mean(f1), "element_f1_std": round(st.pstdev(f1), 4) if len(f1) > 1 else None,
            "evidence_verbatim_rate": a.get("evidence_verbatim_rate"), "terminology_exact_rate": a.get("terminology_exact_rate"),
            "hallucination_count": a.get("hallucination_count"),
            "consistency_gold_set_jaccard": a.get("consistency_gold_set_jaccard"),
            "consistency_element_name_jaccard": a.get("consistency_element_name_jaccard"),
            "latency_median_s": _pct(lat, 0.5), "latency_p90_s": _pct(lat, 0.9),
            "input_tokens_mean": _mean([r["input_tokens"] for r in ok if r.get("input_tokens") is not None]),
            "output_tokens_mean": _mean([r["output_tokens"] for r in ok if r.get("output_tokens") is not None]),
            "reasoning_tokens_mean": _mean([r["reasoning_tokens"] for r in ok if r.get("reasoning_tokens") is not None]),
            "cost_usd_total": round(sum(r.get("cost_usd") or 0 for r in rs), 6),
            "judge_valid": len(judged), "judge_invalid_json": invalid,
            "judge_status_counts": dict(jstat),
            **{f"judge_{c}": _mean([v for j in judged if (v := _score(j["scores"].get(c))) is not None]) for c in crit},
            "judge_valid_evaluations_in_metrics_file": a.get("judge_valid_evaluations"),
        })
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in r.items()})


def plots(rows: list[dict], out: Path) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    names = [r["model_id"].split("/")[-1].replace(":free", "") for r in rows]
    made = []
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    x = range(len(rows))
    ax[0].bar(x, [r["success"] for r in rows], label="success")
    ax[0].bar(x, [r["rate_limited"] for r in rows], bottom=[r["success"] for r in rows], label="rate limited (429)")
    ax[0].bar(x, [r["quality_failure"] for r in rows], bottom=[r["success"] + r["rate_limited"] for r in rows], label="quality failure")
    ax[0].set_title("Runs (of 12)"); ax[0].legend(fontsize=7)
    ax[1].bar(x, [r["latency_median_s"] or 0 for r in rows], label="median")
    ax[1].scatter(list(x), [r["latency_p90_s"] or 0 for r in rows], color="k", zorder=3, label="p90")
    ax[1].set_title("Latency of successful runs (s)"); ax[1].legend(fontsize=7)
    w = 0.38
    ax[2].bar([i - w / 2 for i in x], [r["output_tokens_mean"] or 0 for r in rows], w, label="output")
    ax[2].bar([i + w / 2 for i in x], [r["reasoning_tokens_mean"] or 0 for r in rows], w, label="reasoning (subset of output)")
    ax[2].set_title("Mean tokens per successful run"); ax[2].legend(fontsize=7)
    for a in ax:
        a.set_xticks(list(x)); a.set_xticklabels(names, fontsize=8)
    fig.tight_layout(); p = out / "comparison_overview.png"; fig.savefig(p, dpi=130); plt.close(fig); made.append(str(p))
    crit = [k for k in rows[0] if k.startswith("judge_") and k not in ("judge_valid", "judge_invalid_json", "judge_status_counts", "judge_valid_evaluations_in_metrics_file")]
    crit = list(dict.fromkeys(k for r in rows for k in r if k.startswith("judge_") and k not in ("judge_valid", "judge_invalid_json", "judge_status_counts", "judge_valid_evaluations_in_metrics_file")))
    if crit:
        fig, ax = plt.subplots(figsize=(10, 3.6))
        for i, r in enumerate(rows):
            vals = [r.get(c) for c in crit]
            ax.bar([j + i * 0.27 for j in range(len(crit))], [v if v is not None else 0 for v in vals], 0.27,
                   label=f"{names[i]} (n={r['judge_valid']} valid judge outputs)")
        ax.set_xticks([j + 0.27 for j in range(len(crit))]); ax.set_xticklabels([c[6:] for c in crit], rotation=20, fontsize=8)
        ax.set_title("Provisional LLM-judge scores (nemotron-3.5-super-vl, 0-2; not ground truth)"); ax.legend(fontsize=7)
        fig.tight_layout(); p = out / "judge_scores_provisional.png"; fig.savefig(p, dpi=130); plt.close(fig); made.append(str(p))
    return made


def md_table(rows: list[dict], cols: list[str]) -> str:
    def f(v):
        return "not evaluated" if v is None else (f"{v}" if not isinstance(v, dict) else ", ".join(f"{k}:{n}" for k, n in v.items()))
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(f(r.get(c)) for c in cols) + " |" for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/experiments")
    root = Path(ap.parse_args().root)
    run = root / RUN
    out = run / "report"
    out.mkdir(exist_ok=True)
    results = _jsonl(run / "results.jsonl")
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    rows = model_rows(results, json.loads((run / "metrics_by_model.json").read_text(encoding="utf-8")))
    write_csv(out / "model_comparison.csv", rows)
    (out / "model_comparison.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    failures = [{"model_id": r["model_id"], "case_id": r["case_id"], "rep": r["rep"], "status": r["status"],
                 "reason": ("HTTP 429 upstream rate limit" if "429" in str(r.get("error")) else
                            (r.get("metrics") or {}).get("parse_error") or str(r.get("error"))[:120])}
                for r in results if r["status"] != "success"]
    judge_fail = [{"model_id": r["model_id"], "case_id": r["case_id"], "rep": r["rep"], "judge_status": r["judge"].get("status"),
                   "reason": (r["judge"].get("parse_error") or str(r["judge"].get("error"))[:100])}
                  for r in results if r["status"] == "success" and (r.get("judge") or {}) and
                  (r["judge"].get("status") != "ok" or r["judge"].get("parse_error") or not r["judge"].get("scores"))]
    write_csv(out / "failures.csv", failures)
    write_csv(out / "judge_failures.csv", judge_fail or [{"note": "none"}])

    jv_path = root / JUDGE_PARTIAL / "summary_partial.json"
    jv = json.loads(jv_path.read_text(encoding="utf-8")) if jv_path.exists() else None
    cl_path = root / CROSSLINGUAL / "results.json"
    cl = json.loads(cl_path.read_text(encoding="utf-8"))["summary"] if cl_path.exists() else []
    write_csv(out / "crosslingual_summary.csv", cl or [{"note": "missing"}])
    vis = []
    vp = root / VISION_OK / "results.json"
    if vp.exists():
        v = json.loads(vp.read_text(encoding="utf-8"))
        for r in v["rows"]:
            for mode in ("no_text_hints", "with_text_hints"):
                s = r[mode].get("score") or {}
                vis.append({"model_id": v["model_id"], "case_id": r["case_id"], "mode": mode, "status": r[mode]["status"],
                            "label_precision": s.get("label_precision"), "label_recall": s.get("label_recall"),
                            "component_exact_match": s.get("component_exact_match"), "bbox_iou_mean": s.get("bbox_iou_mean"),
                            "ocr_confirmed": s.get("ocr_confirmed"), "latency_s": r[mode].get("latency_s"), "output_tokens": r[mode].get("output_tokens")})
    vf = root / VISION_FAILED / "results.json"
    vfail = json.loads(vf.read_text(encoding="utf-8")) if vf.exists() else None
    write_csv(out / "vision_summary.csv", vis or [{"note": "missing"}])
    pl = plots(rows, out)

    core = ["model_id", "runs", "success", "rate_limited", "quality_failure", "element_f1_mean", "element_f1_std",
            "consistency_gold_set_jaccard", "consistency_element_name_jaccard", "latency_median_s", "latency_p90_s",
            "input_tokens_mean", "output_tokens_mean", "reasoning_tokens_mean", "cost_usd_total"]
    jcols = ["model_id", "judge_valid", "judge_invalid_json", "judge_status_counts"] + \
        list(dict.fromkeys(k for r in rows for k in r if k.startswith("judge_") and k not in ("judge_valid", "judge_invalid_json", "judge_status_counts", "judge_valid_evaluations_in_metrics_file")))
    lines = [
        "# Model comparison report (generated offline from saved artifacts)", "",
        f"Source: `{run.as_posix()}` — task `{cfg['prompt_version']}`, cases {', '.join(cfg['cases'])}, {cfg['reps']} reps, "
        f"temperature {cfg['temperature']}, seed {cfg['seed']}, data classification `{cfg['data_classification']}`.", "",
        "## Generation", md_table(rows, core), "",
        "Consistency: `consistency_gold_set_jaccard` = agreement of matched gold elements across reps; "
        "`consistency_element_name_jaccard` = agreement of proposed names across reps; F1 std over successful runs.", "",
        "## Failures", md_table(failures, ["model_id", "case_id", "rep", "status", "reason"]), "",
        f"## Provisional LLM-judge scores (judge `{cfg['judge_model']}`, prompt `{cfg['judge_prompt']}`; label: llm_judge_not_ground_truth)",
        "Means over judge outputs that parsed with scores; scale 0-2. Runs without a valid judge output are excluded, not scored.", "",
        md_table(rows, jcols), "", "Judge failures:", md_table(judge_fail, ["model_id", "case_id", "rep", "judge_status", "reason"]) if judge_fail else "none", "",
        "## Stage-judge validation (PARTIAL, stopped for shutdown)",
        (f"`{jv_path.as_posix()}` — {jv['label']}. Records {jv['records']}, detection rate {jv['detection_rate']} "
         f"({json.dumps(jv['detection_by_kind'])}), false-alarm rate {jv['false_alarm_rate']} ({json.dumps(jv['false_alarm_by_kind'])}), "
         f"uncertainty {json.dumps(jv['uncertainty'])}." if jv else "not run"), "",
        "## Cross-lingual TR-EN retrieval (provisional author labels)", md_table(cl, ["method", "query_language", "queries", "hit_at_1", "hit_at_3", "mrr", "relevant_above_hard_negatives"]) if cl else "missing", "",
        "## Vision extraction on synthetic drawings", md_table(vis, list(vis[0].keys())) if vis else "missing", "",
        (f"Failed run `{VISION_FAILED}` ({vfail['model_id']}): all calls failed (provider 503 content-safety screening unavailable); no metrics." if vfail else ""), "",
        "## Plots", *[f"- `{Path(p).as_posix()}`" for p in pl],
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(out / "report.md"), "plots": pl, "models": [(r["model_id"], r["success"]) for r in rows]}, indent=1))


if __name__ == "__main__":
    main()
