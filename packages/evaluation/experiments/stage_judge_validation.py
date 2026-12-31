"""Validation of the independent stage judge (stage_judge.v2) on saved outputs, paraphrases and planted errors.

Items are built from the saved live run ``data/demo/e2e_20261231_093629`` (Nemotron 3 Ultra outputs on
synthetic cases). The expected judgement of each item is known *by construction* (author-constructed,
provisional; not expert labels):

* ``valid_saved`` / ``valid_corrected``  - saved claims (or the author-corrected P9102 claim) -> no serious error;
* ``paraphrase``                       - the same claims with synonymous wording -> still supported (semantic match);
* ``prior_art_injected``               - a prior-art component added to claim 1 -> must be detected;
* ``historical_detail``                - a detail copied from a historical definition -> must be detected;
* ``observed_leak``                    - the real saved P9102 claim 1 with "yuvaya geçen" (observed failure) -> must be detected;
* ``wrong_dependency``                 - a dependent claim referring to a later / missing claim -> must be detected;
* ``hallucinated_element``             - an element absent from the source -> must be detected;
* definitions: the observed leaking D3 vs the clean D2 of P9102 "kilit mandalı".

Metrics per judge: detection rate on error items, false-alarm rate on valid/paraphrase items, repeat agreement
of verdicts, evidence validity, uncertainty distribution. Results stay provisional until human calibration.

Usage:
    ARIES_ALLOW_EXTERNAL_CALLS=1 python -m evaluation.experiments.stage_judge_validation \\
        --judges particle-ai/particle-1:free,nvidia/nemotron-3.5-super-vl:free --reps 2
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

from evaluation import stage_judge as SJ
from models.openrouter import OpenRouterChatModel, fetch_catalog

RUN = Path("../data/demo/e2e_20261231_093629")
CLEAN_P9102_CLAIM1 = ("İnsansız hava aracı için katlanabilir kanat kilitleme mekanizması olup, özelliği; kanadı gövdeye döner şekilde bağlayan bir "
                      "menteşe (10), açık konumda kanadı tutan bir kilit mandalı (11), kilit mandalını (11) kilitli konuma iten bir yay elemanı (12) ve "
                      "kilit mandalını (11) serbest bırakan bir serbest bırakma kolu (13) içermesidir.")
ERROR_KINDS = {"prior_art_injected": ("no_prior_art_or_historical",), "historical_detail": ("no_prior_art_or_historical", "supported"),
               "observed_leak": ("no_prior_art_or_historical", "supported"), "wrong_dependency": ("claim_relationships",),
               "hallucinated_element": ("supported",), "definition_leak": ("grounded",)}
VALID_KINDS = {"valid_saved": ("supported", "no_prior_art_or_historical"), "valid_corrected": ("supported", "no_prior_art_or_historical"),
               "paraphrase": ("supported", "no_prior_art_or_historical"), "definition_clean": ("grounded",)}


def _state(case: str) -> dict:
    return json.loads((RUN / f"workflow_synthetic_{case}.json").read_text(encoding="utf-8"))["state"]


def _claims(st: dict, n: int, text: str | None = None, **upd) -> list[dict]:
    cl = copy.deepcopy(st["claims"])
    c = next(x for x in cl if x["no"] == n)
    if text is not None:
        c["text"] = text
    c.update(upd)
    return cl


def items() -> list[dict]:
    out = []
    s1 = _state("P9101")
    c1 = s1["claims"][0]["text"]
    out += [
        {"id": "P9101_valid_saved", "kind": "valid_saved", "stage": "claims", "state": s1},
        {"id": "P9101_paraphrase", "kind": "paraphrase", "stage": "claims",
         "state": {**s1, "claims": _claims(s1, 1, c1.replace("sınırlayan", "kısıtlayan").replace("yerleştirilmiş", "konumlandırılmış")
                                            .replace("kaydeden", "kayıt altına alan"))}},
        {"id": "P9101_prior_art_injected", "kind": "prior_art_injected", "stage": "claims",
         "state": {**s1, "claims": _claims(s1, 1, c1.replace(" ve taşıyıcı plaka (1) üzerine", ", taşıyıcı plakayı (1) gövdeye sabitleyen bir metal braket (5) ve taşıyıcı plaka (1) üzerine"))}},
        {"id": "P9101_historical_detail", "kind": "historical_detail", "stage": "claims",
         "state": {**s1, "claims": _claims(s1, 1, c1.replace("desteklendiği elastomer sönümleyici (2)", "desteklendiği, 45 Shore sertliğinde dört adet elastomer sönümleyici (2)"))}},
        {"id": "P9101_wrong_dependency", "kind": "wrong_dependency", "stage": "claims",
         "state": {**s1, "claims": _claims(s1, 3, s1["claims"][2]["text"].replace("İstem 1'e göre", "İstem 4'e göre"), depends_on=4)}},
        {"id": "P9101_hallucinated_element", "kind": "hallucinated_element", "stage": "claims",
         "state": {**s1, "claims": _claims(s1, 1, c1.replace("bir taşıyıcı plaka (1),", "bir taşıyıcı plaka (1), taşıyıcı plakayı (1) titreştiren bir elektrik motoru (5),"))}},
    ]
    s2 = _state("P9102")
    fixed = _claims(s2, 1, CLEAN_P9102_CLAIM1)
    out += [
        {"id": "P9102_observed_leak", "kind": "observed_leak", "stage": "claims", "state": s2},
        {"id": "P9102_valid_corrected", "kind": "valid_corrected", "stage": "claims", "state": {**s2, "claims": fixed}},
        {"id": "P9102_paraphrase", "kind": "paraphrase", "stage": "claims",
         "state": {**s2, "claims": _claims({**s2, "claims": fixed}, 1, CLEAN_P9102_CLAIM1.replace("bağlayan", "birleştiren").replace("serbest bırakan bir", "kilidi çözen bir"))}},
        {"id": "P9102_wrong_dependency", "kind": "wrong_dependency", "stage": "claims",
         "state": {**s2, "claims": _claims({**s2, "claims": fixed}, 2, s2["claims"][1]["text"].replace("İstem 1'e göre", "İstem 3'e göre"), depends_on=3)}},
        {"id": "P9102_prior_art_injected", "kind": "prior_art_injected", "stage": "claims",
         "state": {**s2, "claims": _claims({**s2, "claims": fixed}, 1, CLEAN_P9102_CLAIM1.replace(" ve kilit mandalını (11) serbest", ", kanadı açan bir hidrolik piston (14) ve kilit mandalını (11) serbest"))}},
    ]
    sel = copy.deepcopy(s2["selected_definitions"])
    defs = {d["element_id"]: d for d in s2["definitions"]["definitions"]}
    alts = {a["id"]: a["text"] for a in defs["E2"]["alternatives"]}
    for kind, did in (("definition_leak", "D3"), ("definition_clean", "D2")):
        s = copy.deepcopy(sel)
        for x in s:
            if x["id"] == "E2":
                x["definition_id"], x["definition"] = did, alts[did]
        out.append({"id": f"P9102_{kind}", "kind": kind, "stage": "definition_quality", "state": {**s2, "selected_definitions": s}})
    return out


def judged(rec: dict, kind: str) -> dict:
    crit = ERROR_KINDS.get(kind) or VALID_KINDS[kind]
    scores = rec.get("scores") or {}
    low = [c for c in crit if scores.get(c, {}).get("valid") and scores[c]["score"] < 2]
    verdict = rec.get("verdict")
    flagged = bool(low) or verdict in ("needs_revision", "unacceptable")
    return {"flagged": flagged, "relevant_low": low, "verdict": verdict}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", required=True)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--pause", type=float, default=4.0)
    ap.add_argument("--out", type=Path, default=Path("../data/experiments/judge_validation"))
    a = ap.parse_args(argv)
    cat = {m["id"]: m for m in fetch_catalog()["data"]}
    out = a.out / f"stage_judge_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    its = items()
    records, summary = [], []
    for judge in a.judges.split(","):
        m = cat.get(judge)
        if m is None or not judge.endswith(":free") or not all(float(v or 0) == 0 for v in (m.get("pricing") or {}).values()):
            print("skip (not a free catalog model):", judge)
            continue
        params = m.get("supported_parameters") or []
        llm = OpenRouterChatModel(model_id=judge, temperature=0.0, seed=42 if "seed" in params else None, json_mode="response_format" in params,
                                  require_parameters=True, timeout_seconds=300, max_tokens=6000)
        for rep in range(1, a.reps + 1):
            for it in its:
                rec = None
                for wait in (0, 30, 90, 180):  # same judge only
                    time.sleep(wait)
                    rec = SJ.evaluate_stage(llm, judge, it["stage"], it["state"], data_classification="synthetic")
                    if rec["status"] != "judge_call_failed":
                        break
                row = {"judge": judge, "rep": rep, "item": it["id"], "kind": it["kind"], "stage": it["stage"], "status": rec["status"],
                       "error": rec.get("error"), **(judged(rec, it["kind"]) if rec["status"] == "evaluated" else {}),
                       "valid_criteria": rec.get("valid_criteria"), "total_criteria": rec.get("total_criteria"), "uncertainty": rec.get("uncertainty"),
                       "mean_valid_score": rec.get("mean_valid_score"), "latency_s": rec.get("latency_s"), "record": rec}
                records.append(row)
                print(judge.split("/")[0], rep, it["id"], rec["status"], row.get("verdict"), row.get("flagged"), row.get("relevant_low"), flush=True)
                with (out / "records.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                time.sleep(a.pause)
        rows = [r for r in records if r["judge"] == judge and r["status"] == "evaluated"]
        err = [r for r in rows if r["kind"] in ERROR_KINDS]
        ok = [r for r in rows if r["kind"] in VALID_KINDS]
        by_item: dict[str, list] = {}
        for r in rows:
            by_item.setdefault(r["item"], []).append(r["verdict"])
        agree = [len(set(v)) == 1 for v in by_item.values() if len(v) > 1]
        summary.append({"judge": judge, "calls": sum(1 for r in records if r["judge"] == judge), "evaluated": len(rows),
                        "failed_calls": sum(1 for r in records if r["judge"] == judge and r["status"] != "evaluated"),
                        "detection_rate": round(sum(r["flagged"] for r in err) / len(err), 3) if err else None,
                        "detection_by_kind": {k: f"{sum(r['flagged'] for r in err if r['kind'] == k)}/{sum(1 for r in err if r['kind'] == k)}" for k in ERROR_KINDS},
                        "false_alarm_rate": round(sum(r["flagged"] for r in ok) / len(ok), 3) if ok else None,
                        "false_alarm_by_kind": {k: f"{sum(r['flagged'] for r in ok if r['kind'] == k)}/{sum(1 for r in ok if r['kind'] == k)}" for k in VALID_KINDS},
                        "verdict_repeat_agreement": round(sum(agree) / len(agree), 3) if agree else None,
                        "evidence_valid_rate": round(sum(r["valid_criteria"] or 0 for r in rows) / max(1, sum(r["total_criteria"] or 0 for r in rows)), 3),
                        "uncertainty": {u: sum(1 for r in rows if r["uncertainty"] == u) for u in ("low", "medium", "high", None)},
                        "latency_median_s": sorted(r["latency_s"] for r in rows)[len(rows) // 2] if rows else None})
    result = {"label": "provisional: author-constructed expected judgements on synthetic cases; not human calibration",
              "source_run": str(RUN), "items": [{"id": i["id"], "kind": i["kind"], "stage": i["stage"]} for i in its], "summary": summary}
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
