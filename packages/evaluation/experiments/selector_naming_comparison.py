"""Controlled replay: does Particle-1 improve definition selection and element naming over Nemotron 3 Ultra?

Only saved inputs are reused (no new generation of alternatives, no benchmark rerun):

* Definition selection - the alternatives saved by the acceptance session (synthetic P9102, includes one known
  historical-detail alternative) and by the completed model comparison (Ultra rep 1, synthetic P9101-P9104).
  Both selector models get the identical selection prompt; the saved in-context Ultra recommendation is kept as a
  third, zero-cost baseline.
* Element naming - the exact saved element_naming.v2 prompts of the two clean P9102 sessions are replayed with
  Particle-1; Ultra's saved responses are re-validated with the same deterministic normalizer.

Evaluation: an independent judge (Super VL; differs from both selectors and from the generator) scores every
alternative blind - it never sees which model chose what - plus deterministic lexical grounding. All inputs are
synthetic; only explicit ``:free`` model ids; no fallback routing. Judge labels are provisional.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from agents import element_naming as NM
from agents.json_output import parse_json_object
from evaluation.benchmarks import synthetic_cases as SC
from graphs.drafting import grounding as G
from graphs.drafting.e2e import AgentFailed, call_agent
from models.cache import ResponseCache
from models.openrouter import OpenRouterChatModel, fetch_catalog

GENERATOR = "nvidia/nemotron-3-ultra-550b-a55b:free"
CHALLENGER = "particle-ai/particle-1:free"
JUDGE = "nvidia/nemotron-3.5-super-vl:free"
ROOT = Path(__file__).resolve().parents[3]
ACCEPT = ROOT / "data/runs/live/live_20261231_111211_7d70dc/workflow_upload_doc_63bb8d1eda.json"
NAMING_SESSIONS = [ACCEPT, ROOT / "data/runs/live/live_20261231_102440_dd4f78/workflow_synthetic_P9102.json"]
COMPARE = ROOT / "data/experiments/model_comparison/compare_20261231_090941/responses/nvidia__nemotron-3-ultra-550b-a55b_free"

SEL_VERSION = "definition_selector_experiment.v1"
SEL_SYSTEM = """You select one definition per patent element. Use only SOURCE TEXT (the current invention) as truth.
Rules: never select an alternative that contains a structural or functional detail absent from SOURCE TEXT, even if it sounds
technically plausible; among supported alternatives prefer the one that is technically correct and suitable for claims.
Return JSON only: {"selections": [{"element_id": "E1", "definition_id": "D1|D2|D3", "reason": "<=25 words"}]}"""
SEL_KEYS = ("selections",)

JUDGE_VERSION = "selection_judge.v1"
JUDGE_SYSTEM = """You are an independent evaluator. You did not write these definitions. Score EVERY alternative against SOURCE TEXT.
Criteria (integer 0-2 each): grounded (every detail is supported by SOURCE TEXT; 0 if any detail is absent from it),
technically_correct, claim_suitable. For each alternative give "evidence": one short verbatim quote (<=15 words) copied from
SOURCE TEXT, and "unsupported_details": details not found in SOURCE TEXT ([] if none). Do not rewrite definitions.
Return JSON only: {"scores": [{"element_id": "E1", "definition_id": "D1", "grounded": 0, "technically_correct": 0,
"claim_suitable": 0, "evidence": "...", "unsupported_details": []}]}"""
JUDGE_KEYS = ("scores",)
CRITERIA = ("grounded", "technically_correct", "claim_suitable")


def llm(model_id: str, catalog: dict) -> OpenRouterChatModel:
    entry = next((m for m in catalog["data"] if m["id"] == model_id), None)
    if entry is None or not model_id.endswith(":free"):
        raise SystemExit(f"{model_id}: not in catalog or not an explicit :free id")
    p = entry.get("supported_parameters") or []
    return OpenRouterChatModel(model_id=model_id, temperature=0.0, seed=42 if "seed" in p else None, json_mode="response_format" in p,
                               reasoning_effort="low" if "reasoning" in p else None, require_parameters=True, timeout_seconds=300)


def invoke(model, **kw) -> tuple[dict | None, dict]:
    errors = []
    for wait in (0, 30, 90):  # same model only: transient provider errors are retried, never routed elsewhere
        time.sleep(wait)
        try:
            parsed, call = call_agent(model, classification="synthetic", cache=ResponseCache(), config=None, **kw)
            return parsed, {**call, "retry_errors": errors}
        except (AgentFailed, RuntimeError) as exc:
            errors.append(str(exc)[:300])
    return None, {"status": "failed", "retry_errors": errors}


def selection_items() -> list[dict]:
    """Saved alternatives: one item per case, elements with D1-D3 and the saved in-context Ultra recommendation."""
    st = json.loads(ACCEPT.read_text(encoding="utf-8"))["state"]
    hist = [h.get("text", "") for hits in (st["retrieval"].get("by_element") or {}).values() for h in hits]
    els = {e["id"]: e for e in st["extraction"]["elements"]}
    items = [{"case": "acceptance:synthetic_P9102", "source": st["analysis"]["invention_text"], "title": st.get("title"), "historical": hist,
              "elements": [{"element_id": d["element_id"], "name": els.get(d["element_id"], {}).get("name"), "ref": els.get(d["element_id"], {}).get("ref"),
                            "alternatives": {a["id"]: a["text"] for a in d["alternatives"]}, "saved_recommendation": d.get("recommended")}
                           for d in st["definitions"]["definitions"]]}]
    texts = {c.case_id: c for c in SC.CASES}
    for f in sorted(COMPARE.glob("*_rep1.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if r.get("status") != "success" or not r.get("parsed"):
            continue
        c = texts[r["case_id"]]
        items.append({"case": r["case_id"], "source": c.text, "title": c.title, "historical": [],
                      "elements": [{"element_id": e["element_id"], "name": e.get("original_name"), "ref": e.get("reference"),
                                    "alternatives": {a["definition_id"]: a["text"] for a in e.get("alternative_definitions") or []},
                                    "saved_recommendation": e.get("recommended_definition_id")}
                                   for e in r["parsed"].get("physical_elements") or [] if e.get("alternative_definitions")]})
    return items


def sel_user(item: dict) -> str:
    els = [{"element_id": e["element_id"], "name": e["name"], "ref": e["ref"], "alternatives": e["alternatives"]} for e in item["elements"]]
    return f"SOURCE TEXT:\n{item['source']}\n\nELEMENTS:\n{json.dumps(els, ensure_ascii=False)}"


def lexical(item: dict, text: str) -> dict:
    support = G.support_vocabulary(item["source"], item["title"], [{"term": e["name"], "name": e["name"]} for e in item["elements"] if e["name"]])
    r = G.classify(text, support, G.vocabulary(*item["historical"]))
    return {"historical_only": r["historical_only"], "ungrounded": r["ungrounded"]}


def judge_validate(parsed: dict | None, item: dict) -> dict:
    out = {}
    src = " ".join(item["source"].split()).casefold()
    for s in (parsed or {}).get("scores") or []:
        if not isinstance(s, dict):
            continue
        key = (s.get("element_id"), s.get("definition_id"))
        ev = str(s.get("evidence") or "")
        ok = all(isinstance(s.get(c), int) and 0 <= s[c] <= 2 for c in CRITERIA) and bool(ev) and " ".join(ev.split()).casefold() in src
        out[key] = {**{c: s.get(c) for c in CRITERIA}, "valid": ok, "evidence": ev, "unsupported_details": s.get("unsupported_details") or []}
    return out


def naming_metrics(naming: dict, issues: list[str]) -> dict:
    alts = [a for n in naming["names"].values() for a in n["alternatives"]]
    return {"alternatives": len(alts), "historical_accepted": sum(a["basis"] == "historical" for a in alts),
            "rejected": sum(len(n["rejected"]) for n in naming["names"].values()), "issues": len(issues),
            "metal_braket_for_mentese": any("braket" in a["name"].casefold() for i, n in naming["names"].items()
                                            if "mente" in (n["original_name"] or "").casefold() for a in n["alternatives"]),
            "names": {i: [a["name"] for a in n["alternatives"]] for i, n in naming["names"].items()}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data/experiments/selector_comparison")
    a = ap.parse_args(argv)
    catalog = fetch_catalog()
    models = {m: llm(m, catalog) for m in (GENERATOR, CHALLENGER)}
    judge = llm(JUDGE, catalog)
    out = a.out / f"selector_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    rec = (out / "records.jsonl").open("a", encoding="utf-8")

    def log(row: dict) -> None:
        rec.write(json.dumps(row, ensure_ascii=False) + "\n")
        rec.flush()

    # ---- definition selection
    sel_rows = []
    for item in selection_items():
        picks = {"saved_ultra_in_context": {e["element_id"]: e["saved_recommendation"] for e in item["elements"]}}
        for mid, model in models.items():
            parsed, call = invoke(model, agent="definition_selector", prompt_version=SEL_VERSION, system=SEL_SYSTEM, user=sel_user(item),
                                  budget=3000, required=SEL_KEYS)
            picks[mid] = {s.get("element_id"): s.get("definition_id") for s in (parsed or {}).get("selections") or [] if isinstance(s, dict)}
            log({"task": "selection", "case": item["case"], "model": mid, "status": "ok" if parsed else "failed", "parsed": parsed,
                 "call": {k: call.get(k) for k in ("span_id", "latency_s", "output_tokens", "reasoning_tokens", "model_id_returned", "retry_errors", "raw_output")}})
            print(item["case"], mid, picks[mid], flush=True)
        jitems = [{"element_id": e["element_id"], "name": e["name"], "alternatives": e["alternatives"]} for e in item["elements"]]
        jparsed, jcall = invoke(judge, agent="selection_judge", prompt_version=JUDGE_VERSION, system=JUDGE_SYSTEM,
                                user=f"SOURCE TEXT:\n{item['source']}\n\nALTERNATIVES:\n{json.dumps(jitems, ensure_ascii=False)}", budget=6000, required=JUDGE_KEYS)
        jscores = judge_validate(jparsed, item)
        log({"task": "selection_judge", "case": item["case"], "model": JUDGE, "status": "ok" if jparsed else "failed", "parsed": jparsed,
             "call": {k: jcall.get(k) for k in ("span_id", "latency_s", "output_tokens", "retry_errors", "raw_output")}})
        for e in item["elements"]:
            for arm, p in picks.items():
                did = p.get(e["element_id"])
                text = e["alternatives"].get(did)
                j = jscores.get((e["element_id"], did)) if did else None
                sel_rows.append({"case": item["case"], "element_id": e["element_id"], "arm": arm, "definition_id": did, "text": text,
                                 "lexical": lexical(item, text) if text else None, "judge": j})
    # ---- element naming replay
    name_rows = []
    for path in NAMING_SESSIONS:
        st = json.loads(path.read_text(encoding="utf-8"))["state"]
        saved = next(c for c in st["calls"] if c["agent"] == "element_naming")
        elements, retrieved = st["extraction"]["elements"], st["retrieval"]["by_element"]
        prior, text = st["extraction"].get("excluded_prior_art") or [], st["input_document"]["text"]
        results = {"saved_ultra": parse_json_object(saved["raw_output"], NM.REQUIRED_KEYS)}
        parsed, call = invoke(models[CHALLENGER], agent="element_naming", prompt_version=NM.PROMPT_VERSION, system=saved["system_prompt"],
                              user=saved["user_input"], budget=6000, required=NM.REQUIRED_KEYS)
        log({"task": "naming", "session": path.parent.name, "model": CHALLENGER, "status": "ok" if parsed else "failed", "parsed": parsed,
             "call": {k: call.get(k) for k in ("span_id", "latency_s", "output_tokens", "reasoning_tokens", "retry_errors", "raw_output")}})
        results[CHALLENGER] = parsed
        for arm, p in results.items():
            if p is None:
                name_rows.append({"session": path.parent.name, "arm": arm, "status": "failed"})
                continue
            naming, issues = NM.normalize(p, elements, retrieved, text, prior_art=prior)
            name_rows.append({"session": path.parent.name, "arm": arm, "status": "ok", **naming_metrics(naming, issues), "issue_list": issues})
            print(path.parent.name, arm, name_rows[-1]["names"], flush=True)
    # ---- summary (only valid judge scores are averaged; missing ones are counted, never imputed)
    summary = {"label": "llm_judge_provisional_not_ground_truth", "judge": JUDGE, "selectors": [GENERATOR, CHALLENGER], "by_arm": {}, "naming": name_rows}
    for arm in sorted({r["arm"] for r in sel_rows}):
        rows = [r for r in sel_rows if r["arm"] == arm]
        valid = [r["judge"] for r in rows if r["judge"] and r["judge"]["valid"]]
        summary["by_arm"][arm] = {
            "selections": len(rows), "missing_selection": sum(r["text"] is None for r in rows),
            "lexical_historical_only_selected": sum(bool(r["lexical"] and r["lexical"]["historical_only"]) for r in rows),
            "judge_valid": len(valid), **{f"judge_{c}_mean": round(statistics.mean(v[c] for v in valid), 3) if valid else None for c in CRITERIA},
            "known_leak_E2_choice": next((r["definition_id"] for r in rows if r["case"].startswith("acceptance") and r["element_id"] == "E2"), None)}
    (out / "selections.json").write_text(json.dumps(sel_rows, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary["by_arm"], ensure_ascii=False, indent=1))
    print("out:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
