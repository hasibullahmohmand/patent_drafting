"""CLI: prepare real-patent experiments locally (no model calls, nothing leaves the machine).

    python -m evaluation.experiments.real_data_prep --split ../data/experiments/splits/davinci_split_v1.json

For every case of the split it records, under ``data/experiments/real_prep/<split>_<timestamp>/``:

* partition (development / held-out test) and the allowed model-input documents (disclosure form,
  research report) with sizes; final patents and other roles are listed as excluded inputs;
* the leakage policy and its audit (active family, held-out families, exact and near-duplicates);
* a leakage dry run: lexical retrieval for each auto-generated reference element name must return
  no excluded family and no near-duplicate (reference elements are used only as query strings
  here, never as model input);
* a check that the OpenRouter adapter refuses this corporate input before any network I/O;
* token and maximum-cost estimates for invention analysis with selected paid models, for a later,
  explicitly approved run. **No call is made.**
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from langchain_core.messages import HumanMessage

from agents import invention_analysis as IA
from evaluation.reports import write_excel_report
from graphs.drafting.sources import ALLOWED_INPUT_ROLES, LocalModelInputSource
from graphs.drafting.splits import case_ids, load_split, partition_of, policy_for
from models.base import ExternalCallBlocked
from models.env import REPO_ROOT
from models.openrouter import OpenRouterChatModel
from rag.retrieval.corpus import load_corpus
from rag.retrieval.langchain_retriever import CaseBoundRetriever, KnowledgeBaseIndex, LeakageViolation

CHARS_PER_TOKEN = 3.0
REPS = 3
MAX_OUTPUT_TOKENS = 16000


def _paid_prices(catalog_path: Path | None, ids: list[str]) -> dict:
    if not catalog_path or not catalog_path.exists():
        return {}
    cat = {m["id"]: m for m in json.loads(catalog_path.read_text(encoding="utf-8"))["data"]}
    return {i: (float(cat[i]["pricing"]["prompt"]), float(cat[i]["pricing"]["completion"])) for i in ids if i in cat}


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    p = argparse.ArgumentParser(prog="python -m evaluation.experiments.real_data_prep")
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--kb-dir", type=Path, default=REPO_ROOT / "data" / "processed")
    p.add_argument("--cases-dir", type=Path, default=REPO_ROOT / "data" / "processed" / "cases")
    p.add_argument("--references", type=Path, default=REPO_ROOT / "data" / "experiments" / "retrieval" / "lexical_baseline_seed42" / "benchmark" / "reference_elements.jsonl")
    p.add_argument("--catalog", type=Path, default=None, help="catalog snapshot for paid-model cost estimates")
    p.add_argument("--paid-models", default="", help="comma-separated exact paid model IDs to estimate (no calls)")
    p.add_argument("--near-dup-threshold", type=float, default=0.8)
    args = p.parse_args(argv)
    split = load_split(args.split)
    corpus = load_corpus(args.kb_dir / "definitions.jsonl")
    index = KnowledgeBaseIndex(corpus)
    by_id = {e.definition_id: e for e in corpus}
    source = LocalModelInputSource(args.cases_dir, corpus)
    docs = [json.loads(line) for line in (args.cases_dir / "case_documents.jsonl").read_text(encoding="utf-8").splitlines()]
    refs = [json.loads(line) for line in args.references.read_text(encoding="utf-8").splitlines()] if args.references.exists() else []
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = REPO_ROOT / "data" / "experiments" / "real_prep" / f"{split['split_id']}_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    paid_ids = [m for m in args.paid_models.split(",") if m]
    prices = _paid_prices(args.catalog, paid_ids)

    rows, totals = [], Counter()
    for cid in case_ids(split, "development") + case_ids(split, "test"):
        case = source.load(cid)
        policy = policy_for(cid, split, corpus, threshold=args.near_dup_threshold)
        inputs = [{"document_id": d["document_id"], "role": d["role"], "chars": len(d["text"]), "images": len(d.get("images", []))}
                  for d in case.documents if d["role"] in ALLOWED_INPUT_ROLES]
        case_docs = [d for d in docs if d["case_id"] == cid]
        excluded_roles = Counter(d["role"] for d in case_docs if d["role"] not in ALLOWED_INPUT_ROLES)
        names = sorted({r["patent_name"] or (r.get("excel_names") or [""])[0] for r in refs if r["case_id"] == cid} - {""})
        violations, returned = 0, 0
        for name in names:
            retriever = CaseBoundRetriever(index=index, method="R5_lexical_fusion", k=10, family_key=policy.active_family,
                                           held_out_texts=policy.protected_texts, element_name=name,
                                           excluded_families=policy.held_out_families, excluded_definition_ids=policy.near_duplicate_ids)
            try:
                hits = retriever.invoke(name)
                returned += len(hits)
                violations += sum(1 for h in hits if not policy.allows(by_id[h.metadata["definition_id"]]))
            except LeakageViolation:
                violations += 1
        try:  # must be refused before any network I/O (transport would raise if reached)
            def _no_network(*_a, **_k):
                raise AssertionError("network reached")
            OpenRouterChatModel(model_id="google/gemma-4-31b-it:free", allow_network=True, transport=_no_network).invoke(
                [HumanMessage("x")], data_classification=case.data_classification.value)
            external = "NOT_BLOCKED"
        except ExternalCallBlocked:
            external = "blocked_before_network"
        longest = max((i["chars"] for i in inputs), default=0)
        in_tokens = int((len(IA.SYSTEM_PROMPT) + min(longest, 12000)) / CHARS_PER_TOKEN)
        row = {"case_id": cid, "partition": partition_of(split, cid), "data_classification": case.data_classification.value,
               "model_input_documents": inputs, "input_roles": sorted({i["role"] for i in inputs}), "excluded_input_roles": dict(excluded_roles),
               "final_patents_excluded": excluded_roles.get("final_patent", 0), "leakage_audit": policy.audit,
               "held_out_families_excluded": sorted(policy.held_out_families), "near_duplicate_ids": len(policy.near_duplicate_ids),
               "leakage_dry_run": {"reference_names_queried": len(names), "results": returned, "violations": violations},
               "external_call_check": external, "estimated_input_tokens_per_call": in_tokens}
        rows.append(row)
        totals["cases"] += 1
        totals["violations"] += violations
        totals["calls"] += REPS if inputs else 0
        totals["input_tokens"] += (in_tokens * REPS) if inputs else 0

    estimate = {"assumptions": {"calls_per_case": REPS, "max_output_tokens_per_call": MAX_OUTPUT_TOKENS, "chars_per_token": CHARS_PER_TOKEN,
                                "input_truncated_at_chars": 12000, "task": IA.PROMPT_VERSION},
                "total_calls_per_model": totals["calls"], "total_input_tokens_per_model": totals["input_tokens"], "per_model": {}}
    for mid, (pin, pout) in prices.items():
        estimate["per_model"][mid] = {"usd_per_m_input": round(pin * 1e6, 4), "usd_per_m_output": round(pout * 1e6, 4),
                                      "max_cost_usd": round(totals["input_tokens"] * pin + totals["calls"] * MAX_OUTPUT_TOKENS * pout, 4),
                                      "typical_cost_usd_at_4k_output": round(totals["input_tokens"] * pin + totals["calls"] * 4000 * pout, 4)}
    manifest = {"split_id": split["split_id"], "created": stamp, "cases": rows, "leakage_violations_total": totals["violations"],
                "external_calls_made": 0, "requires_explicit_data_sharing_approval_before_any_external_call": True, "paid_estimate": estimate}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    write_excel_report(out / "real_prep.xlsx", {
        "cases": [{**{k: v for k, v in r.items() if k not in ("model_input_documents", "leakage_audit", "leakage_dry_run")},
                   **{f"leak_{k}": v for k, v in r["leakage_audit"].items()}, **{f"dry_{k}": v for k, v in r["leakage_dry_run"].items()},
                   "inputs": json.dumps(r["model_input_documents"])} for r in rows],
        "paid_estimate": [{"model_id": k, **v} for k, v in estimate["per_model"].items()]},
        notes=["Local preparation only. No model call was made; corporate content never left the machine."])
    print(json.dumps({"output_dir": str(out), "leakage_violations_total": totals["violations"],
                      "cases": [{k: r[k] for k in ("case_id", "partition", "input_roles", "final_patents_excluded", "near_duplicate_ids",
                                                   "external_call_check")} | {"audit": r["leakage_audit"], "dry_run": r["leakage_dry_run"]} for r in rows],
                      "paid_estimate": estimate}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
