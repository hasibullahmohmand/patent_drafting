"""Agent experiment runner, reports and the ground-truth annotation pilot (synthetic fixtures only)."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from openpyxl import load_workbook

from evaluation.annotation.ground_truth_pilot import PilotConfig, build_pilot, import_annotations, pool_candidates
from evaluation.experiments.agent_experiment import AgentExperiment, Arm, ExperimentDesignError, run_agent_experiment, validate_single_factor
from evaluation.reports import EXCEL_CELL_LIMIT, write_excel_report
from graphs.drafting.config import DraftingConfig
from models.base import ModelSpec
from models.catalog import candidate_spec

FAKE = ModelSpec("fake", "fake/oracle-v1")
BASE = DraftingConfig(extraction_model=FAKE, definition_model=FAKE)


# ---------------------------------------------------------------------------- experiment design
def test_single_factor_validation():
    ok = AgentExperiment("retrieval_ablation", "r", [Arm("a", BASE, "oracle"), Arm("b", replace(BASE, query_variant="E"), "oracle")])
    assert validate_single_factor(ok) == {"query_variant": ["A", "E"]}
    mixed = AgentExperiment("retrieval_ablation", "r", [Arm("a", BASE, "oracle"), Arm("b", replace(BASE, architecture="single_branch"), "oracle")])
    with pytest.raises(ExperimentDesignError, match="architecture"):
        validate_single_factor(mixed)
    with pytest.raises(ExperimentDesignError):
        validate_single_factor(AgentExperiment("prompt_ablation", "p", [Arm("a", BASE, "oracle"), Arm("b", BASE, "noisy")]))
    with pytest.raises(ExperimentDesignError):
        validate_single_factor(AgentExperiment("vibes", "x", [Arm("a", BASE)]))


def test_external_arms_refused_without_flag(tmp_path):
    spec = candidate_spec("google/gemma-4-31b-it")
    exp = AgentExperiment("model_comparison", "m", [Arm("g", DraftingConfig(extraction_model=spec, definition_model=spec))])
    with pytest.raises(ExperimentDesignError, match="external"):
        run_agent_experiment(exp, tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_estimate_only_makes_no_network_call(tmp_path, monkeypatch):
    monkeypatch.delenv("ARIES_ALLOW_EXTERNAL_CALLS", raising=False)
    spec = candidate_spec("google/gemma-4-31b-it")
    exp = AgentExperiment("model_comparison", "m", [Arm("g", DraftingConfig(extraction_model=spec, definition_model=spec))],
                          case_ids=["synthetic:P9101"], modes=("end_to_end",))
    summary = run_agent_experiment(exp, tmp_path / "run", estimate_only=True)
    est = summary["cost_estimate"]["g"]["per_model"]["google/gemma-4-31b-it"]
    assert est["calls"] > 0 and est["usd_worst_case"] >= est["usd_typical"] > 0


def test_fake_experiment_outputs_and_propagation(tmp_path):
    exp = AgentExperiment("model_comparison", "fake", [Arm("oracle", BASE, "oracle"),
                                                        Arm("noisy", replace(BASE, extraction_model=ModelSpec("fake", "fake/noisy-v1"),
                                                                             definition_model=ModelSpec("fake", "fake/noisy-v1")), "noisy")],
                          case_ids=["synthetic:P9101", "synthetic:P9104"])
    out = tmp_path / "run"
    summary = run_agent_experiment(exp, out)
    for name in ("config.json", "results.jsonl", "spans.jsonl", "traces.jsonl", "events.jsonl", "propagation.jsonl", "metrics_summary.json",
                 "evaluation_report.xlsx"):
        assert (out / name).exists(), name
    rows = {(r["arm"], r["case_id"], r["mode"], r["node"]): r for r in map(json.loads, (out / "results.jsonl").read_text(encoding="utf-8").splitlines())}
    assert all(r["runner_error"] is None for r in rows.values())
    assert rows[("oracle", "synthetic:P9101", "end_to_end", None)]["metrics"]["extraction"]["f1"] == 1.0
    assert rows[("noisy", "synthetic:P9101", "end_to_end", None)]["metrics"]["extraction"]["prior_art_leaks"] >= 1
    assert rows[("oracle", "synthetic:P9104", "end_to_end", None)]["condition_effective"] == "C"  # research report case
    assert summary["result_label"] == "synthetic_pilot_not_research_result"
    assert len((out / "propagation.jsonl").read_text(encoding="utf-8").splitlines()) == 4
    with pytest.raises(FileExistsError):
        run_agent_experiment(exp, out)
    wb = load_workbook(out / "evaluation_report.xlsx", read_only=True)
    assert {"summary", "per_case_metrics", "propagation", "validator_failures", "spans", "errors"} <= set(wb.sheetnames)


def test_excel_report_truncates_long_cells(tmp_path):
    p = write_excel_report(tmp_path / "r.xlsx", {"s": [{"a": "x" * (EXCEL_CELL_LIMIT + 50), "b": {"k": 1}}]})
    ws = load_workbook(p, read_only=True)["s"]
    value = list(ws.iter_rows(values_only=True))[1][0]
    assert value.endswith("[truncated]") and len(value) <= EXCEL_CELL_LIMIT + 20


# ---------------------------------------------------------------------------- annotation pilot
def _jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def pilot_inputs(tmp_path):
    ret, kb, cases = tmp_path / "ret", tmp_path / "kb", tmp_path / "cases"
    defs = [{"definition_id": f"def_{i:02d}", "element_name_normalized": n, "definition_text": f"{n} tanımı {i}", "patent_title": "sentetik başlık",
             "parent_project_code": f"P92{i:02d}", "quality_flags": []} for i, n in enumerate(["yay", "yay", "pim", "plaka", "vida", "somun", "kol", "mil"])]
    _jsonl(kb / "definitions.jsonl", defs)
    queries, refs, runs = [], [], {"R1_exact_name": [], "R2_bm25__A": [], "R5_lexical_only__A": []}
    for c in range(3):
        case = f"synthetic:P910{c}"
        for j, name in enumerate(["yay", "dişli", "kapak", "conta"]):
            qid, rid = f"pilot_{c}_{j}", f"ref_{c}_{j}"
            queries.append({"query_id": qid, "benchmark": "pilot_case_elements.v1", "element_name": name, "invention_title": "sentetik",
                            "technical_explanation": f"{name} açıklaması", "variant_texts": {}, "related_elements": [],
                            "metadata": {"case_id": case, "reference_element_id": rid, "explanation_scope": "case_level_features",
                                         "related_elements_source": "synthetic"}})
            refs.append({"reference_element_id": rid, "case_id": case, "patent_reference": str(j + 1), "patent_name": name, "excel_references": [],
                         "excel_names": [], "match_status": "matched_name", "flags": [], "specification_mentions": 1,
                         "verification_status": "auto_generated_unverified", "evidence": [{"source": "excel", "quote": f"{name} alıntı"}]})
            runs["R1_exact_name"].append({"query_id": qid, "ranking": [{"definition_id": "def_00", "score": 1.0}] if name == "yay" else []})
            runs["R2_bm25__A"].append({"query_id": qid, "ranking": [{"definition_id": f"def_{k:02d}", "score": 9 - k} for k in range(1, 7)]})
            runs["R5_lexical_only__A"].append({"query_id": qid, "ranking": [{"definition_id": f"def_{k:02d}", "score": 1 / (k + 1)} for k in (7, 6, 1, 0)]})
    queries.append({"query_id": "weak_0000", "benchmark": "weak_label_cross_family_name_match.v1", "element_name": "yay", "metadata": {}})
    _jsonl(ret / "benchmark" / "queries.jsonl", queries)
    _jsonl(ret / "benchmark" / "reference_elements.jsonl", refs)
    for m, rows in runs.items():
        _jsonl(ret / "human" / "pilot_runs" / f"{m}.jsonl", rows)
    _jsonl(cases / "case_documents.jsonl", [{"document_id": "d1", "case_id": "synthetic:P9100", "role": "final_patent", "block_count": 3}])
    _jsonl(cases / "research_features.jsonl", [{"feature_id": "f1", "case_id": "synthetic:P9100", "source_role": "research_report",
                                                "text": "sentetik özellik", "label": {"label": "current_invention", "rule": "r"}}])
    return PilotConfig(ret, kb, cases, tmp_path / "out", n_queries=6, max_candidates=5)


def test_pool_interleaves_methods_by_rank():
    runs = {"A": {"q": [{"definition_id": "a1"}, {"definition_id": "a2"}]}, "B": {"q": [{"definition_id": "b1"}, {"definition_id": "a1"}]}}
    pooled, prov = pool_candidates("q", runs, ["A", "B"], 3)
    assert pooled == ["a1", "b1", "a2"] and prov["a1"] == {"A": {"rank": 1, "score": None}, "B": {"rank": 2, "score": None}}


def test_pilot_is_blinded_deterministic_and_unjudged(pilot_inputs, tmp_path):
    manifest = build_pilot(pilot_inputs)
    assert manifest["n_queries_sampled"] == 6 and manifest["ground_truth_status"].startswith("empty")
    assert set(manifest["per_case_queries"]) == {"synthetic:P9100", "synthetic:P9101", "synthetic:P9102"}
    assert manifest["profiles"]["same_name_available"] > 0 and manifest["profiles"]["no_exact_name_hit"] > 0
    out = pilot_inputs.output_dir
    wb = load_workbook(out / "ground_truth_pilot_v1.xlsx", read_only=True)
    header = next(wb["retrieval_relevance"].iter_rows(values_only=True))
    assert not [h for h in header if any(t in h.lower() for t in ("method", "rank", "score", "retrieved", "specific"))]
    values = [r[header.index("relevance(0|1|2)")] for r in list(wb["retrieval_relevance"].iter_rows(values_only=True))[1:]]
    assert all(v in (None, "") for v in values)  # nothing pre-filled
    for sheet in ("research_features", "extracted_elements", "approved_elements", "reference_elements", "general_knowledge",
                  "case_specific_knowledge", "reference_documents"):
        assert sheet in wb.sheetnames
    key1 = (out / "_key" / "annotation_key_v1.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        build_pilot(pilot_inputs)
    build_pilot(replace(pilot_inputs, output_dir=tmp_path / "out2"))
    assert key1 == (tmp_path / "out2" / "_key" / "annotation_key_v1.jsonl").read_bytes()


def test_import_uses_only_filled_judgements(pilot_inputs, tmp_path):
    build_pilot(pilot_inputs)
    out = pilot_inputs.output_dir
    wb = load_workbook(out / "ground_truth_pilot_v1.xlsx")
    ws = wb["retrieval_relevance"]
    header = [c.value for c in ws[1]]
    g, a = header.index("relevance(0|1|2)") + 1, header.index("annotator") + 1
    ws.cell(row=2, column=g, value=2)
    ws.cell(row=2, column=a, value="A1")
    ws.cell(row=3, column=g, value=0)
    ws.cell(row=3, column=a, value="A1")
    ws.cell(row=4, column=g, value=7)
    ws.cell(row=4, column=a, value="A1")
    ws.cell(row=5, column=g, value=1)  # no annotator -> rejected
    wb.save(out / "filled.xlsx")
    report = import_annotations(out / "filled.xlsx", out / "_key" / "annotation_key_v1.jsonl", tmp_path / "imp")
    assert report["judged_items"] == 2 and len(report["problems"]) == 2
    qrels = json.loads((tmp_path / "imp" / "human_qrels_v1.json").read_text(encoding="utf-8"))
    assert sum(len(v) for v in qrels.values()) == 2
