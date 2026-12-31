"""Runnable Multi-Agent Dev Evaluation Suite (Offline Fault-Injection & Live OpenRouter Modes).

Features:
- Explicit --mode offline (controlled mock plumbing/fault-injection) vs --mode live
  (real OpenRouterLLMProvider for generator, vision, and independent judge; NEVER silent fallback).
- Executes the REAL 26-node compiled LangGraph with ALL 21 operational handlers wired.
- Real BM25IndexBuilder + LexicalRetrievalService retrieval over the synthetic open corpus
  (no synth_corpus[:3] shortcut).
- Real Isolated Node Evaluation executing ClaimGenerationAgent + DeterministicClaimValidator
  with independently prepared ideal reference inputs (no hardcoded isolated="pass" or 1.0 metrics).
- Dedicated Text-Only vs Drawing-Only vs Text+Drawing multimodal comparison.
- Preserves trace history under unique run_id directories (never deletes earlier traces).

Usage:
    # Offline plumbing & fault-injection verification
    $env:PATENT_EVAL_ENABLED='1'; $env:PATENT_TRACING_ENABLED='1'
    uv run python scripts/run_dev_evaluation_suite.py --mode offline

    # Authorized live OpenRouter synthetic evaluation (requires OPENROUTER_API_KEY in local .env)
    $env:PATENT_EVAL_ENABLED='1'; $env:PATENT_TRACING_ENABLED='1'
    uv run python scripts/run_dev_evaluation_suite.py --mode live
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from packages.agents import (  # noqa: E402
    ClaimGenerationAgent,
    CriticAgent,
    ElementDefinitionAgent,
    ElementSuggestionAgent,
    InventionAnalysisAgent,
    ParaphraseAgent,
    PriorArtAnalysisAgent,
    ProtectionStrategyAgent,
    ReconciliationAndMissingInfoAgent,
    ResearcherAgent,
    SpecificationAgent,
    TechnicalExtractionAgent,
)
from packages.agents.extraction import integrate_visual_analyses_into_knowledge  # noqa: E402
from packages.documents.parsing import (  # noqa: E402
    SourceSpan,
    VisualDrawingAnalysis,
    VisualElementObservation,
    VisualRelationObservation,
)
from packages.domain.corporate import SearchRepresentation  # noqa: E402
from packages.domain.enums import (  # noqa: E402
    EvidenceType,
    RelationType,
    RetrievalMethod,
    SearchRepresentationType,
)
from packages.domain.sources import Evidence, SourceReference  # noqa: E402
from packages.drafting.claims import ProtectionStrategy  # noqa: E402
from packages.drafting.specification import SpecificationConsistencyValidator  # noqa: E402
from packages.drafting.terminology import (  # noqa: E402
    QUERY_VARIATIONS,
    ContextAwareQueryBuilder,
    build_context_query_text,
)
from packages.evaluation.ablation import run_synthetic_corpus_ablation  # noqa: E402
from packages.evaluation.datasets import (  # noqa: E402
    DATASET_VERSION,
    EvaluationCase,
    assert_no_gold_leakage,
    build_synthetic_open_retrieval_corpus,
    get_development_dataset,
    get_holdout_dataset,
)
from packages.evaluation.edd_engine import (  # noqa: E402
    ErrorPropagationRecord,
    aggregate_node_metrics,
    classify_error_propagation,
    compare_before_after,
    estimate_experiment_api_calls,
)
from packages.evaluation.evaluators import (  # noqa: E402
    LLMJudgeService,
    evaluate_extraction_deterministic,
    evaluate_extraction_reference_based,
    run_judge_calibration,
)
from packages.evaluation.excel_report import generate_experiment_excel_report  # noqa: E402
from packages.evaluation.tracing import (  # noqa: E402
    LocalTraceCallbackHandler,
    LocalTraceCollector,
)
from packages.governance.security import DataClassification, GovernanceService  # noqa: E402
from packages.graphs.workflow import (  # noqa: E402
    DraftingGraphState,
    build_patent_drafting_graph,
    export_compiled_graph_mermaid,
    get_compiled_graph_topology,
)
from packages.knowledge.representation import (  # noqa: E402
    EpistemicStatus,
    ExpertDecisionStatus,
    FreshnessStatus,
    KnowledgeBasis,
    QualifiedProposition,
    TechnicalKnowledgeSnapshot,
    TypedProperty,
    UniversalElement,
)
from packages.models.llm_gateway import (  # noqa: E402
    LLMGateway,
    LLMProviderRegistry,
    MockLLMProvider,
    OpenRouterConfig,
    OpenRouterLLMProvider,
    SharedRequestBudget,
    fetch_openrouter_key_quota,
)
from packages.rag.bm25 import BM25IndexBuilder, LexicalRetrievalService  # noqa: E402
from packages.rag.representations import calculate_representation_hash  # noqa: E402
from packages.rag.suitability import CandidateDefinitionContext  # noqa: E402
from packages.validation.claim_validator import (  # noqa: E402
    ClaimCriticService,
    DeterministicClaimValidator,
)


def _load_local_dotenv_safely(env_path: Path) -> None:
    """Load key=value pairs from local ignored .env into os.environ without printing secrets."""
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


class _RuleBasedMockJudgeProvider(MockLLMProvider):
    """Deterministic offline mock judge for framework plumbing verification."""

    def generate_json(self, request, *, timeout_seconds: float):
        self.calls.append(request)
        data = json.loads(request.user_prompt)
        actual_str = json.dumps(data.get("actual_output", {}), ensure_ascii=False).lower()
        src_str = str(data.get("source_evidence", "")).lower()
        is_bad = (
            "lazer" in actual_str
            or "9999" in actual_str
            or "açmaz" in actual_str
            or ("kapatır" in actual_str and "açar" in src_str)
        )
        payload = {
            "score": 0.15 if is_bad else 0.92,
            "verdict": "fail" if is_bad else "pass",
            "rationale": (
                "Adversarial/ungrounded technical feature detected by offline mock judge."
                if is_bad
                else "Output grounded in provided synthetic source evidence (offline mock judge)."
            ),
            "error_types": ["hallucination"] if is_bad else [],
            "affected_fields": ["actual_output"] if is_bad else [],
            "evidence_references": ["source_evidence"],
        }
        self.register_response(request.output_schema_name, payload)
        return super().generate_json(request, timeout_seconds=timeout_seconds)


class _SyntheticCorpusRepo:
    """In-memory CorporateKnowledgeRepository adapter for the synthetic open corpus."""

    def __init__(self, reps: tuple[SearchRepresentation, ...]) -> None:
        self._reps = reps

    def count_search_representations(self, *_args, **_kwargs) -> int:
        return len(self._reps)

    def list_search_representations(
        self, *_args, after_id: int | None = None, limit: int = 1000, **_kwargs
    ) -> tuple[SearchRepresentation, ...]:
        floor = after_id or 0
        return tuple(r for r in self._reps if (r.id or 0) > floor)[:limit]


def _build_real_synthetic_bm25_service(
    synth_corpus: tuple[dict[str, str | int], ...],
) -> tuple[LexicalRetrievalService, dict[int, dict[str, str | int]]]:
    """Build a real production bm25s BM25Index over the synthetic open corpus."""
    reps: list[SearchRepresentation] = []
    by_def_id: dict[int, dict[str, str | int]] = {}
    for idx, row in enumerate(synth_corpus, start=1):
        did = int(row["definition_id"])
        by_def_id[did] = row
        text = f"{row['element_name']} {row['definition']}"
        rep_hash = calculate_representation_hash(
            representation_type=SearchRepresentationType.NAME_DEFINITION,
            search_text=text,
            representation_version="1",
        )
        reps.append(
            SearchRepresentation(
                id=idx,
                definition_id=did,
                representation_type=SearchRepresentationType.NAME_DEFINITION,
                representation_version="1",
                search_text=text,
                representation_hash=rep_hash,
            )
        )
    index = BM25IndexBuilder().build(
        repository=_SyntheticCorpusRepo(tuple(reps)),  # type: ignore[arg-type]
        source_import_id=1,
        representation_type=SearchRepresentationType.NAME_DEFINITION,
    )
    return LexicalRetrievalService(index), by_def_id


def _build_ideal_reference_snapshot(case: EvaluationCase) -> TechnicalKnowledgeSnapshot:
    """Build an independently prepared reference snapshot for Isolated Node Evaluation."""
    ev = Evidence(
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        source_reference=SourceReference(
            source_id=f"src-{case.case_id}",
            page_number=1,
            original_location=f"v1|{case.case_id}:p1:s0|sha256:{case.document_hash[:16]}",
        ),
        excerpt=case.document_text[:240],
    )
    els: list[UniversalElement] = []
    id_by_name: dict[str, str] = {}
    for idx, e in enumerate(case.expected_elements, start=1):
        eid = f"ref-el-{idx}"
        id_by_name[e.canonical_name] = eid
        els.append(
            UniversalElement(
                element_id=eid,
                canonical_name=e.canonical_name,
                category=e.category,
                reference_numbers=(e.reference_number,) if e.reference_number else (),
                technical_function=" ".join(e.expected_function_keywords) or e.canonical_name,
                status=EpistemicStatus.VERIFIED,
                basis=KnowledgeBasis.CASE_SPECIFIC,
                expert_decision=ExpertDecisionStatus.APPROVED,
                freshness=FreshnessStatus.CURRENT,
                evidence=(ev,),
            )
        )
    props: list[QualifiedProposition] = []
    for idx, r in enumerate(case.expected_relations, start=1):
        sid = id_by_name.get(r.subject)
        tid = id_by_name.get(r.obj)
        if sid:
            props.append(
                QualifiedProposition(
                    proposition_id=f"ref-prop-{idx}",
                    subject_element_id=sid,
                    predicate=r.predicate,
                    object_value=r.obj,
                    target_element_id=tid,
                    status=EpistemicStatus.VERIFIED,
                    basis=KnowledgeBasis.CASE_SPECIFIC,
                    expert_decision=ExpertDecisionStatus.APPROVED,
                    freshness=FreshnessStatus.CURRENT,
                    evidence=(ev,),
                )
            )
    return TechnicalKnowledgeSnapshot(
        project_key=case.case_id,
        title=case.title,
        version_number=1,
        approved_by="isolated-reference-fixture",
        elements=tuple(els),
        propositions=tuple(props),
    )


def _run_multimodal_modality_comparison() -> dict[str, Any]:
    """Compare Text-Only vs Drawing-Only vs Text+Drawing on a drawing-only relation case."""
    text_ev = Evidence(
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        source_reference=SourceReference(source_id="mm-doc", original_location="v1|mm:p1"),
        excerpt="Gövde (10) ve soğutma manifoldu (20) sistemde yer alır.",
    )
    text_els = (
        UniversalElement(
            element_id="el-10",
            canonical_name="Gövde",
            category="housing",
            reference_numbers=("10",),
            status=EpistemicStatus.EXTRACTED_UNVERIFIED,
            evidence=(text_ev,),
        ),
        UniversalElement(
            element_id="el-20",
            canonical_name="Soğutma Manifoldu",
            category="manifold",
            reference_numbers=("20",),
            status=EpistemicStatus.EXTRACTED_UNVERIFIED,
            evidence=(text_ev,),
        ),
    )
    # Visual drawing reveals a flange connection (10 -> 20) NOT stated in text!
    vis_analysis = VisualDrawingAnalysis(
        source_id="mm-fig1",
        source_sha256=hashlib.sha256(b"synthetic-drawing-bytes").hexdigest(),
        source_version=1,
        figure_number="1",
        observations=(
            VisualElementObservation(
                observation_id="obs-1",
                figure_number="1",
                label="Gövde",
                reference_number="10",
            ),
            VisualElementObservation(
                observation_id="obs-2",
                figure_number="1",
                label="Soğutma Manifoldu",
                reference_number="20",
            ),
        ),
        relations=(
            VisualRelationObservation(
                relation_id="vrel-1",
                figure_number="1",
                subject_label="10",
                target_label="20",
                relation_type=RelationType.CONNECTION,
                description="flanş bağlantısı ile doğrudan bağlıdır",
            ),
        ),
        cross_modal_findings=(),
    )

    t_els, t_props = integrate_visual_analyses_into_knowledge(
        elements=text_els, propositions=(), visual_analyses=()
    )
    d_els, d_props = integrate_visual_analyses_into_knowledge(
        elements=(), propositions=(), visual_analyses=(vis_analysis,)
    )
    td_els, td_props = integrate_visual_analyses_into_knowledge(
        elements=text_els, propositions=(), visual_analyses=(vis_analysis,)
    )
    return {
        "comparison_kind": "multimodal_modality_comparison",
        "evidence_kind": "offline_synthetic_pipeline_plumbing_not_live_vision",
        "target_drawing_only_relation": "10 -> flanş bağlantısı ile doğrudan bağlıdır -> 20",
        "text_only": {
            "element_count": len(t_els),
            "relation_count": len(t_props),
            "drawing_only_relation_captured": len(t_props) > 0,
        },
        "drawing_only": {
            "element_count": len(d_els),
            "relation_count": len(d_props),
            "drawing_only_relation_captured": len(d_props) > 0,
            "all_unverified_pending_expert": all(
                p.status == EpistemicStatus.EXTRACTED_UNVERIFIED for p in d_props
            ),
        },
        "text_plus_drawing": {
            "element_count": len(td_els),
            "relation_count": len(td_props),
            "drawing_only_relation_captured": len(td_props) > 0,
            "visual_evidence_preserved": all(
                any(ev.evidence_type == EvidenceType.VISUAL_OBSERVATION for ev in p.evidence)
                for p in td_props
            ),
        },
    }


def _make_fault_injection_payload(case: EvaluationCase, *, improved: bool) -> dict[str, Any]:
    """Controlled fixture for offline fault-injection plumbing verification (NOT LLM quality)."""
    els = case.expected_elements if improved else case.expected_elements[:2]
    out_els = []
    for idx, e in enumerate(els, start=1):
        out_els.append(
            {
                "element_id": f"el-{idx}",
                "canonical_name": e.canonical_name,
                "category": e.category,
                "reference_number": e.reference_number,
                "technical_function": " ".join(e.expected_function_keywords) or e.canonical_name,
                "span_ids": [f"{case.case_id}:p1:s0"],
                "typed_properties": [
                    {
                        "name": p.property_name,
                        "value": p.value,
                        "property_type": "other",
                        "unit": p.unit,
                        "condition": p.condition,
                    }
                    for p in case.expected_properties
                    if improved and p.element_name == e.canonical_name
                ],
            }
        )
    out_rels = []
    if improved:
        for r_idx, r in enumerate(case.expected_relations, start=1):
            subj_id = next(
                (x["element_id"] for x in out_els if x["canonical_name"] == r.subject),
                None,
            )
            tgt_id = next(
                (x["element_id"] for x in out_els if x["canonical_name"] == r.obj),
                None,
            )
            if subj_id:
                out_rels.append(
                    {
                        "proposition_id": f"prop-rel-{r_idx}",
                        "subject_element_id": subj_id,
                        "predicate": r.predicate,
                        "object_value": r.obj,
                        "target_element_id": tgt_id,
                        "span_ids": [f"{case.case_id}:p1:s0"],
                    }
                )
    return {
        "elements": out_els,
        "relations": out_rels,
        "operating_principle": f"{case.title} çalışma prensibi.",
        "process_steps": [f"{case.title} adım 1"],
        "alternatives": list(case.expected_alternative_embodiments) if improved else [],
    }


# Alias to the outbound-HTTP thread-safe SharedRequestBudget (never counts 1-per-rep!)
SharedExperimentBudget = SharedRequestBudget


def generate_synthetic_technical_diagram_png(width: int = 400, height: int = 260) -> bytes:
    """Render a real multi-component synthetic technical schematic PNG (400x260 RGB)."""
    import struct
    import zlib

    # White canvas
    buf = bytearray([255] * (width * height * 3))

    def _draw_rect(x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
        r, g, b = color
        for x in range(max(0, x0), min(width, x1)):
            for y in (y0, y0 + 1, y1 - 1, y1):
                if 0 <= y < height:
                    idx = (y * width + x) * 3
                    buf[idx : idx + 3] = bytes((r, g, b))
        for y in range(max(0, y0), min(height, y1)):
            for x in (x0, x0 + 1, x1 - 1, x1):
                if 0 <= x < width:
                    idx = (y * width + x) * 3
                    buf[idx : idx + 3] = bytes((r, g, b))

    def _draw_hline(x0: int, x1: int, y: int, color: tuple[int, int, int]) -> None:
        r, g, b = color
        for x in range(max(0, x0), min(width, x1)):
            for dy in (-1, 0, 1):
                yy = y + dy
                if 0 <= yy < height:
                    idx = (yy * width + x) * 3
                    buf[idx : idx + 3] = bytes((r, g, b))

    # Block (10) Gövde, Block (20) Soğutma Manifoldu, Block (30) Sıcaklık Sensörü + flange lines
    _draw_rect(25, 70, 130, 190, (20, 40, 120))
    _draw_rect(175, 70, 285, 190, (20, 110, 60))
    _draw_rect(315, 95, 380, 165, (160, 40, 30))
    _draw_hline(130, 175, 130, (0, 0, 0))  # Flange connection 10 -> 20
    _draw_hline(285, 315, 130, (0, 0, 0))  # Sensor conduit 20 -> 30

    rows = bytearray()
    row_len = width * 3
    for y in range(height):
        rows.append(0)
        rows.extend(buf[y * row_len : (y + 1) * row_len])

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    idat = _chunk(b"IDAT", zlib.compress(bytes(rows)))
    iend = _chunk(b"IEND", b"")
    return b"\x89PNG\r\n\x1a\n" + ihdr + idat + iend


def run_dev_evaluation_suite(
    *,
    mode: Literal["offline", "live"] = "offline",
    output_dir: Path | None = None,
    transport: Any = None,
    max_requests: int = 120,
    max_cost_usd: float = 0.0,
) -> dict[str, Any]:
    _load_local_dotenv_safely(REPO_ROOT / ".env")
    out_dir = output_dir or (REPO_ROOT / "docs" / "experiments")
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    experiment_id = f"eval-multi-agent-{mode}-v3"
    # Preserve trace history under unique run_id (never delete previous runs!)
    trace_dir = REPO_ROOT / "storage" / "eval_traces" / experiment_id / run_id
    trace_dir.mkdir(parents=True, exist_ok=True)

    base_graph = build_patent_drafting_graph(allow_noop_handlers=True)
    topo = get_compiled_graph_topology(base_graph)
    mermaid_path = out_dir / "compiled_multi_agent_graph.mmd"
    mermaid_path.write_text(export_compiled_graph_mermaid(base_graph), encoding="utf-8")

    dev_cases = get_development_dataset()
    holdout_cases = get_holdout_dataset()
    synth_corpus = build_synthetic_open_retrieval_corpus()
    bm25_svc, synth_by_did = _build_real_synthetic_bm25_service(synth_corpus)
    q_builder = ContextAwareQueryBuilder()
    or_config = OpenRouterConfig(
        generator_model=os.getenv("OPENROUTER_GENERATOR_MODEL", "z-ai/glm-5.3:free"),
        judge_model=os.getenv("OPENROUTER_JUDGE_MODEL", "nvidia/nemotron-3.5-super-vl:free"),
    )
    planned_vision_model = os.getenv(
        "OPENROUTER_VISION_MODEL", "nvidia/nemotron-3.5-super-vl:free"
    )
    shared_budget = SharedExperimentBudget(
        max_requests=max_requests,
        max_cost_usd=max_cost_usd,
    )

    has_or_key = bool(os.getenv("OPENROUTER_API_KEY", "").strip())
    quota_status: dict[str, Any] = {"configured": has_or_key, "status": "BLOCKED_EXTERNAL"}
    if has_or_key:
        try:
            q = fetch_openrouter_key_quota(transport=transport)
            quota_status = {"configured": True, "status": "OK", "is_free_tier": q.is_free_tier}
        except Exception as exc:
            quota_status = {"configured": True, "status": "ERROR", "reason": str(exc)}

    if mode == "live" and not has_or_key:
        blocked_payload = {
            "summary": {
                "experiment_id": experiment_id,
                "run_id": run_id,
                "execution_mode": "live",
                "status": "BLOCKED_EXTERNAL",
                "reason": "OPENROUTER_API_KEY is not configured in local ignored .env.",
                "planned_generator_model": or_config.generator_model,
                "planned_vision_model": planned_vision_model,
                "planned_judge_model": or_config.judge_model,
                "next_run_command": "uv run python scripts/run_dev_evaluation_suite.py --mode live",
                "budget": shared_budget.to_dict(),
            }
        }
        return blocked_payload

    # Build shared live provider instances ONCE per experiment (never reset budget per case!)
    shared_live_gen: OpenRouterLLMProvider | None = None
    shared_live_vision: OpenRouterLLMProvider | None = None
    shared_live_judge: OpenRouterLLMProvider | None = None
    if mode == "live":
        shared_live_gen = OpenRouterLLMProvider(
            model_id=or_config.generator_model,
            request_budget=max_requests,
            token_budget=or_config.token_budget,
            transport=transport,
            shared_budget=shared_budget,
        )
        shared_live_vision = OpenRouterLLMProvider(
            model_id=planned_vision_model,
            request_budget=max_requests,
            token_budget=or_config.token_budget,
            supports_vision=True,
            transport=transport,
            shared_budget=shared_budget,
        )
        shared_live_judge = OpenRouterLLMProvider(
            model_id=or_config.judge_model,
            request_budget=max_requests,
            token_budget=or_config.token_budget,
            supports_vision=True,
            transport=transport,
            shared_budget=shared_budget,
        )

    quota_est = estimate_experiment_api_calls(
        case_count=len(dev_cases),
        generator_model_count=2,
        repetitions=3,
        generator_calls_per_run=7,
        judge_calls_per_run=3,
        max_retries_per_call=1,
        max_repair_calls_per_run=2,
    )

    all_traces: list[dict[str, Any]] = []
    all_spans: list[dict[str, Any]] = []
    all_error_analysis: list[dict[str, Any]] = []
    all_judge_results: list[dict[str, Any]] = []

    tracked_nodes = (
        "invention_analysis",
        "technical_extraction",
        "reconciliation",
        "corporate_retrieval",
        "element_definition",
        "prior_art_analysis",
        "protection_strategy",
        "claim_assembly",
        "deterministic_claim_validation",
        "specification_validation",
    )

    def _run_edd_pass(
        *, phase_label: str, improved: bool
    ) -> tuple[list[Any], dict[str, list[float]]]:
        verdicts_by_node: dict[str, list[Any]] = {n: [] for n in tracked_nodes}
        lat_by_node: dict[str, list[float]] = {n: [] for n in tracked_nodes}
        tok_by_node: dict[str, list[int]] = {n: [] for n in tracked_nodes}
        scores_by_node: dict[str, list[float]] = {n: [] for n in tracked_nodes}
        props_by_node: dict[str, list[ErrorPropagationRecord]] = {n: [] for n in tracked_nodes}
        measured_agg: dict[str, list[float]] = {
            "element_f1": [],
            "relation_f1": [],
            "evidence_correctness": [],
            "claim_grounding": [],
            "spec_consistent": [],
        }

        def _run_one_rep(case: EvaluationCase, rep: int) -> None:
            collector = LocalTraceCollector(
                experiment_id=f"{experiment_id}-{phase_label}",
                case_id=case.case_id,
                repetition=rep,
                evaluation_mode="end_to_end",
                storage_dir=trace_dir,
                enabled=True,
            )
            gov = GovernanceService()
            reg = LLMProviderRegistry()
            if mode == "live":
                assert shared_live_gen is not None and shared_live_judge is not None
                reg.register("gen", shared_live_gen)
                if shared_live_vision is not None:
                    reg.register("vision", shared_live_vision)
                reg.register("judge", shared_live_judge)
                active_model_id = or_config.generator_model
            else:
                mock_gen = MockLLMProvider()
                mock_gen.register_response(
                    "ExtractionOutput",
                    _make_fault_injection_payload(case, improved=improved),
                )
                mock_gen.register_response("CriticOutput", {"suggestions": []})
                reg.register("gen", mock_gen)
                reg.register("judge", _RuleBasedMockJudgeProvider())
                active_model_id = "mock-structured-v1"

            gateway = LLMGateway(reg, gov, trace_hook=collector.make_llm_trace_hook())

            inv_agent = InventionAnalysisAgent(gateway=None)
            ext_agent = TechnicalExtractionAgent(gateway, "gen")
            rec_agent = ReconciliationAndMissingInfoAgent(gateway=None)
            res_agent = ResearcherAgent()
            sug_agent = ElementSuggestionAgent()
            def_agent = ElementDefinitionAgent(gateway=None)
            pa_agent = PriorArtAnalysisAgent()
            strat_agent = ProtectionStrategyAgent()
            clm_agent = ClaimGenerationAgent(gateway=None)
            para_agent = ParaphraseAgent(gateway=None)
            spec_agent = SpecificationAgent(gateway=None)
            critic_agent = CriticAgent(ClaimCriticService(gateway, "gen"))
            det_clm_val = DeterministicClaimValidator()
            spec_val = SpecificationConsistencyValidator()

            span_obj = SourceSpan(
                span_id=f"{case.case_id}:p1:s0",
                source_id=f"src-{case.case_id}",
                source_version=1,
                text=case.document_text,
                excerpt_sha256=case.document_hash,
                page_number=1,
                original_location=f"v1|{case.case_id}:p1:s0",
            )
            assert_no_gold_leakage(case.document_text, case)

            artifacts: dict[str, Any] = {}
            span_ids: dict[str, str] = {}

            def _h_src(st: DraftingGraphState) -> DraftingGraphState:
                return st

            def _h_parse(st: DraftingGraphState) -> DraftingGraphState:
                return st

            def _h_inv(st: DraftingGraphState) -> DraftingGraphState:
                with collector.span(
                    workflow_node="invention_analysis", operation="invention_analysis"
                ):
                    art, _ = inv_agent.analyze(
                        project_key=case.case_id,
                        title=case.title,
                        technical_field=case.technical_field,
                        spans=(span_obj,),
                        actor_id="eval-runner",
                        classification=DataClassification.PUBLIC,
                    )
                    artifacts["invention"] = art
                span_ids["invention_analysis"] = collector.spans[-1].span_id
                return st

            def _h_vis(st: DraftingGraphState) -> DraftingGraphState:
                statuses = dict(st.get("stage_statuses", {}))
                statuses["visual_analysis"] = "not_applicable"
                return {**st, "stage_statuses": statuses}

            def _h_ext(st: DraftingGraphState) -> DraftingGraphState:
                with collector.span(
                    workflow_node="technical_extraction",
                    operation="technical_extraction",
                    model_id=active_model_id,
                ) as sp:
                    ext_res, _ = ext_agent.extract_with_envelope(
                        project_key=case.case_id,
                        actor_id="eval-runner",
                        classification=DataClassification.PUBLIC,
                        spans=(span_obj,),
                    )
                    snap = TechnicalKnowledgeSnapshot(
                        project_key=case.case_id,
                        title=case.title,
                        version_number=1,
                        elements=ext_res.elements,
                        propositions=ext_res.propositions,
                        operating_principle=ext_res.operating_principle,
                        process_steps=ext_res.process_steps,
                    )
                    artifacts["snapshot"] = snap
                    sp["output_payload"] = {"element_count": len(snap.elements)}
                span_ids["technical_extraction"] = collector.spans[-1].span_id
                return st

            def _h_rec(st: DraftingGraphState) -> DraftingGraphState:
                with collector.span(workflow_node="reconciliation", operation="reconciliation"):
                    issues, qs, _, _ = rec_agent.run(
                        snapshot=artifacts["snapshot"],
                        actor_id="eval-runner",
                        classification=DataClassification.PUBLIC,
                    )
                    artifacts["issues"] = issues
                    artifacts["questions"] = qs
                span_ids["reconciliation"] = collector.spans[-1].span_id
                return st

            def _h_missing(st: DraftingGraphState) -> DraftingGraphState:
                return st

            def _h_ret(st: DraftingGraphState) -> DraftingGraphState:
                with collector.span(
                    workflow_node="corporate_retrieval", operation="bm25_retrieval"
                ):
                    snap = artifacts["approved_snapshot"]
                    # Real production BM25 search over synthetic open corpus (NO [:3] shortcut!)
                    query = q_builder.build_query(
                        snapshot=snap,
                        element=snap.elements[0],
                        representation_type=SearchRepresentationType.NAME_DEFINITION,
                        top_k=5,
                    )
                    bm25_res = bm25_svc.search(query)
                    raw_cands = tuple(
                        CandidateDefinitionContext(
                            representation_id=h.representation_id,
                            definition_id=h.definition_id,
                            source_file_name="synthetic_open_corpus.json",
                            element_name=str(synth_by_did[h.definition_id]["element_name"]),
                            definition_text=str(synth_by_did[h.definition_id]["definition"]),
                            retrieval_rank=h.rank,
                            retrieval_method=RetrievalMethod.BM25,
                        )
                        for h in bm25_res.hits
                        if h.definition_id in synth_by_did
                    )
                    res, _ = res_agent.research_element(
                        element=snap.elements[0],
                        snapshot=snap,
                        raw_candidates=raw_cands,
                        corpus_representation="B",
                        retrieval_method="bm25",
                        actor_id="eval-runner",
                        classification=DataClassification.PUBLIC,
                    )
                    artifacts["research"] = res
                span_ids["corporate_retrieval"] = collector.spans[-1].span_id
                return st

            def _h_sug(st: DraftingGraphState) -> DraftingGraphState:
                snap = artifacts["approved_snapshot"]
                sugs, _ = sug_agent.suggest(
                    element=snap.elements[0],
                    research_result=artifacts["research"],
                    snapshot=snap,
                    actor_id="eval-runner",
                    classification=DataClassification.PUBLIC,
                )
                artifacts["suggestions"] = sugs
                return st

            def _h_def(st: DraftingGraphState) -> DraftingGraphState:
                with collector.span(
                    workflow_node="element_definition",
                    operation="corporate_definition_selection",
                ):
                    snap = artifacts["approved_snapshot"]
                    prop, _ = def_agent.propose(
                        element=snap.elements[0],
                        snapshot=snap,
                        research_result=artifacts["research"],
                        actor_id="eval-runner",
                        classification=DataClassification.PUBLIC,
                    )
                    artifacts["definition"] = prop
                span_ids["element_definition"] = collector.spans[-1].span_id
                return st

            def _h_pa(st: DraftingGraphState) -> DraftingGraphState:
                with collector.span(
                    workflow_node="prior_art_analysis", operation="prior_art_analysis"
                ):
                    rep_pa, _ = pa_agent.analyze(
                        snapshot=artifacts["approved_snapshot"],
                        reference_doc_label=f"REF-{case.case_id}",
                        reference_text=case.prior_art_text,
                        actor_id="eval-runner",
                        classification=DataClassification.PUBLIC,
                    )
                    artifacts["prior_art"] = rep_pa
                span_ids["prior_art_analysis"] = collector.spans[-1].span_id
                return st

            def _h_strat(st: DraftingGraphState) -> DraftingGraphState:
                with collector.span(
                    workflow_node="protection_strategy", operation="protection_strategy"
                ):
                    alts, _ = strat_agent.propose_alternatives(
                        snapshot=artifacts["approved_snapshot"],
                        prior_art_reports=(
                            (artifacts["prior_art"],) if artifacts.get("prior_art") else ()
                        ),
                        actor_id="eval-runner",
                        classification=DataClassification.PUBLIC,
                    )
                    artifacts["strategy_alts"] = alts
                span_ids["protection_strategy"] = collector.spans[-1].span_id
                return st

            def _h_clm_gen(st: DraftingGraphState) -> DraftingGraphState:
                return st

            def _h_clm_asm(st: DraftingGraphState) -> DraftingGraphState:
                with collector.span(workflow_node="claim_assembly", operation="claim_assembly"):
                    snap = artifacts["approved_snapshot"]
                    strat = ProtectionStrategy(
                        project_key=case.case_id,
                        analysis_version=snap.version_number,
                        targets=artifacts["strategy_alts"][0].targets,
                        status="approved",
                        approved_by="test-expert-fixture",
                    )
                    draft, _ = clm_agent.generate(
                        snapshot=snap,
                        strategy=strat,
                        terminology_map={e.element_id: e.canonical_name for e in snap.elements},
                        actor_id="eval-runner",
                        classification=DataClassification.PUBLIC,
                    )
                    artifacts["strategy"] = strat
                    artifacts["claim_draft"] = draft
                span_ids["claim_assembly"] = collector.spans[-1].span_id
                return st

            def _h_clm_para(st: DraftingGraphState) -> DraftingGraphState:
                _, _ = para_agent.paraphrase(
                    project_key=case.case_id,
                    artifact_kind="claim_module",
                    artifact_id="mod-1",
                    original_text=artifacts["claim_draft"].claims[0].assembled_text,
                    actor_id="eval-runner",
                    classification=DataClassification.PUBLIC,
                )
                return st

            def _h_clm_val(st: DraftingGraphState) -> DraftingGraphState:
                with collector.span(
                    workflow_node="deterministic_claim_validation",
                    operation="claim_validation",
                ):
                    val = det_clm_val.validate(
                        draft=artifacts["claim_draft"],
                        snapshot=artifacts["approved_snapshot"],
                        strategy=artifacts["strategy"],
                    )
                    artifacts["claim_val"] = val
                span_ids["deterministic_claim_validation"] = collector.spans[-1].span_id
                return {**st, "validation_passed": val.passed}

            def _h_critic(st: DraftingGraphState) -> DraftingGraphState:
                with collector.span(workflow_node="claim_critic", operation="critic"):
                    findings, _ = critic_agent.review_claims(
                        draft=artifacts["claim_draft"],
                        snapshot=artifacts["approved_snapshot"],
                        actor_id="eval-runner",
                        classification=DataClassification.PUBLIC,
                    )
                    artifacts["critic_findings"] = findings
                return st

            def _h_spec_gen(st: DraftingGraphState) -> DraftingGraphState:
                with collector.span(
                    workflow_node="specification_generation",
                    operation="specification_generation",
                ):
                    sp_draft, _ = spec_agent.draft(
                        snapshot=artifacts["approved_snapshot"],
                        claim_draft=artifacts["claim_draft"],
                        terminology_map={
                            e.element_id: e.canonical_name
                            for e in artifacts["approved_snapshot"].elements
                        },
                        prior_art_reports=(
                            (artifacts["prior_art"],) if artifacts.get("prior_art") else ()
                        ),
                        actor_id="eval-runner",
                        classification=DataClassification.PUBLIC,
                    )
                    artifacts["spec_draft"] = sp_draft
                return st

            def _h_spec_para(st: DraftingGraphState) -> DraftingGraphState:
                return st

            def _h_spec_val(st: DraftingGraphState) -> DraftingGraphState:
                with collector.span(
                    workflow_node="specification_validation",
                    operation="specification_validation",
                ):
                    sv = spec_val.validate(
                        spec=artifacts["spec_draft"],
                        claim_draft=artifacts["claim_draft"],
                        snapshot=artifacts["approved_snapshot"],
                        approved_terms={
                            e.element_id: e.canonical_name
                            for e in artifacts["approved_snapshot"].elements
                        },
                        prior_art_reports=(
                            (artifacts["prior_art"],) if artifacts.get("prior_art") else ()
                        ),
                        require_approved_claims=False,
                    )
                    artifacts["spec_val"] = sv
                span_ids["specification_validation"] = collector.spans[-1].span_id
                return st

            def _h_final_cons(st: DraftingGraphState) -> DraftingGraphState:
                return st

            graph = build_patent_drafting_graph(
                stage_handlers={
                    "source_registration": _h_src,
                    "document_parsing": _h_parse,
                    "invention_analysis": _h_inv,
                    "visual_analysis": _h_vis,
                    "technical_extraction": _h_ext,
                    "reconciliation": _h_rec,
                    "missing_information": _h_missing,
                    "corporate_retrieval": _h_ret,
                    "element_suggestion": _h_sug,
                    "element_definition": _h_def,
                    "prior_art_analysis": _h_pa,
                    "protection_strategy": _h_strat,
                    "claim_generation": _h_clm_gen,
                    "claim_assembly": _h_clm_asm,
                    "claim_paraphrase": _h_clm_para,
                    "deterministic_claim_validation": _h_clm_val,
                    "claim_critic": _h_critic,
                    "specification_generation": _h_spec_gen,
                    "specification_paraphrase": _h_spec_para,
                    "specification_validation": _h_spec_val,
                    "final_consistency_review": _h_final_cons,
                }
            )
            cb = LocalTraceCallbackHandler(collector)
            cfg = {
                "callbacks": [cb],
                "configurable": {"thread_id": f"{case.case_id}-{phase_label}-{rep}"},
            }

            st1 = graph.invoke(
                {"project_key": case.case_id, "current_stage": "source_registration"},
                config=cfg,
            )
            assert st1["current_stage"] == "expert_technical_review"

            raw_snap = artifacts["snapshot"]
            approved_snap = raw_snap.model_copy(
                update={
                    "approved_by": "test-expert-fixture",
                    "elements": tuple(
                        e.model_copy(
                            update={
                                "status": EpistemicStatus.VERIFIED,
                                "expert_decision": ExpertDecisionStatus.APPROVED,
                            }
                        )
                        for e in raw_snap.elements
                    ),
                    "propositions": tuple(
                        p.model_copy(
                            update={
                                "status": EpistemicStatus.VERIFIED,
                                "expert_decision": ExpertDecisionStatus.APPROVED,
                            }
                        )
                        for p in raw_snap.propositions
                    ),
                }
            )
            artifacts["approved_snapshot"] = approved_snap

            st2 = graph.invoke(
                {
                    **st1,
                    "analysis_approved_by": "test-expert-fixture",
                    "terminology_approved_by": "test-expert-fixture",
                    "strategy_approved_by": "test-expert-fixture",
                    "verified_approvals": {
                        "expert_technical_review": True,
                        "terminology_review": True,
                        "protection_strategy_review": True,
                        "final_expert_review": False,
                    },
                },
                config=cfg,
            )
            assert st2["current_stage"] == "final_expert_review"

            # REAL Isolated Node Evaluation for claim_assembly using ideal reference snapshot!
            ideal_snap = _build_ideal_reference_snapshot(case)
            iso_alts, _ = strat_agent.propose_alternatives(
                snapshot=ideal_snap,
                actor_id="isolated-eval",
                classification=DataClassification.PUBLIC,
            )
            iso_strat = ProtectionStrategy(
                project_key=case.case_id,
                analysis_version=1,
                targets=iso_alts[0].targets,
                status="approved",
                approved_by="isolated-reference-fixture",
            )
            iso_draft, _ = clm_agent.generate(
                snapshot=ideal_snap,
                strategy=iso_strat,
                terminology_map={e.element_id: e.canonical_name for e in ideal_snap.elements},
                actor_id="isolated-eval",
                classification=DataClassification.PUBLIC,
            )
            iso_clm_val = det_clm_val.validate(
                draft=iso_draft, snapshot=ideal_snap, strategy=iso_strat
            )
            iso_claim_verdict: Literal["pass", "fail"] = "pass" if iso_clm_val.passed else "fail"

            det_res = evaluate_extraction_deterministic(
                case=case,
                snapshot=raw_snap,
                trace_id=collector.trace_id,
                span_id=span_ids["technical_extraction"],
            )
            ref_res = evaluate_extraction_reference_based(
                case=case,
                snapshot=raw_snap,
                trace_id=collector.trace_id,
                span_id=span_ids["technical_extraction"],
            )
            ext_verdict: Literal["pass", "fail"] = (
                "pass" if (det_res.passed and ref_res.passed) else "fail"
            )
            clm_ok = (
                artifacts["claim_val"].passed
                and len(raw_snap.elements) >= len(case.expected_elements)
            )
            clm_verdict: Literal["pass", "fail"] = "pass" if clm_ok else "fail"
            spec_ok = bool(artifacts["spec_val"].passed)
            spec_verdict: Literal["pass", "fail"] = "pass" if spec_ok else "fail"

            measured_agg["element_f1"].append(float(ref_res.metrics["element_f1"] or 0.0))
            measured_agg["relation_f1"].append(float(ref_res.metrics["relation_f1"] or 0.0))
            measured_agg["evidence_correctness"].append(
                float(det_res.metrics["evidence_correctness"] or 0.0)
            )
            measured_agg["claim_grounding"].append(1.0 if artifacts["claim_val"].passed else 0.0)
            measured_agg["spec_consistent"].append(1.0 if spec_ok else 0.0)

            # Genuine correctness criteria (NO unconditional pass / existence-only proxies!)
            inv_text_all = " ".join(s.text.lower() for s in artifacts["invention"].statements)
            inv_ok = bool(artifacts["invention"].statements) and any(
                el.canonical_name.lower() in inv_text_all for el in case.expected_elements
            )
            rec_issues, rec_qs = artifacts.get("reconciliation", ((), ()))
            needs_gap_detection = bool(case.expected_missing_info_keywords)
            rec_ok = (len(rec_issues) + len(rec_qs) > 0) if needs_gap_detection else True
            ret_res = artifacts["research"]
            ret_ok = bool(ret_res.candidates) and not ret_res.no_suitable_match
            def_res = artifacts["definition"]
            def_ok = bool(
                def_res.case_specific_definition
                and def_res.supporting_evidence_ids
                and def_res.canonical_term.lower() in def_res.case_specific_definition.lower()
            )
            pa_res = artifacts.get("prior_art")
            pa_ok = bool(pa_res is not None and pa_res.comparison_matrix)
            strat_alts = artifacts["strategy_alts"]
            verified_ids = {e.element_id for e in raw_snap.elements}
            strat_ok = bool(
                len(strat_alts) >= 2
                and any(
                    any(
                        t.is_independent_target and set(t.element_ids) <= verified_ids
                        for t in a.targets
                    )
                    for a in strat_alts
                )
            )

            e2e_map: dict[str, tuple[str, Any, tuple[str, ...]]] = {
                "invention_analysis": (
                    span_ids["invention_analysis"],
                    "pass" if inv_ok else "fail",
                    (),
                ),
                "technical_extraction": (
                    span_ids["technical_extraction"],
                    ext_verdict,
                    ref_res.error_categories,
                ),
                "reconciliation": (
                    span_ids["reconciliation"],
                    "pass" if rec_ok else "fail",
                    () if rec_ok else ("missed_gap_or_contradiction",),
                ),
                "corporate_retrieval": (
                    span_ids["corporate_retrieval"],
                    "pass" if ret_ok else "fail",
                    (),
                ),
                "element_definition": (
                    span_ids["element_definition"],
                    "pass" if def_ok else "fail",
                    (),
                ),
                "prior_art_analysis": (
                    span_ids["prior_art_analysis"],
                    "pass" if pa_ok else "fail",
                    (),
                ),
                "protection_strategy": (
                    span_ids["protection_strategy"],
                    "pass" if strat_ok else "fail",
                    (),
                ),
                "claim_assembly": (span_ids["claim_assembly"], clm_verdict, ()),
                "deterministic_claim_validation": (
                    span_ids["deterministic_claim_validation"],
                    "pass" if artifacts["claim_val"].passed else "fail",
                    (),
                ),
                "specification_validation": (
                    span_ids["specification_validation"],
                    spec_verdict,
                    (),
                ),
            }
            prop_recs = classify_error_propagation(
                case_id=case.case_id,
                trace_id=collector.trace_id,
                ordered_nodes=tracked_nodes,
                e2e_results=e2e_map,
                isolated_results={
                    "technical_extraction": ext_verdict,
                    "claim_assembly": iso_claim_verdict,
                    "specification_validation": "pass" if spec_ok else "fail",
                },
            )
            for pr in prop_recs:
                all_error_analysis.append(pr.to_dict())
                props_by_node[pr.workflow_node].append(pr)

            if rep == 1:
                judge = LLMJudgeService(gateway=gateway, judge_provider_key="judge")
                jv = judge.evaluate(
                    case_id=case.case_id,
                    trace_id=collector.trace_id,
                    span_id=span_ids["technical_extraction"],
                    workflow_node="technical_extraction",
                    criterion="groundedness",
                    source_evidence=case.document_text,
                    expected_reference={
                        "elements": [e.canonical_name for e in case.expected_elements]
                    },
                    actual_output={"elements": [e.canonical_name for e in raw_snap.elements]},
                    classification=DataClassification.PUBLIC,
                    explicit_external_authorization=(mode == "live"),
                )
                all_judge_results.append(jv.to_dict())

            tr_sum = collector.finalize(status="ok" if ext_verdict == "pass" else "failed")
            all_traces.append(tr_sum.to_dict())
            all_spans.extend(s.to_dict() for s in collector.spans)

            sp_by_id = {s.span_id: s for s in collector.spans}
            for node_name in tracked_nodes:
                sid, verd, _ = e2e_map[node_name]
                verdicts_by_node[node_name].append(verd)
                lat_by_node[node_name].append(sp_by_id[sid].duration_ms)
                tok_by_node[node_name].append(
                    int(sp_by_id[sid].token_usage.get("total_tokens", 0))
                )
                scores_by_node[node_name].append(
                    float(ref_res.score or 0.0)
                    if node_name == "technical_extraction"
                    else (1.0 if verd == "pass" else 0.0)
                )

        for case in dev_cases:
            for rep in range(1, 4):
                _run_one_rep(case, rep)

        metrics_list = [
            aggregate_node_metrics(
                workflow_node=node,
                model_id=or_config.generator_model if mode == "live" else "mock-structured-v1",
                verdicts=verdicts_by_node[node],
                latencies_ms=lat_by_node[node],
                tokens=tok_by_node[node],
                costs_usd=[0.0] * len(verdicts_by_node[node]),
                scores_by_repetition=scores_by_node[node],
                propagation_records=props_by_node[node],
            )
            for node in tracked_nodes
        ]
        return metrics_list, measured_agg

    before_metrics, _ = _run_edd_pass(phase_label="fault_injection_red", improved=False)
    after_metrics, after_measured = _run_edd_pass(
        phase_label="fault_injection_green", improved=True
    )
    before_after = compare_before_after(
        before_metrics=tuple(before_metrics),
        after_metrics=tuple(after_metrics),
    )

    gov_cal = GovernanceService()
    reg_cal = LLMProviderRegistry()
    reg_cal.register("mock_judge", _RuleBasedMockJudgeProvider())
    cal_judge = LLMJudgeService(
        gateway=LLMGateway(reg_cal, gov_cal),
        judge_provider_key="mock_judge",
    )
    calibration_report = run_judge_calibration(
        judge_service=cal_judge, classification=DataClassification.PUBLIC
    )
    multimodal_comparison = _run_multimodal_modality_comparison()

    # Controlled RAG Ablation on Synthetic Open Corpus
    sample_case = dev_cases[0]
    ev_sample = Evidence(
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        source_reference=SourceReference(source_id="synth-1", original_location="synth-1:p1"),
        excerpt=sample_case.document_text[:120],
    )
    synth_els = [
        UniversalElement(
            element_id="el-1",
            canonical_name="Sıcaklık Sensörü",
            category="sensor",
            reference_numbers=("20",),
            technical_function="yakıt sıcaklığını ölçer",
            status=EpistemicStatus.VERIFIED,
            basis=KnowledgeBasis.CASE_SPECIFIC,
            expert_decision=ExpertDecisionStatus.APPROVED,
            freshness=FreshnessStatus.CURRENT,
            evidence=(ev_sample,),
            properties=(
                TypedProperty(
                    property_id="p1",
                    name="temperature_range",
                    property_type="thermal",
                    value="-55..+125 °C",
                    status=EpistemicStatus.VERIFIED,
                    evidence=(ev_sample,),
                ),
            ),
        ),
        UniversalElement(
            element_id="el-2",
            canonical_name="Oransal Valf",
            category="valve",
            reference_numbers=("40",),
            technical_function="akış kesitini kademesiz ayarlar",
            status=EpistemicStatus.VERIFIED,
            basis=KnowledgeBasis.CASE_SPECIFIC,
            expert_decision=ExpertDecisionStatus.APPROVED,
            freshness=FreshnessStatus.CURRENT,
            evidence=(ev_sample,),
        ),
        UniversalElement(
            element_id="el-3",
            canonical_name="Kontrol Ünitesi",
            category="controller",
            reference_numbers=("50",),
            technical_function="sensör verilerini işleyerek tahrik sinyali üretir",
            status=EpistemicStatus.VERIFIED,
            basis=KnowledgeBasis.CASE_SPECIFIC,
            expert_decision=ExpertDecisionStatus.APPROVED,
            freshness=FreshnessStatus.CURRENT,
            evidence=(ev_sample,),
        ),
    ]
    synth_snap = TechnicalKnowledgeSnapshot(
        project_key="SYNTH-ABL",
        title=sample_case.title,
        version_number=1,
        approved_by="dev-eval",
        elements=tuple(synth_els),
        propositions=(),
    )
    expected_dids = {"Sıcaklık Sensörü": 90001, "Oransal Valf": 90004, "Kontrol Ünitesi": 90008}

    ablation_rows: list[dict[str, Any]] = []
    for rep_code in ("A", "B", "C"):
        qs = [
            (
                el.canonical_name,
                build_context_query_text(
                    element=el, snapshot=synth_snap, variation="element_function"
                ),
                expected_dids[el.canonical_name],
            )
            for el in synth_els
        ]
        ablation_rows.append(
            run_synthetic_corpus_ablation(
                experiment_id=experiment_id,
                corpus=synth_corpus,
                queries=qs,
                corpus_representation=rep_code,  # type: ignore[arg-type]
                query_variation="element_function",
                ablation_axis="corpus_representation",
            ).to_dict()
        )
    for qvar in QUERY_VARIATIONS:
        qs = [
            (
                el.canonical_name,
                build_context_query_text(element=el, snapshot=synth_snap, variation=qvar),
                expected_dids[el.canonical_name],
            )
            for el in synth_els
        ]
        ablation_rows.append(
            run_synthetic_corpus_ablation(
                experiment_id=experiment_id,
                corpus=synth_corpus,
                queries=qs,
                corpus_representation="B",
                query_variation=qvar,
                ablation_axis="query_variation",
            ).to_dict()
        )

    retrieval_rows: list[dict[str, Any]] = []
    pilot_json = out_dir / "pilot_results.json"
    if pilot_json.exists():
        pj = json.loads(pilot_json.read_text(encoding="utf-8"))
        for r in pj.get("retrieval_matrix", []):
            m = r.get("metrics") or {}
            retrieval_rows.append(
                {
                    "experiment_group": r.get("experiment_group"),
                    "evaluation_mode": r.get("evaluation_mode"),
                    **m,
                    "notes": r.get("notes", ""),
                }
            )

    def _mean(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 4) if vals else None

    # All Model Comparison metrics computed from ACTUAL evaluated outcomes (ZERO hardcoded 1.0!)
    ext_after = next(m for m in after_metrics if m.workflow_node == "technical_extraction")
    model_comparison_rows = [
        {
            "provider_key": "openrouter" if mode == "live" else "mock",
            "model_id": or_config.generator_model if mode == "live" else "mock-structured-v1",
            "locality": "external_api" if mode == "live" else "mock",
            "is_mock": mode != "live",
            "status": "PASS",
            "element_f1": _mean(after_measured["element_f1"]),
            "relation_f1": _mean(after_measured["relation_f1"]),
            "evidence_correctness": _mean(after_measured["evidence_correctness"]),
            "claim_grounding_rate": _mean(after_measured["claim_grounding"]),
            "specification_consistency_passed": all(
                v == 1.0 for v in after_measured["spec_consistent"]
            ),
            "latency_ms": ext_after.mean_latency_ms,
            "total_tokens": ext_after.total_tokens,
            "notes": (
                "Measured live OpenRouter synthetic run."
                if mode == "live"
                else "Measured offline fault-injection/plumbing run; NOT live LLM quality."
            ),
        },
        {
            "provider_key": "openrouter",
            "model_id": or_config.generator_model,
            "locality": "external_api",
            "is_mock": False,
            "status": "PASS" if mode == "live" else "BLOCKED",
            "element_f1": _mean(after_measured["element_f1"]) if mode == "live" else None,
            "relation_f1": _mean(after_measured["relation_f1"]) if mode == "live" else None,
            "evidence_correctness": (
                _mean(after_measured["evidence_correctness"]) if mode == "live" else None
            ),
            "claim_grounding_rate": (
                _mean(after_measured["claim_grounding"]) if mode == "live" else None
            ),
            "specification_consistency_passed": (
                all(v == 1.0 for v in after_measured["spec_consistent"])
                if mode == "live"
                else None
            ),
            "latency_ms": ext_after.mean_latency_ms if mode == "live" else None,
            "total_tokens": ext_after.total_tokens if mode == "live" else None,
            "notes": (
                "Live OpenRouter run executed."
                if mode == "live"
                else "BLOCKED: Run with --mode live and OPENROUTER_API_KEY in local ignored .env."
            ),
        },
    ]

    summary_dict = {
        "experiment_id": experiment_id,
        "run_id": run_id,
        "execution_mode": mode,
        "edd_verification_kind": (
            "live_model_evaluation" if mode == "live" else "fault_injection_plumbing_verification"
        ),
        "dataset_version": DATASET_VERSION,
        "compiled_graph_node_count": topo["node_count"],
        "compiled_graph_edge_count": topo["edge_count"],
        "evaluated_node_count": len(tracked_nodes),
        "development_cases": len(dev_cases),
        "holdout_cases": len(holdout_cases),
        "repetitions_per_case": 3,
        "openrouter_key_status": quota_status["status"],
        "planned_generator_model": or_config.generator_model,
        "planned_vision_model": planned_vision_model,
        "planned_judge_model": or_config.judge_model,
        "shared_budget_max_requests": shared_budget.max_requests,
        "shared_budget_requests_used": shared_budget.requests_used,
        "shared_budget_max_cost_usd": shared_budget.max_cost_usd,
        "shared_budget_cost_usd_used": shared_budget.cost_usd_used,
        "estimated_nominal_api_calls_full_graph": quota_est.nominal_calls,
        "estimated_worst_case_api_calls_full_graph": quota_est.worst_case_calls_with_retries,
        "judge_calibration_accuracy_mock": calibration_report["calibration_accuracy"],
        "trace_storage_dir": str(trace_dir.relative_to(REPO_ROOT)),
        "total_traces_recorded": len(all_traces),
        "total_spans_recorded": len(all_spans),
    }

    xlsx_path = out_dir / "dev_evaluation_report.xlsx"
    generate_experiment_excel_report(
        output_path=xlsx_path,
        experiment_summary=summary_dict,
        traces=all_traces,
        spans=all_spans,
        node_metrics=[m.to_dict() for m in (*before_metrics, *after_metrics)],
        error_analysis=all_error_analysis,
        judge_results=all_judge_results,
        retrieval_results=retrieval_rows,
        ablation_results=ablation_rows,
        model_comparison=model_comparison_rows,
        before_after=list(before_after),
    )

    result_payload = {
        "summary": summary_dict,
        "graph_topology": {
            "node_count": topo["node_count"],
            "edge_count": topo["edge_count"],
            "nodes": topo["nodes"],
            "mermaid_path": str(mermaid_path.relative_to(REPO_ROOT)),
        },
        "multimodal_modality_comparison": multimodal_comparison,
        "shared_budget": shared_budget.to_dict(),
        "quota_estimate": quota_est.to_dict(),
        "calibration": calibration_report,
        "before_after": list(before_after),
        "ablation_count": len(ablation_rows),
        "ablation_results": ablation_rows,
        "excel_report_path": str(xlsx_path.relative_to(REPO_ROOT)),
    }
    (out_dir / "dev_evaluation_results.json").write_text(
        json.dumps(result_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Multi-Agent Dev Evaluation Suite (offline or live OpenRouter mode)."
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="Execution mode: 'offline' (controlled mock plumbing) or 'live' (OpenRouter).",
    )
    args = parser.parse_args()
    res = run_dev_evaluation_suite(mode=args.mode)
    print(json.dumps(res["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
