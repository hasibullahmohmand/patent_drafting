"""Verified static architecture map linking all 12 layers to real repo files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class ArchitectureNode:
    """One real module/component in the ARIES repository."""

    node_id: str
    layer: str
    label: str
    repo_path: str
    status: str  # "implemented" | "planned"
    description: str
    match_tokens: tuple[str, ...] = ()


@dataclass(frozen=True)
class ArchitectureEdge:
    """Directed data/control dependency between two architecture nodes."""

    source: str
    target: str
    label: str = ""


ARCHITECTURE_LAYERS: tuple[str, ...] = (
    "Domain Schemas",
    "Prompt Files",
    "LLM Providers",
    "Agents",
    "LangGraph Nodes",
    "Database Repositories",
    "Embedding Providers",
    "Semantic Search",
    "BM25",
    "RRF",
    "Reranker Providers",
    "Evaluation Modules",
)

ARCHITECTURE_NODES: tuple[ArchitectureNode, ...] = (
    # Domain schemas
    ArchitectureNode("domain_unsur", "Domain Schemas", "Unsur Domain Models", "packages/domain/unsur.py", "implemented", "Pydantic v2 schemas: SourceDocument, SourceImage, ExtractedElement, UnsurExtractionResult, InventionAnalysisResult, ElementReviewDecision.", ("unsur.py", "domain")),
    ArchitectureNode("domain_tanim", "Domain Schemas", "Tanım Domain & Validators", "packages/domain/tanim.py", "implemented", "Phase 4.3 two-branch Tanım schemas, reference mapping, deterministic [E02]->[2] renderer, isolation & provenance validators.", ("domain/tanim.py", "tanim.py")),
    ArchitectureNode("domain_claims", "Domain Schemas", "Claims Domain, DAG & Validators", "packages/domain/claims.py", "implemented", "Phase 5 Claim Generation schemas, ClaimDependencyGraph DAG builder, Turkish dependency parser, and 13 deterministic validators.", ("domain/claims.py", "claims.py")),
    # Prompts
    ArchitectureNode("prompt_loader", "Prompt Files", "Prompt Loader", "packages/prompts/unsur_extraction.py", "implemented", "Versioned Turkish prompt loader and multimodal HumanMessage builder.", ("prompts/unsur_extraction.py",)),
    ArchitectureNode("prompt_v1", "Prompt Files", "Extraction Prompt v1 (frozen)", "packages/prompts/unsur_extraction_v1.md", "implemented", "Frozen Phase 2.2/2.3 Turkish Unsur extraction prompt.", ("prompt_v1", "v1")),
    ArchitectureNode("prompt_v2", "Prompt Files", "Extraction Prompt v2 (frozen)", "packages/prompts/unsur_extraction_v2.md", "implemented", "Frozen Phase 2.4/2.5/2.6 refined Turkish Unsur extraction prompt.", ("prompt_v2", "v2")),
    ArchitectureNode("prompt_ka_v1", "Prompt Files", "Knowledge Aggregation Prompt v1 (frozen)", "packages/prompts/knowledge_aggregation_v1.md", "implemented", "Frozen Phase 4.1 Turkish Knowledge Aggregation prompt separating invention facts from historical patterns.", ("knowledge_aggregation_v1", "knowledge_aggregation")),
    ArchitectureNode("prompt_hist_gen_v1", "Prompt Files", "Historical General Def Prompt v1 (frozen)", "packages/prompts/historical_general_definition_v1.md", "implemented", "Frozen Phase 4.3 Branch A Turkish prompt (strictly no BBF text/images).", ("historical_general_definition_v1",)),
    ArchitectureNode("prompt_csa_v1", "Prompt Files", "Case-Specific Adaptation Prompt v1 (frozen)", "packages/prompts/case_specific_adaptation_v1.md", "implemented", "Frozen Phase 4.3 Branch B Turkish multimodal prompt (strictly no historical Tanımlar).", ("case_specific_adaptation_v1",)),
    ArchitectureNode("prompt_tanim_v1", "Prompt Files", "Tanım Generation Prompt v1 (frozen)", "packages/prompts/tanim_generation_v1.md", "implemented", "Frozen Phase 4.3 Turkish synthesis prompt combining Branch A and Branch B.", ("tanim_generation_v1",)),
    ArchitectureNode("prompt_claims", "Prompt Files", "Phase 5 Claim Prompts (v1)", "packages/prompts/claim_generation.py", "implemented", "Phase 5 Turkish prompts for feature analysis, claim planning, claim drafting (ile karakterize edilen), and semantic validation.", ("claim_generation", "claim_drafting_v1", "claim_planning_v1", "claim_feature_analysis_v1")),
    ArchitectureNode("prompt_sem_eval_v1", "Prompt Files", "Semantic Unsur Eval Prompt v1 (frozen)", "packages/prompts/unsur_semantic_evaluation_v1.md", "implemented", "Frozen Turkish evaluation-only prompt for evidence-aware semantic Unsur adjudication.", ("unsur_semantic_evaluation_v1", "unsur_semantic_evaluation")),
    # LLM Providers
    ArchitectureNode("llm_base", "LLM Providers", "LLM Base & Config", "packages/models/llms/base.py", "implemented", "LLMConfig, LLMCallRecord, StructuredChatModel protocol.", ("llms/base.py",)),
    ArchitectureNode("llm_openai", "LLM Providers", "OpenAI GPT-6.1 Terra Adapter", "packages/models/llms/openai_adapter.py", "implemented", "Responses API structured-output adapter with reasoning effort & cost estimation.", ("openai_adapter", "OpenAIStructuredChatModel")),
    ArchitectureNode("llm_openrouter", "LLM Providers", "OpenRouter Chat Completions Adapter", "packages/models/llms/openrouter_adapter.py", "implemented", "OpenAI-compatible Chat Completions adapter for OpenRouter models (e.g. Nemotron 3.5 Super VL) with reasoning via extra_body.", ("openrouter_adapter", "OpenRouterStructuredChatModel")),
    # Agents (implemented + planned stubs)
    ArchitectureNode("agent_analysis", "Agents", "Invention Analysis Agent", "packages/agents/invention_analysis.py", "implemented", "Structured invention summary, technical problem/solution, BBF headings.", ("invention_analysis",)),
    ArchitectureNode("agent_elements", "Agents", "Unsur Suggestions Agent", "packages/agents/element_suggestions.py", "implemented", "Structured Unsur extraction using Prompt v1/v2.", ("element_suggestions", "run_element_suggestions")),
    ArchitectureNode("agent_ka", "Agents", "Knowledge Aggregation Agent", "packages/agents/knowledge_aggregation.py", "implemented", "Phase 4.1 mixed-context KA + Phase 4.3 Branch A historical-only General Definition strategy.", ("knowledge_aggregation", "run_knowledge_aggregation", "run_historical_general_definition")),
    ArchitectureNode("agent_defs", "Agents", "Element Definitions Agent", "packages/agents/element_definitions.py", "implemented", "Phase 4.3 Branch B multimodal Case-Specific Adaptation & Final Two-Branch Tanım Generation Agent.", ("element_definitions", "run_case_specific_adaptation", "run_tanim_generation")),
    ArchitectureNode("agent_claims", "Agents", "Claims Agent (Phase 5)", "packages/agents/claims.py", "implemented", "Phase 5 agents: Feature Analysis, Claim Planning, DAG build/validate, Turkish Claim Drafting, Semantic Validation, HITL Review & Export.", ("agents/claims.py", "run_claim_", "Claim Feature Analysis Agent", "Claim Planning Agent", "Claim Drafting Agent", "Claim Semantic Validation Agent")),
    ArchitectureNode("agent_spec", "Agents", "Specification Agent (stub)", "packages/agents/specification.py", "planned", "0-byte planned stub for future Tarifname drafting phase.", ()),
    ArchitectureNode("agent_critic", "Agents", "Critic Agent (stub)", "packages/agents/critic.py", "planned", "0-byte planned stub for future evaluation/critique phase.", ()),
    ArchitectureNode("agent_paraphrase", "Agents", "Paraphrase Agent (stub)", "packages/agents/paraphrase.py", "planned", "0-byte planned stub.", ()),
    # LangGraph
    ArchitectureNode("graph_unsur", "LangGraph Nodes", "Unsur HITL StateGraph", "packages/graphs/unsur_workflow.py", "implemented", "Nodes: document_intake → invention_analysis → suggest_elements → review_elements (interrupt).", ("unsur_workflow", "document_intake", "suggest_elements", "review_elements")),
    ArchitectureNode("graph_ka", "LangGraph Nodes", "Knowledge Aggregation StateGraph", "packages/graphs/knowledge_aggregation_workflow.py", "implemented", "Nodes: prepare_context → aggregate_knowledge → validate_packet (checkpointable).", ("knowledge_aggregation_workflow", "aggregate_knowledge", "validate_packet")),
    ArchitectureNode("graph_tanim", "LangGraph Nodes", "Two-Branch Tanım StateGraph", "packages/graphs/tanim_generation_workflow.py", "implemented", "Phase 4.3 two-branch Tanım Generation StateGraph with HITL interrupt/resume.", ("tanim_generation_workflow", "synthesize_tanim", "resolve_unsur_references")),
    ArchitectureNode("graph_auto_tanim", "LangGraph Nodes", "Automated Tanım Orchestrator", "packages/graphs/automated_tanim_workflow.py", "implemented", "Phase 4.5 two-layer LangGraph orchestration: shared patent retrieval + independent per-target retrieval/selection/Phase 4.3 generation.", ("automated_tanim_workflow", "build_automated_tanim_orchestration_graph")),
    ArchitectureNode("graph_claims", "LangGraph Nodes", "Claim Generation StateGraph", "packages/graphs/claim_generation_workflow.py", "implemented", "Phase 5 LangGraph workflow: feature analysis -> plan -> DAG -> validate -> draft -> validate/revise -> HITL review -> final İSTEMLER.", ("claim_generation_workflow", "build_claim_generation_graph")),
    # Database
    ArchitectureNode("db_conn", "Database Repositories", "PostgreSQL Connection", "packages/rag/database/connection.py", "implemented", "Environment-driven psycopg connection manager and health check.", ("database/connection.py",)),
    ArchitectureNode("db_repos", "Database Repositories", "pgvector Repositories", "packages/rag/database/repositories.py", "implemented", "Exact KNN SQL queries, coverage counts, stored vector samples.", ("repositories.py",)),
    # Embedding Providers
    ArchitectureNode("emb_config", "Embedding Providers", "Embedding Config & Factory", "packages/models/embeddings/factory.py", "implemented", "Model registry: Qwen3-0.6B (1024d), PatentSBERTa (768d), EmbeddingGemma-2 (768d).", ("embeddings/factory.py",)),
    ArchitectureNode("emb_remote", "Embedding Providers", "Remote HTTP Embedding Provider", "packages/models/embeddings/remote_provider.py", "implemented", "Colab FastAPI client with bounded retries & model-specific formatting.", ("remote_provider.py", "RemoteEmbeddingProvider")),
    # Semantic Search
    ArchitectureNode("search_semantic", "Semantic Search", "Semantic Search Service", "packages/rag/search/semantic.py", "implemented", "Query formatters & pgvector Exact KNN wrappers for patents and elements.", ("search/semantic.py", "search_similar_")),
    ArchitectureNode("rag_retrieval", "Semantic Search", "High-Level Retrieval Service", "packages/rag/retrieval.py", "implemented", "Coordinates remote query embedding, vector reuse, pgvector search & HITL boundary.", ("rag/retrieval.py", "SemanticRetrievalService")),
    # BM25
    ArchitectureNode("search_bm25", "BM25", "Turkish-Aware BM25Okapi", "packages/rag/search/bm25.py", "implemented", "Pure-Python BM25Okapi index with Turkish normalization & 1 doc per element_id.", ("search/bm25.py", "BM25SearchService")),
    # RRF
    ArchitectureNode("search_rrf", "RRF", "Reciprocal Rank Fusion", "packages/rag/search/fusion.py", "implemented", "Rank-based RRF combining semantic & BM25 rankings with provenance.", ("fusion.py", "reciprocal_rank_fusion")),
    ArchitectureNode("search_hybrid", "RRF", "Hybrid Retrieval Service", "packages/rag/search/hybrid.py", "implemented", "Coordinates Semantic KNN + Turkish BM25 + RRF fusion.", ("search/hybrid.py", "HybridRetrievalService")),
    # Reranker Providers
    ArchitectureNode("rerank_remote", "Reranker Providers", "Remote BGE Reranker Client", "packages/models/rerankers/remote_provider.py", "implemented", "HTTP client targeting BAAI/bge-reranker-v2-m3 (/health, /rerank).", ("rerankers/remote_provider.py", "RemoteRerankerProvider")),
    ArchitectureNode("rerank_svc", "Reranker Providers", "Cross-Encoder Service & Cache", "packages/rag/search/reranking.py", "implemented", "Score-only reranking preserving provenance & atomic SHA-256 score cache.", ("search/reranking.py", "CrossEncoderRerankingService")),
    # Evaluation Modules
    ArchitectureNode("eval_cases", "Evaluation Modules", "Case Loader & Anti-Leakage", "packages/evaluation/unsur_cases.py", "implemented", "Loads P0257/P0485/P0271/P0209/P0262 with forbidden-marker guards & PII masking.", ("unsur_cases.py",)),
    ArchitectureNode("eval_comp", "Evaluation Modules", "Unsur Comparison & Evidence", "packages/evaluation/unsur_comparison.py", "implemented", "Exact match, quote/image verification, hierarchy check.", ("unsur_comparison.py",)),
    ArchitectureNode("eval_sem_rev", "Evaluation Modules", "Semantic Review (Metrics A–E)", "packages/evaluation/semantic_review.py", "implemented", "Contextual semantic adjudication separating provisional vs human-confirmed.", ("semantic_review.py",)),
    ArchitectureNode("eval_sem_v2", "Evaluation Modules", "Semantic Unsur Evaluator (GT-A/B)", "packages/evaluation/semantic_evaluator.py", "implemented", "Two-stage Hungarian 1-to-1 semantic Unsur evaluator with 10-class taxonomy and human review overlay.", ("semantic_evaluator.py", "semantic_evaluation")),
    ArchitectureNode("eval_metrics", "Evaluation Modules", "IR Evaluation Metrics", "packages/evaluation/metrics.py", "implemented", "P@K, CondensedP@K, R@K, HitRate, MRR, nDCG, JudgmentCoverage, latency stats.", ("evaluation/metrics.py",)),
    ArchitectureNode("eval_p32", "Evaluation Modules", "Phase 3.2 Semantic Benchmark", "packages/evaluation/retrieval_benchmark.py", "implemented", "25 controlled + 5 AI-E2E patent + 70 element frozen benchmark runner.", ("retrieval_benchmark.py",)),
    ArchitectureNode("eval_p33", "Evaluation Modules", "Phase 3.3 Hybrid Benchmark", "packages/evaluation/hybrid_benchmark.py", "implemented", "S1–S3, L1 BM25, H1–H3 Hybrid RRF offline benchmark runner.", ("hybrid_benchmark.py",)),
    ArchitectureNode("eval_p34", "Evaluation Modules", "Phase 3.4 Reranker Benchmark", "packages/evaluation/reranker_benchmark.py", "implemented", "BGE Top-50/depth-sensitivity benchmark & qrels_v3 expansion.", ("reranker_benchmark.py",)),
    ArchitectureNode("eval_p35", "Evaluation Modules", "Phase 3.5 Contextual Benchmark", "packages/evaluation/contextual_benchmark.py", "implemented", "Staged contextual representation benchmark with checkpoint & resume.", ("contextual_benchmark.py",)),
    ArchitectureNode("eval_tanim", "Evaluation Modules", "Tanım Generation Lab (Phase 4.3)", "packages/evaluation/tanim_generation_benchmark.py", "implemented", "Minimal Phase 4.3 Experiment Lab runner with engineering metrics & future ablation config.", ("tanim_generation_benchmark.py",)),
    ArchitectureNode("eval_claims_gt", "Evaluation Modules", "Claim Ground Truth Extractor", "packages/evaluation/claim_ground_truth.py", "implemented", "Phase 5.7 PDF İSTEMLER extractor with line-number cleaning, anomaly flagging, and duplicate SHA-256 detection.", ("claim_ground_truth.py",)),
    ArchitectureNode("eval_claims", "Evaluation Modules", "Claim Evaluation & Benchmark", "packages/evaluation/claim_evaluation.py", "implemented", "Phase 5 Track A/B anti-leakage evaluator with 1-to-1 semantic claim alignment and Metrics A–E.", ("claim_evaluation.py",)),
)

ARCHITECTURE_EDGES: tuple[ArchitectureEdge, ...] = (
    ArchitectureEdge("eval_cases", "graph_unsur", "model-visible inputs"),
    ArchitectureEdge("domain_unsur", "graph_unsur"),
    ArchitectureEdge("graph_unsur", "agent_analysis"),
    ArchitectureEdge("graph_unsur", "agent_elements"),
    ArchitectureEdge("agent_analysis", "llm_openai"),
    ArchitectureEdge("agent_elements", "prompt_loader"),
    ArchitectureEdge("prompt_loader", "prompt_v1"),
    ArchitectureEdge("prompt_loader", "prompt_v2"),
    ArchitectureEdge("agent_elements", "llm_openai"),
    ArchitectureEdge("llm_base", "llm_openai"),
    ArchitectureEdge("llm_base", "llm_openrouter"),
    ArchitectureEdge("prompt_ka_v1", "agent_ka"),
    ArchitectureEdge("agent_ka", "llm_base"),
    ArchitectureEdge("graph_ka", "agent_ka"),
    ArchitectureEdge("agent_elements", "eval_comp"),
    ArchitectureEdge("eval_comp", "eval_sem_rev"),
    ArchitectureEdge("eval_comp", "eval_sem_v2"),
    ArchitectureEdge("prompt_sem_eval_v1", "eval_sem_v2"),
    ArchitectureEdge("graph_unsur", "rag_retrieval", "HITL approved Unsurlar"),
    ArchitectureEdge("rag_retrieval", "emb_remote"),
    ArchitectureEdge("emb_config", "emb_remote"),
    ArchitectureEdge("rag_retrieval", "search_semantic"),
    ArchitectureEdge("search_semantic", "db_repos"),
    ArchitectureEdge("db_conn", "db_repos"),
    ArchitectureEdge("db_conn", "search_bm25"),
    ArchitectureEdge("search_semantic", "search_hybrid"),
    ArchitectureEdge("search_bm25", "search_hybrid"),
    ArchitectureEdge("search_rrf", "search_hybrid"),
    ArchitectureEdge("search_hybrid", "rerank_svc"),
    ArchitectureEdge("rerank_remote", "rerank_svc"),
    ArchitectureEdge("rerank_svc", "eval_p34"),
    ArchitectureEdge("eval_metrics", "eval_p32"),
    ArchitectureEdge("eval_metrics", "eval_p33"),
    ArchitectureEdge("eval_metrics", "eval_p34"),
    ArchitectureEdge("eval_metrics", "eval_p35"),
    ArchitectureEdge("rag_retrieval", "eval_p35"),
    ArchitectureEdge("search_bm25", "eval_p35"),
    ArchitectureEdge("rerank_svc", "eval_p35"),
    ArchitectureEdge("rerank_svc", "agent_defs"),
    ArchitectureEdge("domain_tanim", "agent_defs"),
    ArchitectureEdge("prompt_hist_gen_v1", "agent_ka"),
    ArchitectureEdge("prompt_csa_v1", "agent_defs"),
    ArchitectureEdge("prompt_tanim_v1", "agent_defs"),
    ArchitectureEdge("graph_tanim", "agent_ka"),
    ArchitectureEdge("graph_tanim", "agent_defs"),
    ArchitectureEdge("graph_auto_tanim", "graph_tanim"),
    ArchitectureEdge("graph_auto_tanim", "rag_retrieval"),
    ArchitectureEdge("agent_defs", "eval_tanim"),
    ArchitectureEdge("agent_defs", "agent_claims", "Phase 4.5 Tanımlar"),
    ArchitectureEdge("domain_claims", "agent_claims"),
    ArchitectureEdge("prompt_claims", "agent_claims"),
    ArchitectureEdge("graph_claims", "agent_claims"),
    ArchitectureEdge("agent_claims", "eval_claims"),
    ArchitectureEdge("eval_claims_gt", "eval_claims"),
    ArchitectureEdge("agent_claims", "agent_spec", "planned"),
)


def resolve_catalog_with_disk_check(repo_root: Path | str = ".") -> list[dict[str, object]]:
    """Return architecture nodes verified against actual files on disk."""
    root = Path(repo_root)
    out: list[dict[str, object]] = []
    for node in ARCHITECTURE_NODES:
        full = root / node.repo_path
        exists = full.is_file()
        size_bytes = full.stat().st_size if exists else 0
        out.append(
            {
                "node_id": node.node_id,
                "layer": node.layer,
                "label": node.label,
                "repo_path": node.repo_path,
                "status": node.status,
                "description": node.description,
                "exists": exists,
                "size_bytes": size_bytes,
                "match_tokens": node.match_tokens,
            }
        )
    return out


def compute_node_execution_states(
    trace_events: Iterable[dict[str, object]],
) -> dict[str, str]:
    """Map architecture node IDs to actual trace states (executed / cached / failed)."""
    states: dict[str, str] = {}
    events = list(trace_events)
    for node in ARCHITECTURE_NODES:
        if node.status == "planned":
            states[node.node_id] = "planned"
            continue
        matched_status: str | None = None
        for ev in events:
            haystack = " ".join(
                str(ev.get(k) or "")
                for k in ("file_path", "service_or_agent", "symbol_name", "langgraph_node", "stage_name")
            ).replace("\\", "/")
            if node.repo_path in haystack or any(tok and tok in haystack for tok in node.match_tokens):
                op = str(ev.get("operation_status") or "")
                if op == "failed":
                    matched_status = "failed"
                elif op == "executed" and matched_status != "failed":
                    matched_status = "executed"
                elif op == "cached" and matched_status not in {"failed", "executed"}:
                    matched_status = "cached"
                elif op == "skipped" and matched_status is None:
                    matched_status = "skipped"
        if matched_status:
            states[node.node_id] = matched_status
    return states


def build_architecture_dot(
    *,
    execution_states: dict[str, str] | None = None,
    include_planned: bool = True,
) -> str:
    """Build a Graphviz DOT diagram highlighting actually executed nodes."""
    exec_map = execution_states or {}
    color_map = {
        "executed": ("#dcfce7", "#15803d"),
        "cached": ("#dbeafe", "#1d4ed8"),
        "failed": ("#fee2e2", "#b91c1c"),
        "skipped": ("#fef9c3", "#a16207"),
        "planned": ("#f3f4f6", "#9ca3af"),
        "idle": ("#ffffff", "#475569"),
    }
    lines = [
        "digraph ARIES {",
        '  rankdir=LR;',
        '  graph [fontname="Arial", fontsize=10, splines=true, nodesep=0.35, ranksep=0.55];',
        '  node [shape=box, style="rounded,filled", fontname="Arial", fontsize=9, penwidth=1.4];',
        '  edge [fontname="Arial", fontsize=8, color="#94a3b8"];',
    ]
    for node in ARCHITECTURE_NODES:
        if not include_planned and node.status == "planned":
            continue
        state = exec_map.get(node.node_id, "planned" if node.status == "planned" else "idle")
        fill, border = color_map.get(state, color_map["idle"])
        style = "rounded,filled,dashed" if node.status == "planned" else "rounded,filled"
        badge = "" if state == "idle" else f"\\n[{state.upper()}]"
        label = f"{node.label}{badge}".replace('"', '\\"')
        lines.append(
            f'  "{node.node_id}" [label="{label}", fillcolor="{fill}", color="{border}", style="{style}"];'
        )
    valid_ids = {n.node_id for n in ARCHITECTURE_NODES if include_planned or n.status != "planned"}
    for edge in ARCHITECTURE_EDGES:
        if edge.source not in valid_ids or edge.target not in valid_ids:
            continue
        is_planned = edge.label == "planned"
        style_attr = ', style=dashed, color="#cbd5e1"' if is_planned else ""
        label_attr = f', label="{edge.label}"' if edge.label else ""
        lines.append(f'  "{edge.source}" -> "{edge.target}" [arrowsize=0.7{style_attr}{label_attr}];')
    lines.append("}")
    return "\n".join(lines)
