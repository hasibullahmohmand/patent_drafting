# Final Architectural Requirement & Acceptance Matrix

- **Repository**: `C:\patent_drafting`
- **Branch**: `dev/multi-agent-completion`
- **Date**: 2026-12-30
- **Scope Note**: Historical external ADR source documents and the original 237/68 external requirements spreadsheet are not present in this repository; this matrix maps every verified architectural decision present in `docs/ARCHITECTURE.md`, advisor meeting notes, and independent code reviews directly to its concrete implementation files, database tables, and passing acceptance tests without fabricating missing historical entries.

---

## 1. Core Architectural Invariants & Implementation Matrix

| # | Architectural Decision / Invariant | Implementation File(s) & Key Symbol(s) | Database Table(s) | Acceptance Test(s) | Status |
|---|---|---|---|---|---|
| 1 | Modular Monolith architecture | `apps/api/`, `apps/web/`, `packages/*` | `corporate.*`, `workspace.*` | Full regression suite | **PASS** |
| 2 | PostgreSQL 16 + pgvector + immutable raw data | `deploy/migrations/001`–`015`, `apps/api/src/patent_api/repositories/` | `source_imports`, `source_rows`, `corporate.embedding_records` | `test_postgres_embedding_storage.py`, `test_postgres_embedding_repository.py` | **PASS** |
| 3 | Universal Element Model + Typed Properties + Qualified Propositions | `packages/knowledge/representation.py` (`UniversalElement`, `TypedProperty`, `QualifiedProposition`) | `workspace.analysis_versions` (`knowledge_snapshot JSONB`) | `test_end_to_end_drafting_workflow.py` | **PASS** |
| 4 | Every important technical fact carries own evidence & verification status (no `spans[0]` fallback) | `packages/knowledge/representation.py` (`GroundedTechnicalStatement`, `verify_snapshot_evidence_integrity`), `packages/agents/extraction.py` (`extract_full`, `extract_with_envelope`) | `workspace.analysis_versions`, `workspace.expert_statements` | `test_invariant_1_grounded_technical_statements_have_evidence_and_status`, `test_true_per_statement_evidence_grounding_never_falls_back_to_first_span` | **PASS** |
| 5 | Category Profiles & Controlled Vocabulary active in extraction & Q&A | `packages/knowledge/representation.py` (`DEFAULT_CONTROLLED_VOCABULARY` v2), `packages/knowledge/reconciliation.py` (`MissingInfoQuestionService.generate_questions`) | `workspace.missing_info_questions` | `test_invariant_2_category_profiles_drive_category_specific_questions` | **PASS** |
| 6 | Separation of Case-Specific vs Common General Knowledge & Prior-Art Isolation + Frontend 7-Role Upload | `packages/domain/enums.py` (`DocumentRole`, `INVENTION_EXTRACTION_ROLES`), `apps/api/src/patent_api/main.py` (`run_extraction`), `apps/web/src/features/projects/SourcesStep.tsx` | `workspace.project_sources` (`source_role`) | `test_meeting_aligned_full_workflow_prior_art_restart_freshness_and_promotion`, `npx tsc --noEmit` | **PASS** |
| 7 | Authoritative Research Report structured conclusions (heading + LLM semantic extraction) | `packages/documents/parsing.py` (`ResearchReportConclusions`, `extract_research_report_conclusions`), `packages/documents/research_report.py` (`extract_report`, sentence-level scope and evidence) | `workspace.agent_artifacts` (`research_report_conclusions`) | `test_meeting_aligned_closure.py`, `test_research_report_semantic_llm_extraction_and_unknown_span_rejection` | **PASS** (Offline/Mock) / **BLOCKED_INPUT** (Real Lift Up/DaVinci archives absent) |
| 8 | A/B/C Corporate Representations + BM25 + Dual Local Dense (`BAAI/bge-m3` & `Qwen/Qwen3-Embedding-0.6B`) + RRF Hybrid + Suitability | `packages/models/providers/qwen3_embedding.py`, `packages/models/providers/bge_m3.py`, `apps/api/src/patent_api/embedding_cli.py`, `packages/rag/*` | `corporate.embedding_models` (2), `corporate.embedding_records` (52,784), `corporate.representation_embeddings` (54,204), `workspace.retrieval_runs` | `test_postgres_dense_hybrid_retrieval.py`, `test_qwen_and_final_closure.py`, `scripts/benchmark_bge_vs_qwen.py` | **PASS** |
| 9 | Protection Strategy driven by Research Report & technical feature combinations (not hub degree) | `packages/drafting/claims.py` (`generate_strategy_alternatives`), `packages/agents/drafting_agents.py` (`ProtectionStrategyAgent`), `apps/api/src/patent_api/main.py` (`_h_protection_strategy`) | `workspace.protection_strategies`, `workspace.agent_artifacts` | `test_invariant_3_and_4_strategy_uses_research_report_not_hub_degree_and_combines_features` | **PASS** |
| 10 | Element Definition vs Claim Expression separation + Modular Claim DAG + Deterministic Validation | `packages/drafting/claims.py` (`ModularClaimAssembler`), `packages/validation/claim_validator.py` (`DeterministicClaimValidator`) | `workspace.terminology_decisions`, `workspace.claim_drafts` | `test_final_integrity_closure.py`, `test_architectural_invariants.py` | **PASS** |
| 11 | Full 12-Section Specification + Cross-Section Consistency Validation + Gated DOCX Export | `packages/drafting/specification.py` (`PatentSpecificationGenerator`, `SpecificationConsistencyValidator`, `export_full_patent_docx`) | `workspace.patent_specifications` | `test_verified_corrections.py`, `test_meeting_aligned_closure.py` | **PASS** |
| 12 | Model-Agnostic LLM Gateway + Switchable Semantic LLM Mode (OpenRouter/OpenAI/Anthropic/Local/Mock) | `packages/models/llm_gateway.py`, `apps/api/src/patent_api/main.py` (`PATENT_SEMANTIC_AGENTS_MODE`) | `workspace.audit_log` | `test_invariant_5_semantic_agents_switch_between_deterministic_and_llm_mode` | **PASS** |
| 13 | 13 Bounded Agents & 26-Node Compiled LangGraph with Fail-Closed HITL Gates & Durable Artifacts | `packages/agents/*`, `packages/graphs/workflow.py` (`_gate_is_satisfied`), `apps/api/src/patent_api/main.py` (`advance_workflow_via_langgraph`) | `workspace.workflow_checkpoints`, `workspace.agent_artifacts` | `test_final_production_closure.py`, `test_meeting_aligned_closure.py` | **PASS** |
| 14 | Fine-Grained Selective Recompute (Element, Property, Proposition, Claim Module, Spec Section) & Source Freshness | `packages/graphs/workflow.py` (`DependencyTracker`), `apps/api/src/patent_api/main.py` (`_compute_invention_source_fingerprint`) | `workspace.dependency_nodes`, `workspace.recompute_events` | `test_invariant_6_fine_grained_selective_recompute_preserves_unrelated_artifacts`, `test_meeting_aligned_closure.py` | **PASS** |
| 15 | Multimodal Source Understanding (DOCX/PDF/PNG, Drawing-Only, Cross-Figure Ambiguity) | `packages/documents/parsing.py`, `packages/agents/extraction.py` (`integrate_visual_analyses_into_knowledge`) | `workspace.project_sources`, `workspace.visual_analyses` | `test_multi_agent_integration_closure.py`, `test_final_production_closure.py` | **PASS** (Offline) / **BLOCKED_EXTERNAL** (Live Vision API) |
| 16 | Controlled Corporate Memory Promotion + Active Cross-Project RAG Reuse (versioned, idempotent, rejection/supersession, fail-closed classification, raw Excel untouched) | `deploy/migrations/015_*`, `apps/api/src/patent_api/repositories/project_repository.py`, `apps/api/src/patent_api/main.py` (`promote_to_corporate_memory`, `run_corporate_retrieval`) | `corporate.memory_promotions` | `test_meeting_aligned_closure.py`, `test_corporate_memory_promotion_reusable_across_projects_and_removed_on_rejection` | **PASS** |
| 17 | Local Trace/Span + EDD + 10-Sheet Excel + Per-HTTP Shared Budget (No LangSmith) | `packages/evaluation/*`, `packages/models/llm_gateway.py` (`SharedRequestBudget`), `scripts/run_dev_evaluation_suite.py` | Local JSONL (`storage/eval_traces/`), `docs/experiments/dev_evaluation_report.xlsx` | `test_dev_evaluation_framework.py`, `test_meeting_aligned_closure.py` | **PASS** (Offline & Controlled HTTP) / **BLOCKED_EXTERNAL** (Live OpenRouter API) |

---

### 1.1 Guide-driven corrections (checked on the VM: PostgreSQL 16, BM25 on the real corpus, mock LLM, no GPU)

| Guide rule | Where | Test |
|---|---|---|
| The workflow runs end to end; before, it stopped with an error at `element_suggestion` | `advance_workflow_via_langgraph` | `test_workflow_reaches_completion_and_recomputes_only_the_changed_branch` |
| A second dense search works and embedding spaces never mix | `services/corporate_retrieval.py`, `packages/rag/model_selection.py` | `test_workspace_search_is_model_isolated_and_survives_a_second_call` |
| An exact corporate name is a strong candidate, not proof; no source is labelled as such | `CorporateRetrievalRuntime.search` (`term_status`) | same, and `test_unrelated_corporate_memory_is_not_padded_into_results` |
| Approved terminology and strategy are input conditions of claims | `approve_strategy_and_assemble` | `test_phase1_fencing_qa_abc_stale_and_langgraph_current_version` |
| A new invention source cancels an earlier approval | `_gate_state`, `_entry_stage` | `test_new_invention_source_invalidates_an_earlier_expert_approval` |
| Wrong document roles can be corrected; prior art leaves the invention | `change_source_role` | `test_wrong_document_role_is_corrected_and_prior_art_leaves_the_invention` |
| Only affected branches are recomputed; unaffected approvals and expert wording are carried | `services/recompute.py`, `preserve_expert_wording` | `test_workflow_reaches_completion_and_recomputes_only_the_changed_branch` |
| Failed validation returns to the stage that can repair it | `claim_repair_target` | `test_validation_failure_goes_to_the_stage_that_can_repair_it` |
| Personal identifiers and form fields about people do not reach a model | `packages/governance/security.py` | `test_personal_identifiers_are_removed_and_technical_numbers_stay` |

**Still open:** live LLM/VLM quality, real BBF / Araştırma Raporu documents, expert relevance labels, and
part-function accuracy (needs expert-labelled examples). Patent-level first-stage retrieval and
cross-encoder reranking are research variants in the ARIES reports and are not part of this application.

---

## 2. Deliberate Scope Expansions Beyond Initial Advisor Meeting

1. **Multimodal Technical Drawing Analysis**: Elevated from future work to first-class invention evidence (DOCX/PDF raster extraction, vector-drawing detection, standalone drawings, drawing-only inputs).
2. **Full 12-Section Patent Specification**: Expanded beyond claims-only to unified claims + specification drafting with cross-section consistency validation.
3. **Dual Local Dense Embedding Baseline (`BAAI/bge-m3` + `Qwen/Qwen3-Embedding-0.6B`)**: Both models are locally SHA-256 verified and stored immutably in PostgreSQL/pgvector (`27,102` bindings each across A/B/C, `54,204` total) with model-agnostic runtime selection (`PATENT_EMBEDDING_MODEL`) and controlled benchmark evidence (`docs/experiments/qwen_vs_bge_benchmark.json`).
4. **Versioned PostgreSQL Corporate Memory Promotions**: Replaced direct write-back to raw Excel files with `corporate.memory_promotions` so raw Excel imports remain 100% immutable.
5. **13 Bounded Agents + 26-Node LangGraph + Local EDD/Tracing**: Replaced monolithic prompt flow with measurable per-node orchestration and local JSONL tracing.
