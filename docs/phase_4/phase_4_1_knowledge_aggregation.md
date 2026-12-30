# Phase 4.1 — LLM-Based Per-Unsur Knowledge Aggregation Agent

This technical report documents the Phase 4.1 implementation of the **LLM-based per-Unsur Knowledge Aggregation Agent**, bridging Pre-Phase 4.1 per-Unsur retrieval/selection and future **Tanım Generation** (Phase 4.2).

> **Scope note:** No final `Tanım` Generation, no `İstem` Generation, no live paid LLM benchmarks, no PostgreSQL mutations, and no modifications to frozen Phase 2 prompts or Phase 3 benchmark artifacts were performed.

---

## 1. Motivation & Architecture

```mermaid
flowchart LR
    S1["Stage 1-3\nDocument Intake, Invention Analysis\n& HITL Approved Unsurlar"]
    S6["Stage 6-7\nPatent Retrieval & Shared Scope"]
    S8["Stage 8-9\nPer-Unsur Retrieval &\nSelected Historical Tanımlar"]
    KA["Stage 10 — Phase 4.1\nIndependent Per-Unsur\nKnowledge Aggregation Agent"]
    VAL["Deterministic Provenance Validator\n(target ID, refs, quotes, visuals,\nfact/history separation)"]
    REV["Separate Human Review\nAnnotations (knowledge_review_v1)"]
    BUN["AggregatedKnowledgeBundle\n(deterministic, 0 LLM calls)"]
    FUT["Future Phase 4.2\nTanım Generation (Disabled)"]

    S1 --> KA
    S6 -.shared metadata.-> KA
    S8 -->|"target_element_id isolated"| KA
    KA --> VAL
    VAL --> REV
    VAL --> BUN
    BUN -.-> FUT
```

Each approved target Unsur (`E01`, `E02`, `E03`, …) executes as an independent logical Knowledge Aggregation operation reusing the same configurable agent (`packages/agents/knowledge_aggregation.py`) and strictly receiving only its own selected historical `Tanım` records alongside the shared invention context.

---

## 2. Knowledge Categories & Pydantic Schemas (`packages/domain/knowledge.py`)

Schema versions:
- `KNOWLEDGE_PACKET_SCHEMA_VERSION = "knowledge_packet_v1"`
- `KNOWLEDGE_BUNDLE_SCHEMA_VERSION = "aggregated_knowledge_bundle_v1"`
- `KNOWLEDGE_REVIEW_SCHEMA_VERSION = "knowledge_review_v1"`

Strict LLM output schema `ElementKnowledgeLLMOutput` (compiled cleanly with OpenAI `to_strict_json_schema`, no `dict[str, Any]` or `min_length`/`max_length`):
1. `invention_facts` (`InventionFact`) — explicitly supported by permitted invention documents/visuals only.
2. `historical_technical_knowledge` (`HistoricalKnowledgeItem`) — distinguishes `isolated_historical_observation` from `multi_example_historical_pattern` (never classified as legally established Common General Knowledge).
3. `technical_terminology` (`TechnicalTerminologyItem`) — Turkish patent nouns, alternatives, functional/structural expressions.
4. `functional_patterns` (`FunctionalPattern`) — `confirmed_in_new_invention` | `historically_observed_possible` | `not_established_for_new_invention`.
5. `structural_patterns` (`StructuralPattern`) — connections, positioning, interfaces, relationships, alternatives.
6. `definition_writing_patterns` (`DefinitionWritingPattern`) — expert phrasing patterns without generating target `Tanım` or copying long passages.
7. `applicability_assessments` (`KnowledgeApplicabilityAssessment`) — 5-class applicability taxonomy (`confirmed_by_invention_evidence`, `potentially_applicable_unconfirmed`, `historical_reference_only`, `inapplicable_or_conflicting`, `insufficient_evidence`).
8. `non_transferable_details` (`NonTransferableDetail`) — specific dimensions, materials, shapes, extra parts, operating parameters, mechanisms that must not transfer automatically.
9. `uncertainties` (`KnowledgeUncertainty`) — ambiguities, conflicts, missing evidence (`needs_human_confirmation`).

Runtime wrappers:
- `ElementKnowledgePacket`: stores all 9 categories, `validation_report`, `input_preparation_summary`, `execution_metadata`, `dependency_snapshot`, `readiness_state` (`missing_input`, `stale_input`, `execution_failed`, `validation_failed`, `generated_and_validated`, `human_review_pending`, `human_reviewed`).
- `KnowledgeReviewAnnotation`: stored separately so the original LLM output is never overwritten.
- `AggregatedKnowledgeBundle`: assembled deterministically from validated packets keyed by `target_element_id` (zero LLM calls).

---

## 3. Deterministic Provenance Validation

`validate_knowledge_packet_output(...)` checks:
1. Exact match of `target_element_id` and `target_element_name`.
2. Every cited `historical_definition_id` belongs to the target's included selected historical definitions.
3. Every cited `document_id` belongs to permitted `source_documents`.
4. Quotations (`quote`) match source text under Turkish normalization (`normalize_turkish` + `collapse_whitespace`), recording `verbatim_quote_verification_rate`.
5. Visual references cite valid `image_id` entries from attached images or validated target evidence.
6. Fact/history separation: `InventionFact`, `confirmed_in_new_invention`, and `confirmed_by_invention_evidence` require at least one permitted invention reference.
7. Consistent deduplication of duplicate knowledge items (`duplicate_items_removed`).
8. Rejection of forbidden evaluation-only identifiers (`EXPERT-REF`, `application_as_filed`, `final_tarifname`).
9. Mandatory `evidence_ref_ids` on factual assertions.
10. Rejection of `historical_technical_knowledge` when zero historical definitions were supplied.

> **Disclaimer:** Deterministic provenance validation verifies structural integrity and source grounding only; it does **not** prove semantic correctness of LLM claims.

---

## 4. Versioned Turkish Prompt, Context Budgeting & Provider Integration

- Frozen runtime prompt: [`packages/prompts/knowledge_aggregation_v1.md`](../../packages/prompts/knowledge_aggregation_v1.md) (registered in `packages/prompts/knowledge_aggregation.py`; custom experimental versions supported without overwriting `v1`).
- Context budgeter: `prepare_knowledge_aggregation_context(...)` deduplicates selected historical definitions, tracks included vs. omitted definitions with explicit reasons, estimates Turkish tokens conservatively, and raises `ContextBudgetExceededError` if mandatory invention/target evidence exceeds `max_input_tokens` (never silently truncates mandatory evidence).
- Agent: [`packages/agents/knowledge_aggregation.py`](../../packages/agents/knowledge_aggregation.py) reuses the existing provider-independent `StructuredChatModel` abstraction (OpenAI and OpenRouter adapters), verifies structured-output compatibility without silent model substitution, applies bounded retry/repair (`max_structured_repair_retries`), and never fabricates packets on failure.
- LangGraph subgraph: [`packages/graphs/knowledge_aggregation_workflow.py`](../../packages/graphs/knowledge_aggregation_workflow.py) (`prepare_context` → `aggregate_knowledge` → `validate_packet`), compatible with checkpointing.

---

## 5. Caching, Persistence, Workbench & Experiment Lab

- **Per-target cache:** `knowledge_aggregation_packet_v1` in `WorkbenchCacheStore`. Keyed by invention scope, target ID/content, shared invention analysis hash, approved element list/hierarchy hash, permitted source docs hash, exact selected historical definitions hash, provider/model, prompt version & SHA-256, output schema version, generation params, and context strategy. Does **not** invalidate retrieval caches.
- **Incremental persistence & history:** Latest packets saved atomically under `evaluations/developer_workbench/state_store/<session_id>/knowledge_packets/<tid>.json` plus immutable per-run archives under `knowledge_aggregation_runs/<packet_run_id>/<tid>/` and preserved packet history in `session.knowledge_packet_history_by_id`.
- **Developer Workbench:** Enabled Stage 10 (`apps/developer_workbench/pages/knowledge_aggregation_view.py`) with Mode A/B support, independent provider/model/prompt settings, readiness overview table, **Select All Ready** / **Select Missing / Stale** / **Run Missing / Stale Only** / **Load Saved Result** / **Force Recompute** / **Export Bundle JSON**, 12-tab per-Unsur inspector, and separate human review annotation persistence. Stages 11–13 remain planned/disabled.
- **Experiment Lab:** `packages/evaluation/knowledge_aggregation_benchmark.py` and the new **Knowledge Aggregation Lab (Phase 4.1)** tab in `benchmark_lab_view.py` support `manual_selected`, `top_3`, `top_5`, `top_10`, and `invention_only_control` policies with engineering metrics only (explicitly excluding Precision/Recall/F1 without independent ground truth).

---

## 6. Verification & Live Run Checklist

All scenarios are covered offline via mocked LLMs and clearly labeled synthetic P0485 (`E01`–`E03`) fixtures in [`tests/unit/workbench/test_phase41_knowledge_aggregation.py`](../../tests/unit/workbench/test_phase41_knowledge_aggregation.py).

> **Pending live verification:** Real LLM Knowledge Aggregation runs against OpenRouter/OpenAI for P0485 were not executed automatically. To run live:
> 1. Complete Stage 1–9 for P0485 in the Developer Workbench so valid `selected_historical_definitions_by_id` exist for `E01`–`E03`.
> 2. Open Stage 8 (**Knowledge Aggregation**) in the sidebar, select provider/model (e.g. `openrouter` or `openai`) and verify `OPENROUTER_API_KEY` or `OPENAI_API_KEY` in `.env`.
> 3. Confirm the authorization checkbox and run a single target (`E01`) first to verify structured-output compatibility, latency, and validation report before running all targets.
