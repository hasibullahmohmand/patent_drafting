# Patent Drafting — Full Architecture Specification & Implementation Status (v2.0)

## Scope & Target vs. Realized Architecture
Expert-assisted, source-grounded, Human-in-the-Loop patent drafting system (TUSAŞ Lift-Up).
The expert supplies and reviews multimodal invention sources, resolves missing technical information,
reviews corporate terminology suggestions and prior-art comparisons, selects protection strategy
alternatives, edits modular claims and full specification sections, and explicitly approves every
versioned output before export.

The system MUST NOT:
- Independently declare patentability, novelty, inventive step, or legal validity.
- Treat historical corporate patent definitions as verified facts of the current invention.
- Auto-promote unverified extractions, alternatives, or critic suggestions to verified facts.
- Send restricted/unknown corporate or unpublished invention data to external LLM APIs without explicit policy authorization.

## Target Full Architecture vs. Current Realization Matrix

| Package / Layer | Target Full Architecture Responsibility | Current Realization Status |
| --- | --- | --- |
| `packages/domain` | Framework-independent domain contracts (sources, enums, corporate, embeddings, retrieval) | **IMPLEMENTED** (real domain models, unit tested) |
| `packages/ingestion` | Immutable Excel import, quality rules, normalization, corporate knowledge | **IMPLEMENTED** (real PostgreSQL corpus: 15,131 raw rows, 9,131 definitions, 27,102 A/B/C reps) |
| `packages/rag` | A/B/C representations, BM25, pgvector dense retrieval, RRF hybrid fusion, suitability reranking | **IMPLEMENTED** (dual local dense spaces: 26,392 BGE-M3 + 26,392 Qwen3-Embedding-0.6B float32 vectors, 54,204 total bindings, real GPU hybrid search + active corporate promotion overlay) |
| `packages/models` | Policy-aware Embedding & LLM Gateway (Mock, OpenAI, Anthropic, OpenRouter, Local OpenAI-compatible, BGE-M3, Qwen3-Embedding-0.6B) | **IMPLEMENTED** (OpenAI/Anthropic/OpenRouter/Local HTTP adapters + BGE-M3 & Qwen3-Embedding-0.6B CUDA runtimes; live external API quality eval is `BLOCKED_EXTERNAL` without authorized API key) |
| `packages/documents` | PDF/DOCX/TXT/Image/CAD registration, selective OCR routing, Vision-capable drawing analysis, bounding-box & cross-modal findings | **IMPLEMENTED** (deterministic/vision gateway adapter; local `tesseract` OCR binary optional; proprietary binary CAD returns explicit unsupported/conversion-required status) |
| `packages/knowledge` | Universal Element Model, Typed Properties, Controlled Vocabulary, Category Profiles, Qualified Propositions, Reconciliation, Missing-Info Q&A | **IMPLEMENTED** (strict epistemic/decision/freshness separation, prioritized expert Q&A loop) |
| `packages/agents` | Bounded technical extraction & relation agents with strict span validation | **IMPLEMENTED** (typed properties, directional relations, operating principle, process steps) |
| `packages/drafting` | Corporate terminology review, Prior-Art comparison matrix, Protection strategy alternatives, Modular Claim DAG, 12-section Specification & Abstract + DOCX export | **IMPLEMENTED** (separated corporate RAG vs prior-art flow; versioned jurisdiction rule sets) |
| `packages/validation` | Deterministic semantic/numeric/unit/condition/negation/spec-claim validator + evidence-grounded LLM Critic | **IMPLEMENTED** (strict separation of deterministic rules vs advisory critic) |
| `packages/graphs` | Real LangGraph HITL StateGraph with stage handlers, bounded repair loops, duplicate decision guard, PostgreSQL checkpointing & full DAG dependency tracker | **IMPLEMENTED** (wired into FastAPI `PersistentWorkspaceService`) |
| `packages/evaluation` | Reproducible A/B/C BM25/Dense/Hybrid, extraction, visual, unsupported-rate, spec-consistency, recompute-efficiency & gold-dataset harness | **IMPLEMENTED** (operational metrics live; expert gold-labeled Recall/MRR/F1 require external expert judgments) |
| `apps/api` | PostgreSQL-backed FastAPI ASGI server, durable lease-fenced Worker CLI, forward-only SQL migrations 001–015 | **IMPLEMENTED** (real PostgreSQL persistence, Bearer/dev auth, real job handlers, model-agnostic retrieval runtime, corporate memory promotion overlay) |
| `apps/web` | Full interactive Next.js + TypeScript expert workspace with 7-role source upload, Bearer DOCX export & job polling | **IMPLEMENTED** (all 5 workspace tabs + Turkish `Kaynak Rolü` selector live & TypeScript-verified) |

Modular monolith, PostgreSQL 16 + pgvector, separate model runtime and
persistent worker. No separate graph database or message broker required.
Domain logic must not depend on HTTP, PostgreSQL, or model providers. Existing
migrations 001–012 remain unchanged; forward-only migration 013 adds full-architecture
workspace tables (`visual_analyses`, `missing_info_questions`, `prior_art_analyses`,
`patent_specifications`, `expert_statements`, `recompute_events`).

### Dense embedding persistence (DEV-013)

- `corporate.embedding_models` stores immutable embedding space identities keyed
  by `(config_fingerprint, artifact_fingerprint)` with JSONB configuration
  validated on both write and read-back.
- `corporate.embedding_records` stores immutable float32 pgvector vectors keyed
  by `(embedding_model_id, purpose, input_sha256)`, isolating document and query
  purposes as well as distinct model configs/artifacts.
- `corporate.representation_embeddings` binds `corporate.search_representations`
  to `document` embedding records, preserving source traceability even when
  multiple representations share an identical `input_sha256` vector.
- PostgreSQL triggers (migration 009) reject `UPDATE` on all three tables.
- Concrete PostgreSQL repositories (`PostgresEmbeddingModelRepository`,
  `PostgresEmbeddingRecordRepository`,
  `PostgresRepresentationEmbeddingRepository`), transactional unit of work
  (`PostgresEmbeddingUnitOfWork` / `PostgresEmbeddingUnitOfWorkFactory`), and
  persistent cache adapter (`PostgresEmbeddingCache`) live in
  `apps/api/src/patent_api/repositories/` and implement the ports in
  `packages/rag/embedding_ports.py` and `packages/models/cache.py`.
- `PostgresEmbeddingUnitOfWork` runs at explicit `READ COMMITTED` isolation (so
  `ON CONFLICT DO NOTHING` read-back sees concurrent commits), invalidates all
  repository references after commit/rollback/exit, and marks transactions
  rollback-only after critical persistence errors or aborted (`INERROR`) states.
- `PostgresEmbeddingCache` uses short explicit transactions so database locks
  are never held during GPU inference, processes model groups in deterministic
  `(config_fingerprint, artifact_fingerprint)` order, enforces a fail-closed
  policy requiring registered model identities for both persistent reads and
  writes, persists `document` embeddings by default, and keeps `query`
  embeddings non-persistent unless `persist_queries=True` is explicitly enabled
  (with optional process-local `InMemoryEmbeddingCache`).

## Workflow and invariants

Sources → parse → technical propositions/evidence → expert review → corporate
retrieval and suitability → terminology/definition review → protection strategy
review → modular claim assembly → validation → final expert approval/export.
The expert can return to technical analysis. Stable entity IDs are independent
of document reference numbers. Knowledge and protection strategy are separate.
Unknown is not negative. Approval, evidence, freshness and lifecycle are separate
axes. Historical approvals remain attached to exact versions. Changes invalidate
only affected outputs; model upgrades alone do not revoke historical approvals.

PostgreSQL is authoritative for domain records; checkpoints store workflow state.
Persist decisions and resume work atomically using a durable job/outbox design.
Use bounded retries, idempotency, lease fencing and input-version checks before
publishing results. Claim dependencies are a DAG with alternative paths checked
independently. No automatic promotion of generated text to corporate memory.

## Retrieval and security

Preserve raw Excel rows and duplicate provenance. Corporate definition is the
retrieval unit. Corpus representations and query representations are separate.
Exact match is a candidate, not proof of suitability. BM25 and dense retrieval
must use compatible immutable corpus snapshots; fusion uses rank, not a claimed
probability. Model calls require explicit data-use policy; no external fallback
for restricted or unknown data. Source text is untrusted input, not instructions.

### Methods adopted from the `anisa` branch

- **Reading documents** (`packages/documents/docling_reader.py`): Docling, when the group `documents` is installed, turns Word and PDF files into paragraphs, numbered lists, tables and, in a PDF, cut-out figures; scanned areas are read by EasyOCR in Turkish. What a drawing shows is read by the vision model. The built-in reader stays the reference for a Word file: text missing in Docling's result, or an error, brings it back. Names on a cover page are left out. `PATENT_DOCUMENT_READER=builtin` switches Docling off.
- **Whole documents** (`packages/documents/reading.py`): analysis, extraction and definitions read the invention's documents as connected text with short sentence numbers (`P12`), which the program maps back to the stored spans. A "known design" sentence that uses the invention's own numerals is part of that text; statements about cited documents are not.
- **Two-branch definitions** (`packages/agents/element_definition.py`): the general part sees only corporate records, the case part only this invention's documents and drawings; a third request joins them. One request writes up to 12 elements; those the program refuses are asked once more, and unchanged inputs are not asked again. The model writes element ids; the program inserts reference numbers.
- **Links from drawings**: the extraction model may cite a drawing for a link. Links that only the separate figure reading saw are not added.
- **Corporate part names**: names used by at least five patents are offered to the extraction as vocabulary, when corporate texts may reach the model.
- **One embedding model**: on our 17 reports, adding BGE-M3 to name search + Qwen3 changed no measure beyond chance.
- **Rate limits** (`RequestPacer` in `packages/models/llm_gateway.py`): after HTTP 429 all requests wait and go on at the pace the provider accepted. One request waits at most `PATENT_LLM_RATE_WAIT_SECONDS` (300). A definition that still fails is shown as missing and can be asked for again.
- **Checked quotes** (`packages/agents/extraction.py`): every extracted element carries a verbatim quote. A quote found elsewhere moves the evidence; a quote found nowhere removes the element and is shown to the expert.
- **Drawings with text**: figures travel in the extraction request when the generator reads images.
- **Element hierarchy**: `parent_element_id`; the claim of a part depends on the claim of its whole.
- **Element ranking** (`packages/rag/name_index.py`, `corporate_retrieval.py`): BM25 over element names (word stems) and dense search over name + function are fused by RRF. The problem of the whole invention is not part of the query. The suitability verdict is a label and never reorders. An optional cross-encoder orders the first 20.
- **Search scope**: the approved element list is compared with the element lists of the corporate patents (BM25). `nearest` (10 or 5 patents: up to two records of the same kind of part go first, then the whole corpus), `chosen` (ticked by the expert, never widened) or `all`; stored in `query_payload`.
- **Invention summary**: `TechnicalKnowledgeSnapshot.summary`, approved with the analysis; used for definitions, claims and specification, not for patent selection. Claim modules are worded with the approved definitions.
- **Gap questions**: off unless `PATENT_ASK_MISSING_INFORMATION=1`; the inventor's answers arrive as a document.
- **Leakage protection**: the invention's own patent (`known_patent`, or a file with the same content) is hidden from retrieval.
- **Versioned prompts** (`packages/prompts`) and their comparison in `eval_lab`.

## Delivery

DEV-011-CLOSE: verify source/representation integrity, index freshness and
concurrency, benchmark and tests. DEV-012–017: embedding, pgvector, snapshot,
hybrid retrieval, suitability and evaluation. DEV-018–028: projects, governance,
documents, technical knowledge and extraction/review. DEV-029–037: terminology,
definitions, strategy and claims. DEV-038–042: validation, workflow and recompute.
DEV-043–052: integrated UI, deployment and final experiments. Security, tests and
versioning begin with their dependent features, not at the end.

This is a draft baseline, not a verified implementation specification. The full
237-to-68 requirement traceability matrix, database contracts, jurisdictional
validation rules and expert-labelled evaluation remain open. Do not mark these
complete based on this document.


---

## Implemented Multi-Agent Architecture & Real 26-Node LangGraph Orchestration (v2.0)

### 1. Bounded Role-Specific Agents (`packages/agents/`)
All 13 planned roles share the lightweight universal contract in `packages/agents/contracts.py` (`AgentRoleConfig`, `AgentExecutionEnvelope`, `GroundedStatement`):
- **Analysis (`packages/agents/analysis_agents.py`, `packages/agents/extraction.py`):** `InventionAnalysisAgent`, `VisualAnalysisAgent` (processes all current visual figures; returns `not_applicable` or `blocked` explicitly), `TechnicalExtractionAgent` (segmented extraction with cross-segment deduplication and span validation), `ReconciliationAndMissingInfoAgent`.
- **Research & Terminology (`packages/agents/research_agents.py`):** `ResearcherAgent` (reuses `ContextAwareQueryBuilder`, BM25, local BGE-M3 Dense, Hybrid RRF, `SuitabilityRerankingService` across `A`/`B`/`C` and 7 query variations), `ElementSuggestionAgent`, `ElementDefinitionAgent` (`element_definition.py`; general and case-specific branches, then synthesis), `PriorArtAnalysisAgent`.
- **Drafting & Review (`packages/agents/drafting_agents.py`):** `ProtectionStrategyAgent` (a model plans the claims after reading the whole documents: which elements form the first claim, what each dependent claim adds, which claims are alternatives; `packages/agents/claim_planning.py` checks the plan; fixed rules are the fallback without a model), `ClaimGenerationAgent` (a model words the approved plan; numbers, parents, reference numerals and the closing "ile karakterize edilen" come from `ModularClaimAssembler`), `ParaphraseAgent` (conditional rewrite with deterministic numeric/negation/modality/term drift invariants), `SpecificationAgent` (a model reads the whole documents and the drawings and writes every section, each claim separately; `packages/agents/specification_writing.py` drops paragraphs without a source and unknown numbers; `packages/drafting/specification_docx.py` writes the Word file in the layout of filed applications), `CriticAgent` (advisory findings; cannot approve or override deterministic validators).

### 2. Real 26-Node Compiled LangGraph (`packages/graphs/workflow.py`)
The single-node `advance_stage` dispatcher has been replaced by **26 individually named LangGraph nodes** (`WORKFLOW_SCHEMA_VERSION = "2.0"`, 89 edges) with conditional edges for HITL review gates (`expert_technical_review`, `terminology_review`, `protection_strategy_review`, `final_expert_review`), optional paraphrase (`claim_paraphrase`, `specification_paraphrase`), targeted bounded repair loops (`deterministic_claim_validation` -> `claim_generation`/`corporate_retrieval`/`protection_strategy_review`/`expert_technical_review` by rule; `final_consistency_review` -> `specification_generation`; `specification_validation` -> `specification_generation`), duplicate decision rejection, and legacy 1.0 checkpoint stage migration (`migrate_legacy_checkpoint_stage`). The authentic compiled Mermaid diagram is exported via `export_compiled_graph_mermaid()` (`docs/experiments/compiled_multi_agent_graph.mmd`) and `PersistentWorkspaceService.get_workflow_topology()`.

### 3. Model Gateway, Governance & Local Development Evaluation
- **Model Gateway (`packages/models/llm_gateway.py`):** Supports `mock`, `openai`, `anthropic`, `local_openai` (strict loopback-only `LOCAL`), and `openrouter` (`OpenRouterLLMProvider` with hard free-model, no-fallback, request/token budget, and `GovernanceService` fail-closed `RESTRICTED` data guards). Local dense embeddings support both `BAAI/bge-m3` (`id=1`, rev `5617a9f61b028005a4858fdac845db406aefb181`) and `Qwen/Qwen3-Embedding-0.6B` (`id=115`, rev `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, 1024-d, last-token pooling, left padding, float32 L2 norm) strictly locally via model-agnostic runtime selection (`PATENT_EMBEDDING_MODEL`, `PATENT_EMBEDDING_CONFIG_FINGERPRINT`, `PATENT_EMBEDDING_ARTIFACT_FINGERPRINT`).
- **Evidence Grounding, Report Semantics & Corporate Memory Reuse:** `TechnicalExtractionAgent` requires per-statement `span_ids` (or verified lexical overlap) for technical problem/effect/operating principle/process steps/alternatives—zero `spans[0]` fallback—recording ungrounded statements as unresolved. `packages/documents/research_report.py` reads free-form Research Reports sentence by sentence (semantic model when allowed, conservative rules otherwise), keeps prior-art statements apart from the invention, and stores evidence per conclusion, paired with a 7-role Turkish source role choice in `SourcesStep.tsx`. Approved `corporate.memory_promotions` entries are actively indexed into cross-project corporate retrieval (lexical + active dense model overlay) with fail-closed classification & approved-term checks while leaving raw Excel tables untouched.
- **Dev-Only Evaluation & Local Tracing (`packages/evaluation/`):** Disabled by default in production (`PATENT_EVAL_ENABLED=0`, `PATENT_TRACING_ENABLED=0`). Uses offline JSONL tracing (`LocalTraceCollector`, `LocalTraceCallbackHandler`, zero LangSmith cloud), dev/holdout synthetic datasets, deterministic + reference + `LLMJudgeService` evaluators, E2E vs Isolated error propagation analysis, controlled RAG ablation (including `scripts/benchmark_bge_vs_qwen.py`), and formula-safe 10-sheet Excel reporting.

### 4. Service Modules Behind the API
- `services/corporate_retrieval.py`: one retrieval runtime per representation, corpus and embedding identity. Exact names and aliases, BM25, dense search and approved corporate memory are merged and then judged by suitability. `PATENT_RETRIEVAL_MODE=bm25` is the only way to search lexically while embeddings exist; a partly embedded corpus is an error.
- `services/recompute.py`: elements, properties, relations, statements, targets, claim modules and specification sections are dependency nodes. A change marks only what it reaches; approvals whose technical basis is unchanged are carried to the new analysis version with their original approver.
- `services/workspace_rules.py`: newest sources by role, effective expert decisions, and repair routing. The workflow reads its approval gates from these rules on every write, and resumes at the earliest stage whose output is no longer current.
- Paraphrases, critic findings and claim wording options are proposals. None of them replaces reviewed text without an expert decision.
