# Patent Agent Architecture

| Directory | Responsibility | Status |
| --- | --- | --- |
| `apps/web` | Next.js and TypeScript interface for projects, claims, and sources. | Planned |
| `apps/api` | FastAPI routes, application services, repositories, and database access. | Planned |
| `packages/` | Python core distribution `patent-core` (configured in `packages/pyproject.toml`). | Partly implemented |
| `packages/domain` | Framework-independent domain models: knowledge base (patent documents, elements, definitions, provenance), case documents (`cases.py`: roles, content labels with heuristic vs expert source, blocks, images, PDF pages, research features) and benchmark entities (`elements.py`: extracted, approved and reference elements with verification status). Normalization rules and deterministic identifiers. | Implemented (Phases 1–2) |
| `packages/rag` | `rag.ingestion` builds the JSONL knowledge base from the element-definition spreadsheet. `rag.documents` extracts case archives safely, classifies document roles, extracts DOCX/PDF text, tables and images, labels content heuristically, redacts personal and administrative data, and writes sanitized model inputs and the Colab export bundle. `rag.retrieval` provides exact-name, BM25, dense (bge-m3 / e5), RRF hybrid and context-fusion retrievers, query variants A–E and the leakage filter. | Implemented (Phases 1–2); OCR deferred |
| `packages/evaluation` | Data quality reporting (Phase 1); retrieval metrics (Recall/Precision@K, MRR, nDCG) and extraction metrics (strict and optimistic P/R/F1 with aliases and manual mappings); weak-label and pilot benchmarks; experiment runners for retrieval and extraction. Phase 3: local tracing (`tracing`: LangChain callback handler, LangGraph event stream, hosted-tracing guard), deterministic validators, evidence-based LLM judge, per-agent and end-to-end experiments with oracle inputs (`agent_eval`, `experiments/agent_experiment.py`), JSONL/Excel reports, the synthetic pilot benchmark and the blinded ground-truth annotation pilot (`annotation`). | Implemented (Phases 1–3) |
| `packages/agents` | Drafting agents. `element_suggestions` holds the versioned extraction prompt, JSON schema parsing and the backend-independent `ElementExtractor`. `element_definitions` holds the two-branch prompts (general knowledge from historical patents; case-specific knowledge from the current invention) and the ablation prompts. Other agents (invention analysis, claims, critique, specification, paraphrasing) are empty modules. | Extraction and definitions implemented (Phases 2–3); rest planned |
| `packages/graphs` | LangGraph workflows. `graphs.drafting` implements the slice from `document_intake` to `review_definitions` with interrupt-based human review, explicit run configuration, case sources and single-node graphs for independent agent evaluation; later stages attach through `extra_nodes`. | First slice implemented (Phase 3) |
| `packages/models` | Model adapters. `qwen_vl` runs Qwen2.5-VL-3B-Instruct through Hugging Face Transformers (CUDA required; Colab). Phase 3: explicit `ModelSpec`, deterministic fake chat model for tests, OpenRouter chat model with data-classification, kill-switch and no-fallback guards, and the verified candidate catalog. | Qwen-VL, fake and OpenRouter adapters implemented; local drafting adapters planned |
| `packages/tests` | Unit tests for the core packages, using synthetic data only. | Implemented (Phases 1–2) |
| `notebooks/colab` | Thin Colab runners for dense retrieval ablation and multimodal extraction; all logic stays in `packages/`. | Implemented (Phase 2); notebook 01 run on Colab T4 |
| `deploy` | Web and API Docker images and Compose configurations for development and production. | Planned |
| `tests/integration` | Tests across application and library boundaries. | Planned |
| `.github/workflows` | Continuous integration. | Planned |
| `data/` | Local raw, extracted and processed datasets, case outputs, embeddings, model caches, export bundles and experiment artifacts. Excluded from Git and Docker build contexts. | Local only |

The web app calls the API. API services coordinate project storage through repositories and invoke drafting workflows from the core packages under `packages/`. The core packages are independent of the web app, HTTP routes, and database. Within the core, `domain` has no dependency on the other packages; `rag`, `agents` and `evaluation` depend on `domain`; `models` depends only on third-party libraries; `evaluation.experiments` composes `rag`, `agents` and `models`.

The planned drafting workflow is:

```
document_intake → invention_analysis → suggest_elements → review_elements → contextual_rag
→ element_definitions → review_definitions → draft_claims → critic → review_claims
→ draft_specification → final_review → save_draft
```

Phase 1 prepares the knowledge base that `contextual_rag` will retrieve from; see [PHASE1_DATA_PREPARATION.md](PHASE1_DATA_PREPARATION.md). Phase 2 prepares case documents and runs preliminary experiments for `suggest_elements` (multimodal extraction) and `contextual_rag` (retrieval methods R1–R5, query variants A–E); see [PHASE2_EXPERIMENTS.md](PHASE2_EXPERIMENTS.md). Leakage control (excluding a query's own project family and duplicate texts) is part of the retrieval layer, not only of evaluation. Phase 3 implements the first LangGraph slice (`document_intake → suggest_elements → review_elements → contextual_rag → element_definitions → review_definitions`) and local evaluation; see [PHASE3_IMPLEMENTATION.md](PHASE3_IMPLEMENTATION.md). `invention_analysis` is folded into intake and extraction for now. The API, the web app and deployment are not implemented yet.
