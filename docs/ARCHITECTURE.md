# Patent Agent Architecture

| Directory | Responsibility | Status |
| --- | --- | --- |
| `apps/web` | Next.js and TypeScript interface for projects, claims, and sources. | Planned |
| `apps/api` | FastAPI routes, application services, repositories, and database access. | Planned |
| `packages/` | Python core distribution `patent-core` (configured in `packages/pyproject.toml`). | Partly implemented |
| `packages/domain` | Framework-independent domain models (patent documents, elements, definitions, provenance), normalization rules and deterministic identifiers. | Implemented (Phase 1) |
| `packages/rag` | Retrieval layer. `rag.ingestion` turns the corporate element-definition spreadsheet into validated JSONL knowledge-base files. | Ingestion implemented (Phase 1); retrieval planned |
| `packages/evaluation` | Data quality reporting and referential-integrity checks; later retrieval metrics and tracing. | Data quality implemented (Phase 1); metrics planned |
| `packages/agents` | Drafting agents: invention analysis, element suggestions and definitions, claim drafting, critique, specification drafting, and paraphrasing. | Planned (empty modules) |
| `packages/graphs` | LangGraph workflows that orchestrate the agents. | Planned |
| `packages/models` | Model adapters for Ollama or vLLM. | Planned |
| `packages/tests` | Unit tests for the core packages, using synthetic data only. | Implemented (Phase 1) |
| `deploy` | Web and API Docker images and Compose configurations for development and production. | Planned |
| `tests/integration` | Tests across application and library boundaries. | Planned |
| `.github/workflows` | Continuous integration. | Planned |
| `data/` | Local raw and processed datasets. Excluded from Git and Docker build contexts. | Local only |

The web app calls the API. API services coordinate project storage through repositories and invoke drafting workflows from the core packages under `packages/`. The core packages are independent of the web app, HTTP routes, and database. Within the core, `domain` has no dependency on the other packages; `rag` and `evaluation` depend on `domain`.

The planned drafting workflow is:

```
document_intake → invention_analysis → suggest_elements → review_elements → contextual_rag
→ element_definitions → review_definitions → draft_claims → critic → review_claims
→ draft_specification → final_review → save_draft
```

Phase 1 prepares the knowledge base that `contextual_rag` will retrieve from; see [PHASE1_DATA_PREPARATION.md](PHASE1_DATA_PREPARATION.md). The planned retrieval layer combines BM25 and dense search through reciprocal rank fusion. Model adapters connect the workflows to Ollama or vLLM. The evaluation package will also hold retrieval metrics and tracing.
