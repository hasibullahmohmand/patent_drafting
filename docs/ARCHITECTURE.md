# Patent Agent Architecture

| Directory | Planned responsibility |
| --- | --- |
| `apps/web` | Next.js and TypeScript interface for projects, claims, and sources. |
| `apps/api` | FastAPI routes, application services, repositories, and database access. |
| `packages/patent-core` | Drafting agents, LangGraph workflows, retrieval, model adapters, and evaluation. |
| `deploy` | Web and API Docker images and Compose configurations for development and production. |
| `tests/integration` | Tests across application and library boundaries. |
| `.github/workflows` | Continuous integration. |

The web app calls the API. API services coordinate project storage through repositories and invoke drafting workflows in `patent-core`. The core package is independent of the web app, HTTP routes, and database.

The drafting agents cover invention analysis, element suggestions and definitions, claim drafting, critique, specification drafting, and paraphrasing. The retrieval layer combines BM25 and dense search through reciprocal rank fusion. Model adapters connect the workflows to Ollama or vLLM. The evaluation package holds metrics and tracing.

## Phase 4.3 — Two-Branch Tanım Generation MVP

Stage 11 (`Tanım Generation`) is implemented using two strictly isolated branches prior to final synthesis:

- **Branch A (`historical_only_general_definition`):** `packages/agents/knowledge_aggregation.py` + `packages/prompts/historical_general_definition_v1.md` (historical `Tanım` records only; zero BBF text/images).
- **Branch B (`Case-Specific Adaptation`):** `packages/agents/element_definitions.py` + `packages/prompts/case_specific_adaptation_v1.md` (permitted invention text/images + multi-component `UnsurRelationship` extraction; zero historical `Tanım` records).
- **Final Synthesis & Deterministic Rendering:** `packages/agents/element_definitions.py` + `packages/prompts/tanim_generation_v1.md` + `packages/domain/tanim.py` (`[E02]` → `[2]` deterministic resolution via approved `UnsurReferenceMapping`, 15 deterministic validation checks).
- **LangGraph Workflow:** `packages/graphs/tanim_generation_workflow.py` with independent branch reuse and HITL interrupt/resume (`approve`, `edit_and_approve`, `revise`, `reject`).
- **Deferred Roadmap:** Query Enrichment, HyDE, new embeddings, BM25/reranking tuning, advanced LLM Critic (`Stage 12`), autonomous multi-Unsur orchestration, and İstem Generation (`Stage 13`).

See [`docs/phase_4/phase_4_3_two_branch_tanim_generation_mvp.md`](phase_4/phase_4_3_two_branch_tanim_generation_mvp.md) for full details.
