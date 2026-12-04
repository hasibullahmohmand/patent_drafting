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
